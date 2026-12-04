"""Connectivity fault category: candidate contract, determinism, operator mix, legacy parity.

No simulation: these tests only check the netlists the category proposes.
"""

from __future__ import annotations

import csv
import itertools
import json
import random
import re

import pytest

from cdb.circuit import Circuit
from cdb.faults import get_category
from cdb.faults.connectivity import (OPERATORS, ConnectivityFaults, apply_fault, invert_edits,
                                     make_view, sample_single)
from cdb.netlist.common import (FORBIDDEN_NAME_RE, apply_line_ops, line_ops, new_identifiers,
                                normalize, suspicious_names)
from cdb.netlist.lossless import Netlist
from cdb.paths import REPO_ROOT

CIRCUITS = ["miller_200", "cmirror_prog", "osc_2m"]
N = 300
SEED = 2026
LEGACY = REPO_ROOT / "connectivity" / "dataset" / "connectivity"


def _draw(name: str, n: int = N, seed: int = SEED):
    c = Circuit(name)
    return c, list(itertools.islice(ConnectivityFaults().candidates(c, random.Random(seed)), n))


@pytest.fixture(scope="module", params=CIRCUITS)
def drawn(request):
    return _draw(request.param)


def _top_lines(text: str, top: str) -> set[int]:
    """Line indices strictly inside ``.subckt top`` ... ``.ends``."""
    inside, out = False, set()
    for i, line in enumerate(text.splitlines()):
        tok = line.split()
        head = tok[0].lower() if tok else ""
        if head == ".subckt":
            inside = len(tok) > 1 and tok[1].lower() == top.lower()
        elif head.startswith(".ends"):
            inside = False
        elif inside:
            out.add(i)
    return out


def test_registry():
    cat = get_category("connectivity")
    assert isinstance(cat, ConnectivityFaults)
    assert (cat.name, cat.token, cat.strategy) == ("connectivity", "conn", "sequential")


def test_candidates_are_valid(drawn):
    c, cands = drawn
    golden = c.golden
    assert len(cands) == N
    top_lines = _top_lines(golden, c.top)
    for x in cands:
        t = x.faulted_text
        assert normalize(t) == t, x.description
        assert t != golden, x.description
        assert suspicious_names(golden, t) == [], x.description
        assert apply_line_ops(golden, line_ops(golden, t)) == t
        assert len(t.splitlines()) == len(golden.splitlines()), "connectivity faults only rewire"
        ops = line_ops(golden, t)
        assert all(op["end"] - op["start"] == len(op["lines"]) for op in ops)
        assert {i for op in ops for i in range(op["start"], op["end"])} <= top_lines, \
            f"edit outside {c.top}: {x.description}"
        # the recorded edits are the fault, and their inverse restores the golden exactly
        edits = x.args["edits"]
        assert apply_fault(golden, c.top, edits) == t
        assert apply_fault(t, c.top, invert_edits(edits)) == golden
        assert x.operator in OPERATORS
        assert x.diversity_key == x.operator and x.blocks == []
        assert x.description and "[bias network]" not in x.description
        assert x.pool in ("easy", "medium", "hard")


def test_sites_are_top_elements(drawn):
    c, cands = drawn
    names = {e.name for e in Netlist(c.golden).elements(c.top)}
    for x in cands:
        assert x.sites, x.description
        assert len(set(x.sites)) == len(x.sites)
        for s in x.sites:
            top, _, elem = s.partition("/")
            assert top == c.top and elem in names, s
        assert {e["elem"] for e in x.args["edits"]} == {s.split("/", 1)[1] for s in x.sites}


def test_fresh_nets_are_neutral(drawn):
    c, cands = drawn
    fresh = set()
    for x in cands:
        new = new_identifiers(c.golden, x.faulted_text)
        assert len(new) <= 1, x.description
        fresh |= new
        if x.operator in ("float_terminal", "open_net"):
            assert len(new) == 1, x.description
    assert fresh, "no float/open fault drawn"
    for n in fresh:
        assert not FORBIDDEN_NAME_RE.search(n) and not re.fullmatch(r"net\d+", n), n


def test_deterministic(drawn):
    c, cands = drawn
    _, again = _draw(c.name)
    assert [(x.faulted_text, x.args, x.sites, x.bias_net) for x in cands] == \
           [(x.faulted_text, x.args, x.sites, x.bias_net) for x in again]
    _, other = _draw(c.name, seed=SEED + 1)
    assert [x.faulted_text for x in other] != [x.faulted_text for x in cands]


def test_every_operator_appears(drawn):
    c, cands = drawn
    assert {x.operator for x in cands} == set(OPERATORS)
    assert {x.pool for x in cands} == {"easy", "medium", "hard"}


def test_bias_faults_flagged(drawn):
    c, cands = drawn
    view = make_view(c.golden, c.top, c.bias_nets)
    bias_nets = {n.lower() for n in view.bias_nets()}
    bias = [x for x in cands if x.bias_net]
    assert len(bias) >= N // 10
    # the flag is a property of the edit: some pin moved onto or off a bias net
    refs = {e.name.lower() for n in view.bias_nets() for e in view.diode_ref_devices(n)}
    for x in cands:
        moved = {str(e.get(k, "")).lower() for e in x.args["edits"] if e.get("op") == "set_node"
                 for k in ("old", "new")}
        on_ref = any(str(e.get("elem", "")).lower() in refs for e in x.args["edits"])
        assert x.bias_net == (bool(moved & bias_nets) or on_ref), x.description
    assert all(x.bias_net for x in cands if x.pool == "hard")   # bias draws always touch a bias net
    for x in bias:
        assert x.args["bias_net_name"].lower() in bias_nets | {"reference device"}
    # same edit -> same flag, whatever draw produced it
    flags = {}
    for x in cands:
        flags.setdefault(x.faulted_text, set()).add(x.bias_net)
    assert all(len(v) == 1 for v in flags.values())


@pytest.mark.parametrize("name", CIRCUITS)
def test_bias_nets_match_legacy_heuristic(name):
    c = Circuit(name)
    view = make_view(c.golden, c.top, c.bias_nets)
    detected = sorted(view.detected_bias_nets())
    if c.bias_nets:
        assert sorted(n.lower() for n in c.bias_nets) == detected
    else:  # a circuit listing none in circuit.yaml falls back to the legacy heuristic
        assert sorted(view.bias_nets()) == detected and detected


def _legacy_singles():
    out = []
    for fj in sorted(LEGACY.glob("*/conn_*/fault.json")):
        d = json.loads(fj.read_text())
        if d["fault"]["type"] != "combined":
            out.append(fj)
    return out


@pytest.mark.skipif(not LEGACY.is_dir(), reason="legacy connectivity dataset not present")
@pytest.mark.parametrize("fj", _legacy_singles(), ids=lambda p: f"{p.parents[1].name}-{p.parent.name}")
def test_legacy_single_reproduced(fj):
    """Legacy attempt seed + round-robin index give the same edit (fresh net renamed)."""
    d = json.loads(fj.read_text())
    c = Circuit(fj.parents[1].name)
    rows = list(csv.DictReader(open(fj.parents[1] / "candidates.csv")))
    aseed, tier = d["attempt_seed"], d["sampled_as"]
    idx = next(k for k, r in enumerate(rows) if int(r["attempt_seed"]) == aseed)
    rr = sum(1 for r in rows[:idx + 1] if r["sampled_as"] == tier)
    view = make_view(c.golden, c.top, c.bias_nets)
    f = sample_single(view, tier, rr, aseed)
    assert f is not None
    nodes = view.nl.all_node_names()

    def canon(edits):
        return sorted((e["elem"], e["term"], e["old"], e["new"] if e["new"].lower() in nodes
                       else "<fresh>") for e in edits)

    assert canon(f.edits) == canon(d["edits"])
    assert bool(f.tags.get("nonlocal")) == bool(d["fault"]["tags"].get("nonlocal"))
    assert f.description == d["fault"]["description"].removeprefix("[bias network] ") \
        .replace("net net1", f"net {view.fresh_node()}")
