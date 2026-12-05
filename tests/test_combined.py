"""The combined fault category (PR #2 port) and the driver's ``combined`` strategy (no ngspice).

Draw tests use the real ota_5t / two_stage_miller goldens (text only). Driver, writer and audit
tests use the toy circuit and fake evaluator from conftest: resistor faults only, where a scale or
a delete fails a check and a rewire or float (values unchanged) is silent.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter

import pytest

from conftest import toy_evaluator_factory
from cdb import build
from cdb.check_dataset import audit
from cdb.circuit import Circuit
from cdb.faults import get_category
from cdb.faults.combined import CATEGORY_OF, CombinedFaults, all_singles, apply_edits, name_floats
from cdb.netlist.common import (apply_unified_patch, identifiers, is_normalized, line_ops,
                                suspicious_names, unified_patch)
from cdb.netlist.params import parse_value
from cdb.pipeline.config import load_config
from cdb.pipeline.driver import generate

QUIET = lambda *_: None  # noqa: E731

# First draws of PR #2's dataset/combined/ota_5t/candidates.csv (seed 0, 90 draws).
PR2_OTA_FIRST = [
    "XM4.s vdd->vss + XM6.w 60->15",
    "XM3<->XM6 + XM5 nfet_01v8->nfet_01v8_lvt + XM4.s vdd->vinn",
    "XM1.g vinp->vdd + XM3 pfet->nfet",
    "XM6.d ibias->vdd + XM1 nfet->pfet + XM3.d nleft->ibias",
    "XM6 nfet->pfet + XM2.l 1.0->4",
    "XM4 pfet->nfet + XM1<->XM5 + XM6.d ibias->vdd",
    "XM5 removed + XM6.s vss->vdd",
    "XM1.s tail->ibias + XM4.w 64->80 + XM5.d tail->vinp",
]


def _canon(desc: str) -> str:
    """Numbers as values: our parameter port writes 4.0 where PR #2 wrote 4."""
    return re.sub(r"(?<=[ >])([0-9.]+[a-z]*)", lambda m: repr(parse_value(m.group(1))), desc)


@pytest.fixture(scope="module")
def ota():
    return Circuit("ota_5t")


@pytest.fixture(scope="module")
def tsm():
    return Circuit("two_stage_miller")


# --------------------------------------------------------------------------- the draw
def test_draw_replays_pr2(ota):
    cands = list(CombinedFaults(draws=90).candidates(ota, random.Random(0)))
    assert len(cands) == 90
    got = [_canon(" + ".join(c.args["draws"])) for c in cands[:len(PR2_OTA_FIRST)]]
    assert got == [_canon(d) for d in PR2_OTA_FIRST]


def test_singles_cover_three_families(ota, tsm):
    for c in (ota, tsm):
        fam = Counter(s.family for s in all_singles(c.golden, c.top, [0.5, 2.0]))
        assert set(fam) == {"parameter", "component", "connectivity"}, (c.name, fam)
        ops = Counter(s.op for s in all_singles(c.golden, c.top, [0.5, 2.0]))
        assert {"scale", "swap", "delete", "polarity_flip", "variant", "float", "rewire"} <= set(ops)


@pytest.mark.parametrize("name,draws", [("ota_5t", 90), ("two_stage_miller", 120)])
def test_candidate_contract(name, draws):
    c = Circuit(name)
    golden = c.golden
    for cand in CombinedFaults(draws=draws).candidates(c, random.Random(1)):
        assert is_normalized(cand.faulted_text) and cand.faulted_text != golden
        assert 2 <= len(cand.parts) <= 3
        devices = [s for p in cand.parts for s in p.sites]
        assert len(devices) == len(set(devices)), "two faults touch the same device"
        assert len({p.args["family"] for p in cand.parts}) >= 2
        assert {p.category for p in cand.parts} <= set(CATEGORY_OF.values())
        assert all(p.faulted_text != golden and is_normalized(p.faulted_text) for p in cand.parts)
        # the combination is exactly its parts' edits
        ops = [op for p in cand.parts for op in line_ops(golden, p.faulted_text)]
        from cdb.netlist.common import apply_line_ops
        assert apply_line_ops(golden, ops) == cand.faulted_text
        assert not suspicious_names(golden, cand.faulted_text)
        assert apply_unified_patch(cand.faulted_text, unified_patch(cand.faulted_text, golden)) == golden
        assert all(s.startswith(f"{c.top}/") for s in cand.sites)


def test_floats_get_distinct_fresh_nets(ota):
    singles = [s for s in all_singles(ota.golden, ota.top, [2.0]) if s.op == "float"]
    a, b = singles[0], next(s for s in singles if not (s.devices & singles[0].devices))
    e1, e2 = name_floats(ota.golden, [a, b])
    text = apply_edits(ota.golden, [e1, e2])
    new = identifiers(text) - identifiers(ota.golden)
    assert new == {"n1", "n2"}, new                      # neutral names, one net per float


def test_leave_one_out_texts(ota):
    cand = next(c for c in CombinedFaults(draws=30).candidates(ota, random.Random(3))
                if len(c.parts) == 3)
    loo = CombinedFaults.leave_one_out(ota.golden, cand)
    assert len(loo) == 3
    for i, text in enumerate(loo):
        others = [p for j, p in enumerate(cand.parts) if j != i]
        for p in others:      # every kept fault's lines are present, the undone one's are not
            for op in line_ops(ota.golden, p.faulted_text):
                assert all(line in text.splitlines() for line in op["lines"])
        undone = line_ops(ota.golden, cand.parts[i].faulted_text)
        assert all(ota.golden.splitlines()[k] in text.splitlines()
                   for op in undone for k in range(op["start"], op["end"]))


def test_tier_plan_all_hard():
    assert CombinedFaults().tier_plan({"easy": 5, "medium": 5, "hard": 5}) == \
        {"easy": 0, "medium": 0, "hard": 15}
    assert get_category("parameter").tier_plan({"easy": 5, "medium": 5, "hard": 5}) == \
        {"easy": 5, "medium": 5, "hard": 5}


# --------------------------------------------------------------------------- driver + writer + audit
@pytest.fixture
def combo_toy(toy_root, toy_config_path, fake_categories):
    yml = toy_root / "toy" / "circuit.yaml"
    yml.write_text(yml.read_text().replace("categories: [fakeseq, fakeexh, fakelist]",
                                           "categories: [fakeseq, fakeexh, fakelist, combined]"))
    toy_config_path.write_text(toy_config_path.read_text().replace(
        "  - {category: fakeexh, circuits: [toy]}",
        "  - {category: fakeexh, circuits: [toy]}\n  - {category: combined, circuits: [toy], draws: 60}"))
    return Circuit("toy", toy_root), load_config(toy_config_path)


def _gen(circuit, cfg, jobs=1):
    return generate(circuit, "combined", cfg, cfg.seed, job=cfg.job("toy", "combined"), jobs=jobs,
                    evaluator_factory=toy_evaluator_factory, log=QUIET)


def test_combined_strategy(combo_toy):
    circuit, cfg = combo_toy
    gen = _gen(circuit, cfg)
    assert gen.short == {"easy": 0, "medium": 0, "hard": 0}
    assert len(gen.entries) == 6 and {e.tier for e in gen.entries} == {"hard"}
    for e in gen.entries:
        assert e.basis == "leave_one_out" and 2 <= len(e.faults) <= 3
        assert len(e.loo) == len(e.faults)
        assert all(r["outcome"] in ("clear_failure", "does_not_simulate") for r in e.loo)
    outcomes = Counter(r["outcome"] for r in gen.attempts)
    assert outcomes["accepted"] == 6
    assert outcomes["redundant"] > 0          # rewire/float + one failing fault: undoing it repairs
    assert [r["n"] for r in gen.attempts] == sorted(r["n"] for r in gen.attempts)
    sizes = Counter(len(e.faults) for e in gen.entries)
    assert set(sizes) == {2, 3}               # selection alternates pairs and triples
    mixes = Counter("+".join(sorted({p.pool for p in e.faults})) for e in gen.entries)
    assert len(mixes) >= 2 and max(mixes.values()) <= 3, mixes   # ... and rotates family mixes
    caps = Counter(e.diversity_key for e in gen.entries)
    assert max(caps.values()) <= cfg.difficulty["max_per_diversity_key"]


def test_combined_deterministic_across_workers(combo_toy):
    circuit, cfg = combo_toy
    a, b = _gen(circuit, cfg, jobs=1), _gen(circuit, cfg, jobs=3)
    assert [e.text for e in a.entries] == [e.text for e in b.entries]
    assert a.attempts == b.attempts


def test_combined_build_and_audit(combo_toy, tmp_path, toy_root, toy_config_path):
    _, cfg = combo_toy
    ds = tmp_path / "dataset"
    args = ["--config", str(toy_config_path), "--circuits-root", str(toy_root), "--dataset", str(ds),
            "--work", str(tmp_path / "work"), "--build-dir", str(tmp_path / "build"), "--jobs", "1"]
    assert build.main(args, evaluator_factory=toy_evaluator_factory) == 0
    rep = audit(ds, cfg, toy_root)
    assert rep.ok, rep.problems
    assert rep.counts[("toy", "combined")] == Counter(hard=6)
    metas = [json.loads(p.read_text()) for p in sorted(ds.glob("toy/toy-combo-hard-*/hidden/fault.json"))]
    assert len(metas) == 6
    for m in metas:
        assert m["category"] == "combined" and m["difficulty_basis"] == "leave_one_out"
        assert len(m["leave_one_out"]) == m["n_faults"] == len(m["faults"])
        assert {f["category"] for f in m["faults"]} <= {"parameter", "structural", "connectivity"}
    # the other categories' instances carry no leave_one_out key (their bytes are unchanged)
    other = json.loads(next(ds.glob("toy/toy-fseq-*/hidden/fault.json")).read_text())
    assert "leave_one_out" not in other
    # the audit catches a combination where one fault does not matter
    p = next(ds.glob("toy/toy-combo-hard-*/hidden/fault.json"))
    m = json.loads(p.read_text())
    m["leave_one_out"][0]["outcome"] = "silent"
    p.write_text(json.dumps(m))
    rep = audit(ds, cfg, toy_root)
    assert not rep.ok and any("every fault must matter" in x for x in rep.problems)
