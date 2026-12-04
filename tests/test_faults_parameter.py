"""Parameter fault category (cdb/faults/parameter.py) and its netlist helpers (cdb/netlist/params.py).

No simulation: these check the candidate set itself (text contract, reversibility, determinism,
legacy parity). Legacy-parity tests skip when the legacy dataset/parameter folder is absent.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from types import SimpleNamespace

import pytest

from cdb.circuit import Circuit
from cdb.faults import get_category
from cdb.faults.parameter import (DEFAULT_FACTORS, MIN_FET_L, MIN_FET_W_PER_FINGER, MIN_MIM_W,
                                  ParameterFaults)
from cdb.netlist.common import (apply_line_ops, apply_unified_patch, gnu_patch, line_ops, normalize,
                                suspicious_names, unified_patch)
from cdb.netlist.params import format_value, parse_devices, parse_value, set_param
from cdb.paths import REPO_ROOT

EXPECTED_COUNTS = {"bandgap_ref": 219, "capless_ldo": 339}   # = legacy candidates.csv rows
CIRCUITS = sorted(EXPECTED_COUNTS)
LEGACY = REPO_ROOT / "dataset" / "parameter"


@pytest.fixture(scope="module", params=CIRCUITS)
def circ_cands(request):
    circ = Circuit(request.param)
    return circ, list(ParameterFaults().candidates(circ, random.Random(0)))


def _device(c):
    return c.sites[0].split("/", 1)[1]


# --------------------------------------------------------------------------- values
@pytest.mark.parametrize("text,value", [("2.2k", 2200), ("3p", 3e-12), ("750k", 7.5e5), ("72", 72),
                                        ("1.0", 1.0), ("10meg", 1e7), ("10MEG", 1e7), ("0.35", 0.35),
                                        ("1e+05", 1e5), ("3pF", 3e-12), (".5u", 5e-7), ("-2m", -2e-3)])
def test_parse_value(text, value):
    assert parse_value(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["vdd", "sky130_fd_pr__pfet_01v8", "", "k3"])
def test_parse_value_rejects_non_numbers(text):
    assert parse_value(text) is None


def test_format_keeps_suffix():
    assert format_value(1100.0, "2.2k") == "1.1k"
    assert format_value(36.0, "72") == "36"
    assert format_value(1e7, "1MEG") == "10MEG"
    assert format_value(0.75e-12, "3p") == "0.75p"
    assert format_value(57.6, "72") == "57.6"


@pytest.mark.parametrize("like", ["2.2k", "3p", "750k", "72", "1.0", "10meg", "0.35", "150", "850p"])
@pytest.mark.parametrize("factor", DEFAULT_FACTORS)
def test_format_parse_round_trip(like, factor):
    x = parse_value(like) * factor
    tok = format_value(x, like)
    assert parse_value(tok) == pytest.approx(x, rel=5e-4)          # 4 significant figures
    suf = like.lstrip("0123456789.+-e")
    assert tok.endswith(suf)
    assert format_value(parse_value(tok), like) == tok             # stable once formatted


# --------------------------------------------------------------------------- devices
SCOPED = """.subckt helper a b
XH1 a b sky130_fd_pr__nfet_01v8 l=0.5 w=2
.ends helper
.subckt dut in out vss
XM1 out in vss vss sky130_fd_pr__nfet_01v8 L=0.5 w=4 nf=2
.subckt inner p q
R9 p q 1k
.ends inner
R1 in out 2.2k
XU1 in out helper
.ends dut
R0 in out 5k
"""


def test_parse_devices_scope():
    names = [d.name for d in parse_devices(SCOPED)]
    assert names == ["XH1", "XM1", "R9", "R1", "XU1", "R0"]
    top = parse_devices(SCOPED, subckt="DUT")
    assert [d.name for d in top] == ["XM1", "R1", "XU1"]
    assert {d.subckt for d in top} == {"dut"}
    xm1 = top[0]
    assert xm1.model == "sky130_fd_pr__nfet_01v8" and xm1.nodes == ["out", "in", "vss", "vss"]
    assert xm1.params == {"l": "0.5", "w": "4", "nf": "2"}
    assert top[1].params == {"value": "2.2k"} and top[1].kind == "R"


def test_set_param():
    line = "XM1 out in vss vss sky130_fd_pr__nfet_01v8 L=0.5 w=4 nf=2"
    assert set_param(line, "l", "1") == "XM1 out in vss vss sky130_fd_pr__nfet_01v8 L=1 w=4 nf=2"
    assert set_param(line, "w", "8").endswith(" w=8 nf=2")
    assert set_param(line, "m", "2", insert=True).endswith(" nf=2 m=2")
    with pytest.raises(KeyError):
        set_param(line, "m", "2")
    assert set_param("R1 in out 2.2k", "value", "4.4k") == "R1 in out 4.4k"


def test_only_top_devices_are_edited():
    golden = normalize(SCOPED)
    fake = SimpleNamespace(name="scoped", top="dut", golden=golden)
    cands = list(ParameterFaults().candidates(fake, random.Random(0)))
    assert cands
    assert {_device(c) for c in cands} == {"XM1", "R1"}
    assert all(c.sites[0].startswith("dut/") for c in cands)
    helper_line = golden.splitlines()[1]
    assert all(helper_line in c.faulted_text.splitlines() for c in cands)


def test_continued_devices_are_skipped():
    text = ".subckt dut a b\nXM1 a b a b sky130_fd_pr__nfet_01v8 l=0.5\n+ w=4\nR1 a b 1k\n.ends dut\n"
    fake = SimpleNamespace(name="cont", top="dut", golden=text)
    cands = list(ParameterFaults().candidates(fake, random.Random(0)))
    assert {_device(c) for c in cands} == {"R1"}


# --------------------------------------------------------------------------- category
def test_category_registration():
    cat = get_category("parameter")
    assert isinstance(cat, ParameterFaults)
    assert (cat.name, cat.token, cat.strategy) == ("parameter", "param", "exhaustive")
    for name in CIRCUITS:
        assert cat.supports(Circuit(name))


def test_counts(circ_cands):
    circ, cands = circ_cands
    assert len(cands) == EXPECTED_COUNTS[circ.name]


def test_candidate_fields(circ_cands):
    circ, cands = circ_cands
    for c in cands:
        assert c.operator == "scale"
        assert len(c.sites) == 1 and c.sites[0].startswith(f"{circ.top}/")
        assert set(c.args) == {"param", "old", "new", "factor", "implicit"}
        assert c.diversity_key == f"scale:{c.args['param']}" == c.div_key
        assert c.args["param"] in ("w", "l", "m", "value")
        assert c.blocks == [] and c.bias_net is False and c.nets == []
        assert c.description.startswith(f"{_device(c)} {c.args['param']} scaled ")
        assert c.description.endswith(f" -> {c.args['new']})")
        json.dumps(c.record())


def test_text_contract(circ_cands):
    circ, cands = circ_cands
    golden = circ.golden
    gl = golden.splitlines()
    for c in cands:
        t = c.faulted_text
        assert normalize(t) == t
        assert t != golden
        ops = line_ops(golden, t)
        assert len(ops) == 1, c.description
        op = ops[0]
        assert op["end"] - op["start"] == 1 and len(op["lines"]) == 1, c.description
        old, new = gl[op["start"]].split(), op["lines"][0].split()
        assert old[0] == new[0] == _device(c)                         # the site's own line
        p, a = c.args["param"], c.args
        if a["implicit"]:
            assert new == old + [f"{p}={a['new']}"] and a["old"] == "1"
        elif p == "value":
            assert old[3] == a["old"] and new[3] == a["new"] and old[:3] + old[4:] == new[:3] + new[4:]
        else:
            diff = [(x, y) for x, y in zip(old, new) if x != y]
            assert len(old) == len(new) and diff == [(f"{p}={a['old']}", f"{p}={a['new']}")]
        assert parse_value(a["new"]) == pytest.approx(parse_value(a["old"]) * a["factor"], rel=1e-3)
        assert suspicious_names(golden, t) == []


def test_inverse_restores_golden(circ_cands):
    circ, cands = circ_cands
    golden = circ.golden
    for c in cands:
        t = c.faulted_text
        assert apply_line_ops(t, line_ops(t, golden)) == golden
        assert apply_line_ops(golden, line_ops(golden, t)) == t
        assert apply_unified_patch(t, unified_patch(t, golden)) == golden
        assert apply_unified_patch(golden, unified_patch(golden, t)) == t


@pytest.mark.skipif(shutil.which("patch") is None, reason="`patch` not on PATH")
def test_gnu_patch_inverse_sample(circ_cands):
    circ, cands = circ_cands
    for c in cands[:: max(1, len(cands) // 8)]:
        assert gnu_patch(c.faulted_text, unified_patch(c.faulted_text, circ.golden)) == circ.golden


def test_unique_and_deterministic(circ_cands):
    circ, cands = circ_cands
    texts = [c.faulted_text for c in cands]
    assert len(set(texts)) == len(texts)
    again = list(ParameterFaults().candidates(Circuit(circ.name), random.Random(12345)))
    assert [c.faulted_text for c in again] == texts
    assert [(c.sites, c.args, c.description) for c in again] == [(c.sites, c.args, c.description)
                                                                 for c in cands]


def test_sky130_minimum_sizes(circ_cands):
    circ, cands = circ_cands
    devs = {d.name: d for d in parse_devices(circ.golden, subckt=circ.top)}
    for c in cands:
        d, p, v = devs[_device(c)], c.args["param"], parse_value(c.args["new"])
        model = (d.model or "").lower()
        if "fet" in model and p == "l":
            assert v >= MIN_FET_L
        if "fet" in model and p == "w":
            assert v / (parse_value(d.params.get("nf", "1")) or 1) >= MIN_FET_W_PER_FINGER
        if "cap_" in model and p == "w":
            assert v >= MIN_MIM_W
        if p == "m":
            assert c.args["new"].isdigit() and int(c.args["new"]) >= 1


def test_bandgap_specifics():
    circ = Circuit("bandgap_ref")
    cands = list(ParameterFaults().candidates(circ, random.Random(0)))
    by = {(_device(c), c.args["param"], c.args["new"]): c for c in cands}
    assert by[("XM2", "w", "36")].description == "XM2 w scaled 0.25x (144 -> 36)"
    # unit BJTs / caps in parallel are one site (the first of each group)
    devices = {_device(c) for c in cands}
    assert "XQ1A" in devices and not devices & {"XQ1B", "XQ1H", "XQREFB", "XCREF2"}
    # BJT count: m=1 is implicit (mult= is mismatch only) -> inserted
    q0 = [c for c in cands if _device(c) == "XQ0"]
    assert [c.args["new"] for c in q0] == ["2", "4", "10"]
    assert all(c.args["implicit"] and c.diversity_key == "scale:m" for c in q0)
    assert q0[0].description == "XQ0 m scaled 2x (implicit 1 -> 2)"
    q0_line = next(l for l in q0[0].faulted_text.splitlines() if l.startswith("XQ0 "))
    assert q0_line == "XQ0 va va vss vss sky130_fd_pr__npn_05v5_W1p00L1p00 mult=1 m=2"


# --------------------------------------------------------------------------- legacy parity
@pytest.mark.skipif(not LEGACY.is_dir(), reason="legacy dataset/parameter not present")
def test_matches_legacy_candidates_csv(circ_cands):
    circ, cands = circ_cands
    rows = list(csv.DictReader(open(LEGACY / circ.name / "candidates.csv")))
    assert [(r["device"], r["param"], r["old"], r["new"]) for r in rows] == \
           [(_device(c), c.args["param"], c.args["old"], c.args["new"]) for c in cands]
    assert all(abs(float(r["factor"]) - c.args["factor"]) < 1e-9 for r, c in zip(rows, cands))


@pytest.mark.skipif(not LEGACY.is_dir(), reason="legacy dataset/parameter not present")
def test_legacy_instances_are_candidates(circ_cands):
    circ, cands = circ_cands
    by = {(_device(c), c.args["param"], c.args["new"]): c for c in cands}
    insts = sorted((LEGACY / circ.name).glob("*/fault.json"))
    assert insts
    for f in insts:
        e = json.loads(f.read_text())["edits"][0]
        c = by[(e["device"], e["param"], e["new"])]
        legacy_faulted = (f.parent / "faulted.spi").read_text()
        assert normalize(legacy_faulted) == c.faulted_text
