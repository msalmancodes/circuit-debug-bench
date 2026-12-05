"""Engine tests with a synthetic circuit, a fake evaluator and fake categories (no ngspice).

Covers acceptance, symptom dedup, tiering + rank fallback, the diversity cap, the composer
(line-op merge, overlap rejection, identifier-collision renaming), determinism across worker
counts, the writer layout and fault.json schema, the audit (passes, and catches injected defects),
the cache and the atomic publish.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from conftest import FakeEvaluator, FakeList, make_candidate, scaled, toy_evaluator_factory
from cdb import build
from cdb.check_dataset import audit, compare, defines_subckt, exponent_tokens
from cdb.check_dataset import Report as AuditReport
from cdb.evaluators.base import EvalResult
from cdb.faults import get_category
from cdb.netlist.common import (identifiers, is_normalized, line_ops, new_identifiers, normalize,
                                rename_identifiers)
from cdb.pipeline.cache import EvalCache, cache_key, is_transient
from cdb.pipeline.composer import (ComposeError, compatible, compose, rename_in_record,
                                   rename_value, token_roles)
from cdb.pipeline.config import load_config
from cdb.pipeline.difficulty import check_label, single_tier
from cdb.pipeline.driver import GenerationError, generate, symptom_signature
from cdb.pipeline.writer import SCHEMA, _fault_entry, normalize_log, write_global, write_job

QUIET = lambda *_: None  # noqa: E731


def run(circuit, cfg, category, **kw):
    kw.setdefault("jobs", 1)
    kw.setdefault("evaluator_factory", toy_evaluator_factory)
    job = cfg.job(circuit.name, category.name if not isinstance(category, str) else category)
    return generate(circuit, category, cfg, cfg.seed, job=job, log=QUIET, **kw)


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- acceptance
def test_acceptance_outcomes_and_timeouts(toy_circuit, toy_cfg, fake_categories, tmp_path):
    cache = EvalCache(tmp_path / "cache")
    gen = run(toy_circuit, toy_cfg, get_category("fakeseq"), cache=cache)
    outcomes = Counter(r["outcome"] for r in gen.attempts)
    for want in ("accepted", "silent", "marginal", "does_not_simulate", "timeout",
                 "suspicious_names", "duplicate_netlist", "duplicate_symptom"):
        assert outcomes[want] >= 1, (want, outcomes)
    # every instance fails clearly and is normalised
    assert gen.entries and all(e.result.clear_failure() for e in gen.entries)
    assert all(is_normalized(e.text) for e in gen.entries)
    # tier quotas met
    assert Counter(e.tier for e in gen.entries) == Counter(easy=2, medium=2, hard=2)
    # the timeout was retried once and never cached
    t_text = scaled(toy_circuit, "R2", "666")
    assert FakeEvaluator.calls.count(t_text) == 2
    assert cache.get(cache_key(t_text, "fake-evaluator-v1")) is None
    # timeouts never count as accepted or rejected
    row = next(r for r in gen.attempts if r["outcome"] == "timeout")
    assert "tier" not in row and "rule_tier" not in row


def test_golden_must_pass(toy_circuit, toy_cfg, fake_categories):
    def broken(text):
        r = FakeEvaluator(toy_circuit).evaluate(text)
        r.all_pass = False
        return r
    with pytest.raises(GenerationError):
        run(toy_circuit, toy_cfg, get_category("fakeseq"), evaluate_fn=broken,
            evaluator_factory=None)


def test_normalisation_contract_is_asserted(toy_circuit, toy_cfg, fake_categories):
    FakeList.items = [("R1", 2.0)]
    cat = get_category("fakelist")
    bad = make_candidate(toy_circuit, "R1", 2.0)
    bad.faulted_text = "* comment\n" + bad.faulted_text
    cat.candidates = lambda circuit, rng: iter([bad])
    with pytest.raises(AssertionError):
        run(toy_circuit, toy_cfg, cat)


def test_symptom_dedup(toy_circuit, toy_cfg, fake_categories):
    # R1 and R5 both belong to check c1: same metrics -> same symptom
    FakeList.items = [("R1", 2.0), ("R5", 2.0), ("R2", 2.0)]
    gen = run(toy_circuit, toy_cfg, get_category("fakelist"))
    by_n = {r["n"]: r["outcome"] for r in gen.attempts if r.get("kind") == "single"}
    assert by_n[2] == "duplicate_symptom"
    assert by_n[1].startswith("accepted") and by_n[3].startswith("accepted")
    a = FakeEvaluator(toy_circuit).evaluate(scaled(toy_circuit, "R1", 2.0))
    b = FakeEvaluator(toy_circuit).evaluate(scaled(toy_circuit, "R5", 2.0))
    assert symptom_signature(a) == symptom_signature(b)


# --------------------------------------------------------------------------- difficulty
def test_single_tier_rule():
    d = {"easy_severity": 5.0, "shared_subckt_is_hard": False}
    assert single_tier(False, False, 5.01, d) == ("easy", "severity")
    assert single_tier(False, False, 5.0, d) == ("medium", "severity")
    assert single_tier(False, False, 1.0, d) == ("medium", "severity")
    assert single_tier(False, False, math.inf, d) == ("easy", "severity")
    assert single_tier(True, False, 2.0, d) == ("hard", "bias_net")
    assert single_tier(False, True, 2.0, d) == ("medium", "severity")
    assert single_tier(False, True, 2.0, {**d, "shared_subckt_is_hard": True}) == ("hard", "shared_subckt")
    assert check_label("hard", "combined", 2, False, False, 3.0, d) == []
    assert check_label("medium", "severity", 2, False, False, 3.0, d)          # multi-fault not hard
    assert check_label("easy", "severity", 1, False, False, 3.0, d)            # severity says medium
    assert check_label("medium", "rank_fallback", 1, False, False, 30.0, d) == []


def test_rank_fallback_fills_short_tier(toy_circuit, toy_cfg, fake_categories):
    # only easy-severity singles (factor 10 / 0.25 / 4): medium must come from the fallback
    FakeList.items = [(r, f, "scale", f"k{i}") for i, (r, f) in enumerate(
        [("R1", 10.0), ("R2", 10.0), ("R3", 4.0), ("R4", 0.25), ("R6", 10.0), ("R7", 4.0),
         ("R8", 10.0), ("R9", 0.25), ("R10", 4.0), ("RB1", 4.0)])]
    gen = run(toy_circuit, toy_cfg, get_category("fakelist"))
    tiers = {t: [e for e in gen.entries if e.tier == t] for t in ("easy", "medium", "hard")}
    assert len(tiers["medium"]) == 2
    assert all(e.basis == "rank_fallback" for e in tiers["medium"])
    assert all(e.basis == "severity" for e in tiers["easy"])
    assert max(e.severity for e in tiers["medium"]) <= min(
        s for s in (e.severity for e in gen.entries if e.n not in {m.n for m in tiers["medium"]}
                    and e.tier != "hard"))
    rows = [r for r in gen.attempts if r.get("basis") == "rank_fallback"]
    assert len(rows) == 2 and all(r["outcome"] == "accepted_rank_fallback" for r in rows)
    assert [e.basis for e in tiers["hard"]].count("bias_net") == 1


def test_diversity_cap(toy_circuit, toy_cfg, fake_categories):
    # five easy singles with one diversity key; cap 2 -> at most two easy instances with it
    FakeList.items = [("R1", 10.0, "scale", "same"), ("R2", 10.0, "scale", "same"),
                      ("R3", 10.0, "scale", "same"), ("R6", 10.0, "scale", "other"),
                      ("R4", 2.0, "scale", "m1"), ("R7", 2.0, "scale", "m2"),
                      ("R8", 0.5, "scale", "m3"), ("R9", 1.5, "scale", "m4")]
    gen = run(toy_circuit, toy_cfg, get_category("fakelist"))
    for t in ("easy", "medium", "hard"):
        keys = Counter(e.diversity_key for e in gen.entries if e.tier == t)
        assert all(v <= 2 for v in keys.values()), (t, keys)
    easy = [e for e in gen.entries if e.tier == "easy"]
    assert Counter(e.diversity_key for e in easy) == Counter(same=1, other=1) or \
        Counter(e.diversity_key for e in easy)["same"] == 2
    row3 = next(r for r in gen.attempts if r["n"] == 3)
    assert row3["outcome"] in ("spare",) or row3.get("tier") == "hard"


def test_unique_edit_keys(toy_circuit, toy_cfg, fake_categories):
    # same (operator, site) twice with different factors -> only one instance
    FakeList.items = [("R1", 10.0, "scale", "a"), ("R1", 0.5, "scale", "b"), ("R2", 2.0, "scale", "c"),
                      ("R3", 4.0, "scale", "d"), ("R6", 0.5, "scale", "e"), ("R7", 10.0, "scale", "f"),
                      ("R9", 1.5, "scale", "g"), ("R10", 4.0, "scale", "h")]
    gen = run(toy_circuit, toy_cfg, get_category("fakelist"))
    singles = [e for e in gen.entries if len(e.faults) == 1]
    keys = [(e.faults[0].operator, tuple(e.faults[0].sites)) for e in singles]
    assert len(keys) == len(set(keys))


def test_exhaustive_strategy(toy_circuit, toy_cfg, fake_categories):
    gen = run(toy_circuit, toy_cfg, get_category("fakeexh"))
    assert Counter(e.tier for e in gen.entries) == Counter(easy=2, medium=2, hard=2)
    assert gen.stats["drawn"] == 12 * 4                      # every candidate evaluated
    sites = [s for e in gen.entries if e.tier != "hard" for c in e.faults for s in c.sites]
    assert len(sites) == len(set(sites))                     # devices spread over tiers


# --------------------------------------------------------------------------- composer
def test_compose_merges_line_ops(toy_circuit):
    g = toy_circuit.golden
    a, b = scaled(toy_circuit, "R1", 2.0), scaled(toy_circuit, "R9", 4.0)
    comp = compose(g, [a, b])
    assert comp.text == scaled(toy_circuit, "R1", 2.0).replace("R9 n8 out 9k", "R9 n8 out 36000")
    assert is_normalized(comp.text)
    assert [len(o) for o in comp.fault_ops] == [1, 1]
    assert comp.renames == [{}, {}]


def test_compose_rejects_overlap(toy_circuit):
    g = toy_circuit.golden
    with pytest.raises(ComposeError):
        compose(g, [scaled(toy_circuit, "R1", 2.0), scaled(toy_circuit, "R1", 4.0)])
    # an insertion anchored on a line the other fault edits also overlaps
    lines = g.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("R3 "))
    ins = "\n".join(lines[:i] + ["R11 n2 vss 1k"] + lines[i:]) + "\n"
    with pytest.raises(ComposeError):
        compose(g, [ins, scaled(toy_circuit, "R3", 2.0)])


def test_compose_renames_colliding_identifiers(toy_circuit):
    g = toy_circuit.golden
    lines = g.splitlines()

    def split_device(name):
        # replace "Rk a b v" by "Rk a nx1 v" + new device "R11 nx1 b 1" (both faults pick the
        # same fresh names nx1 / R11)
        k = next(j for j, l in enumerate(lines) if l.split()[0] == name)
        t = lines[k].split()
        new = lines[:k] + [f"{t[0]} {t[1]} nx1 {t[3]}", f"R11 nx1 {t[2]} 1"] + lines[k + 1:]
        return "\n".join(new) + "\n"

    a, b = split_device("R2"), split_device("R8")
    comp = compose(g, [a, b])
    assert comp.renames[0] == {}
    assert set(comp.renames[1]) == {"nx1", "R11"}
    fresh_net, fresh_dev = comp.renames[1]["nx1"], comp.renames[1]["R11"]
    assert fresh_net.lower() not in ("nx1",) and fresh_dev not in ("R11",)
    text = comp.text
    assert is_normalized(text)
    assert "R2 n1 nx1 2k" in text and "R11 nx1 n2 1" in text
    assert f"R8 n7 {fresh_net} 8k" in text and f"{fresh_dev} {fresh_net} n8 1" in text
    names = [l.split()[0] for l in text.splitlines() if not l.startswith(".")]
    assert len(names) == len(set(names))
    # a shared new *model/parameter* name is not renamed
    ren, fixed = token_roles(["XM9 a b c d newmodel w=1"])
    assert "newmodel" in fixed and "w" in fixed and {"xm9", "a", "d"} <= ren


def test_rename_identifiers_token_boundaries():
    m = {"n1": "n7"}
    # a name that ends a sentence is renamed; dotted identifiers (x.n1, n1.x) stay intact
    assert rename_identifiers(["split onto new net n1.", "(net n1)", "N1, n1;"], m) == \
        ["split onto new net n7.", "(net n7)", "n7, n7;"]
    assert rename_identifiers(["x.n1 n1.x n1.5 n10 n1_a n1"], m) == ["x.n1 n1.x n1.5 n10 n1_a n7"]
    assert rename_identifiers(["XM1 n1 g s b model"], m) == ["XM1 n7 g s b model"]


def test_rename_in_record_is_recursive():
    rec = {"category": "connectivity", "operator": "open_net", "sites": ["top/XA", "top/n1"],
           "nets": ["tail", "n1"], "blocks": ["n1"], "pool": "n1",
           "description": "Net 'tail' broken: XA.s split onto new net n1.",
           "args": {"old": "tail", "new": "n1", "attempt_seed": 5, "nested": {"x": ["n1", 3]},
                    "edits": [{"op": "set_node", "elem": "XA", "term": 2, "old": "tail",
                               "new": "n1"},
                              {"op": "set_node", "elem": "XB", "term": 2, "old": "tail",
                               "new": "n1"}]}}
    out = rename_in_record(rec, {"n1": "n2"})
    assert out["sites"] == ["top/XA", "top/n2"] and out["nets"] == ["tail", "n2"]
    assert out["description"] == "Net 'tail' broken: XA.s split onto new net n2."
    assert out["args"]["new"] == "n2" and [e["new"] for e in out["args"]["edits"]] == ["n2", "n2"]
    assert [e["old"] for e in out["args"]["edits"]] == ["tail", "tail"]
    assert out["args"]["nested"] == {"x": ["n2", 3]} and out["args"]["attempt_seed"] == 5
    assert out["blocks"] == ["n1"] and out["pool"] == "n1"        # not identifiers: untouched
    assert out["renamed"] == {"n1": "n2"}
    assert rec["args"]["edits"][0]["new"] == "n1"                   # input not modified
    assert rename_value(("n1", ["n1"]), {"N1": "n3"}) == ("n3", ["n3"])
    assert rename_in_record(rec, {}) is rec


def _new_nets_after(golden: str, rec: dict) -> set[str]:
    return new_identifiers(golden, "\n".join(rec["netlist_after"]))


def test_composite_connectivity_records_name_the_renamed_net():
    """Two miller_200 connectivity singles that both introduce net n1: the composite renames the
    second one's net, and its fault record (args, args.edits, description) names that net exactly
    as netlist_after does."""
    from cdb.circuit import Circuit
    from cdb.faults.connectivity import ConnectivityFaults
    circ = Circuit("miller_200")
    g = circ.golden
    stream = ConnectivityFaults().candidates(circ, random.Random("miller_200:test-rename"))
    with_n1 = [c for c, _ in zip(stream, range(300)) if "n1" in new_identifiers(g, c.faulted_text)]
    pair = comp = None
    for a in with_n1:
        for b in with_n1:
            if a is b or b.operator != "open_net" or not b.description.endswith(" n1."):
                continue
            try:
                comp = compose(g, [a.faulted_text, b.faulted_text])
            except ComposeError:
                continue
            pair = (a, b)
            break
        if pair:
            break
    assert pair, "no composable pair of n1-introducing singles"
    assert comp.renames[0] == {} and set(comp.renames[1]) == {"n1"}
    fresh = comp.renames[1]["n1"]
    assert fresh.lower() not in identifiers(g) and fresh != "n1"
    gl = g.splitlines()
    recs = [_fault_entry(c, ops, m, gl) for c, ops, m in zip(pair, comp.fault_ops, comp.renames)]
    first, second = recs
    assert _new_nets_after(g, first) == {"n1"}
    assert _new_nets_after(g, second) == {fresh.lower()}
    assert set(comp.text.split()) >= {"n1", fresh}
    # the renamed record agrees with its own netlist_after everywhere
    assert {e["new"] for e in second["args"]["edits"]} == {fresh}
    assert second["description"].endswith(f" {fresh}.")
    assert "n1" not in identifiers(second["description"] + "\n" + "\n".join(
        str(v) for e in second["args"]["edits"] for v in e.values()))
    assert "n1" not in second["nets"] and "n1" not in second["args"].values()
    assert second["renamed"] == {"n1": fresh}
    # the first constituent keeps n1
    assert first["args"].get("new", "n1") == "n1" and "n1" in identifiers(first["description"])


def test_composite_structural_duplicates_rename_copy_site():
    """Two DAC duplicates whose copies both get the neutral name XR5: they touch different golden
    devices (compatible), and the composite renames the second copy in sites and args.copy."""
    from cdb.circuit import Circuit
    from cdb.faults.structural import StructuralFaults
    circ = Circuit("dac")
    g = circ.golden
    dups = {c.sites[0].split("/")[1]: c for c in
            StructuralFaults().candidates(circ, random.Random("dac:2026")) if c.operator == "duplicate"}
    a, b = dups["XR0"], dups["XR2"]
    assert a.args["copy"] == b.args["copy"] == "XR5"
    assert a.sites[1] == b.sites[1] == "switched_resistor_dac_5bit/XR5"      # shared fresh name

    class S:
        def __init__(self, cand):
            self.cand, self.tier, self.rule_tier = cand, None, "medium"

    assert compatible(S(a), S(b), strict=False)                # different golden devices
    comp = compose(g, [a.faulted_text, b.faulted_text])
    assert comp.renames[0] == {} and set(comp.renames[1]) == {"XR5"}
    fresh = comp.renames[1]["XR5"]
    recs = [_fault_entry(c, ops, m, g.splitlines())
            for c, ops, m in zip((a, b), comp.fault_ops, comp.renames)]
    assert recs[0]["sites"] == ["switched_resistor_dac_5bit/XR0", "switched_resistor_dac_5bit/XR5"]
    assert recs[1]["sites"] == ["switched_resistor_dac_5bit/XR2", f"switched_resistor_dac_5bit/{fresh}"]
    assert recs[1]["args"]["copy"] == fresh
    assert [l.split()[0] for l in recs[1]["netlist_after"]] == [fresh]     # the inserted copy
    names = [l.split()[0] for l in comp.text.splitlines() if not l.startswith(".")]
    assert len(names) == len(set(names)) and {"XR5", fresh} <= set(names)


def test_hard_combos_prefers_different_blocks(toy_circuit):
    import random
    from cdb.pipeline.composer import hard_combos

    class S:                                    # stands in for driver.Single (identity hash)
        def __init__(self, cand, tier, rule_tier):
            self.cand, self.tier, self.rule_tier = cand, tier, rule_tier

    def single(name, block, tier="medium"):
        c = make_candidate(toy_circuit, name, 2.0)
        c.blocks = [block]
        return S(c, None, tier)

    same = [single("R1", "stage1"), single("R2", "stage1"), single("R3", "stage1")]
    out = list(hard_combos(same, 2, random.Random(1)))
    assert out and all(strict is False for _, strict in out)          # only same-block combos
    mixed = same + [single("R7", "stage2", tier="easy")]
    first, strict = next(hard_combos(mixed, 2, random.Random(1)))
    assert strict and {c.cand.blocks[0] for c in first} == {"stage1", "stage2"}
    assert first[0].rule_tier == "medium"                              # medium constituent first
    assert list(hard_combos([], 2, random.Random(1))) == []           # never rng.choice([])
    assert list(hard_combos(same[:1], 2, random.Random(1))) == []


def test_composites_in_generated_hard_tier(toy_circuit, toy_cfg, fake_categories):
    gen = run(toy_circuit, toy_cfg, get_category("fakeseq"))
    comps = [e for e in gen.entries if e.constituents]
    assert comps
    used_sites = set()
    for e in comps:
        assert e.tier == "hard" and e.basis == "combined" and len(e.faults) >= 2
        sites = [s for c in e.faults for s in c.sites]
        assert len(sites) == len(set(sites)) and not (set(sites) & used_sites)
        used_sites |= set(sites)
        assert all(c.result.clear_failure() for c in e.constituents)   # each fails alone
        assert any(c.rule_tier == "medium" for c in e.constituents)
        blocks = [set(c.cand.blocks) for c in e.constituents]
        assert not (blocks[0] & blocks[1])


def test_compose_without_medium_singles(toy_circuit, toy_cfg, fake_categories):
    # no medium single at all: composition must still work (any accepted singles), no crash
    FakeList.items = [(r, f, "scale", f"k{i}") for i, (r, f) in enumerate(
        [("R1", 10.0), ("R5", 8.0), ("R9", 6.0), ("R2", 10.0), ("R6", 8.0), ("R3", 10.0),
         ("R7", 8.0), ("R4", 10.0), ("R8", 8.0)])]
    gen = run(toy_circuit, toy_cfg, get_category("fakelist"))
    assert all(e.severity > 5 for e in gen.entries)
    hard = [e for e in gen.entries if e.tier == "hard"]
    assert len(hard) == 2 and all(len(e.faults) >= 2 for e in hard)


# --------------------------------------------------------------------------- determinism
def test_determinism_across_worker_counts(toy_circuit, toy_cfg, fake_categories, tmp_path):
    out = []
    for jobs in (1, 2, 3):
        FakeEvaluator.calls = []
        gen = run(toy_circuit, toy_cfg, get_category("fakeseq"), jobs=jobs,
                  cache=EvalCache(tmp_path / f"cache{jobs}"))
        out.append(([(e.n, e.tier, e.basis, e.text) for e in gen.entries], gen.attempts))
        assert gen.stats["simulated"] > 20
        if jobs > 1:
            assert FakeEvaluator.calls == []      # every simulation ran in a worker process
    assert out[0] == out[1] == out[2]


def test_fi_jobs_environment(monkeypatch, toy_circuit):
    from cdb.pipeline.parallel import Evaluation, default_jobs
    monkeypatch.setenv("FI_JOBS", "1")
    assert default_jobs() == 1
    ev = Evaluation(toy_circuit, evaluator_factory=toy_evaluator_factory)
    assert ev.jobs == 1 and ev.evaluate(toy_circuit.golden).all_pass and ev._pool is None
    monkeypatch.setenv("FI_JOBS", "2")
    with Evaluation(toy_circuit, evaluator_factory=toy_evaluator_factory) as ev:
        assert ev.jobs == 2 and ev.evaluate(toy_circuit.golden).all_pass and ev._pool is not None
    monkeypatch.setenv("FI_JOBS", "")
    monkeypatch.setenv("FI_WORKERS", "2")
    assert default_jobs() >= 1


# --------------------------------------------------------------------------- writer
def test_writer_layout_and_schema(toy_circuit, toy_cfg, fake_categories, tmp_path):
    gen = run(toy_circuit, toy_cfg, get_category("fakeseq"))
    root = tmp_path / "ds"
    ids = write_job(root, gen, {"ngspice": "47"})
    write_global(root, toy_cfg, {"ngspice": "47"}, toy_circuit.dir.parent)
    assert ids == ["toy-fseq-easy-01", "toy-fseq-easy-02", "toy-fseq-medium-01",
                   "toy-fseq-medium-02", "toy-fseq-hard-01", "toy-fseq-hard-02"]
    c = root / "toy"
    assert (c / "golden" / "circuit.spi").read_text() == toy_circuit.golden
    assert json.loads((c / "golden" / "eval.json").read_text())["all_pass"] is True
    assert (c / "golden" / "logs" / "testbench.log").is_file()
    assert (c / "generation_log.fakeseq.jsonl").is_file()
    for iid in ids:
        i = c / iid
        files = sorted(p.relative_to(i / "task").as_posix() for p in (i / "task").rglob("*") if p.is_file())
        assert files == ["circuit.spi", "spec.yaml", "spec_reference.md", "testbench/testbench.spi"]
        assert "margin" not in (i / "task" / "spec.yaml").read_text()
        assert sorted(p.name for p in (i / "hidden").iterdir()) == [
            "eval_faulted.json", "fault.json", "forward.patch", "inverse.patch", "logs", "original.spi"]
        meta = json.loads((i / "hidden" / "fault.json").read_text())
        assert meta["schema"] == SCHEMA and meta["instance_id"] == iid
        assert meta["difficulty"] == iid.split("-")[2]
        for f in meta["faults"]:
            assert f["sites"][0].startswith("toy/") and f["netlist_before"] and f["netlist_after"]
        assert set(meta["symptom"]) >= {"failing_checks", "blocked_checks", "passing_checks"}
        if meta["n_faults"] > 1:
            assert meta["difficulty_basis"] == "combined"
            assert len(meta["constituent_symptoms"]) == meta["n_faults"]
        log = (i / "hidden" / "logs" / "testbench.log").read_text()
        assert "Total analysis time" not in log and "DRAM" not in log and "/tmp/" not in log
        assert "<run>/deck.spi" in log
        ev = json.loads((i / "hidden" / "eval_faulted.json").read_text())
        assert not set(ev) & {"wall_clock_s", "runtime_s"} and ev["timed_out"] is False
    manifest = json.loads((root / "manifest.json").read_text())
    assert [r["instance_id"] for r in manifest] == ids
    assert all(r["split"] == "dev" for r in manifest)
    assert (root / "DATASET_CARD.md").read_text().count("| toy | fakeseq | 2 | 2 | 2 | 6 |") == 1


def test_normalize_log():
    raw = ("ok line\nTotal elapsed time (seconds) = 1.2\nMaximum ngspice program size = 9 MB\n"
           "Shared ngspice pages = 3\nfile /private/var/folders/ab/cd123/T/cdb-run-q1w2/deck.spi\n")
    out = normalize_log(raw)
    assert out == "ok line\nfile <run>/deck.spi\n"


# --------------------------------------------------------------------------- build + audit
def build_args(tmp_path, toy_root, toy_config_path, dataset, *extra):
    return ["--config", str(toy_config_path), "--circuits-root", str(toy_root),
            "--dataset", str(dataset), "--work", str(tmp_path / "work"),
            "--build-dir", str(tmp_path / "build"), "--jobs", "1", *extra]


@pytest.fixture
def built(tmp_path, toy_root, toy_config_path, fake_categories):
    ds = tmp_path / "dataset"
    rc = build.main(build_args(tmp_path, toy_root, toy_config_path, ds),
                    evaluator_factory=toy_evaluator_factory)
    assert rc == 0
    return ds


def test_build_end_to_end_and_audit(built, toy_root, toy_cfg, tmp_path):
    rep = audit(built, toy_cfg, toy_root)
    assert rep.ok, rep.problems
    assert rep.counts[("toy", "fakeseq")] == Counter(easy=2, medium=2, hard=2)
    assert rep.counts[("toy", "fakeexh")] == Counter(easy=2, medium=2, hard=2)
    assert not list((tmp_path / "build").glob("staging*"))         # staging-<pid> was published
    assert not (tmp_path / "build" / build.LOCK_NAME).exists()      # lock released
    assert not list(tmp_path.glob(".dataset.*"))
    # timeouts and same-block composites are warnings, never failures
    assert any("timing out" in w for w in rep.warnings), rep.warnings
    rep = audit(built, toy_cfg, toy_root, resim=2, evaluator_factory=toy_evaluator_factory)
    assert rep.ok, rep.problems


def test_build_is_byte_identical_and_cached(built, tmp_path, toy_root, toy_config_path, toy_cfg,
                                            capsys):
    other = tmp_path / "dataset2"
    rc = build.main(build_args(tmp_path, toy_root, toy_config_path, other),
                    evaluator_factory=toy_evaluator_factory)
    assert rc == 0
    out = capsys.readouterr().out
    rep = AuditReport()
    compare(built, other, rep)
    assert rep.ok, rep.problems
    assert tree_digest(built) == tree_digest(other)
    # second build: no new simulation, everything comes from the cache
    rows = [l.split() for l in out.splitlines() if l.startswith("toy ")]
    assert len(rows) == 2
    sims = {cols[1]: int(cols[7]) for cols in rows}
    # only the timed-out candidate is simulated again (never cached; first try + one retry)
    assert sims == {"fakeseq": 2, "fakeexh": 0}, rows
    # the summary lists the skipped timed-out candidate and same-block hard instances
    warn = [l for l in out.splitlines() if l.startswith("WARNING: toy/")]
    assert any("timing out twice" in l and "#4 scale toy/R2" in l for l in warn), warn
    n_same = sum(json.loads((p / "hidden" / "fault.json").read_text()).get("same_block") is True
                 for p in (built / "toy").glob("toy-*-hard-*"))
    if n_same:
        assert f"same_block hard instances in this build: {n_same}" in out


def _copy(ds: Path, tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    shutil.copytree(ds, dst)
    return dst


@pytest.mark.parametrize("defect, expect", [
    ("comment", "comment"),
    ("dup_name", "suspicious"),
    ("broken_patch", "inverse.patch"),
    ("tier_count", "config wants"),
    ("margin", "margin"),
    ("extra_task_file", "task/ files differ"),
    ("hard_rule", "hard rule"),
    ("timing", "timings"),
    ("golden_in_task_file", "is the golden netlist (equal after normalisation)"),
    ("golden_as_circuit", "task/circuit.spi is the golden netlist"),
    ("top_subckt_in_task_file", "defines the top subcircuit"),
    ("exponent", "exponent notation"),
    ("constituent_not_clear", "does not fail clearly on its own"),
    ("constituent_missing_severity", "no numeric severity_max"),
    ("reversed_inverse_patch", "inverse.patch does not apply"),
])
def test_audit_catches_defects(built, toy_root, toy_cfg, tmp_path, defect, expect):
    ds = _copy(built, tmp_path, f"broken-{defect}")
    inst = ds / "toy" / "toy-fseq-easy-01"
    spi = inst / "task" / "circuit.spi"
    golden = (ds / "toy" / "golden" / "circuit.spi").read_text()
    composite = next(p for p in sorted((ds / "toy").glob("toy-*-hard-*"))
                     if json.loads((p / "hidden" / "fault.json").read_text())["n_faults"] >= 2)
    if defect == "golden_in_task_file":
        # a commented, re-spaced copy of the golden is still the golden
        (inst / "task" / "testbench" / "testbench.spi").write_text(
            "* reference design\n" + golden.replace(" ", "   "))
    elif defect == "golden_as_circuit":
        spi.write_text(golden)
    elif defect == "top_subckt_in_task_file":
        (inst / "task" / "spec_reference.md").write_text(
            "Hint:\n.subckt toy in out vdd vss vb\nR1 in n1 1k\n.ends toy\n")
    elif defect == "exponent":
        spi.write_text(spi.read_text().replace(" 1k\n", " 1e+03\n", 1))
    elif defect in ("constituent_not_clear", "constituent_missing_severity"):
        f = composite / "hidden" / "fault.json"
        meta = json.loads(f.read_text())
        if defect == "constituent_not_clear":
            meta["constituent_symptoms"][1]["severity_max"] = 0.55
        else:
            del meta["constituent_symptoms"][0]["severity_max"]
        f.write_text(json.dumps(meta, indent=2) + "\n")
    elif defect == "reversed_inverse_patch":
        # the forward patch stored as the inverse: batch-mode patch must not reverse-apply it
        shutil.copy(inst / "hidden" / "forward.patch", inst / "hidden" / "inverse.patch")
    if defect == "comment":
        spi.write_text("* the fault is on R3\n" + spi.read_text())
    elif defect == "dup_name":
        spi.write_text(spi.read_text().replace("R1 ", "R1_dup ", 1))
    elif defect == "broken_patch":
        p = inst / "hidden" / "inverse.patch"
        p.write_text(p.read_text().replace("+R", "+Q", 1))
    elif defect == "tier_count":
        shutil.rmtree(ds / "toy" / "toy-fseq-medium-02")
    elif defect == "margin":
        (inst / "task" / "spec.yaml").write_text("metrics:\n  c0: {max: 0.2, margin: 1.0}\n")
    elif defect == "extra_task_file":
        shutil.copy(inst / "hidden" / "fault.json", inst / "task" / "fault.json")
    elif defect == "hard_rule":
        f = inst / "hidden" / "fault.json"
        meta = json.loads(f.read_text())
        meta["n_faults"] = 2
        meta["faults"] = meta["faults"] * 2
        f.write_text(json.dumps(meta, indent=2) + "\n")
    elif defect == "timing":
        f = inst / "hidden" / "eval_faulted.json"
        d = json.loads(f.read_text())
        d["wall_clock_s"] = 1.5
        f.write_text(json.dumps(d))
    rep = audit(ds, toy_cfg, toy_root)
    assert not rep.ok
    assert any(expect in p for p in rep.problems), rep.problems


def test_audit_same_block_is_a_warning(built, toy_root, toy_cfg, tmp_path):
    ds = _copy(built, tmp_path, "same-block")
    composite = next(p for p in sorted((ds / "toy").glob("toy-*-hard-*"))
                     if json.loads((p / "hidden" / "fault.json").read_text())["n_faults"] >= 2)
    f = composite / "hidden" / "fault.json"
    meta = json.loads(f.read_text())
    meta["same_block"] = True
    f.write_text(json.dumps(meta, indent=2) + "\n")
    rep = audit(ds, toy_cfg, toy_root)
    assert rep.ok, rep.problems
    assert any(composite.name in w and "same_block" in w for w in rep.warnings), rep.warnings


def test_audit_helpers():
    # a spec's interface skeleton is not a definition; a body with devices is
    assert defines_subckt(".subckt top a b\n...\n.ends top\n", {"top"}) is None
    assert defines_subckt("```spice\n.SUBCKT Top a b\nR1 a b 1k\n.ends\n```", {"top"}) == "Top"
    assert defines_subckt(".subckt helper a b\nR1 a b 1k\n.ends\n", {"top"}) is None
    assert exponent_tokens("R1 a b 1e+03\nXM1 d g s b nfet w=2.5E-6 l=0.15\nV1 a 0 PULSE(0 1 1e-9)") \
        == ["1e+03", "2.5E-6", "1e-9"]
    assert exponent_tokens("R1 a b 1k\nXQ1 e1 b c npn m=2\n* 1e+05 in a comment") == []


def test_audit_cli_exit_code(built, toy_root, toy_config_path, tmp_path):
    from cdb.check_dataset import main
    assert main(["--dataset", str(built), "--config", str(toy_config_path),
                 "--circuits-root", str(toy_root)]) == 0
    ds = _copy(built, tmp_path, "cli-broken")
    shutil.rmtree(ds / "toy" / "toy-fexh-hard-01")
    assert main(["--dataset", str(ds), "--config", str(toy_config_path),
                 "--circuits-root", str(toy_root)]) == 1


# --------------------------------------------------------------------------- publish
def test_atomic_publish_and_partial_build(tmp_path, toy_root, toy_config_path, fake_categories):
    ds = tmp_path / "dataset"
    # pre-existing content: a legacy folder and a legacy circuit folder are carried over
    (ds / "parameter" / "old").mkdir(parents=True)
    (ds / "parameter" / "old" / "fault.json").write_text("{}")
    (ds / "toy").mkdir()
    (ds / "toy" / "manifest.csv").write_text("legacy\n")
    rc = build.main(build_args(tmp_path, toy_root, toy_config_path, ds, "--categories", "fakeseq"),
                    evaluator_factory=toy_evaluator_factory)
    assert rc == 0
    assert (ds / "parameter" / "old" / "fault.json").read_text() == "{}"
    assert not (ds / "toy" / "manifest.csv").exists()            # superseded legacy file
    assert sorted(p.name for p in (ds / "toy").iterdir() if "fseq" in p.name)[0] == "toy-fseq-easy-01"
    assert not any("fexh" in p.name for p in (ds / "toy").iterdir())
    # add the second category: the first category's instances survive byte for byte
    before = (ds / "toy" / "toy-fseq-hard-01" / "hidden" / "fault.json").read_bytes()
    rc = build.main(build_args(tmp_path, toy_root, toy_config_path, ds, "--categories", "fakeexh"),
                    evaluator_factory=toy_evaluator_factory)
    assert rc == 0
    assert (ds / "toy" / "toy-fseq-hard-01" / "hidden" / "fault.json").read_bytes() == before
    assert (ds / "toy" / "toy-fexh-easy-01").is_dir()
    cfg = load_config(toy_config_path)
    assert audit(ds, cfg, toy_root).ok
    # a build whose audit fails leaves dataset/ untouched and keeps the staging copy
    digest_before = tree_digest(ds)
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(toy_config_path.read_text().replace("easy: 2,", "easy: 40,"))
    rc = build.main(build_args(tmp_path, toy_root, bad_cfg, ds, "--categories", "fakeseq"),
                    evaluator_factory=toy_evaluator_factory)
    assert rc == 1
    assert tree_digest(ds) == digest_before
    assert (tmp_path / "build" / f"staging-{os.getpid()}" / "toy").is_dir()   # per-process staging
    assert not (tmp_path / "build" / build.LOCK_NAME).exists()                 # released on failure
    assert not list(tmp_path.glob(".dataset.*"))


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert not build.pid_alive(p.pid)
    return p.pid


@pytest.fixture
def live_pid():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield p.pid
    p.kill()
    p.wait()


def test_publish_lock_exclusive_stale_and_released(tmp_path, live_pid):
    path = tmp_path / "build" / build.LOCK_NAME
    # free lock: created with our pid, released (removed) on exit, also after an exception
    with pytest.raises(RuntimeError):
        with build.PublishLock(path, timeout=1):
            assert path.read_text().split() == [str(os.getpid())]
            raise RuntimeError("boom")
    assert not path.exists()
    # held by a live process: waits, then times out; the holder's lock is untouched
    path.write_text(f"{live_pid}\n")
    with pytest.raises(build.LockTimeout):
        build.PublishLock(path, timeout=0.3, poll=0.05).acquire()
    assert path.read_text().split() == [str(live_pid)]
    # held by a dead process: stale, taken over
    path.write_text(f"{_dead_pid()}\n")
    lock = build.PublishLock(path, timeout=1).acquire()
    assert lock.held and path.read_text().split() == [str(os.getpid())]
    lock.release()
    assert not path.exists()
    # a lock that is not ours is never removed by release()
    path.write_text(f"{live_pid}\n")
    other = build.PublishLock(path)
    other.held = True
    other.release()
    assert path.exists()


def test_build_waits_for_live_publish_lock(tmp_path, toy_root, toy_config_path, fake_categories,
                                           live_pid):
    ds = tmp_path / "dataset"
    lock = tmp_path / "build" / build.LOCK_NAME
    lock.parent.mkdir(parents=True)
    lock.write_text(f"{live_pid}\n")
    rc = build.main(build_args(tmp_path, toy_root, toy_config_path, ds, "--categories", "fakeseq",
                               "--lock-timeout", "0.3"), evaluator_factory=toy_evaluator_factory)
    assert rc == 3 and not ds.exists()
    assert lock.read_text().split() == [str(live_pid)]
    assert not list((tmp_path / "build").glob("staging*"))      # nothing staged without the lock
    # once the holder is gone (stale lock), the build proceeds and cleans up
    lock.write_text(f"{_dead_pid()}\n")
    rc = build.main(build_args(tmp_path, toy_root, toy_config_path, ds, "--categories", "fakeseq"),
                    evaluator_factory=toy_evaluator_factory)
    assert rc == 0 and (ds / "toy" / "toy-fseq-easy-01").is_dir() and not lock.exists()


def test_interrupted_publish_is_recovered(tmp_path, toy_root, toy_config_path, fake_categories):
    ds = tmp_path / "dataset"
    rc = build.main(build_args(tmp_path, toy_root, toy_config_path, ds, "--categories", "fakeseq"),
                    evaluator_factory=toy_evaluator_factory)
    assert rc == 0
    (ds / "parameter").mkdir()
    (ds / "parameter" / "keep.txt").write_text("legacy\n")
    digest_before = tree_digest(ds)
    # a publish killed between its two renames: dataset/ missing, .dataset.old-<pid> left over
    dead = _dead_pid()
    os.replace(ds, tmp_path / f".dataset.old-{dead}")
    (tmp_path / f".dataset.new-{dead}").mkdir()
    stale_staging = tmp_path / "build" / f"staging-{dead}"
    stale_staging.mkdir(parents=True)
    notes = build.recover(ds)
    assert ds.is_dir() and tree_digest(ds) == digest_before
    assert any("restored" in n for n in notes)
    assert not list(tmp_path.glob(".dataset.*"))
    # the next build would have done the same before staging (and drops stale staging folders)
    os.replace(ds, tmp_path / f".dataset.old-{dead}")
    rc = build.main(build_args(tmp_path, toy_root, toy_config_path, ds, "--categories", "fakeexh"),
                    evaluator_factory=toy_evaluator_factory)
    assert rc == 0
    assert (ds / "parameter" / "keep.txt").read_text() == "legacy\n"     # carried over, not lost
    assert (ds / "toy" / "toy-fseq-easy-01").is_dir() and (ds / "toy" / "toy-fexh-easy-01").is_dir()
    assert not stale_staging.exists() and not list(tmp_path.glob(".dataset.*"))


def test_publish_restores_old_dataset_when_interrupted(tmp_path, monkeypatch):
    ds, staging = tmp_path / "dataset", tmp_path / "build" / "staging-1"
    (ds / "a").mkdir(parents=True)
    (ds / "a" / "f").write_text("old\n")
    (staging / "a").mkdir(parents=True)
    (staging / "a" / "f").write_text("new\n")
    real = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] == 3:                      # staging->new, dataset->old, new->dataset
            raise KeyboardInterrupt
        return real(src, dst)

    monkeypatch.setattr(build.os, "replace", flaky)
    with pytest.raises(KeyboardInterrupt):
        build.publish(staging, ds)
    monkeypatch.setattr(build.os, "replace", real)
    assert (ds / "a" / "f").read_text() == "old\n"
    assert not list(tmp_path.glob(".dataset.*"))                        # .new-<pid> cleaned up
    assert build.recover(ds) == []


def test_env_filters(monkeypatch, toy_cfg):
    from cdb.pipeline.config import filters_from
    monkeypatch.setenv("CATEGORIES", "fakeseq")
    monkeypatch.setenv("CIRCUITS", "toy")
    cats, circs = filters_from(None, None)
    assert cats == ["fakeseq"] and circs == ["toy"]
    assert [j.category for j in toy_cfg.select(cats, circs)] == ["fakeseq"]
    assert filters_from("a,b", None)[0] == ["a", "b"]
    monkeypatch.setenv("CATEGORIES", "")
    assert filters_from(None, None)[0] is None


# --------------------------------------------------------------------------- cache
def test_cache_atomic_and_truncated_entries(toy_circuit, tmp_path):
    cache = EvalCache(tmp_path / "cache")
    ev = FakeEvaluator(toy_circuit)
    text = scaled(toy_circuit, "R1", 2.0)
    r = ev.evaluate(text)
    k = cache_key(text, ev.cache_key())
    assert cache.put(k, r, text)
    got = cache.get(k)
    assert got is not None and got.to_dict() == r.to_dict() and got.logs == r.logs
    assert not list((tmp_path / "cache").rglob(".tmp-*"))
    # truncate: ignored, then replaced by the next put
    f = tmp_path / "cache" / k[:2] / k / "eval.json"
    f.write_text(f.read_text()[:40])
    assert cache.get(k) is None
    assert cache.put(k, r, text) and cache.get(k) is not None
    # missing log file: ignored
    for lf in (tmp_path / "cache" / k[:2] / k / "logs").iterdir():
        lf.unlink()
    assert cache.get(k) is None
    # timed-out results are never stored
    t = EvalResult("toy", "fake", simulated=False, all_pass=False, checks=[], timed_out=True)
    k2 = cache_key("x", "y")
    assert not cache.put(k2, t) and cache.get(k2) is None


def _res(**kw) -> EvalResult:
    return EvalResult(**{"circuit": "toy", "evaluator": "fake", "simulated": False,
                         "all_pass": False, "checks": [], **kw})


def _sims(*rcs) -> list[dict]:
    return [{"bench": f"b{i}", "case": "tt", "returncode": rc} for i, rc in enumerate(rcs)]


@pytest.mark.parametrize("result", [
    _res(timed_out=True, error="timeout after 900 s", sims=_sims(-9)),
    _res(error="simulation failed to start: OSError: [Errno 24] Too many open files", sims=_sims(-1)),
    _res(error="evaluation error: MemoryError: "),
    _res(error="ngspice exit code -9", sims=_sims(-9)),                       # killed
    _res(error="1 of 2 ngspice runs failed (first: b1/tt exit -11)", sims=_sims(0, -11)),
], ids=["timeout", "failed_to_start", "evaluation_error", "killed", "one_run_killed"])
def test_transient_results_are_never_cached(result, toy_circuit, tmp_path):
    from cdb.pipeline.parallel import Evaluation
    assert is_transient(result)
    cache = EvalCache(tmp_path / "cache")
    k = cache_key("netlist", "key")
    assert not cache.put(k, result, "netlist") and cache.get(k) is None
    # nor through Evaluation (the next request re-evaluates)
    calls = []

    def evaluate(text):
        calls.append(text)
        return result
    evaluate.cache_key = lambda: "transient-v1"
    ev = Evaluation(toy_circuit, cache=cache, evaluate_fn=evaluate)
    ev.evaluate("netlist")
    ev.evaluate("netlist")
    assert len(calls) == 2 and ev.stats["cache_hits"] == 0
    assert not list((tmp_path / "cache").rglob("eval.json"))


def test_deterministic_failures_are_cached_and_stale_transients_ignored(tmp_path):
    cache = EvalCache(tmp_path / "cache")
    bad = _res(error="ngspice exit code 1", sims=_sims(1))                 # a broken netlist
    fatal = _res(error="fatal: timestep too small", sims=_sims(0))
    for i, r in enumerate((bad, fatal)):
        assert not is_transient(r)
        k = cache_key(f"n{i}", "key")
        assert cache.put(k, r, "n") and cache.get(k) is not None
    # an entry with a killed run (written by an older version) is treated as a miss
    k = cache_key("n0", "key")
    f = tmp_path / "cache" / k[:2] / k / "eval.json"
    meta = json.loads(f.read_text())
    meta["result"]["sims"][0]["returncode"] = -9
    f.write_text(json.dumps(meta))
    assert cache.get(k) is None


def test_line_ops_roundtrip(toy_circuit):
    g = toy_circuit.golden
    t = scaled(toy_circuit, "R4", 3.0)
    ops = line_ops(g, t)
    assert len(ops) == 1 and ops[0]["lines"] == ["R4 n3 n4 12000"]
    assert normalize(t) == t
