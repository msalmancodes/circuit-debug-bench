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
import shutil
from collections import Counter
from pathlib import Path

import pytest

from conftest import FakeEvaluator, FakeList, make_candidate, scaled, toy_evaluator_factory
from cdb import build
from cdb.cache import EvalCache, cache_key
from cdb.check_dataset import audit, compare
from cdb.check_dataset import Report as AuditReport
from cdb.composer import ComposeError, compose, token_roles
from cdb.config import load_config
from cdb.difficulty import check_label, single_tier
from cdb.driver import GenerationError, generate, symptom_signature
from cdb.evaluators.base import EvalResult
from cdb.faults import get_category
from cdb.netlist.common import is_normalized, line_ops, normalize
from cdb.writer import SCHEMA, normalize_log, write_global, write_job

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


def test_hard_combos_prefers_different_blocks(toy_circuit):
    import random
    from cdb.composer import hard_combos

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
    from cdb.parallel import Evaluation, default_jobs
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
    assert not (tmp_path / "build" / "staging").exists()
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
])
def test_audit_catches_defects(built, toy_root, toy_cfg, tmp_path, defect, expect):
    ds = _copy(built, tmp_path, f"broken-{defect}")
    inst = ds / "toy" / "toy-fseq-easy-01"
    spi = inst / "task" / "circuit.spi"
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
    assert (tmp_path / "build" / "staging" / "toy").is_dir()
    assert not list(tmp_path.glob(".dataset.*"))


def test_env_filters(monkeypatch, toy_cfg):
    from cdb.config import filters_from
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


def test_line_ops_roundtrip(toy_circuit):
    g = toy_circuit.golden
    t = scaled(toy_circuit, "R4", 3.0)
    ops = line_ops(g, t)
    assert len(ops) == 1 and ops[0]["lines"] == ["R4 n3 n4 12000"]
    assert normalize(t) == t
