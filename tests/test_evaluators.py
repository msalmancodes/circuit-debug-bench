"""Evaluator, simulator-runner and toolchain tests.

Fast tests need neither ngspice nor the SKY130 models (a fake ngspice script stands in where a
process is needed). Tests marked ``needs_ngspice`` are skipped when the real toolchain is missing.
"""

from __future__ import annotations

import json
import os
import stat
import textwrap

import pytest

from cdb import sim, toolchain
from cdb.circuit import Circuit
from cdb.evaluators import adb as adb_mod
from cdb.evaluators import metric as metric_mod
from cdb.evaluators.base import ADB_MARGIN, INF, EvalResult


def _real_toolchain() -> bool:
    try:
        toolchain.ngspice()
        toolchain.model_lib("continuous")
        return True
    except toolchain.ToolchainError:
        return False


needs_ngspice = pytest.mark.skipif(not _real_toolchain(),
                                   reason="ngspice or the SKY130 continuous models are not installed")

SPEC = textwrap.dedent("""
    pdk_lib: continuous
    derived:
      ratio: "a / b"
      worst: "max(abs(a - 1), abs(b - 2))"
    metrics:
      gain:   {min: 60.0, margin: 0.5, kind: ac}
      band:   {min: 1.18, max: 1.26, margin: 0.02, kind: dc}
      freq:   {min: 2.0e6, margin: 2.0e4, kind: ac}
      ratio:  {max: 1.0, margin: 0.1, kind: dc}
      worst:  {max: 0.5, margin: 0.05, kind: dc}
      recross: {absent: true, kind: ac}
""")


@pytest.fixture
def spec():
    return metric_mod.parse_spec(SPEC)


def _by_name(checks):
    return {c.name: c for c in checks}


# --------------------------------------------------------------------------- metric spec logic
def test_parse_spec_accepts_unsigned_exponent(spec):
    assert spec["metrics"]["freq"]["min"] == 2.0e6          # YAML 1.1 reads "2.0e6" as a string


def test_parse_metrics_regex():
    out = "METRIC gain 61.5\nMETRIC freq 2.94677E+08\nMETRIC empty \n  METRIC  x -1e-3 \njunk METRIC y 1"
    assert metric_mod.parse_metrics(out) == {"gain": 61.5, "freq": 2.94677e8, "x": -1e-3}


def test_violation_and_severity(spec):
    vals = metric_mod.apply_derived({"gain": 59.0, "band": 1.30, "freq": 2.1e6, "a": 1.0, "b": 2.0},
                                    spec)
    c = _by_name(metric_mod.score(vals, spec))
    assert not c["gain"].passed and c["gain"].violation == pytest.approx(1.0)
    assert c["gain"].severity == pytest.approx(2.0) and not c["gain"].discrete
    assert c["band"].violation == pytest.approx(0.04) and c["band"].severity == pytest.approx(2.0)
    assert c["band"].limit == ">= 1.18, <= 1.26"
    assert c["freq"].passed and c["freq"].severity == 0.0 and c["freq"].violation == 0.0
    assert c["ratio"].passed and c["ratio"].value == pytest.approx(0.5)      # derived
    assert c["worst"].passed and c["worst"].value == 0.0
    assert c["recross"].passed and c["recross"].measured                      # absent and absent
    assert all(ch.kind for ch in c.values())


def test_value_exactly_at_limit_passes(spec):
    c = _by_name(metric_mod.score({"gain": 60.0, "band": 1.26}, spec))
    assert c["gain"].passed and c["band"].passed


def test_missing_metric_in_simulated_run_is_discrete(spec):
    c = _by_name(metric_mod.score({"gain": 61.0}, spec, simulated=True))
    m = c["band"]
    assert (m.passed, m.measured, m.discrete, m.severity, m.message) == (False, True, True, INF,
                                                                        "not measured")


def test_missing_metric_in_unsimulated_run_is_unmeasured(spec):
    c = _by_name(metric_mod.score({}, spec, simulated=False))
    assert all(not ch.passed and not ch.measured and ch.severity is None for ch in c.values())


def test_absent_metric_present_fails_discretely(spec):
    c = _by_name(metric_mod.score({"recross": 3e8}, spec))["recross"]
    assert not c.passed and c.measured and c.discrete and c.severity == INF


def test_derived_with_missing_input_is_not_measured(spec):
    vals = metric_mod.apply_derived({"a": 1.0}, spec)
    assert "ratio" not in vals and "worst" not in vals
    c = _by_name(metric_mod.score(vals, spec))
    assert c["ratio"].message == "not measured" and c["ratio"].severity == INF


def test_derived_division_by_zero_is_left_out(spec):
    assert "ratio" not in metric_mod.apply_derived({"a": 1.0, "b": 0.0}, spec)


def test_measured_fraction(spec):
    # 5 non-absent metrics; derived ones count once computed
    assert metric_mod.measured_fraction({"gain": 1, "band": 1}, spec) == pytest.approx(0.4)
    vals = metric_mod.apply_derived({"gain": 1, "band": 1, "a": 1, "b": 1}, spec)
    assert metric_mod.measured_fraction(vals, spec) == pytest.approx(0.8)


def test_singular_matrix_is_not_fatal():
    assert metric_mod.fatal_error("Warning: singular matrix: check node x\nMETRIC a 1") is None
    assert metric_mod.fatal_error("Error: timestep too small") is not None
    assert metric_mod.fatal_error("simulation(s) aborted") is not None


def test_eval_result_json_round_trip(spec):
    checks = metric_mod.score({"gain": 59.0, "recross": 1.0}, spec)
    r = EvalResult(circuit="x", evaluator="metric", simulated=True, all_pass=False, checks=checks,
                   metrics={"gain": 59.0, "bad": INF}, sims=[{"bench": "testbench", "case": "nominal",
                                                             "returncode": 0}],
                   logs={"testbench": "log"})
    d = json.loads(json.dumps(r.to_dict(), allow_nan=False))      # strict JSON: inf -> "inf"
    assert d["severity_max"] == "inf" and "logs" not in d
    back = EvalResult.from_dict(d)
    assert [c.to_dict() for c in back.checks] == [c.to_dict() for c in r.checks]
    assert back.severity_max() == INF and back.metrics["bad"] == INF
    assert back.clear_failing() == r.clear_failing()


# --------------------------------------------------------------------------- ADB check mapping
def test_adb_check_mapping():
    ok = adb_mod._check("a", True, "fine", None, value=0.1)
    assert ok.passed and ok.severity == 0.0 and ok.violation == 0.0 and ok.measured
    blocked = adb_mod._check("b", False, "blocked: nominal code ramp failed", None)
    assert not blocked.measured and blocked.severity is None and blocked.violation is None
    finite = adb_mod._check("c", False, "x", 1.3508)
    assert finite.severity == pytest.approx(1.3508 / ADB_MARGIN) and not finite.discrete
    disc = adb_mod._check("d", False, "x", INF)
    assert disc.severity == INF and disc.discrete
    neg = adb_mod._check("e", False, "x", -0.2)
    assert neg.violation == 0.0 and neg.severity == 0.0
    flash = adb_mod._check("transfer", False, "x", 0.3, severity=3.0)
    assert flash.severity == 3.0 and flash.discrete and flash.kind == "tran"
    assert ok.margin is None


def _fake_run(rc=0):
    return sim.SimRun(rc, "log", None, False)


def test_dac_nominal_failure_mapping(monkeypatch):
    """Reproduces the legacy eval of dac-struct-easy-01 from its nominal row (no ngspice)."""
    ev = Circuit("dac").evaluator
    row = {"name": "tt_1p80v_27c", "inl_lsb_max": 3.680444453628498,
           "dnl_lsb_max": 3.736109054698868, "monotonic": False,
           "zero_code_error_v": 8.732777e-05, "full_scale_error_v": 0.011754000000000042,
           "power_avg_w": 0.0006833328}
    monkeypatch.setattr(ev, "_run", lambda bench, case, netlist: (dict(row), _fake_run()))
    r = ev.evaluate("* netlist\n")
    c = _by_name(r.checks)
    assert r.stop_stage == "nominal" and r.simulated and not r.all_pass
    assert c["pvt_inl"].severity == pytest.approx(13.721777814513992 / ADB_MARGIN)
    assert c["pvt_inl"].value == pytest.approx(3.680444453628498)
    assert c["pvt_dnl_monotonic"].severity == INF and c["pvt_dnl_monotonic"].discrete
    assert c["pvt_endpoints"].violation == pytest.approx(1.3508000000000084)
    for n in ("mismatch_linearity_monotonic", "pvt_major_carry_settling", "pvt_output_resistance",
              "pvt_power"):
        assert not c[n].measured and c[n].severity is None and c[n].message.startswith("blocked")
    assert [x.name for x in r.checks] == list(ev.v.CHECK_NAMES)
    assert r.sims == [{"bench": "code_ramp", "case": "tt_1p80v_27c", "returncode": 0}]
    assert set(r.logs) == {"code_ramp__tt_1p80v_27c"}
    assert sorted(r.clear_failing()) == ["pvt_dnl_monotonic", "pvt_endpoints", "pvt_inl"]


def _flash_with_codes(monkeypatch, codes):
    ev = Circuit("flash_adc").evaluator

    def fake_run(name, netlist, record):
        record(name, _fake_run(), True)
        return {"time": [0.0]}

    def fake_transfer(_vec, *a, **k):
        return {"transfer_codes": codes,
                "transfer_error_count": sum(v != i for i, v in enumerate(codes)),
                "missing_codes": 16 - len(set(codes))}

    monkeypatch.setattr(ev, "_run", fake_run)
    monkeypatch.setattr(ev.v, "extract_metrics_for_transfer", fake_transfer)
    return ev.evaluate(Circuit("flash_adc").golden)


def test_flash_one_wrong_code_is_medium(monkeypatch):
    codes = list(range(16))
    codes[9] = 10                                    # 1 wrong code (=> code 9 missing)
    r = _flash_with_codes(monkeypatch, codes)
    c = _by_name(r.checks)["transfer"]
    assert r.stop_stage == "transfer" and r.simulated
    assert c.severity == 3.0 and c.discrete and c.value == 1.0
    assert all(not x.measured for x in r.checks if x.name != "transfer")


def test_flash_two_wrong_codes_is_inf(monkeypatch):
    codes = list(range(16))
    codes[3], codes[9] = 4, 10
    c = _by_name(_flash_with_codes(monkeypatch, codes).checks)["transfer"]
    assert c.severity == INF and c.discrete


def test_flash_integrity_failure_does_not_simulate():
    r = Circuit("flash_adc").evaluator.evaluate("V1 a 0 1\n")
    assert not r.simulated and r.stop_stage == "integrity" and r.error.startswith("integrity")
    assert len(r.checks) == 6 and all(not c.measured for c in r.checks)


def test_cache_key_tracks_spec_and_toolchain(monkeypatch):
    fp = {"sha16": "aaaa"}
    monkeypatch.setattr(toolchain, "fingerprint", lambda variant="continuous": fp)
    ev = Circuit("miller_200").evaluator
    k1 = ev.cache_key()
    ev.spec_text += "\n# changed\n"
    k2 = ev.cache_key()
    fp["sha16"] = "bbbb"
    k3 = ev.cache_key()
    assert len({k1, k2, k3}) == 3 and all(len(k) == 16 for k in (k1, k2, k3))
    d1 = Circuit("dac").evaluator.cache_key()
    assert len(d1) == 16 and d1 != k3


@pytest.mark.parametrize("name, backend", [("miller_200", "metric.py"), ("dac", "adb.py"),
                                           ("flash_adc", "adb.py")])
def test_cache_key_tracks_implementation_and_acceptance(monkeypatch, tmp_path, name, backend):
    """Changing evaluator code (base, backend, sim, toolchain) or the acceptance config section
    changes every evaluator's cache key, so stale cached results are never reused."""
    from cdb.evaluators import base as base_mod
    monkeypatch.setattr(toolchain, "fingerprint", lambda variant="continuous": {"sha16": "aaaa"})
    cfg = {"acceptance": {"min_measured_fraction": 0.5}}
    monkeypatch.setattr(toolchain, "config", lambda: cfg)
    ev = Circuit(name).evaluator
    files = base_mod.implementation_files(ev)
    assert [p.name for p in files] == ["base.py", backend, "sim.py", "toolchain.py"]
    assert all(p.is_file() for p in files)
    # stand-in for an edit of one of those source files
    src = tmp_path / backend
    src.write_text("# v1\n")
    monkeypatch.setattr(base_mod, "implementation_files", lambda e: files[:1] + [src] + files[2:])
    k1 = ev.cache_key()
    src.write_text("# v2\n")
    k2 = ev.cache_key()
    cfg["acceptance"] = {"min_measured_fraction": 0.6}
    k3 = ev.cache_key()
    assert len({k1, k2, k3}) == 3
    src.write_text("# v1\n")
    cfg["acceptance"] = {"min_measured_fraction": 0.5}
    assert ev.cache_key() == k1                                   # deterministic


_DAC_NOMINAL_ROW = {"name": "tt_1p80v_27c", "inl_lsb_max": 3.680444453628498,
                    "dnl_lsb_max": 3.736109054698868, "monotonic": False,
                    "zero_code_error_v": 8.732777e-05, "full_scale_error_v": 0.011754000000000042,
                    "power_avg_w": 0.0006833328}


@pytest.mark.parametrize("log, fatal", [
    ("doAnalyses: TRAN:  Timestep too small; time = 1.2e-09\ntran simulation(s) aborted\n", True),
    ("Error: Could not find include file x.spi\n", True),
    ("Warning: singular matrix:  check node xdut.q3\n", False),      # seen in accepted runs
    ("Note: no compatibility mode selected\n", False),
])
def test_dac_fatal_log_patterns(monkeypatch, log, fatal):
    """The ADB backend applies the metric backend's fatal-pattern list to every run log."""
    ev = Circuit("dac").evaluator
    monkeypatch.setattr(ev, "_run", lambda bench, case, netlist:
                        (dict(_DAC_NOMINAL_ROW), sim.SimRun(0, log, None, False)))
    r = ev.evaluate("* netlist\n")
    assert r.simulated is (not fatal) and not r.all_pass
    if fatal:
        assert r.error.startswith("fatal: ") and "code_ramp/tt_1p80v_27c" in r.error
        assert not r.clear_failure()                              # never accepted as a fault
    else:
        assert r.error is None and r.clear_failure()


def test_flash_fatal_log_pattern_does_not_simulate(monkeypatch):
    ev = Circuit("flash_adc").evaluator
    codes = list(range(16))
    codes[3], codes[9] = 4, 10

    def fake_run(name, netlist, record):
        record(name, sim.SimRun(0, "Error: timestep too small\n", "raw", False), True)
        return {"time": [0.0]}

    monkeypatch.setattr(ev, "_run", fake_run)
    monkeypatch.setattr(ev.v, "extract_metrics_for_transfer", lambda *a, **k: {
        "transfer_codes": codes, "transfer_error_count": 2, "missing_codes": 2})
    r = ev.evaluate(Circuit("flash_adc").golden)
    assert not r.simulated and not r.all_pass and not r.clear_failure()
    assert r.error == "fatal: timestep too small in the transfer/tt log"
    assert r.sims == [{"bench": "transfer", "case": "tt", "returncode": 0}]


# --------------------------------------------------------------------------- toolchain / sim
@pytest.fixture
def fake_toolchain(tmp_path, monkeypatch):
    """A fake ngspice and a model library in a directory whose path contains spaces."""
    lib_dir = tmp_path / "pdk with spaces" / "combined"
    lib_dir.mkdir(parents=True)
    (lib_dir / "sky130.lib.spice").write_text("* fake lib\n")
    (lib_dir / "continuous").mkdir()
    (lib_dir / "continuous" / "models.spice").write_text("* fake models\n")
    exe = tmp_path / "bin" / "ngspice"
    exe.parent.mkdir()
    exe.write_text(textwrap.dedent("""\
        #!/bin/sh
        if [ "$1" = "-v" ]; then echo "** ngspice-47 : fake"; exit 0; fi
        for last; do :; done
        if grep -q SLEEP "$last"; then sleep 30; fi
        echo "cwd=$(pwd)"
        echo "home=$HOME"
        echo "--- deck"; cat "$last"
        echo "--- spiceinit"; cat .spiceinit
        echo "--- pdk"; ls pdk/
        echo "METRIC gain 61"
        echo "an error line" 1>&2
        exit 0
        """))
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("NGSPICE", str(exe))
    monkeypatch.setenv("SKY130_MODEL_LIB", str(lib_dir / "sky130.lib.spice"))
    monkeypatch.setenv("HOME", str(tmp_path / "home with spaces"))
    return lib_dir


def test_model_lib_env_and_spiceinit(fake_toolchain, monkeypatch, tmp_path):
    assert toolchain.model_lib() == fake_toolchain / "sky130.lib.spice"
    monkeypatch.setenv("SKY130_MODEL_LIB", str(tmp_path / "missing.spice"))
    with pytest.raises(toolchain.ToolchainError):
        toolchain.model_lib()
    assert toolchain.spiceinit("continuous") == "set num_threads=1\n"
    assert toolchain.spiceinit("standard") == "set num_threads=1\nset ngbehavior=hsa\n"
    with pytest.raises(toolchain.ToolchainError):
        toolchain.spiceinit("typical")


def test_missing_ngspice_is_a_clear_error(monkeypatch):
    monkeypatch.setenv("NGSPICE", "/nonexistent/ngspice-binary")
    with pytest.raises(toolchain.ToolchainError, match="ngspice not found"):
        toolchain.ngspice()


def test_fingerprint_fields(fake_toolchain):
    fp = toolchain.fingerprint()
    assert fp["ngspice"] == "47"
    assert set(fp) >= {"ngspice", "model_tree_sha16", "spiceinit_sha16", "sha16"}
    assert all(len(fp[k]) == 16 for k in ("model_tree_sha16", "spiceinit_sha16", "sha16"))
    assert toolchain.ngspice_version() == "47"


def test_run_ngspice_paths_are_space_free(fake_toolchain):
    deck = ".lib __PDK_LIB__ tt\n.include __CIRCUIT__\n.end\n"
    r = sim.run_ngspice(deck, {"circuit.spi": "* dut\n"}, variant="continuous", timeout=20)
    assert r.returncode == 0 and not r.timed_out
    deck_out = r.log.split("--- deck\n")[1].split("--- spiceinit")[0]
    assert '.lib "<run>/pdk/sky130.lib.spice" tt' in deck_out
    assert '.include "<run>/circuit.spi"' in deck_out
    assert "spaces" not in deck_out and " with " not in r.stdout.split("--- pdk")[0]
    assert "cwd=<run>" in r.log and "home=<run>" in r.log        # HOME points at the run dir
    assert "set num_threads=1" in r.log
    assert "continuous" in r.log and "sky130.lib.spice" in r.log  # symlinked model dir
    assert "--- stderr ---\nan error line" in r.log
    assert "METRIC gain 61" in r.stdout and "an error line" not in r.stdout
    assert metric_mod.parse_metrics(r.stdout) == {"gain": 61.0}


def test_run_ngspice_timeout(fake_toolchain):
    r = sim.run_ngspice("* SLEEP\n.end\n", {}, timeout=1)
    assert r.timed_out and r.returncode == -9 and "TIMEOUT" in r.log


def test_space_free_tmp_falls_back(monkeypatch, tmp_path):
    spaced = tmp_path / "dir with spaces"
    spaced.mkdir()
    monkeypatch.setattr(sim.tempfile, "gettempdir", lambda: str(spaced))
    base = sim.space_free_tmp()
    assert " " not in str(base) and base.is_dir()


def test_scrub_replaces_real_and_symlinked_paths(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    text = f"{link}/deck.spi and {os.path.realpath(link)}/circuit.spi"
    assert sim.scrub(text, link) == "<run>/deck.spi and <run>/circuit.spi"


# --------------------------------------------------------------------------- CLI helpers
def test_agent_view_hides_margins(spec):
    from cdb.eval import agent_view, format_result
    checks = metric_mod.score({"gain": 59.0}, spec)
    r = EvalResult(circuit="x", evaluator="metric", simulated=True, all_pass=False, checks=checks)
    d = agent_view(r)
    assert "severity_max" not in d and "clear_failing" not in d
    assert all(not ({"margin", "violation", "severity"} & set(c)) for c in d["checks"])
    text = format_result(r, agent=True)
    assert "severity" not in text and "margin" not in text and "FAIL gain:" in text
    assert "severity=" in format_result(r, agent=False)


def test_selftest_number_comparison():
    from cdb.selftest import compare_drift, compare_message, numbers
    assert numbers("max=0.2173LSB at ss_1p62v_m40c (max 0.25LSB)") == [0.2173, 1, 62, 40, 0.25]
    assert compare_message("25.483 dB", "25.4835 dB") is None
    assert compare_message("25.483 dB", "25.6 dB") is not None
    assert compare_message("at ss_1p62v_m40c", "at ff_1p62v_m40c") is None   # same numbers
    assert compare_message("at ss_1p62v_125c", "at ss_1p62v_m40c") is not None
    ref = "INL_max=0.2399LSB at tt_mm_seed_41002; DNL_max=0.2889LSB at tt_mm_seed_41006; monotonic=True"
    ours = "INL_max=0.255LSB at tt_mm_seed_41005; DNL_max=0.29LSB at tt_mm_seed_41006; monotonic=True"
    assert compare_drift(ours, ref, 0.05) is None
    assert compare_drift(ours.replace("0.255", "0.30"), ref, 0.05) is not None


# --------------------------------------------------------------------------- real simulations
@needs_ngspice
@pytest.mark.parametrize("name", ["bandgap_ref", "capless_ldo", "miller_200", "cmirror_prog"])
def test_metric_golden_passes(name):
    c = Circuit(name)
    r = c.evaluator.evaluate(c.golden)
    assert r.simulated and r.all_pass, [(x.name, x.message) for x in r.checks if not x.passed]
    assert r.error is None and r.sims[0]["returncode"] == 0
    assert "/var/folders" not in r.logs["testbench"] and "/tmp/" not in r.logs["testbench"]


@needs_ngspice
def test_metric_bad_netlist_never_raises():
    c = Circuit("miller_200")
    r = c.evaluator.evaluate("this is not a netlist\n")
    assert not r.simulated and not r.all_pass and r.error and not r.clear_failure()
    assert all(not x.measured for x in r.checks if not x.passed)
