"""ADB backend: the Analog Design Bench hidden verifiers of the DAC and the flash ADC, reused unchanged.

Port of the structural branch's ``fault_injection/evaluators.py``. The verifier modules are loaded
from ``circuits/<c>/verifier/`` and drive the same check list, check order and early stop as the
benchmark's ``tests/verify.py``; this module only runs ngspice itself (``cdb.sim``: space-free run
directory, per-run ``.spiceinit``, model library behind a symlink), keeps every log, and adds a
normalised violation per check:

    violation = (value - limit) / |limit|       (sign flipped for minimum limits)
    severity  = violation / ADB_MARGIN          (ADB_MARGIN = 0.10, i.e. "missed by >= 10 %")

Discrete failures (non-monotonic, negative settling time / resistance, incomplete measurements,
wrong output codes) have ``severity = inf``, except the flash transfer check with exactly one wrong
code, which gets ``severity = 3.0`` (medium band). Checks the verifier never reached (early stop,
reported "blocked: <stage> failed") are ``measured=False`` with ``severity=None``; a check it did
reach without complete data ("blocked: incomplete ...", e.g. a missing measurement in a run that
exited 0) is a discrete failure (``severity = inf``), as on the structural branch. Passing checks have
``violation = severity = 0``. A failing check whose computed normalised violation is negative
(possible only for the DAC power check when the *minimum* power is negative) is clamped to 0.

A result is ``simulated`` only when every ngspice run exited 0 (and, flash, produced raw data)
and no run log matches a fatal pattern (``cdb.evaluators.base.FATAL``, shared with the metric
backend; "singular matrix" is not fatal). Otherwise ``simulated=False`` with ``error`` naming the
first offending run; the checks are kept as the verifier computed them.

Concurrency: ``FI_WORKERS`` ngspice runs execute in threads inside one ``evaluate`` call. The DAC
verifier module keeps ``DESIGN``/``MODEL`` in module globals, so ``DacEvaluator.evaluate`` is
guarded by a process-wide lock. Use one evaluator instance per process (parallelise across
processes, not threads).
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import importlib.util
import math
import sys
import tempfile
import threading
from pathlib import Path

from cdb import sim, toolchain
from cdb.evaluators.base import ADB_MARGIN, INF, Check, EvalResult, Evaluator, fatal_error

VARIANT = "continuous"          # every ADB bench is written against the continuous library
FLASH_ONE_WRONG_CODE_SEVERITY = 3.0
_LOAD_LOCK = threading.Lock()
_DAC_LOCK = threading.Lock()
_MODULES: dict[str, object] = {}


# --------------------------------------------------------------------------- helpers
def _load_file(path: Path, name: str):
    """Import ``path`` as module ``name`` without writing ``__pycache__`` into circuits/."""
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(path)
    sys.modules[name] = mod             # before exec: dataclasses look the module up
    exec(compile(path.read_text(), str(path), "exec"), mod.__dict__)  # noqa: S102
    return mod


def load_verifier(vdir: Path, tag: str):
    """Load ``verify.py`` (and a sibling ``utils.py``, which the DAC verifier imports as
    ``utils``) under unique module names, once per process. ``sys.path`` is not modified."""
    key = str(Path(vdir).resolve())
    with _LOAD_LOCK:
        if key in _MODULES:
            return _MODULES[key]
        utils = None
        saved = sys.modules.get("utils")
        try:
            if (vdir / "utils.py").is_file():
                utils = _load_file(vdir / "utils.py", f"cdb_adb_{tag}_utils")
                sys.modules["utils"] = utils
            verify = _load_file(vdir / "verify.py", f"cdb_adb_{tag}_verify")
        finally:
            if saved is not None:
                sys.modules["utils"] = saved
            else:
                sys.modules.pop("utils", None)
        _MODULES[key] = (verify, utils)
        return verify, utils


def _viol_max(value, limit):
    return (value - limit) / abs(limit)


def _viol_min(value, limit):
    return (limit - value) / abs(limit)


def _unquote_tokens(text: str) -> str:
    """The benches quote their paths; ``cdb.sim`` adds the quotes itself."""
    return (text.replace(f'"{sim.PDK_TOKEN}"', sim.PDK_TOKEN)
            .replace(f'"{sim.CIRCUIT_TOKEN}"', sim.CIRCUIT_TOKEN))


class _RawText:
    """Path-like shim so the verifier's ``parse_raw(path)`` can read raw data held in memory."""

    def __init__(self, text: str):
        self._text = text

    def read_text(self, *args, **kwargs) -> str:  # noqa: ARG002
        return self._text


def _check(name, passed, message, viol, *, value=None, limit="", kind="tran",
           severity=None) -> Check:
    """Map one verifier result to a ``Check``.

    ``viol`` is the normalised violation when the verifier measured a failing check, ``None``
    when it never reached it (blocked)."""
    if passed:
        return Check(name, True, True, kind, value, limit, None, 0.0, 0.0, False, message)
    if viol is None:
        return Check(name, False, False, kind, None, limit, None, None, None, False, message)
    if severity is not None:                        # backend-defined finite discrete severity
        return Check(name, False, True, kind, value, limit, None, viol, severity, True, message)
    if math.isinf(viol):
        return Check(name, False, True, kind, value, limit, None, INF, INF, True, message)
    viol = max(0.0, float(viol))
    return Check(name, False, True, kind, value, limit, None, viol, viol / ADB_MARGIN, False,
                 message)


def _num_or_none(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x


def fatal_runs(logs: dict[str, str]) -> list[tuple[str, str]]:
    """``[(log name, "fatal: <pattern>"), ...]`` for every run log matching a fatal pattern."""
    out = []
    for name, log in logs.items():
        why = fatal_error(log)
        if why:
            out.append((name, why))
    return out


def fatal_message(fatal: list[tuple[str, str]]) -> str:
    name, why = fatal[0]
    more = f" (+{len(fatal) - 1} more run(s))" if len(fatal) > 1 else ""
    return f"{why} in the {name.replace('__', '/')} log{more}"


class _AdbEvaluator(Evaluator):
    id = "adb"
    tag = "adb"
    variant = VARIANT
    timeout: float = 1200          # seconds per ngspice run (as the structural branch)

    def __init__(self, circuit):
        super().__init__(circuit)
        self.vdir = circuit.dir / "verifier"
        self.benches = self.vdir / "benches"
        self.v, self.u = load_verifier(self.vdir, self.tag)
        self.bench_text = {p.name: p.read_text() for p in sorted(self.benches.glob("*.spi"))}
        self.workers = toolchain.workers()

    def cache_key(self) -> str:
        h = hashlib.sha256()
        h.update(self.id.encode() + b"\0")
        for name, text in self.bench_text.items():
            h.update(name.encode() + b"\0" + text.encode() + b"\0")
        for name in ("verify.py", "utils.py"):
            p = self.vdir / name
            if p.is_file():
                h.update(name.encode() + b"\0" + p.read_bytes() + b"\0")
        h.update(toolchain.fingerprint(VARIANT)["sha16"].encode() + b"\0")
        for part in self.common_key_parts():
            h.update(part.encode() + b"\0")
        return h.hexdigest()[:16]

    def _ngspice(self, deck: str, netlist: str, deck_name: str, want_raw: bool = False):
        return sim.run_ngspice(_unquote_tokens(deck), {sim.CIRCUIT_FILE: netlist}, variant=VARIANT,
                               timeout=self.timeout, want_raw=want_raw, deck_name=deck_name)

    def _failed(self, error: str, stop_stage: str | None = None) -> EvalResult:
        return EvalResult(circuit=self.circuit.name, evaluator=self.id, simulated=False,
                          all_pass=False, checks=[], stop_stage=stop_stage, error=error)

    def evaluate(self, netlist_text: str) -> EvalResult:
        try:
            return self._evaluate(netlist_text)
        except toolchain.ToolchainError:
            raise
        except Exception as exc:  # noqa: BLE001 - a bad netlist must never raise
            return self._failed(f"evaluation error: {type(exc).__name__}: {exc}")

    def _evaluate(self, netlist_text: str) -> EvalResult:  # pragma: no cover - abstract
        raise NotImplementedError


# --------------------------------------------------------------------------- DAC
class DacEvaluator(_AdbEvaluator):
    """sky130-cmos-switched-resistor-dac-5bit-pvt: 8 checks, 41 ngspice runs when everything passes.

    Early-stop stages: nominal -> pvt_ramps -> mismatch -> major_carry -> output_resistance."""

    id = "adb:dac"
    tag = "dac"

    def __init__(self, circuit):
        super().__init__(circuit)
        # The verifier's substitutions() writes these into the deck; cdb.sim fills them in.
        # They are set once and never changed, so concurrent runs see the same values.
        self.v.MODEL = sim.PDK_TOKEN
        self.v.DESIGN = sim.CIRCUIT_TOKEN

    def evaluate(self, netlist_text: str) -> EvalResult:
        with _DAC_LOCK:                     # the verifier keeps DESIGN/MODEL in module globals
            return super().evaluate(netlist_text)

    # one ngspice run -> one analysed row
    def _run(self, bench, case, netlist):
        v = self.v
        mismatch = bench == "mismatch_ramp"
        text = self.bench_text[f"tb_{bench}.spi"]
        for old, new in v.substitutions(case, mismatch).items():
            text = text.replace(old, str(new))
        r = self._ngspice(text, netlist, f"tb_{bench}.spi")
        values = self.u.parse_measures(r.stdout) if r.returncode == 0 else {}
        if bench in ("code_ramp", "mismatch_ramp"):
            row = v.analyze_ramp(values, case, require_power=not mismatch)
        elif bench == "major_carry":
            row = v.analyze_transition(values, case)
        else:
            row = v.analyze_rout(values, case)
        return row, r

    def _jobs(self, bench, cases, netlist, record):
        with cf.ThreadPoolExecutor(max(1, min(self.workers, len(cases)))) as ex:
            out = list(ex.map(lambda c: self._run(bench, c, netlist), cases))
        for case, (_row, r) in zip(cases, out):
            record(bench, case, r)
        return [row for row, _ in out]

    @staticmethod
    def _ramp_viol(rows, fields):
        if not all(all(f in r for f in fields) for r in rows):
            return None
        out = {"pvt_inl": _viol_max(max(r["inl_lsb_max"] for r in rows), 0.25)}
        dnl = _viol_max(max(r["dnl_lsb_max"] for r in rows), 0.25)
        out["pvt_dnl_monotonic"] = INF if not all(r["monotonic"] for r in rows) else dnl
        out["pvt_endpoints"] = max(_viol_max(max(r["zero_code_error_v"] for r in rows), 2e-3),
                                   _viol_max(max(r["full_scale_error_v"] for r in rows), 5e-3))
        if "power_avg_w" in fields:
            out["pvt_power"] = _viol_max(max(r["power_avg_w"] for r in rows), 1e-3)
        return out

    @staticmethod
    def _ramp_values(rows):
        if not rows or not all(all(f in r for f in ("inl_lsb_max", "dnl_lsb_max", "power_avg_w"))
                               for r in rows):
            return {}
        return {"pvt_inl": max(r["inl_lsb_max"] for r in rows),
                "pvt_dnl_monotonic": max(r["dnl_lsb_max"] for r in rows),
                "pvt_power": max(r["power_avg_w"] for r in rows)}

    LIMITS = {
        "pvt_inl": "<= 0.25 LSB",
        "pvt_dnl_monotonic": "<= 0.25 LSB, monotonic",
        "pvt_endpoints": "zero-code <= 2 mV, code-31 <= 5 mV",
        "mismatch_linearity_monotonic": "INL <= 0.5 LSB, DNL <= 0.5 LSB, monotonic",
        "pvt_major_carry_settling": "crossing 0..5 ns, end error <= 0.25 LSB",
        "pvt_major_carry_excursion": "<= 1 LSB",
        "pvt_output_resistance": "0 .. 2000 ohm",
        "pvt_power": "0 .. 0.001 W",
    }

    def _evaluate(self, netlist_text: str) -> EvalResult:
        v = self.v
        sims: list[dict] = []
        logs: dict[str, str] = {}
        timed_out = []
        res: dict[str, tuple] = {}
        viol: dict[str, float] = {}
        vals: dict[str, float] = {}
        metrics: dict = {}
        stage = "nominal"

        def record(bench, case, r):
            sims.append({"bench": bench, "case": case[0], "returncode": r.returncode})
            logs[f"{bench}__{case[0]}"] = r.log
            if r.timed_out:
                timed_out.append(f"{bench}/{case[0]}")

        def blocked(reason):
            for n in v.CHECK_NAMES:
                res.setdefault(n, (n, False, f"blocked: {reason}"))

        nominal, r0 = self._run("code_ramp", v.NOMINAL, netlist_text)
        record("code_ramp", v.NOMINAL, r0)
        metrics.update({f"nominal_{k}": x for k, x in nominal.items() if k != "name"})
        nchecks = v.ramp_checks([nominal], (v.NOMINAL,))
        nv = self._ramp_viol([nominal], v.RAMP_FIELDS)
        if not all(c[1] for c in nchecks):
            vals.update(self._ramp_values([nominal]))
            res.update({c[0]: c for c in nchecks if not c[1]})
            for c in nchecks:
                if not c[1]:
                    viol[c[0]] = INF if nv is None else nv[c[0]]
            blocked("nominal code ramp failed")
        else:
            stage = "pvt_ramps"
            rest = [c for c in v.POINTS if c != v.NOMINAL]
            ramps = [nominal, *self._jobs("code_ramp", rest, netlist_text, record)]
            rc = v.ramp_checks(ramps, v.POINTS)
            res.update({c[0]: c for c in rc})
            complete = v.complete(ramps, v.POINTS, v.RAMP_FIELDS)
            rv = self._ramp_viol(ramps, v.RAMP_FIELDS) if complete else None
            if complete:
                vals.update(self._ramp_values(ramps))
                metrics.update({
                    "pvt_inl_lsb_max": max(r["inl_lsb_max"] for r in ramps),
                    "pvt_dnl_lsb_max": max(r["dnl_lsb_max"] for r in ramps),
                    "pvt_monotonic": all(bool(r["monotonic"]) for r in ramps),
                    "pvt_zero_code_error_v_max": max(r["zero_code_error_v"] for r in ramps),
                    "pvt_full_scale_error_v_max": max(r["full_scale_error_v"] for r in ramps),
                    "pvt_power_avg_w_max": max(r["power_avg_w"] for r in ramps),
                })
            for c in rc:
                if not c[1]:
                    viol[c[0]] = INF if rv is None else rv[c[0]]
            if any(not c[1] for c in rc):
                blocked("PVT code ramps failed")
            else:
                stage = "mismatch"
                mm = self._jobs("mismatch_ramp", v.MISMATCH_POINTS, netlist_text, record)
                c = v.mismatch_check(mm)
                res[c[0]] = c
                if v.complete(mm, v.MISMATCH_POINTS, v.MISMATCH_FIELDS):
                    metrics.update({
                        "mismatch_inl_lsb_max": max(r["inl_lsb_max"] for r in mm),
                        "mismatch_dnl_lsb_max": max(r["dnl_lsb_max"] for r in mm),
                        "mismatch_monotonic": all(bool(r["monotonic"]) for r in mm),
                    })
                if not c[1]:
                    if v.complete(mm, v.MISMATCH_POINTS, v.MISMATCH_FIELDS):
                        mono = all(r["monotonic"] for r in mm)
                        viol[c[0]] = INF if not mono else max(
                            _viol_max(max(r["inl_lsb_max"] for r in mm), 0.5),
                            _viol_max(max(r["dnl_lsb_max"] for r in mm), 0.5))
                    else:
                        viol[c[0]] = INF
                    blocked("mismatch ramps failed")
                else:
                    stage = "major_carry"
                    tr = self._jobs("major_carry", v.POINTS, netlist_text, record)
                    tc = v.transition_checks(tr)
                    res.update({c[0]: c for c in tc})
                    ok = v.complete(tr, v.POINTS, v.TRANSITION_FIELDS)
                    if ok:
                        vals["pvt_major_carry_excursion"] = max(r["excursion_lsb_max"] for r in tr)
                        metrics.update({
                            "carry_settling_time_s_max": max(r["settling_time_s"] for r in tr),
                            "carry_settling_time_s_min": min(r["settling_time_s"] for r in tr),
                            "carry_end_error_lsb_max": max(r["settling_end_error_lsb_max"] for r in tr),
                            "carry_excursion_lsb_max": max(r["excursion_lsb_max"] for r in tr),
                        })
                    for c in tc:
                        if c[1]:
                            continue
                        if not ok:
                            viol[c[0]] = INF
                        elif c[0] == "pvt_major_carry_settling":
                            ts = [r["settling_time_s"] for r in tr]
                            viol[c[0]] = INF if min(ts) < 0 else max(
                                _viol_max(max(ts), 5e-9),
                                _viol_max(max(r["settling_end_error_lsb_max"] for r in tr), 0.25))
                        else:
                            viol[c[0]] = _viol_max(max(r["excursion_lsb_max"] for r in tr), 1.0)
                    if any(not c[1] for c in tc):
                        blocked("major-carry PVT failed")
                    else:
                        stage = "output_resistance"
                        ro = self._jobs("output_resistance", v.POINTS, netlist_text, record)
                        c = v.rout_check(ro)
                        res[c[0]] = c
                        if v.complete(ro, v.POINTS, v.ROUT_FIELDS):
                            rvals = [r[f] for r in ro for f in v.ROUT_FIELDS]
                            vals["pvt_output_resistance"] = max(rvals)
                            metrics.update({"rout_ohm_min": min(rvals), "rout_ohm_max": max(rvals)})
                        if not c[1]:
                            if v.complete(ro, v.POINTS, v.ROUT_FIELDS):
                                rvals = [r[f] for r in ro for f in v.ROUT_FIELDS]
                                viol[c[0]] = INF if min(rvals) < 0 else _viol_max(max(rvals), 2e3)
                            else:
                                viol[c[0]] = INF
        checks = [_check(n, bool(res[n][1]), str(res[n][2]), viol.get(n),
                         value=_num_or_none(vals.get(n)), limit=self.LIMITS.get(n, ""))
                  for n in v.CHECK_NAMES]
        fatal = fatal_runs(logs)
        simulated = (bool(sims) and all(s["returncode"] == 0 for s in sims) and not timed_out
                     and not fatal)
        error = None
        if timed_out:
            error = f"timeout ({self.timeout:g} s) in {', '.join(timed_out)}"
        elif any(s["returncode"] != 0 for s in sims):
            bad = [s for s in sims if s["returncode"] != 0]
            error = (f"{len(bad)} of {len(sims)} ngspice runs failed "
                     f"(first: {bad[0]['bench']}/{bad[0]['case']} exit {bad[0]['returncode']})")
        elif fatal:
            error = fatal_message(fatal)
        elif not simulated:
            error = "no ngspice run"
        return EvalResult(
            circuit=self.circuit.name, evaluator=self.id, simulated=simulated,
            all_pass=simulated and all(c.passed for c in checks), checks=checks,
            stop_stage=stage, metrics=metrics, sims=sims, timed_out=bool(timed_out),
            error=error, logs=logs)


# --------------------------------------------------------------------------- flash ADC
class FlashEvaluator(_AdbEvaluator):
    """sky130-flash-adc-4bit-50msps: integrity gate, then 6 checks; 1 run if the transfer test
    fails, else 3 (transfer, then dynamic + inl_dnl in parallel). TT only."""

    id = "adb:flash_adc"
    tag = "flash_adc"
    CASE = "tt"
    LIMITS = {
        "transfer": "0 wrong codes, 0 missing codes",
        "sndr": ">= 22 dB",
        "sfdr": ">= 26 dB",
        "power": "<= 0.005 W",
        "inl": "<= 0.5 LSB, valid transfer curve",
        "dnl": "<= 0.5 LSB, monotonic, no missing codes",
    }

    def _run(self, name, netlist, record):
        v = self.v
        text = (self.bench_text[f"tb_{name}.spi"]
                .replace(f'"{v.CANONICAL_MODEL}"', sim.PDK_TOKEN)
                .replace(f'"{v.CANONICAL_DESIGN}"', sim.CIRCUIT_TOKEN))
        r = self._ngspice(text, netlist, f"{name}.spi", want_raw=True)
        vec = None
        if r.raw_text is not None:
            try:
                vec = v.parse_raw(_RawText(r.raw_text))
            except Exception:  # noqa: BLE001 - truncated / malformed raw file
                vec = None
        record(name, r, vec is not None)
        return vec

    def _evaluate(self, netlist_text: str) -> EvalResult:
        v = self.v
        sims: list[dict] = []
        logs: dict[str, str] = {}
        parsed: dict[str, bool] = {}
        timed_out: list[str] = []
        viol: dict[str, float] = {}
        sev: dict[str, float] = {}

        def record(name, r, ok):
            sims.append({"bench": name, "case": self.CASE, "returncode": r.returncode})
            logs[f"{name}__{self.CASE}"] = r.log
            parsed[name] = ok
            if r.timed_out:
                timed_out.append(name)

        with tempfile.TemporaryDirectory(prefix="cdb-int-", dir=sim.space_free_tmp()) as d:
            p = Path(d) / sim.CIRCUIT_FILE
            p.write_text(netlist_text)
            ok, msg = v.integrity(p)
        if not ok:
            checks = v.score({}, {"integrity": {"passed": False, "message": msg}, "runs": 0})
            return EvalResult(
                circuit=self.circuit.name, evaluator=self.id, simulated=False, all_pass=False,
                checks=[_check(c.name, c.passed, c.message, None, limit=self.LIMITS.get(c.name, ""))
                        for c in checks],
                stop_stage="integrity", metrics={"integrity": msg}, sims=[],
                error=f"integrity check failed: {msg}")

        metrics: dict = {}
        summary = {"integrity": {"passed": True, "message": msg}, "runs": 1,
                   "failed_runs": [], "blocked_runs": []}
        stage = "transfer"
        tv = self._run("transfer", netlist_text, record)
        if tv is None:
            summary["failed_runs"] = ["transfer"]
        else:
            tm = v.extract_metrics_for_transfer(tv)
            metrics = tm
            if tm["transfer_codes"] != list(range(16)):
                summary["blocked_runs"] = ["dynamic", "inl_dnl"]
                viol["transfer"] = INF
                # Exactly one wrong code always leaves exactly one code missing (16 samples, 16
                # codes), so "one wrong code" is the smallest possible transfer failure.
                if tm["transfer_error_count"] == 1 and tm["missing_codes"] <= 1:
                    sev["transfer"] = FLASH_ONE_WRONG_CODE_SEVERITY
                    viol["transfer"] = FLASH_ONE_WRONG_CODE_SEVERITY * ADB_MARGIN
            else:
                stage = "dynamic+linearity"
                names = ("dynamic", "inl_dnl")
                with cf.ThreadPoolExecutor(max(1, min(self.workers, len(names)))) as ex:
                    futs = {n: ex.submit(self._run, n, netlist_text, record) for n in names}
                    vecs = {n: futs[n].result() for n in names}
                summary["runs"] = 3
                if any(x is None for x in vecs.values()):
                    summary["failed_runs"] = [n for n, x in vecs.items() if x is None]
                else:
                    metrics = v.extract_metrics({"transfer": tv, **vecs})
                    viol["sndr"] = _viol_min(metrics["sndr_db"], 22.0)
                    viol["sfdr"] = _viol_min(metrics["sfdr_db"], 26.0)
                    viol["power"] = _viol_max(metrics["average_power_w"], 5e-3)
                    lin_ok = metrics.get("linearity_valid") and metrics.get("monotonic")
                    viol["inl"] = _viol_max(metrics["inl_max_lsb"], 0.5) if lin_ok else INF
                    viol["dnl"] = _viol_max(metrics["dnl_max_lsb"], 0.5) if lin_ok else INF
        checks_v = v.score(metrics, summary)
        # sims in a fixed order (dynamic/inl_dnl finish in either order)
        order = {"transfer": 0, "dynamic": 1, "inl_dnl": 2}
        sims.sort(key=lambda s: order.get(s["bench"], 9))
        logs = {k: logs[k] for k in sorted(logs, key=lambda k: order.get(k.split("__")[0], 9))}
        values = {"transfer": metrics.get("transfer_error_count"), "sndr": metrics.get("sndr_db"),
                  "sfdr": metrics.get("sfdr_db"), "power": metrics.get("average_power_w"),
                  "inl": metrics.get("inl_max_lsb"), "dnl": metrics.get("dnl_max_lsb")}
        checks = [_check(c.name, c.passed, c.message, viol.get(c.name),
                         value=_num_or_none(values.get(c.name)), limit=self.LIMITS.get(c.name, ""),
                         severity=sev.get(c.name))
                  for c in checks_v]
        fatal = fatal_runs(logs)
        simulated = (bool(sims) and all(s["returncode"] == 0 for s in sims)
                     and all(parsed.values()) and not timed_out and not fatal)
        error = None
        bad = [s["bench"] for s in sims if s["returncode"] != 0 or not parsed[s["bench"]]]
        if timed_out:
            error = f"timeout ({self.timeout:g} s) in {', '.join(timed_out)}"
        elif bad:
            error = "ngspice run failed or produced no raw data: " + ", ".join(bad)
        elif fatal:
            error = fatal_message(fatal)
        elif not simulated:
            error = "no ngspice run"
        light = {k: x for k, x in metrics.items() if not k.endswith("_codes") or k == "transfer_codes"}
        return EvalResult(
            circuit=self.circuit.name, evaluator=self.id, simulated=simulated,
            all_pass=simulated and all(c.passed for c in checks), checks=checks,
            stop_stage=stage, metrics=light, sims=sims, timed_out=bool(timed_out),
            error=error, logs=logs)
