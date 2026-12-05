"""Simulation cache: one folder per (netlist text, evaluator) pair.

    key   = sha256(netlist_text + "\\0" + evaluator.cache_key())
    entry = work/cache/<key[:2]>/<key>/{eval.json, logs/<name>.log, circuit.spi}

The evaluator's ``cache_key()`` covers its id, bench/testbench/spec files, the toolchain
fingerprint, the evaluator implementation (source hash) and the config ``acceptance`` section, so
a toolchain, code or acceptance-rule change never reuses old results.

Rules:
  * transient failures are never stored (``put`` ignores them) and never served (``get`` treats a
    stored one as a miss): timed-out results, results whose error starts with
    ``TRANSIENT_ERRORS`` ("simulation failed to start", "evaluation error"), and results with a
    negative ngspice return code (killed by a signal) -- see ``is_transient``;
  * an entry is written into a temporary sibling folder and moved into place with ``os.replace``,
    so a crash never leaves a half-written entry under the final name;
  * ``get`` treats anything unreadable (truncated JSON, missing log, wrong key) as a miss.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

from cdb.evaluators.base import EvalResult
from cdb.paths import WORK_DIR

CACHE_FORMAT = 1
TRANSIENT_ERRORS = ("simulation failed to start", "evaluation error")


def cache_key(netlist_text: str, evaluator_key: str) -> str:
    return hashlib.sha256((netlist_text + "\0" + evaluator_key).encode()).hexdigest()


def is_transient(result: EvalResult) -> bool:
    """A result that says more about the machine than about the netlist (must not be cached):
    a timeout, a run that could not start or an evaluator exception, or an ngspice process that
    was killed (negative return code)."""
    if result.timed_out:
        return True
    if str(result.error or "").startswith(TRANSIENT_ERRORS):
        return True
    for s in result.sims or []:
        rc = s.get("returncode") if isinstance(s, dict) else None
        if isinstance(rc, int) and not isinstance(rc, bool) and rc < 0:
            return True
    return False


def safe_log_name(name: str) -> str:
    """Log key -> file name (``tb/code ramp`` -> ``tb_code_ramp.log``)."""
    stem = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(name)).strip("._")
    stem = stem or "log"
    return stem if stem.endswith(".log") else stem + ".log"


class EvalCache:
    def __init__(self, root: Path | str | None = None, enabled: bool = True):
        self.root = Path(root) if root else WORK_DIR / "cache"
        self.enabled = enabled

    def _dir(self, key: str) -> Path:
        return self.root / key[:2] / key

    # ------------------------------------------------------------------ read
    def get(self, key: str) -> EvalResult | None:
        if not self.enabled:
            return None
        d = self._dir(key)
        try:
            meta = json.loads((d / "eval.json").read_text())
            if meta.get("cache_format") != CACHE_FORMAT or meta.get("key") != key:
                return None
            logs = {}
            for name, fname in meta.get("log_files", {}).items():
                logs[name] = (d / "logs" / fname).read_text()
            result = EvalResult.from_dict(meta["result"], logs=logs)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if is_transient(result):            # e.g. written by an older version: recompute
            return None
        return result

    # ------------------------------------------------------------------ write
    def put(self, key: str, result: EvalResult, netlist_text: str | None = None) -> bool:
        if not self.enabled or is_transient(result):
            return False
        final = self._dir(key)
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.parent / f".tmp-{key[:16]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        try:
            (tmp / "logs").mkdir(parents=True)
            log_files: dict[str, str] = {}
            used: set[str] = set()
            for name in sorted(result.logs or {}):
                fname = safe_log_name(name)
                base, k = fname[:-4], 1
                while fname in used:
                    k += 1
                    fname = f"{base}_{k}.log"
                used.add(fname)
                (tmp / "logs" / fname).write_text(result.logs[name])
                log_files[name] = fname
            if netlist_text is not None:
                (tmp / "circuit.spi").write_text(netlist_text)
            meta = {"cache_format": CACHE_FORMAT, "key": key, "log_files": log_files,
                    "result": result.to_dict()}
            (tmp / "eval.json").write_text(json.dumps(meta, indent=1))
            if final.exists():
                # an older, unreadable entry (or a concurrent writer): replace only if invalid
                if self.get(key) is not None:
                    shutil.rmtree(tmp, ignore_errors=True)
                    return True
                shutil.rmtree(final, ignore_errors=True)
            try:
                os.replace(tmp, final)
            except OSError:
                # a concurrent writer won the race; its entry is equivalent
                shutil.rmtree(tmp, ignore_errors=True)
            return True
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            return False
