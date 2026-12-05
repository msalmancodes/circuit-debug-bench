"""Cached, optionally parallel evaluation of netlist texts for one circuit.

Evaluators need not be thread-safe (the ADB DAC verifier keeps module globals), so parallel runs
use a *process* pool: every worker process builds its own evaluator lazily, from a picklable
``evaluator_factory(circuit_name, circuits_root)`` (default: ``Circuit(name, root).evaluator``).

Determinism: callers submit candidates ahead of consumption (``Lookahead``) but consume results
strictly in draw order, so the outcome is identical for any number of workers.

    FI_JOBS=1   evaluate inline in this process (no pool), lazily at consumption time
    FI_JOBS=N   N worker processes (default: cpu_count // FI_WORKERS, at least 1)

Tests can inject ``evaluate_fn(text) -> EvalResult`` (always inline).
"""

from __future__ import annotations

import multiprocessing
import os
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from cdb.evaluators.base import EvalResult
from cdb.pipeline.cache import EvalCache, cache_key, is_transient


def default_jobs() -> int:
    env = os.environ.get("FI_JOBS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            raise SystemExit(f"FI_JOBS={env!r} is not an integer") from None
    try:
        per_eval = max(1, int(os.environ.get("FI_WORKERS", "2") or 2))
    except ValueError:
        per_eval = 2
    return max(1, (os.cpu_count() or 2) // per_eval)


def default_evaluator_factory(circuit_name: str, circuits_root: str):
    from cdb.circuit import Circuit
    return Circuit(circuit_name, Path(circuits_root)).evaluator


# --------------------------------------------------------------------------- worker side
_WORKER_EVALUATORS: dict[tuple, Any] = {}


def _worker_evaluate(factory: Callable, circuit_name: str, circuits_root: str,
                     text: str) -> EvalResult:
    key = (factory, circuit_name, circuits_root)
    ev = _WORKER_EVALUATORS.get(key)
    if ev is None:
        ev = _WORKER_EVALUATORS[key] = factory(circuit_name, circuits_root)
    return ev.evaluate(text)


# --------------------------------------------------------------------------- futures
class _Done:
    """Already-known result (cache hit)."""

    def __init__(self, result: EvalResult):
        self._r = result
        self.cached = True

    def result(self) -> EvalResult:
        return self._r

    def cancel(self) -> bool:
        return False


class _Lazy:
    """Inline evaluation, run when the result is first asked for."""

    def __init__(self, fn: Callable[[], EvalResult]):
        self._fn = fn
        self._r: EvalResult | None = None
        self.cached = False

    def result(self) -> EvalResult:
        if self._r is None:
            self._r = self._fn()
        return self._r

    def cancel(self) -> bool:
        return True


class _Pooled:
    def __init__(self, fut: Future, on_done: Callable[[EvalResult], None]):
        self._fut = fut
        self._on_done = on_done
        self._r: EvalResult | None = None
        self.cached = False

    def result(self) -> EvalResult:
        if self._r is None:
            self._r = self._fut.result()
            self._on_done(self._r)
        return self._r

    def cancel(self) -> bool:
        return self._fut.cancel()

    def finish_if_running(self) -> None:
        """Called at shutdown: keep (cache) a speculative result that is already being computed."""
        if self._r is None and not self._fut.cancelled():
            try:
                self.result()
            except Exception:  # noqa: BLE001 - shutting down; nothing to report
                pass


# --------------------------------------------------------------------------- evaluation
class Evaluation:
    def __init__(self, circuit, *, jobs: int | None = None, cache: EvalCache | None = None,
                 evaluate_fn: Callable[[str], EvalResult] | None = None,
                 evaluator_factory: Callable | None = None, evaluator_key: str | None = None):
        self.circuit = circuit
        self.circuits_root = str(Path(circuit.dir).parent)
        self.evaluate_fn = evaluate_fn
        self.factory = evaluator_factory or default_evaluator_factory
        self.jobs = 1 if evaluate_fn is not None else (jobs or default_jobs())
        self.cache = cache
        self._evaluator = None
        self._evaluator_key = evaluator_key
        self._pool: ProcessPoolExecutor | None = None
        self._pending: set[_Pooled] = set()
        self.stats = {"cache_hits": 0, "simulated": 0}

    # ---- evaluator identity -------------------------------------------------------------
    def _inline_evaluator(self):
        if self._evaluator is None:
            self._evaluator = self.factory(self.circuit.name, self.circuits_root)
        return self._evaluator

    def evaluator_key(self) -> str | None:
        """Cache-key part of the evaluator (None disables caching for injected functions)."""
        if self._evaluator_key is None:
            if self.evaluate_fn is not None:
                self._evaluator_key = getattr(self.evaluate_fn, "cache_key", None)
                if callable(self._evaluator_key):
                    self._evaluator_key = self._evaluator_key()
            else:
                self._evaluator_key = self._inline_evaluator().cache_key()
        return self._evaluator_key

    def _key(self, text: str) -> str | None:
        if self.cache is None or not self.cache.enabled:
            return None
        ek = self.evaluator_key()
        return cache_key(text, ek) if ek is not None else None

    def _store(self, key: str | None, text: str, result: EvalResult) -> None:
        self.stats["simulated"] += 1
        if key is not None and not is_transient(result):     # timeouts, killed runs, crashes
            self.cache.put(key, result, text)

    def _compute(self, text: str) -> EvalResult:
        if self.evaluate_fn is not None:
            return self.evaluate_fn(text)
        return self._inline_evaluator().evaluate(text)

    # ---- public API ---------------------------------------------------------------------
    def submit(self, text: str, use_cache: bool = True):
        """Start (or schedule) the evaluation of ``text``; returns an object with ``.result()``."""
        key = self._key(text)
        if use_cache and key is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.stats["cache_hits"] += 1
                return _Done(hit)
        if self.jobs <= 1:
            def run(text=text, key=key):
                r = self._compute(text)
                self._store(key, text, r)
                return r
            return _Lazy(run)
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=self.jobs,
                                             mp_context=multiprocessing.get_context("spawn"))
        fut = self._pool.submit(_worker_evaluate, self.factory, self.circuit.name,
                                self.circuits_root, text)
        def done(r, key=key, text=text):
            self._pending.discard(p)
            self._store(key, text, r)
        p = _Pooled(fut, done)
        self._pending.add(p)
        return p

    def evaluate(self, text: str, use_cache: bool = True) -> EvalResult:
        return self.submit(text, use_cache=use_cache).result()

    def close(self) -> None:
        if self._pool is not None:
            pending = list(self._pending)
            for p in pending:
                p.cancel()
            for p in pending:
                p.finish_if_running()
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._pending = set()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------- lookahead
def lookahead(items: Iterable[tuple[Any, str | None]], evaluation: Evaluation,
              window: int | None = None, max_buffer: int = 256) -> Iterator[tuple[Any, Any]]:
    """Yield ``(item, future_or_None)`` in input order.

    ``items`` yields ``(item, text)``; ``text`` is ``None`` for items that need no evaluation
    (rejected before simulation). Up to ``window`` evaluations are kept in flight ahead of the
    consumer; the consumer may stop at any point (pending work is cancelled or cached on close).
    """
    window = window or max(1, 2 * evaluation.jobs)
    it = iter(items)
    buf: deque = deque()
    in_flight = 0
    exhausted = False

    def fill():
        nonlocal in_flight, exhausted
        while not exhausted and in_flight < window and len(buf) < max_buffer:
            try:
                item, text = next(it)
            except StopIteration:
                exhausted = True
                return
            fut = evaluation.submit(text) if text is not None else None
            if fut is not None:
                in_flight += 1
            buf.append((item, fut))

    while True:
        if not buf:
            fill()
            if not buf:
                return
        item, fut = buf.popleft()
        if fut is not None:
            in_flight -= 1
        if evaluation.jobs > 1:
            fill()                      # keep the workers busy while the consumer decides
        yield item, fut
