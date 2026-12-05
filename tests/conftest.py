"""Shared test fixtures.

Engine tests (tests/test_engine.py) run without ngspice: a tiny synthetic circuit ``toy`` in a
temporary circuits folder, a fake evaluator whose severities are a pure function of the netlist
text, and two fake fault categories (one ``sequential``, one ``exhaustive``).

Fake evaluator: resistor ``Rk`` belongs to check ``c{k % 4}``, ``RB*`` to check ``bias``. A check's
value is ``4 * sum(|log2(new/old)|)`` over its resistors (``inf`` for a deleted one); it passes when
the value is <= 0.2, otherwise ``severity = value``. So scaling a resistor by 1.01 is silent, 1.1 is
marginal (0.55), 2 or 0.5 is medium (4), 4 / 0.25 / 10 is easy (8 / 8 / 13.3). A netlist that
contains ``BADSIM`` does not simulate; a resistor value of ``666`` times out.
"""

from __future__ import annotations

import math
import random
import re
import textwrap
from pathlib import Path

import pytest

from cdb.circuit import Circuit
from cdb.evaluators.base import Check, EvalResult, Evaluator
from cdb.faults.base import Candidate, FaultCategory
from cdb.netlist.common import normalize

TOY_GOLDEN = textwrap.dedent("""\
    * Toy resistor ladder (this comment must never reach an agent).
    .subckt toy in out vdd vss vb
    R1 in n1 1k
    R2 n1 n2 2k
    * second half
    R3 n2 n3 3k
    R4 n3 n4 4k
    R5 n4 n5 5k     $ inline comment
    R6 n5 n6 6k
    R7 n6 n7 7k
    R8 n7 n8 8k
    R9 n8 out   9k
    R10 out vss 10k
    RB1 vdd vb 11k
    RB2 vb vss 12k
    .ends toy
    """)

TOY_YAML = textwrap.dedent("""\
    name: toy
    base_task: test/toy-ladder
    license: test-only
    top: toy
    evaluator: fake
    spec_scope: nominal
    categories: [fakeseq, fakeexh, fakelist]
    bias_nets: [vb]
    legality: {kind: none}
    task_files:
      spec.yaml: spec.yaml
      spec_reference.md: spec_reference.md
      testbench/testbench.spi: testbench.spi
    """)

TOY_SPEC = textwrap.dedent("""\
    # margin = clear-failure distance (must be removed from task/)
    circuit: toy
    metrics:
      c0: {max: 0.2, margin: 1.0, kind: dc}
      c1: {max: 0.2, margin: 1.0, kind: dc}
      c2: {max: 0.2, margin: 1.0, kind: ac}
      c3: {max: 0.2, margin: 1.0, kind: tran}
      bias: {max: 0.2, margin: 1.0, kind: dc}
    """)

TOY_CONFIG = textwrap.dedent("""\
    seed: 7
    per_tier: {easy: 2, medium: 2, hard: 2}
    toolchain: {ngspice: "47", pdk_variant: continuous}
    difficulty:
      easy_severity: 5.0
      rank_fallback: true
      shared_subckt_is_hard: false
      hard_shapes: [2, 3]
      max_bias_net_hard: 1
      max_per_diversity_key: 2
    jobs:
      - {category: fakeseq, circuits: [toy], max_attempts: 300, hard_spares: 4}
      - {category: fakeexh, circuits: [toy]}
    splits:
      dev: [toy]
      test: []
    """)

FAKE_CATEGORIES = {"fakeseq": "conftest:FakeSequential", "fakeexh": "conftest:FakeExhaustive",
                   "fakelist": "conftest:FakeList"}


# --------------------------------------------------------------------------- fake evaluator
def _value(tok: str) -> float:
    m = re.fullmatch(r"([0-9.]+(?:e[-+]?\d+)?)(meg|k|m)?", tok.lower())
    if not m:
        raise ValueError(tok)
    mult = {"k": 1e3, "meg": 1e6, "m": 1e-3, None: 1.0}[m.group(2)]
    return float(m.group(1)) * mult


def _resistors(text: str) -> dict[str, float | str]:
    out: dict[str, float | str] = {}
    for line in text.splitlines():
        tok = line.split()
        if len(tok) >= 4 and tok[0][0] in "Rr":
            out[tok[0].upper()] = tok[3]
    return out


def _group(name: str) -> str:
    if name.startswith("RB"):
        return "bias"
    m = re.fullmatch(r"R(\d+)", name)
    return f"c{int(m.group(1)) % 4}" if m else "c0"


class FakeEvaluator(Evaluator):
    id = "fake"
    calls: list[str] = []          # class-level call log (inline mode only)

    def __init__(self, circuit):
        super().__init__(circuit)
        self.golden = {k: _value(v) for k, v in _resistors(circuit.golden).items()}

    def cache_key(self) -> str:
        return "fake-evaluator-v1"

    def evaluate(self, netlist_text: str) -> EvalResult:
        FakeEvaluator.calls.append(netlist_text)
        name = self.circuit.name
        log = ("fake ngspice run\nTotal analysis time (seconds) = 0.123\n"
               "Total DRAM available = 1234 MB\nreading /tmp/cdb-run-x1y2z3/deck.spi\n")
        if "BADSIM" in netlist_text:
            return EvalResult(name, self.id, simulated=False, all_pass=False, checks=[],
                              error="singular matrix", logs={"testbench": log + "fatal\n"})
        res = _resistors(netlist_text)
        if any(v == "666" for v in res.values()):
            return EvalResult(name, self.id, simulated=False, all_pass=False, checks=[],
                              timed_out=True, error="timeout", logs={"testbench": log})
        dev = {g: 0.0 for g in ("c0", "c1", "c2", "c3", "bias")}
        for k, old in self.golden.items():
            if k not in res:
                dev[_group(k)] = math.inf
            else:
                dev[_group(k)] += abs(math.log2(_value(res[k]) / old))
        checks, metrics = [], {}
        for g, d in dev.items():
            v = 4 * d
            metrics[g] = v
            ok = v <= 0.2
            checks.append(Check(name=g, passed=ok, measured=True, kind="dc", value=v,
                                limit="<= 0.2", margin=1.0, violation=0.0 if ok else v,
                                severity=0.0 if ok else v, discrete=math.isinf(v),
                                message=f"{g}={v:.4g}"))
        lines = "".join(f"METRIC {g} {v}\n" for g, v in metrics.items())
        return EvalResult(name, self.id, simulated=True, all_pass=all(c.passed for c in checks),
                          checks=checks, metrics=metrics,
                          sims=[{"bench": "testbench", "case": "nominal", "returncode": 0}],
                          logs={"testbench": log + lines})


def toy_evaluator_factory(circuit_name: str, circuits_root: str):
    """Picklable factory: what every worker process calls to build its evaluator."""
    return FakeEvaluator(Circuit(circuit_name, Path(circuits_root)))


# --------------------------------------------------------------------------- fake categories
def _line_index(golden: str, name: str) -> int:
    for i, line in enumerate(golden.splitlines()):
        if line.split()[0] == name:
            return i
    raise KeyError(name)


def scaled(circuit, name: str, factor: float | str) -> str:
    lines = circuit.golden.splitlines()
    i = _line_index(circuit.golden, name)
    tok = lines[i].split()
    tok[3] = factor if isinstance(factor, str) else f"{_value(tok[3]) * factor:g}"
    lines[i] = " ".join(tok)
    return "\n".join(lines) + "\n"


def deleted(circuit, name: str) -> str:
    lines = circuit.golden.splitlines()
    del lines[_line_index(circuit.golden, name)]
    return "\n".join(lines) + "\n"


def block_of(name: str) -> str:
    if name.startswith("RB"):
        return "bias"
    return "stage1" if int(name[1:]) <= 5 else "stage2"


def make_candidate(circuit, name: str, factor, operator="scale", div=None, text=None) -> Candidate:
    text = text if text is not None else scaled(circuit, name, factor)
    return Candidate(operator=operator, sites=[f"toy/{name}"], faulted_text=text,
                     description=f"{name} changed ({factor})", blocks=[block_of(name)],
                     nets=[], args={"factor": str(factor)}, bias_net=name.startswith("RB"),
                     diversity_key=div or (f"{operator}:{'up' if isinstance(factor, float) and factor > 1 else 'down'}"))


RES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "RB1", "RB2"]


class FakeSequential(FaultCategory):
    name = "fakeseq"
    token = "fseq"
    strategy = "sequential"

    def candidates(self, circuit, rng: random.Random):
        pool = []
        for r in RES:
            for f in (1.01, 1.1, 1.5, 2.0, 4.0, 10.0, 0.5, 0.25):
                pool.append(make_candidate(circuit, r, f))
        for r in ("R3", "R7"):
            pool.append(make_candidate(circuit, r, "del", operator="delete", div="delete",
                                       text=deleted(circuit, r)))
        rng.shuffle(pool)
        specials = [
            make_candidate(circuit, "R2", "666", div="special"),                       # timeout
            make_candidate(circuit, "R4", "BADSIM", div="special"),                    # no sim
            make_candidate(circuit, "R6", 2.0, div="special",                          # give-away
                           text=scaled(circuit, "R6", 2.0).replace("R6 ", "R6_dup ")),
            make_candidate(circuit, "R8", 4.0),                                        # repeat text
        ]
        # specials early in the stream so every outcome appears in the attempts log
        yield from pool[:3]
        yield from specials
        yield from pool[3:]


class FakeExhaustive(FaultCategory):
    name = "fakeexh"
    token = "fexh"
    strategy = "exhaustive"

    def candidates(self, circuit, rng: random.Random):
        for r in RES:
            for f in (0.2, 0.4, 3.0, 6.0):
                yield make_candidate(circuit, r, f, operator="resize",
                                     div=f"resize:{'up' if f > 1 else 'down'}")


class FakeList(FaultCategory):
    """Yields exactly ``FakeList.items`` (set by a test): (resistor, factor[, operator, div])."""
    name = "fakelist"
    token = "flist"
    strategy = "sequential"
    items: list = []

    def candidates(self, circuit, rng: random.Random):
        for it in self.items:
            r, f = it[0], it[1]
            op = it[2] if len(it) > 2 else "scale"
            div = it[3] if len(it) > 3 else None
            yield make_candidate(circuit, r, f, operator=op, div=div)


# --------------------------------------------------------------------------- fixtures
@pytest.fixture
def toy_root(tmp_path) -> Path:
    root = tmp_path / "circuits"
    d = root / "toy"
    d.mkdir(parents=True)
    (d / "circuit.yaml").write_text(TOY_YAML)
    (d / "golden.spi").write_text(TOY_GOLDEN)
    (d / "spec.yaml").write_text(TOY_SPEC)
    (d / "spec_reference.md").write_text("Toy ladder: keep every check value <= 0.2.\n")
    (d / "testbench.spi").write_text("* toy testbench\n.include __CIRCUIT__\n.end\n")
    return root


@pytest.fixture
def toy_circuit(toy_root) -> Circuit:
    c = Circuit("toy", toy_root)
    assert c.golden == normalize(TOY_GOLDEN)
    return c


@pytest.fixture
def toy_config_path(tmp_path) -> Path:
    p = tmp_path / "dataset.yaml"
    p.write_text(TOY_CONFIG)
    return p


@pytest.fixture
def toy_cfg(toy_config_path):
    from cdb.pipeline.config import load_config
    return load_config(toy_config_path)


@pytest.fixture
def fake_categories(monkeypatch):
    import cdb.faults
    for k, v in FAKE_CATEGORIES.items():
        monkeypatch.setitem(cdb.faults.CATEGORIES, k, v)
    FakeEvaluator.calls = []
    FakeList.items = []
    yield
