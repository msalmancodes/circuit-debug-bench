"""Check metrics against spec.yaml.

spec.yaml  metrics:  name: {min, max, margin, kind}  or  name: {absent: true}
           derived:  name: "expression"   (optional; computed from METRIC values first)
  violation  = distance outside the limit, in the metric's own units (0 when inside)
  ratio      = violation / margin   (inf when the metric is missing, or present when absent: true)
  clear fail = ratio >= 1
"""
from __future__ import annotations

import math
from pathlib import Path

import yaml


def _num(v):
    """PyYAML (YAML 1.1) reads 2.0e6 without a sign as a string; accept it as a number."""
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def load_spec(path) -> dict:
    with open(Path(path)) as f:
        spec = yaml.safe_load(f)
    for m in spec.get("metrics", {}).values():
        for k in ("min", "max", "margin"):
            if k in m:
                m[k] = _num(m[k])
    return spec


_SAFE = {"abs": abs, "min": min, "max": max, "sqrt": math.sqrt, "log10": math.log10}


def apply_derived(metrics: dict, spec: dict) -> dict:
    """spec.yaml may define  derived: {name: "python expression over metric names"}.
    Each is evaluated in order (later ones may use earlier ones). If any input is
    missing or the result is not finite, the derived metric is left out, so the
    check below reports it as "not measured" (a clear failure)."""
    values = dict(metrics)
    for name, expr in (spec.get("derived") or {}).items():
        try:
            v = float(eval(str(expr), {"__builtins__": {}}, {**_SAFE, **values}))
            if math.isfinite(v):
                values[name] = v
        except Exception:
            pass
    return values


def check(metrics: dict, spec: dict) -> dict:
    metrics = apply_derived(metrics, spec)
    rows = {}
    for name, m in spec["metrics"].items():
        x = metrics.get(name)
        present = isinstance(x, (int, float)) and math.isfinite(x)
        if m.get("absent"):
            rows[name] = {"value": x if present else None, "violation": None,
                          "ratio": math.inf if present else 0.0, "pass": not present,
                          "clear_fail": present, "kind": m.get("kind")}
            continue
        if not present:
            rows[name] = {"value": None, "violation": None, "ratio": math.inf, "pass": False,
                          "clear_fail": True, "kind": m.get("kind"), "note": "not measured"}
            continue
        v = 0.0
        if "min" in m and x < m["min"]:
            v = max(v, m["min"] - x)
        if "max" in m and x > m["max"]:
            v = max(v, x - m["max"])
        ratio = v / m["margin"] if m.get("margin") else (math.inf if v > 0 else 0.0)
        rows[name] = {"value": x, "violation": v, "ratio": ratio, "pass": v == 0.0,
                      "clear_fail": ratio >= 1.0, "kind": m.get("kind")}
    failing = [k for k, r in rows.items() if not r["pass"]]
    clear = [k for k, r in rows.items() if r["clear_fail"]]
    measured = [k for k, m in spec["metrics"].items() if not m.get("absent")]
    return {"metrics": rows, "all_pass": not failing, "failing": failing, "clear_failing": clear,
            "worst_ratio": max([r["ratio"] for r in rows.values()] + [0.0]),
            "measured_fraction": (sum(rows[k]["value"] is not None for k in measured) / len(measured))
            if measured else 1.0}
