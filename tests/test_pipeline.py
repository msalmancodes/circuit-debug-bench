import math

from pipeline.netlist import Netlist, strip_comments
from pipeline.simulate import parse_metrics
from pipeline.verify import check

from conftest import REPO


def test_parse_metrics_only_metric_lines():
    out = "Doing analysis at TEMP = 27\nMETRIC dc_gain_db 7.63e+01\nfoo = 3\nMETRIC ugb_hz 2.4e8\n"
    assert parse_metrics(out) == {"dc_gain_db": 76.3, "ugb_hz": 2.4e8}


def test_check_margins_and_absent():
    spec = {"metrics": {"g": {"min": 60, "margin": 0.5}, "p": {"max": 2e-3, "margin": 2e-5},
                        "guard": {"absent": True}}}
    assert check({"g": 76, "p": 1e-3}, spec)["all_pass"]
    r = check({"g": 59.8, "p": 1e-3}, spec)
    assert r["failing"] == ["g"] and not r["clear_failing"]          # 0.4x margin: marginal
    r = check({"g": 50, "p": 1e-3, "guard": 1e9}, spec)
    assert set(r["clear_failing"]) == {"g", "guard"} and r["worst_ratio"] == math.inf
    assert check({"p": 1e-3}, spec)["metrics"]["g"]["note"] == "not measured"


def test_strip_comments_roundtrip():
    for c in ("miller_200", "cmirror_prog", "osc_2m"):
        t = strip_comments((REPO / "circuits" / c / "circuit.spi").read_text())
        assert "*" not in t and Netlist(t).render() == t


def test_derived_metrics():
    spec = {"derived": {"err": "max(abs(a - 1), abs(b - 1))", "worst": "err * 100"},
            "metrics": {"worst": {"max": 8, "margin": 0.4}}}
    assert check({"a": 1.02, "b": 0.97}, spec)["all_pass"]
    assert check({"a": 1.2, "b": 1.0}, spec)["clear_failing"] == ["worst"]
    assert check({"a": 1.0}, spec)["metrics"]["worst"]["note"] == "not measured"
