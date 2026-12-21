"""Offline checks for text-generation diagnostic decisions."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "text_rsi" / "diagnose.py"
spec = importlib.util.spec_from_file_location("text_diagnose", SCRIPT)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)


def screen():
    return {
        "name": "baseline",
        "stage": "screen",
        "repeat": 3,
        "cases": {"a": [dict(ids=[4, 5, 6], ms=100, ttft_ms=10, decode_ms=80) for _ in range(3)]},
    }


def plan(record, metric="latency", target=20, length=3):
    return planner.diagnose(record, metric, target, length)["cases"]["a"]


def test_pair_each_span_before_taking_median():
    record = screen()
    for row, total, stage in zip(record["cases"]["a"], [60, 100, 120], [30, 80, 40], strict=True):
        row.update(ms=total, decode_ms=stage)
    # With a 25% decode reduction the remaining durations are 52.5, 80, 110.
    result = plan(record)
    phases = result["isolated_phase_estimates"]
    assert phases["decode"]["required_reduction_pct"] == pytest.approx(25)
    assert phases["ttft"]["required_reduction_pct"] is None
    assert result["next_checks"] == [planner.PROBES["decode"]]
    assert result["observed_range_pct"] == 60


@pytest.mark.parametrize(("metric", "baseline"), [("ttft", 10), ("tpot", 40), ("latency", 100)])
def test_metric_boundary(metric, baseline):
    result = plan(screen(), metric)
    assert result["baseline_ms"] == baseline
    assert result["goal_ms"] == pytest.approx(baseline * 0.8)
    assert result["action"] == "profile"


def test_slow_unobserved_path():
    assert plan(screen(), target=85)["action"] == "trace_remaining_path"


def test_one_token():
    record = screen()
    for row in record["cases"]["a"]:
        row.update(ids=[6], decode_ms=0)
    assert plan(record, metric="ttft", length=1)["baseline_ms"] == 10
    assert plan(record, length=1)["action"] == "trace_remaining_path"
    with pytest.raises(ValueError, match="TPOT"):
        plan(record, "tpot", length=1)


@pytest.mark.parametrize("invalid", [None, 0, -1, float("nan"), 101, True])
def test_missing_or_invalid_timing(invalid):
    record = screen()
    record["cases"]["a"][0]["decode_ms"] = invalid
    assert plan(record)["action"] == "check_timing"
    assert plan(record, "ttft")["action"] == "profile"


def test_separate_cases_and_no_token_dump():
    record = screen()
    record["cases"]["b"] = screen()["cases"]["a"]
    record["cases"]["b"][1]["ids"][0] = 91234
    result = planner.diagnose(record, "latency", 20, 3)
    assert result["cases"]["b"]["action"] == "stabilize_reference"
    assert result["cases"]["a"]["action"] == "profile"
    assert "91234" not in json.dumps(result)


@pytest.mark.parametrize(
    "change",
    [
        {"stage": "final"},
        {"name": "variant"},
        {"options": {"tune": True}},
        {"repeat": 4},
        {"cases": {}},
    ],
)
def test_reject_wrong_inputs(change):
    with pytest.raises(ValueError):
        plan(screen() | change)


def test_repeated_measurement_required():
    record = screen()
    record["repeat"] = 1
    record["cases"]["a"] = record["cases"]["a"][:1]
    assert plan(record)["action"] == "repeat_reference"


@pytest.mark.parametrize("target", [0, 100, -10, float("inf")])
def test_invalid_target(target):
    with pytest.raises(ValueError):
        plan(screen(), target=target)


def test_wrong_generation_length():
    with pytest.raises(ValueError, match="length"):
        plan(screen(), length=4)
