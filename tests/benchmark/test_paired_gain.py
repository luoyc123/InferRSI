"""Ranking is descriptive and requires an independent positive verdict."""

import pytest

from inferrsi.benchmark.paired_gain import paired_gain


def test_paired_gain_rejects_missing_or_unrepresentative_wins():
    result = dict(
        verdict="PASS",
        direction="minimize",
        baseline={"values": [10, 11, 100]},
        candidate={"values": [5, 12, 101]},
    )
    assert paired_gain(result) is None
    result["candidate"]["values"] = [5, 10, 101]
    assert paired_gain(result) == pytest.approx(1 / 11)
    assert paired_gain(dict(result, verdict="INCONCLUSIVE")) is None
    assert paired_gain(dict(result, direction="maximize")) is None
    result["candidate"]["values"].pop()
    assert paired_gain(result) is None


def test_maximize_and_invalid_inputs():
    result = dict(
        verdict="PASS",
        direction="maximize",
        baseline={"values": [1, 2]},
        candidate={"values": [2, 4]},
    )
    assert paired_gain(result) == 1
    with pytest.raises(ValueError):
        paired_gain(dict(result, direction="unknown"))
    with pytest.raises(ValueError):
        paired_gain(dict(result, candidate={"values": [0, 1]}))
