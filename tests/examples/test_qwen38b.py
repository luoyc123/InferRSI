"""CPU-only regression checks for the offline Ascend replay."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "examples" / "qwen38b"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify = load("verify")


def replay(name="baseline", stage="screen", ms=100):
    start = 1 if name == "baseline" else 4
    return dict(
        name=name,
        stage=stage,
        identity={"fixture": 1},
        options={},
        repeat=3,
        started=start,
        ended=start + 1,
        cases={
            key: [dict(ms=v, ids=[1] * verify.OUTPUT) for v in [ms + 15, ms, ms - 1]]
            for key in verify.CASES[stage]
        },
    )


def test_median_and_per_case_gate():
    base = replay(stage="final")
    candidate = replay("trial", "final", 90)
    candidate["cases"]["en"][1]["ms"] = 91
    report = verify.compare(base, candidate, 3, 5, 10)
    assert report["code"]["eligible"]
    assert report["code"]["candidate_ms"] == 90
    assert not report["en"]["eligible"]
    assert not verify.compare(replay(), replay("trial"), 3, 5, 0)["zh"]["eligible"]


@pytest.mark.parametrize("name", ["reference", "candidate"])
def test_all_runs_must_match_first_reference(name):
    cases = {"reference": replay(), "candidate": replay("trial", ms=50)}
    cases[name]["cases"]["zh"][2]["ids"][-1] = 7
    result = verify.compare(*cases.values(), 3, 5, 0)["zh"]
    assert not result["eligible"]
    assert result["differences"][name][2] == [verify.OUTPUT - 1]


@pytest.mark.parametrize("fault", ["age", "stage", "count", "identity", "short", "nan", "order"])
def test_invalid_evidence(fault):
    trial = replay("trial", ms=80)
    rows = trial["cases"]["zh"]
    if fault == "age":
        trial["ended"] = 12
    elif fault == "stage":
        trial = replay("trial", "final")
    elif fault == "count":
        rows.pop()
    elif fault == "identity":
        trial["identity"] = {}
    elif fault == "short":
        rows[1]["ids"].pop()
    elif fault == "nan":
        rows[0]["ms"] = float("nan")
    elif fault == "order":
        trial["started"] = 1
    with pytest.raises(ValueError):
        verify.compare(replay(), trial, 3, 5, 0)


def test_fixed_prompts_and_timing(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "verify", verify)
    runner = load("run")

    class Tokenizer:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return list(text.encode())

    inputs = dict(runner.prompts(Tokenizer()))
    assert set(inputs) == {"warm", "zh", "en", "code"}
    assert len({tuple(seq) for seq in inputs.values()}) == len(inputs)
    assert all(len(seq) == verify.INPUT for seq in inputs.values())

    def generate(prompts, params, use_tqdm):
        assert prompts == [{"prompt_token_ids": inputs["code"]}]
        assert not use_tqdm
        stats = SimpleNamespace(first_token_latency=0.1, last_token_ts=12, first_token_ts=10)
        return [
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[5] * verify.OUTPUT)], metrics=stats)
        ]

    row = runner.measure(SimpleNamespace(generate=generate), None, inputs["code"])
    assert row["ttft_ms"] == 100
    assert row["decode_ms"] == 2000
    assert row["ids"] == [5] * verify.OUTPUT


def test_selection_and_holdout(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "verify", verify)
    selector = load("select_profile")
    base = replay()
    wrong = replay("wrong", ms=60)
    wrong["cases"]["zh"][1]["ids"][1] = 3
    slow = replay("slow", ms=130)
    assert selector.rank(base, [slow, wrong], 3, 5)["selected"] is None
    good = replay("good", ms=90)
    good["effective"] = {}
    assert selector.rank(base, [slow, good, wrong], 3, 5)["selected"] == "good"
    final = replay(stage="final")
    final.update(started=6, ended=7)
    candidate = replay("good", stage="final", ms=90)
    candidate.update(started=8, ended=10, effective={})
    assert selector.independent(good, final, candidate, 3, 5, 10)["en"]["eligible"]
    candidate["options"]["extra"] = True
    with pytest.raises(ValueError, match="selected profile changed"):
        selector.independent(good, final, candidate, 3, 5, 10)


def test_profiles_leave_workload_unchanged():
    profile = load("profiles").profile
    for name in ("nz", "paged", "decode", "static", "decode-static"):
        assert set(profile(name)) <= {"additional_config", "compilation_config"}
    assert profile("decode-static") == {**profile("decode"), **profile("static")}
    assert "additional_config" not in profile("decode")
    with pytest.raises(ValueError):
        profile("arbitrary")
