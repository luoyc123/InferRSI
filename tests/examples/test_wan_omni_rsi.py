"""CPU-only checks for the standalone Wan replay skill."""

import hashlib
import importlib.util
import json
from contextlib import ExitStack
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "examples/wan_omni_rsi/scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"wan_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


campaign, candidates, run, watch = map(load_script, ("campaign", "candidates", "run", "watch"))


def test_choose_only_exact_positive_dev_rows():
    def row(name, ms, exact=True):
        return dict(name=name, ms=ms, exact=exact, gain=10 - ms)

    best = row("dev-kv", 8)
    assert (
        campaign.choose(
            [row("dev-branch", 2, False), row("hold-fast", 1), best, row("dev-other", 9)]
        )
        == best
    )
    assert campaign.choose([row("dev-slow", 11), row("dev-tie", 10)]) is None


def test_health_checks_both_chips():
    table = """| 1 AscendXYZ | OK | 11 46 0 / 0 |
| 0 0 | 0000:11:00.0 | 0 |
| 1 AscendXYZ | OK | - 52 0 / 0 |
| 1 1 | 0000:22:00.0 | 0 |"""
    assert watch.parse(table, 1, [0, 1]) == [46, 52]
    for bad in (
        table.replace("OK", "Alarm"),
        table.replace("1 1 |", "1 3 |"),
        table.splitlines()[0],
    ):
        with pytest.raises(RuntimeError):
            watch.parse(bad, 1, [0, 1])


def test_cache_uses_identity_and_restores_on_error():
    class Layer:
        def forward(self, x):
            return object()

    layer = Layer()
    original = layer.forward
    stats = {}
    with pytest.raises(RuntimeError, match="stop"), ExitStack() as stack:
        candidates.memo(stack, layer, stats, "hits")
        x, y = [], []
        first = layer.forward(x)
        assert first is layer.forward(x)
        assert first is not layer.forward(y)
        raise RuntimeError("stop")
    assert stats == {"hits": 1}
    assert layer.forward == original


def test_both_rank_logs_required(tmp_path):
    for rank in range(2):
        for kind in ("rank", "stage"):
            row = dict(name="dev-base", rank=rank, cfg=2, device=rank)
            (tmp_path / f"{kind}{rank}.jsonl").write_text(json.dumps(row) + "\n")
    campaign.validate_rows(tmp_path, "dev", "base")
    (tmp_path / "stage1.jsonl").write_text("")
    with pytest.raises(ValueError, match="missing rank"):
        campaign.validate_rows(tmp_path, "dev", "base")


def test_duplicate_submission_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("results").mkdir()
    Path("results/ready").touch()
    run.submit("kv", "dev")
    with pytest.raises(RuntimeError, match="duplicate"):
        run.submit("kv", "dev")


def test_float_mismatch_preserved_even_if_rgb_equal(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    verify = load_script("verify").verify

    monkeypatch.chdir(tmp_path)
    Path("results").mkdir()
    for mode, value in [("base", 0.5), ("kv", 0.501), ("branch", 0.5)]:
        array = np.array([value], dtype=np.float32)
        dest = Path("results/dev-" + mode)
        np.save(dest, array)
        metadata = dict(
            name=dest.name,
            seed=1,
            fp=hashlib.sha256(array.tobytes()).hexdigest(),
            rgb=hashlib.sha256(bytes([128])).hexdigest(),
            latency_ms=1.0,
        )
        dest.with_suffix(".json").write_text(json.dumps(metadata))
    same, different = verify()
    assert same["exact"] and not different["exact"]
    assert different["rgb_bytes"] == 0 and different["fp_bytes"] > 0
    assert Path("results/dev-kv.npy").exists()
    path = Path("results/dev-kv.json")
    path.write_text(json.dumps(dict(metadata, name=path.stem, seed=2)))
    with pytest.raises(ValueError, match="seed"):
        verify()
