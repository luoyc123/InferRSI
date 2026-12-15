"""Single-request Wan adapter tests. Numeric checks use optional CPU torch."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

PROBES = Path(__file__).resolve().parents[2] / "examples" / "wan_diffusers" / "probes.py"
spec = spec_from_file_location("wan_probes", PROBES)
probes_module = module_from_spec(spec)
spec.loader.exec_module(probes_module)
WanProbes, rotate = probes_module.WanProbes, probes_module.rotate


def test_request_local_projection_cache():
    projection = SimpleNamespace(forward=lambda x: object())
    embedder = SimpleNamespace(text_embedder=projection)
    transformer = SimpleNamespace(condition_embedder=embedder, blocks=[])
    probes = WanProbes(SimpleNamespace(transformer=transformer), "fixed", 16, lambda: None)
    probes.prepared.add(frozenset(["kv"]))
    x, y = object(), object()
    stats = {}
    with probes.request(("kv",), stats):
        first = projection.forward(x)
        assert projection.forward(x) is first
        assert projection.forward(y) is not first
    assert stats == {"text_hits": 1}
    with probes.request(("kv",), stats):
        assert projection.forward(x) is not first


def test_restore_attention_after_request_failure():
    old = type("WanAttnProcessor", (), {})()
    attn = SimpleNamespace(processor=old, fused_projections=False)
    pipe = SimpleNamespace(transformer=SimpleNamespace(blocks=[SimpleNamespace(attn1=attn)]))
    probes = WanProbes(pipe, "fixed", 16, lambda: None)
    probes.prepared.add(frozenset(("negative", "native", "qkv")))
    probes.packed = [object()]
    probes.embedding = object()
    with pytest.raises(RuntimeError):
        with probes.request(("negative", "native", "qkv"), {}) as kw:
            assert kw["negative_prompt_embeds"] is probes.embedding
            assert attn.processor is not old
            assert attn.fused_projections
            raise RuntimeError("interrupt")
    assert attn.processor is old and not attn.fused_projections
    assert not hasattr(attn, "to_qkv")
    with probes.request((), {}) as kw:
        assert kw["negative_prompt"] == "fixed"


def test_fixed_embedding_only_encoded_once():
    torch = pytest.importorskip("torch")
    calls = []
    pipe = SimpleNamespace(
        transformer=SimpleNamespace(training=False, blocks=[]),
        config=SimpleNamespace(expand_timesteps=False),
    )
    pipe.encode_prompt = lambda **kw: (calls.append(kw) or object(), None)
    probes = WanProbes(pipe, "fixed", 16, lambda: None)
    with torch.inference_mode():
        probes.prepare(("negative",), {})
        probes.prepare(("negative",), {})
    assert calls == [
        dict(prompt="fixed", do_classifier_free_guidance=False, max_sequence_length=16)
    ]


def test_rotary_stack_matches_interleaved_reference():
    torch = pytest.importorskip("torch")
    x = torch.arange(48).view(1, 2, 3, 8).to(torch.bfloat16)
    angle = torch.arange(8).float().view(1, 2, 1, 4).repeat_interleave(2, -1)
    cos, sin = angle.cos(), angle.sin()
    ref = torch.empty_like(x)
    ref[..., ::2] = x[..., ::2] * cos[..., ::2] - x[..., 1::2] * sin[..., 1::2]
    ref[..., 1::2] = x[..., ::2] * sin[..., 1::2] + x[..., 1::2] * cos[..., ::2]
    assert torch.equal(rotate(x, cos, sin, native=False), ref)
