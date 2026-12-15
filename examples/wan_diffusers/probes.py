"""Opt-in probes for a serialized, immutable Wan 2.1 Diffusers pipeline.

Test each treatment against its own reference. Recreate the preparation object
after changes to weights, adapters, placements, tokenizer or precision.
"""

from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch


def rotate(x, cos, sin, *, native):
    """Rotate pairs in BSND layout. Only the final cast rounds to model dtype."""
    if native:
        import torch_npu

        return torch_npu.npu_rotary_mul(
            x.float(), cos.float(), sin.float(), rotary_mode="interleave"
        ).to(x.dtype)
    import torch

    even, odd = x[..., ::2], x[..., 1::2]
    c, s = cos[..., ::2], sin[..., 1::2]
    return torch.stack((even * c - odd * s, even * s + odd * c), -1).flatten(-2).to(x.dtype)


class _SelfAttention:
    def __init__(self, mode, stats):
        self.mode = mode
        self.stats = stats

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        rotary_emb=None,
        **kwargs,
    ):
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        if encoder_hidden_states is not None or rotary_emb is None or kwargs:
            raise ValueError("Expected plain rotary self-attention")
        self.stats["rotations"] = self.stats.get("rotations", 0) + 1
        if attn.fused_projections:
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            q = attn.to_q(hidden_states)
            k = attn.to_k(hidden_states)
            v = attn.to_v(hidden_states)
        shape = (attn.heads, -1)
        q = attn.norm_q(q).unflatten(-1, shape)
        k = attn.norm_k(k).unflatten(-1, shape)
        v = v.unflatten(-1, shape)
        q = rotate(q, *rotary_emb, native=self.mode == "native")
        k = rotate(k, *rotary_emb, native=self.mode == "native")
        y = dispatch_attention_fn(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=None,
            parallel_config=None,
        )
        return attn.to_out[1](attn.to_out[0](y.flatten(2, 3).type_as(q)))


def _reuse(stack, module, stats, label):
    """Cache by identity while retaining inputs so Python cannot recycle their IDs."""
    forward = module.forward
    entries = {}

    def cached(x):
        key = id(x)
        if key not in entries:
            entries[key] = (x, forward(x))
        else:
            stats[label] = stats.get(label, 0) + 1
        return entries[key][1]

    stack.enter_context(patch.object(module, "forward", cached))


class WanProbes:
    """Prepare once for one fixed negative prompt, single-video CFG inference."""

    def __init__(self, pipe, negative, length, sync):
        self.pipe = pipe
        self.negative = negative
        self.length = length
        self.sync = sync
        self.embedding = None
        self.packed = None
        self.prepared = set()

    def prepare(self, modes, stats):
        """Record one-off setup separately from steady state."""
        import torch

        if torch.is_grad_enabled() or self.pipe.transformer.training:
            raise ValueError("Inference mode required")
        if getattr(self.pipe, "transformer_2", None) or self.pipe.config.expand_timesteps:
            raise ValueError("Expected a single Wan 2.1 T2V transformer")
        if not set(modes) <= {"kv", "negative", "native", "stack", "qkv"}:
            raise ValueError("Unknown Wan probe")
        if "native" in modes and "stack" in modes:
            raise ValueError("Choose one rotary implementation")
        self.sync()
        start = perf_counter()
        if "negative" in modes and self.embedding is None:
            self.embedding, _ = self.pipe.encode_prompt(
                prompt=self.negative,
                do_classifier_free_guidance=False,
                max_sequence_length=self.length,
            )
        if "qkv" in modes and self.packed is None:
            packed = []
            for block in self.pipe.transformer.blocks:
                attn = block.attn1
                if attn.fused_projections:
                    raise ValueError("Expected unfused reference projections")
                try:
                    attn.fuse_projections()
                    packed.append(attn.to_qkv)
                finally:
                    attn.unfuse_projections()
            self.packed = packed
        self.sync()
        self.prepared.add(frozenset(modes))
        stats["setup_ms"] = (perf_counter() - start) * 1000

    @contextmanager
    def request(self, modes, stats):
        """Return prompt kwargs and always restore attention state on exit."""
        if modes and frozenset(modes) not in self.prepared:
            raise ValueError("Prepare these modes before the request")
        kwargs = {"negative_prompt": self.negative, "max_sequence_length": self.length}
        if "negative" in modes:
            if self.embedding is None:
                raise ValueError("Prepare the fixed prompt first")
            kwargs = {"negative_prompt_embeds": self.embedding, "max_sequence_length": self.length}
            stats["negative_reuse"] = 1
        with ExitStack() as stack:
            if "kv" in modes:
                text = self.pipe.transformer.condition_embedder.text_embedder
                _reuse(stack, text, stats, "text_hits")
            for i, block in enumerate(self.pipe.transformer.blocks):
                if "kv" in modes:
                    cross = block.attn2
                    if not cross.is_cross_attention or cross.fused_projections:
                        raise ValueError("Expected unfused cross-attention")
                    for layer in (cross.to_k, cross.to_v, cross.norm_k):
                        _reuse(stack, layer, stats, "kv_hits")
                attn = block.attn1
                if "qkv" in modes:
                    stack.enter_context(patch.object(attn, "to_qkv", self.packed[i], create=True))
                    stack.enter_context(patch.object(attn, "fused_projections", True))
                    stats["packed_layers"] = i + 1
                if "native" in modes or "stack" in modes:
                    old = attn.processor
                    if (
                        getattr(old, "_attention_backend", None) is not None
                        or getattr(old, "_parallel_config", None) is not None
                        or type(old).__name__ != "WanAttnProcessor"
                    ):
                        raise ValueError("Custom or parallel attention is unsupported")
                    mode = "native" if "native" in modes else "stack"
                    stack.enter_context(
                        patch.object(attn, "processor", _SelfAttention(mode, stats))
                    )
            yield kwargs
