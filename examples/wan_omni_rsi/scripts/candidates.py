"""Request-local treatments for serialized dual-rank Wan T2V inference."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch


def memo(stack, module, stats, label):
    entries = {}
    forward = module.forward

    def cached(x):
        slot = id(x)
        if slot not in entries:
            entries[slot] = (x, forward(x))
        else:
            stats[label] = stats.get(label, 0) + 1
        return entries[slot][1]

    stack.enter_context(patch.object(module, "forward", cached))


def split_prompt(stack, pipe, stats):
    from vllm_omni.diffusion.distributed.cfg_parallel import (
        get_classifier_free_guidance_rank,
    )

    rank = get_classifier_free_guidance_rank()
    encode = pipe.encode_prompt

    def branch(*, prompt, negative_prompt, do_classifier_free_guidance, **kwargs):
        if not do_classifier_free_guidance or kwargs.get("num_videos_per_prompt", 1) != 1:
            raise ValueError("Dual-rank CFG with one output required")
        # Wan dispatches just the local branch on each rank. The other slot
        # must remain non-null to enter the native CFG collective.
        text = prompt if rank == 0 else negative_prompt
        emb, _ = encode(prompt=text, do_classifier_free_guidance=False, **kwargs)
        stats["text_branch"] = rank
        return emb, emb

    stack.enter_context(patch.object(pipe, "encode_prompt", branch))


def tables(stack, dit, stats, native=False):
    import torch_npu
    from mindiesd import rotary_position_embedding

    cache = {}

    def rotate(x, cos, sin):
        if x.ndim != 4 or cos.shape[-1] * 2 != x.shape[-1]:
            raise ValueError("Unsupported rotary layout")
        key = id(cos), id(sin)
        if key not in cache:

            def expand(t):
                return t.reshape(1, -1, 1, t.shape[-1]).repeat_interleave(2, dim=-1)

            cache[key] = (cos, sin, expand(cos), expand(sin))
        else:
            stats["rotary_hits"] = stats.get("rotary_hits", 0) + 1
        _, _, c, s = cache[key]
        if native:
            return torch_npu.npu_rotary_mul(x, c, s, "interleave")
        return rotary_position_embedding(
            x, c, s, rotated_mode="rotated_interleaved", head_first=False, fused=True
        )

    for block in dit.blocks:
        layer = block.attn1.rotary_embedding
        if not (layer.interleaved and layer.half_head_dim and layer.has_mindie):
            raise ValueError("Expected MindIE Wan interleaved RoPE")
        stack.enter_context(patch.object(layer, "forward", rotate))


@contextmanager
def apply(pipe, mode, stats):
    import torch

    dit = pipe.transformer
    if (
        torch.is_grad_enabled()
        or dit.training
        or pipe.transformer_2 is not None
        or pipe.expand_timesteps
    ):
        raise ValueError("Expected single Wan T2V transformer in inference")
    flags = set(mode.split("_"))
    if not flags <= {"kv", "branch", "tables", "native", "retain"}:
        raise ValueError(mode)
    with ExitStack() as stack:
        if "kv" in flags:
            memo(stack, dit.condition_embedder.text_embedder, stats, "text_hits")
            for block in dit.blocks:
                attn = block.attn2
                for layer in (attn.to_k, attn.to_v, attn.norm_k):
                    memo(stack, layer, stats, "kv_hits")
        if "branch" in flags:
            split_prompt(stack, pipe, stats)
        if flags & {"tables", "native"}:
            tables(stack, dit, stats, "native" in flags)
        if "retain" in flags:
            from vllm_omni.platforms import current_omni_platform

            def retain():
                stats["kept_allocator"] = stats.get("kept_allocator", 0) + 1

            stack.enter_context(patch.object(current_omni_platform, "empty_cache", retain))
        yield
