import functools
import json
import os
from pathlib import Path

root = Path(os.environ["WAN_RUN"]) / "results"


def install(cls):
    original = cls.forward

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        active = root / "active"
        if not active.exists():
            return original(self, *args, **kwargs)
        name = active.read_text()
        mode = name.split("-", 1)[1]
        import torch
        from vllm_omni.diffusion.distributed.cfg_parallel import (
            _get_cfg_world_size_or_one,
        )

        n = _get_cfg_world_size_or_one()
        if n != 2:
            raise RuntimeError(f"CFG world {n}")
        stats = dict(
            name=name,
            cfg=n,
            device=torch.npu.current_device(),
            rank=torch.distributed.get_rank(),
        )
        if mode == "base":
            out = original(self, *args, **kwargs)
        else:
            from candidates import apply

            with apply(self, mode, stats):
                out = original(self, *args, **kwargs)
        with (root / f"rank{stats['rank']}.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        return out

    cls.forward = wrapper


def record(text, prep, dit, vae, wall, steps):
    import torch

    active = root / "active"
    if not active.exists():
        return
    rank = torch.distributed.get_rank()
    r = dict(
        name=active.read_text(),
        rank=rank,
        text=text,
        prep=prep,
        denoise=dit,
        vae=vae,
        wall=wall,
        steps=steps,
    )
    with (root / f"stage{rank}.jsonl").open("a") as f:
        print(json.dumps(r), file=f)
