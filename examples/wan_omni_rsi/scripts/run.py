import hashlib
import json
import os
import sys
import time
from pathlib import Path

root = Path("results")


def submit(mode, case):
    if not (root / "ready").exists():
        raise RuntimeError("worker is not ready")
    if case not in {"dev", "hold", "fresh"} or not mode.replace("_", "").isalnum():
        raise ValueError(mode)
    name = case + "-" + mode
    if (root / (name + ".started")).exists() or (root / "job").exists() or (root / "busy").exists():
        raise RuntimeError("duplicate or busy")
    (root / "input").write_text(json.dumps([mode, case]))
    (root / "input").rename(root / "job")


def extract(x):
    import numpy as np

    for _ in range(10):
        if hasattr(x, "images"):
            x = x.images
        elif isinstance(x, dict):
            x = x["video"] if "video" in x else x["frames"]
        elif isinstance(x, (list, tuple)) and len(x) == 1:
            x = x[0]
        elif hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        else:
            break
    x = np.asarray(x)
    if x.ndim == 5 and x.shape[0] == 1:
        x = x[0]
    if x.ndim == 4 and x.shape[0] == 3:
        x = x.transpose(1, 2, 3, 0)
    return x


def worker():
    from watch import ready

    cases = json.loads(Path("cases.json").read_text())
    import numpy as np
    import vllm_omni
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams as Params

    if not Path(vllm_omni.__file__).resolve().is_relative_to(Path("engine").resolve()):
        raise RuntimeError("unexpected engine")
    omni = Omni(
        model=os.environ["WAN_MODEL"],
        cfg_parallel_size=2,
        enforce_eager=True,
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        init_timeout=600,
        stage_init_timeout=600,
    )
    (root / "ready").touch()
    print("RSI_READY")
    try:
        while not (root / "stop").exists():
            if not (root / "job").exists():
                time.sleep(0.15)
                continue
            (root / "job").rename(root / "busy")
            mode, case = json.loads((root / "busy").read_text())
            h, w, f, s, seed, prompt = cases[case]
            name = case + "-" + mode
            ready()
            param = Params(
                height=h,
                width=w,
                num_frames=f,
                num_inference_steps=s,
                seed=seed,
                guidance_scale=5.0,
                output_type="np",
                extra_args={},
            )
            req = dict(
                prompt=prompt,
                negative_prompt="blurry, distorted, static, watermark",
                modalities=["video"],
            )
            dst = root / name
            dst.with_suffix(".started").touch(exist_ok=False)
            (root / "active").write_text(name)
            print("RSI_BEGIN", name, flush=True)
            start = time.perf_counter()
            result = omni.generate(req, param)
            a = extract(result)
            elapsed = 1000 * (time.perf_counter() - start)
            np.save(str(dst) + ".npy", a, allow_pickle=False)
            print("RSI_SHAPE", a.shape, a.dtype, a.min(), a.max(), flush=True)
            if (
                a.shape != (f, h, w, 3)
                or a.dtype.kind != "f"
                or not np.isfinite(a).all()
                or np.ptp(a) == 0
            ):
                raise ValueError("invalid output")
            rgb = np.rint(np.clip(a, 0, 1) * 255).astype("uint8")

            def sha(x):
                return hashlib.sha256(x.tobytes()).hexdigest()

            r = dict(
                name=name,
                latency_ms=elapsed,
                seed=seed,
                shape=list(a.shape),
                dtype=str(a.dtype),
                fp=sha(a),
                rgb=sha(rgb),
            )
            (root / "active").unlink()
            dst.with_suffix(".json").write_text(json.dumps(r))
            print("RSI_END", name, round(elapsed, 2), flush=True)
            (root / "busy").unlink()
    finally:
        (root / "ready").unlink(missing_ok=True)
        if hasattr(omni, "close"):
            omni.close()
        elif hasattr(omni, "shutdown"):
            omni.shutdown()


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker()
    elif sys.argv[1] == "baseline":
        submit("base", sys.argv[2])
    elif sys.argv[1] == "candidate":
        submit(sys.argv[2], sys.argv[3])
