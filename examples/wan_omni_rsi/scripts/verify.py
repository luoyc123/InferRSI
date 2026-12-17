import hashlib
import json
import math
from pathlib import Path

import numpy as np

root = Path("results")


def verify():
    summary = []
    for p in sorted(root.glob("*-*.json")):
        case, mode = p.stem.split("-", 1)
        if mode == "base":
            continue
        base = root / (case + "-base.json")
        x, y = [json.loads(k.read_text()) for k in (base, p)]
        if x["seed"] != y["seed"] or x["name"] != base.stem or y["name"] != p.stem:
            raise ValueError("case identity or seed mismatch")
        if not all(math.isfinite(m["latency_ms"]) and m["latency_ms"] > 0 for m in (x, y)):
            raise ValueError("invalid latency")
        a, b = [
            np.load(k.with_suffix(".npy"), allow_pickle=False, mmap_mode="r") for k in (base, p)
        ]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("output shape/dtype drift")

        def rgb(z):
            return np.rint(np.clip(z, 0, 1) * 255).astype("uint8")

        def sha(z):
            return hashlib.sha256(z.tobytes()).hexdigest()

        for r, z in ((x, a), (y, b)):
            if sha(z) != r["fp"] or sha(rgb(z)) != r["rgb"]:
                raise ValueError("digest mismatch")
        fp = int(np.count_nonzero(a.ravel().view("u1") != b.ravel().view("u1")))
        u = int(np.count_nonzero(rgb(a) != rgb(b)))
        summary.append(
            dict(
                name=p.stem,
                base=x["latency_ms"],
                ms=y["latency_ms"],
                gain=100 * (1 - y["latency_ms"] / x["latency_ms"]),
                fp_bytes=fp,
                rgb_bytes=u,
                exact=not (fp or u),
            )
        )
    Path("evaluation.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    for r in verify():
        print(
            r["name"],
            round(r["ms"], 2),
            round(r["gain"], 3),
            r["fp_bytes"],
            r["rgb_bytes"],
        )
