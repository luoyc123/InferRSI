"""Reject stale or mismatched replays. Keep raw outputs and per-run differences."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import time
from pathlib import Path
from statistics import median

INPUT, OUTPUT = 512, 128
CASES = {"screen": ("zh",), "final": ("code", "en")}


def fingerprint(model, common, inputs):
    def digest(data):
        return hashlib.sha256(data).hexdigest()

    return dict(
        model={
            f: digest((model / f).read_bytes())
            for f in ("config.json", "model.safetensors.index.json", "tokenizer.json")
        },
        packages={
            p: importlib.metadata.version(p)
            for p in ("vllm", "vllm-ascend", "torch", "torch-npu", "transformers")
        },
        runner=digest(Path(__file__).with_name("run.py").read_bytes()),
        inputs=digest(json.dumps(inputs, sort_keys=True).encode()),
        engine=common,
    )


def validate(record, repeat):
    stage = record["stage"]
    if set(record["cases"]) != set(CASES[stage]) or record["repeat"] != repeat or repeat < 1:
        raise ValueError("incomplete replay")
    if not 0 < record["started"] <= record["ended"] <= time.time() + 1:
        raise ValueError("invalid time")
    for rows in record["cases"].values():
        if len(rows) != repeat:
            raise ValueError("missing repetitions")
        for row in rows:
            if not math.isfinite(row["ms"]) or row["ms"] <= 0:
                raise ValueError("invalid latency")
            if len(row["ids"]) != OUTPUT or any(type(i) is not int or i < 0 for i in row["ids"]):
                raise ValueError("invalid generation")


def compare(base, trial, repeat, max_age, target):
    for record in (base, trial):
        validate(record, repeat)
    if base["name"] != "baseline" or base["options"] or trial["name"] == "baseline":
        raise ValueError("role mismatch")
    if base["identity"] != trial["identity"] or base["stage"] != trial["stage"]:
        raise ValueError("different workloads")
    if (
        not base["ended"] <= trial["started"]
        or not 0 <= trial["ended"] - base["started"] <= max_age
    ):
        raise ValueError("reference out of window")
    if not math.isfinite(target) or target < 0:
        raise ValueError("invalid target")
    report = {}
    for case, rows in base["cases"].items():
        ref = rows[0]["ids"]
        other = trial["cases"][case]
        mismatches = {
            name: [
                [i for i, (a, b) in enumerate(zip(ref, r["ids"], strict=True)) if a != b]
                for r in records
            ]
            for name, records in (("reference", rows), ("candidate", other))
        }
        before = median(r["ms"] for r in rows)
        after = median(r["ms"] for r in other)
        gain = 100 * (before - after) / before
        exact = not any(any(v) for v in mismatches.values())
        report[case] = dict(
            reference_ms=before,
            candidate_ms=after,
            gain_pct=gain,
            differences=mismatches,
            eligible=exact and gain > 0 and gain >= target,
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--max-age", type=int, required=True)
    parser.add_argument(
        "--target", type=float, required=True, help="Minimum gain percentage for this stage"
    )
    args = parser.parse_args()
    result = compare(
        json.loads(args.baseline.read_text()),
        json.loads(args.candidate.read_text()),
        args.repeat,
        args.max_age,
        args.target,
    )
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if all(x["eligible"] for x in result.values()) else 1)


if __name__ == "__main__":
    main()
