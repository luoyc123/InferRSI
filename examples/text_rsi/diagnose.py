"""Plan the next measurement from repeated, greedy, single-request text screens."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

PROBES = {
    "ttft": "Separate queue, tokenization, prefill and first sampling on one request trace.",
    "decode": "Trace a decode step and separate device work, communication and host gaps.",
}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def projection(total, stage, goal):
    """Assume removing a fraction of the phase saves that time on the critical path."""

    def remaining(fraction):
        return median(t - fraction * s for t, s in zip(total, stage, strict=True))

    floor = remaining(1)
    required = None
    if floor <= goal:
        lo, hi = 0.0, 1.0
        for _ in range(48):
            mid = (lo + hi) / 2
            if remaining(mid) <= goal:
                hi = mid
            else:
                lo = mid
        required = hi * 100
    return {
        "median_ms": median(stage),
        "optimistic_saving_pct": 100 * (1 - floor / median(total)),
        "required_reduction_pct": required,
    }


def case_plan(rows, metric, target_pct, output_tokens):
    for row in rows:
        ids = row.get("ids")
        if (
            not isinstance(ids, list)
            or len(ids) != output_tokens
            or any(type(token) is not int or token < 0 for token in ids)
        ):
            raise ValueError("invalid output IDs or unexpected generation length")
        if not positive(row.get("ms")):
            raise ValueError("invalid wall time")

    if any(row["ids"] != rows[0]["ids"] for row in rows[1:]):
        return {"action": "stabilize_reference", "reason": "greedy outputs differ"}
    if len(rows) < 2:
        return {"action": "repeat_reference", "reason": "no within-case variability estimate"}
    if metric == "tpot" and output_tokens == 1:
        raise ValueError("TPOT requires at least two generated tokens")

    wall = [row["ms"] for row in rows]
    stages = {}
    phases = {
        "latency": ("ttft", "decode") if output_tokens > 1 else ("ttft",),
        "ttft": ("ttft",),
        "tpot": ("decode",),
    }
    for name in phases[metric]:
        values = [row.get(name + "_ms") for row in rows]
        if any(not positive(v) or v > t for v, t in zip(values, wall, strict=True)):
            return {"action": "check_timing", "reason": f"missing or inconsistent {name} span"}
        stages[name] = values

    if metric == "tpot":
        stages["decode"] = [v / (output_tokens - 1) for v in stages["decode"]]
    samples = wall if metric == "latency" else next(iter(stages.values()))
    baseline = median(samples)
    goal = baseline * (1 - target_pct / 100)
    estimates = {key: projection(samples, values, goal) for key, values in stages.items()}
    possible = [key for key, val in estimates.items() if val["required_reduction_pct"] is not None]
    possible.sort(key=lambda key: estimates[key]["required_reduction_pct"])
    return {
        "baseline_ms": baseline,
        "goal_ms": goal,
        "observed_range_pct": 100 * (max(samples) - min(samples)) / baseline,
        "isolated_phase_estimates": estimates,
        "action": "profile" if possible else "trace_remaining_path",
        "next_checks": [PROBES[key] for key in possible]
        or ["Trace the full request and check overlapping phases and unaccounted time."],
    }


def diagnose(record, metric, target_pct, output_tokens):
    if record.get("stage") != "screen" or record.get("name") != "baseline" or record.get("options"):
        raise ValueError("only the native screening baseline is allowed")
    if metric not in ("latency", "ttft", "tpot") or not positive(target_pct) or target_pct >= 100:
        raise ValueError("expected a latency metric and a reduction strictly between 0 and 100")
    repeat, cases = record.get("repeat"), record.get("cases")
    if type(output_tokens) is not int or output_tokens < 1:
        raise ValueError("expected a positive output length")
    if type(repeat) is not int or repeat < 1 or not isinstance(cases, dict) or not cases:
        raise ValueError("empty screen or invalid repetition count")
    plans = {}
    for name, rows in cases.items():
        if (
            not isinstance(rows, list)
            or len(rows) != repeat
            or any(not isinstance(r, dict) for r in rows)
        ):
            raise ValueError("incomplete screen")
        plans[name] = case_plan(rows, metric, target_pct, output_tokens)
    return {
        "metric": metric,
        "target_reduction_pct": target_pct,
        "output_tokens": output_tokens,
        "repetitions": repeat,
        "scope": "diagnostic only, independent optimistic projections without calibration",
        "cases": plans,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("--metric", choices=("latency", "ttft", "tpot"), required=True)
    parser.add_argument("--target-pct", type=float, required=True)
    parser.add_argument("--output-tokens", type=int, required=True)
    args = parser.parse_args()
    try:
        record = json.loads(args.screen.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("expected a screening record")
        report = diagnose(record, args.metric, args.target_pct, args.output_tokens)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
