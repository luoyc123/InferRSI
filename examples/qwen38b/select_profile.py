"""Rank valid screens and bind independent replay to the selected configuration."""

import argparse
import json
from pathlib import Path

from verify import compare


def rank(base, trials, repeat, max_age):
    if base["stage"] != "screen":
        raise ValueError("expected a screen reference")
    results = {}
    qualified = []
    for trial in trials:
        name = trial["name"]
        if name in results:
            raise ValueError("duplicate profile")
        result = compare(base, trial, repeat, max_age, 0)["zh"]
        results[name] = result
        if result["eligible"]:
            qualified.append((result["candidate_ms"], name))
    winner = min(qualified)[1] if qualified else None
    return {"selected": winner, "screens": results}


def independent(selected, baseline, candidate, repeat, max_age, target):
    if baseline["stage"] != "final" or baseline["started"] < selected["ended"]:
        raise ValueError("expected a fresh holdout")
    for key in ("identity", "options", "effective", "name"):
        if candidate[key] != selected[key]:
            raise ValueError(f"selected profile changed: {key}")
    return compare(baseline, candidate, repeat, max_age, target)


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("screens", nargs="+")
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--max-age", type=int, required=True)
    parser.add_argument("--final", nargs=2, metavar=("REFERENCE", "CANDIDATE"))
    parser.add_argument("--target", type=float)
    args = parser.parse_args()
    trials = list(map(read, args.screens))
    report = rank(read(args.baseline), trials, args.repeat, args.max_age)
    winner = report["selected"]
    if bool(args.final) != (args.target is not None):
        parser.error("supply both --final and --target for a holdout")
    eligible = winner is not None
    if args.final and eligible:
        selected = next(trial for trial in trials if trial["name"] == winner)
        ref, trial = map(read, args.final)
        if ref["started"] < max(item["ended"] for item in trials):
            raise ValueError("final started before screening finished")
        report["holdout"] = independent(
            selected, ref, trial, args.repeat, args.max_age, args.target
        )
        eligible = all(row["eligible"] for row in report["holdout"].values())
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if eligible else 1)


if __name__ == "__main__":
    main()
