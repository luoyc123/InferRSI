"""Supervise a single dedicated two-chip Ascend board in a private run directory."""

import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path


def parse(text, board, physical):
    rows = []
    for line in text.splitlines():
        fields = line.split("|")
        if len(fields) < 5:
            continue
        head = fields[1].split()
        if len(head) == 2 and head[0] == str(board) and head[1].startswith("Ascend"):
            rows.append([fields[2].strip(), int(fields[3].split()[1])])
        elif re.fullmatch(r"[0-9A-Fa-f]+:[0-9A-Fa-f]+:[0-9A-Fa-f]+\.[0-9]+", fields[2].strip()):
            if len(head) != 2 or not rows or len(rows[-1]) != 2:
                raise ValueError("ambiguous topology")
            rows[-1].extend(map(int, head))
    if [r[2:] for r in rows] != [[0, physical[0]], [1, physical[1]]]:
        raise RuntimeError("unexpected topology")
    if any(r[0] != "OK" or r[1] <= 0 for r in rows):
        raise RuntimeError("health alert")
    return [r[1] for r in rows]


def policy():
    p = json.loads(Path("plan.json").read_text())
    if not (
        0 < p["start_c"] < p["stop_c"]
        and math.isfinite(p["stop_c"])
        and math.isfinite(p["minutes"])
        and len(p["physical"]) == 2
        and p["minutes"] > 0
        and len(set(p["physical"])) == 2
    ):
        raise ValueError("invalid limits")
    return p


def sample():
    p = policy()
    info = subprocess.run(
        ["npu-smi", "info"], text=True, capture_output=True, check=True, timeout=3
    ).stdout
    ts = parse(info, p["board"], p["physical"])
    with open("results/health.csv", "a") as f:
        print(time.time(), *ts, "OK", "OK", sep=",", file=f)
    if max(ts) >= p["stop_c"]:
        raise RuntimeError("over temperature")
    return max(ts), bool(
        re.search(r"No running processes found in NPU " + str(int(p["board"])) + r"\b", info)
    )


def ready():
    p = policy()
    while sample()[0] >= p["start_c"]:
        if time.time() > float(Path("deadline").read_text()):
            raise TimeoutError("cooldown")
        time.sleep(1)


def watch():
    ready()
    if not sample()[1]:
        raise RuntimeError("board in use")
    deadline = float(Path("deadline").read_text())
    if time.time() >= deadline:
        raise TimeoutError("budget")
    p = subprocess.Popen([sys.executable, "-u", "run.py", "worker"], start_new_session=True)
    try:
        while p.poll() is None:
            sample()
            if time.time() > deadline:
                raise TimeoutError("budget")
            time.sleep(0.6)
        if p.returncode:
            raise RuntimeError("worker failed")
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    watch()
