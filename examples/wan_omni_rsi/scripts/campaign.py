"""Reproduce one sequential screen in an isolated copy of an approved engine."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from tempfile import TemporaryFile


def choose(rows):
    eligible = [r for r in rows if r["exact"] and r["gain"] > 0 and r["name"].startswith("dev-")]
    return min(eligible, key=lambda r: r["ms"]) if eligible else None


def validate_rows(root, case, mode):
    name = case + "-" + mode
    for rank in range(2):
        for kind in ("rank", "stage"):
            lines = (root / f"{kind}{rank}.jsonl").read_text().splitlines()
            rows = [row for row in map(json.loads, lines) if row["name"] == name]
            if len(rows) != 1 or rows[0]["rank"] != rank:
                raise ValueError("missing rank evidence")
            if kind == "rank" and (rows[0]["cfg"] != 2 or rows[0]["device"] != rank):
                raise ValueError("CFG mapping changed")


def drive():
    from run import submit
    from verify import verify
    from watch import policy

    cfg = policy()
    root = Path("results")
    root.mkdir()
    deadline = time.time() + 60 * cfg["minutes"]
    Path("deadline").write_text(str(deadline))
    env = os.environ.copy()
    env.update(
        WAN_RUN=str(Path.cwd()),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="8",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path("engine").resolve()), str(Path.cwd()), env.get("PYTHONPATH", "")]
    )
    with open("run.log", "x") as log:
        proc = subprocess.Popen(
            [sys.executable, "-u", "watch.py"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        def wait_for(f):
            while not f():
                if proc.poll() is not None:
                    raise RuntimeError("see run.log")
                if time.time() > deadline:
                    raise TimeoutError("budget expired")
                time.sleep(0.15)

        def trial(case, mode):
            if time.time() > deadline:
                raise TimeoutError("expired baseline")
            submit(mode, case)
            name = case + "-" + mode
            wait_for(lambda: (root / (name + ".json")).exists() and not (root / "busy").exists())
            validate_rows(root, case, mode)
            print(name, flush=True)

        try:
            wait_for(lambda: (root / "ready").exists())
            for case in ("dev", "hold", "fresh"):
                trial(case, "base")
            for mode in cfg["candidates"]:
                trial("dev", mode)
                rows = verify()
            winner = choose(rows)
            Path("selection.json").write_text(json.dumps(winner))
            if not winner:
                raise RuntimeError("no eligible candidate")
            for case in ("hold", "fresh"):
                trial(case, winner["name"].split("-", 1)[1])
                rows = verify()
            final = [r for r in rows if not r["name"].startswith("dev-")]
            print(
                "Both validation cases meet target:",
                len(final) == 2
                and all(r["exact"] and r["gain"] >= cfg["target_pct"] for r in final),
            )
        finally:
            (root / "stop").touch()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=20)
        if proc.returncode:
            raise RuntimeError("supervisor failed; inspect run.log")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(a):
    src = Path(__file__).resolve().parent
    out = a.out.resolve()
    repo = a.repo.resolve()
    if out.is_relative_to(repo):
        raise ValueError("use a new directory outside source")
    if (
        not os.environ.get("WAN_MODEL")
        or not (Path(os.environ["WAN_MODEL"]) / "model_index.json").is_file()
    ):
        raise ValueError("set WAN_MODEL to a local Diffusers model")
    os.environ["WAN_MODEL"] = str(Path(os.environ["WAN_MODEL"]).resolve())
    plan = json.loads(a.plan.read_text())
    modes = plan["candidates"]
    if not isinstance(modes, list) or not all(isinstance(v, str) for v in modes):
        raise ValueError("expected a list of candidate modes")
    if not modes or len(modes) != len(set(modes)) or not 0 <= plan["target_pct"] < 100:
        raise ValueError("plan")
    seen = set()
    for v in modes:
        flags = v.split("_")
        key = frozenset(flags)
        if len(flags) != len(key) or key in seen:
            raise ValueError("duplicate candidate")
        seen.add(key)
        if not set(flags) <= {"kv", "branch", "native", "tables", "retain"} or {
            "tables",
            "native",
        } <= set(flags):
            raise ValueError("unknown or conflicting mode")
    rev = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "rev-parse",
            "--verify",
            "--end-of-options",
            plan["revision"] + "^{commit}",
        ],
        text=True,
    ).strip()
    if rev != plan["revision"]:
        raise ValueError("expected full revision")
    out.mkdir(parents=True, exist_ok=False)
    for file in (
        "watch.py",
        "run.py",
        "probe.py",
        "candidates.py",
        "verify.py",
        "instrumentation.patch",
        "campaign.py",
    ):
        shutil.copyfile(src / file, out / file)
    shutil.copyfile(a.plan, out / "plan.json")
    cases = json.loads(a.cases.read_text())
    if set(cases) != {"dev", "hold", "fresh"}:
        raise ValueError("cases")
    for params in cases.values():
        h, w, frames, steps, seed, prompt = params
        if not all(type(n) is int and n > 0 for n in (h, w, frames, steps)):
            raise ValueError("expected positive integer dimensions and steps")
        if type(seed) is not int or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("expected an integer seed and a nonempty prompt")
    shutil.copyfile(a.cases, out / "cases.json")
    stage(out, repo, rev, a.execute)


def stage(out, repo, rev, execute):
    os.chdir(out)
    with TemporaryFile() as dst:
        subprocess.run(["git", "-C", str(repo), "archive", rev], stdout=dst, check=True)
        dst.seek(0)
        with tarfile.open(fileobj=dst) as archive:
            archive.extractall("engine", filter="data")
    generated = repo / "vllm_omni/_version.py"
    if generated.exists() and not Path("engine/vllm_omni/_version.py").exists():
        if (
            subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip()
            != rev
        ):
            raise ValueError("generated version must match the approved checkout")
        shutil.copyfile(generated, "engine/vllm_omni/_version.py")
    subprocess.run(
        ["git", "apply", "--check", "../instrumentation.patch"],
        cwd="engine",
        check=True,
    )
    subprocess.run(["git", "apply", "../instrumentation.patch"], cwd="engine", check=True)
    files = [p for p in Path(".").iterdir() if p.is_file()] + [
        Path("engine/vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py")
    ]
    Path("manifest.json").write_text(json.dumps({str(p): digest(p) for p in files}))
    if execute:
        subprocess.run([sys.executable, "-c", "from campaign import drive; drive()"], check=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    for arg in ("repo", "out", "plan", "cases"):
        cli.add_argument("--" + arg, required=True, type=Path)
    cli.add_argument("--execute", action="store_true")
    prepare(cli.parse_args())
