"""Offline Qwen3-8B latency replay. Run in a fresh process for each profile."""

import argparse
import json
import os
import time
from pathlib import Path

from verify import CASES, INPUT, OUTPUT, fingerprint


def prompts(tokenizer):
    tasks = {
        "warm": ("parks and forests", "Describe a quiet morning in a park."),
        "zh": ("湖区日常巡查和水质监测", "请用中文概括监测变化，并提出下一步调查建议。"),
        "code": (
            "sensor status and sample count",
            "Write a Python function to sum the counts by station. Include a test.",
        ),
        "en": (
            "library loans and returns",
            "Explain how to estimate weekly demand and list potential biases.",
        ),
    }
    for key, (topic, task) in tasks.items():
        context = "".join(
            f"{topic} | station {i % 7} | day {i} | count {i * 23 % 107}\n" for i in range(INPUT)
        )
        end = tokenizer.encode("\n" + task + "\n", add_special_tokens=False)
        ids = tokenizer.encode(context, add_special_tokens=False)[: INPUT - len(end)] + end
        if len(ids) != INPUT:
            raise ValueError("prompt length")
        yield key, ids


def measure(llm, params, ids):
    prompt = {"prompt_token_ids": ids}
    start = time.perf_counter_ns()
    (response,) = llm.generate([prompt], params, use_tqdm=False)
    tokens = list(response.outputs[0].token_ids)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    row = {"ms": elapsed, "ids": tokens}
    stats = response.metrics
    if stats is not None:
        row.update(
            ttft_ms=stats.first_token_latency * 1000,
            decode_ms=(stats.last_token_ts - stats.first_token_ts) * 1000,
        )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["baseline", "candidate"])
    parser.add_argument("--profile")
    parser.add_argument("--stage", choices=["screen", "final"], default="screen")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or (args.role == "candidate") != bool(args.profile):
        parser.error("positive repeat required, specify a profile only for candidates")
    model = Path(os.environ["MODEL_PATH"])
    options = {}
    if args.profile:
        from profiles import profile

        options = profile(args.profile)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    inputs = dict(prompts(AutoTokenizer.from_pretrained(str(model), local_files_only=True)))
    common = dict(
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=0,
        max_model_len=1024,
        max_num_seqs=1,
        gpu_memory_utilization=0.65,
        enable_prefix_caching=False,
        disable_log_stats=False,
    )
    params = SamplingParams(temperature=0, max_tokens=OUTPUT, ignore_eos=True, detokenize=False)
    llm = LLM(model=str(model), **common, **options)
    cfg = llm.llm_engine.vllm_config
    record = dict(
        name=args.profile or "baseline",
        stage=args.stage,
        options=options,
        effective=dict(
            graph=str(cfg.compilation_config.cudagraph_mode),
            asynchronous=cfg.scheduler_config.async_scheduling,
        ),
        identity=fingerprint(model, common, inputs),
        repeat=args.repeat,
        cases={},
    )
    print("effective", record["effective"], flush=True)
    measure(llm, params, inputs["warm"])
    record["started"] = time.time()
    for case in CASES[args.stage]:
        rows = record["cases"][case] = []
        for _ in range(args.repeat):
            row = measure(llm, params, inputs[case])
            rows.append(row)
            print(case, {k: v for k, v in row.items() if k != "ids"}, flush=True)
    record["ended"] = time.time()
    with args.out.open("x") as f:
        json.dump(record, f)


if __name__ == "__main__":
    main()
