# Qwen3-8B offline replay on vLLM-Ascend

Use this example to compare **runtime configuration** on one Ascend device.
It leaves the installed engine, tokenizer and model weights untouched. The
benchmark measures one resident, greedy BF16 request at a time. Each call
takes exactly 512 prompt IDs and returns 128 IDs with EOS stopping disabled.
The prompts are synthetic continuation tasks. This checks token parity on
these requests only. It cannot establish chat quality or service latency.

## Prepare the experiment

Start with `inferrsi read --task task-performance`. Use the project task intake
to approve a standalone protocol and record the engine and plugin revisions,
model revision, device, driver, CANN, thermal limits, trial budget, repetitions,
reference lifetime and required holdout gain in a private experiment directory.
Keep the RunSpec and workload in `plan/`, the frozen comparator and selector in
`validator/`, overrides in `patch/` and all replay JSON files in `results/`.
Review baseline variability and attainable headroom before searching. With
insufficient calibration keep the comparison exploratory.

Run the commands below from this directory on an idle device in a matching
vLLM-Ascend environment with CANN and ATB initialized. Set `MODEL_PATH` to a
local Qwen3-8B directory with a sharded safetensors index. Select one visible
device using the environment's device mapping. Export `REPEATS`, `MAX_AGE`
(seconds), `TARGET` (percent decrease) and `OUT` (a new private results
directory). Apply the approved device health checks and time budget around
each launch. The example does not allocate a device or enforce a thermal policy.

Each invocation starts a new engine. A disjoint warmup precedes measurement.
Prompt construction, model loading, graph capture, warmup, detokenization and
validation are outside the clock. The clock includes the synchronous
`LLM.generate` call and collecting its output IDs. Prefix caching is disabled.
The optional TTFT and decode counters come from vLLM and can use different
clocks. Use wall time for ranking.

## Screen and select

```bash
set -eu
mkdir -p "$OUT"
python run.py baseline --repeat "$REPEATS" --out "$OUT/base.json"
```

Inspect the baseline before launching candidates. Choose the profiles within
the approved budget and run them sequentially. For example, to isolate graph
mode from paged attention use the following comparison.

```bash
set --
for name in decode paged; do
    python run.py candidate --profile "$name" --repeat "$REPEATS" --out "$OUT/$name.json"
    set -- "$@" "$OUT/$name.json"
done
python select_profile.py "$OUT/base.json" "$@" --repeat "$REPEATS" \
    --max-age "$MAX_AGE" > "$OUT/ranking.json"
winner=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$OUT/ranking.json")
```

| Profile | Requested change |
| --- | --- |
| `decode` | Capture uniform decode with `FULL_DECODE_ONLY` |
| `paged` | Add `pa_shape_list=[1]` to the decode profile |
| `nz` | Allow supported BF16 weights to use NZ layout |
| `static` | Request static kernels and Super Kernel with native graph selection |
| `decode-static` | Combine the decode and static profiles |

Support varies across plugin builds. Check the recorded effective graph mode,
scheduler and compiler logs for fallback. A flag alone cannot prove kernel
dispatch. Static compilation may substantially extend startup. To reuse an
override, pass `**profile(name)` from `profiles.py` to `LLM` with the same common
arguments as in `run.py`.

The selector ranks positive median latency reductions on the Chinese screen.
Every generated ID in every repeat must match the first baseline output,
including the remaining baseline repeats. The report retains differing
zero-based positions. If no candidate qualifies the selector exits nonzero
with a null selection. Keep the baseline in that case.

## Replay the winner

In the same shell keep the screen file list in `"$@"`. Use fresh processes and
the two unseen code and English requests. Do not use their results to tune
another candidate in the same comparison.

```bash
python run.py baseline --stage final --repeat "$REPEATS" --out "$OUT/ref.json"
python run.py candidate --profile "$winner" --stage final --repeat "$REPEATS" --out "$OUT/test.json"
python select_profile.py "$OUT/base.json" "$@" --repeat "$REPEATS" \
    --max-age "$MAX_AGE" --final "$OUT/ref.json" "$OUT/test.json" \
    --target "$TARGET" > "$OUT/report.json"
```

Each holdout must independently satisfy the requested improvement and exact
token gate. The selector rejects a changed winner configuration. For a single
pair use `python verify.py <reference.json> <candidate.json> --repeat "$REPEATS" --max-age "$MAX_AGE" --target "$TARGET"`.
A nonzero exit indicates ineligibility or invalid evidence. Inspect the saved
report and stderr. These scripts compare metadata, input hashes and the model
index. Pin the actual weight files and runtime separately in the experiment.
Keep raw outputs private and follow the repository acceptance rules for claims.
