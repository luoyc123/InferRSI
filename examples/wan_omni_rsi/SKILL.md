---
name: wan-omni-rsi
description: Run or audit a one-shot Wan 2.1 T2V inference optimization study on a two-chip Ascend device with vLLM-Omni CFG parallelism. Compare exact video outputs and host latency, keep rejected variants, and package evidence. Use for Wan 双卡推理、DiT 消融、vLLM-Omni RSI when the requested workload matches this path.
---

# Wan 2.1 dual-rank inference study

Use only for a serialized, eager T2V worker with one immutable transformer, one video per request, CFG parallel size two, no adapters, and the Wan22Pipeline interface matched by the bundled patch. Recheck the registry mapping of WanPipeline, rank dispatch, transformer attributes, rotary layout and output type at the requested revision. A Diffusers latency cannot act as an Omni baseline.

## Before running

- Honor the active repository's task intake, approval and evidence rules. Confirm the benchmark, metric, zero-byte quality requirement, deadline and permitted devices. Check the user's exact repetition policy. The driver below is for a single sequential observation per input and variant.
- Check the installed vLLM, vLLM-Ascend, torch-npu, MindIE SD and Omni source paths. Verify compatible imports and copy only a clean approved Git revision. Never modify a shared installation. Keep model paths and machine identity out of shared records.
- Use a dedicated Ascend board with exactly two visible chips in combined-column npu-smi output. Verify physical IDs, logical order, idle status and the approved thermal policy. The monitor rejects unknown layouts. Its sampling supplements platform protection. Respect the stop condition even during startup.
- Use a prepared Linux Python 3.12 environment and set WAN_MODEL to the local Diffusers checkpoint root. Provide a private plan JSON with revision (full Git ID), board (integer), physical (two IDs), start_c, stop_c, minutes, target_pct and candidates (ordered list of modes). Supply cases JSON with dev, hold and fresh, each an array [height, width, frame count, denoising steps, seed, positive prompt]. This driver uses guidance 5 and the fixed negative text in run.py. Confirm both before reuse.

## Run and inspect

From this skill directory, stage a dry run in a new directory outside the engine source.

```bash
python scripts/campaign.py --repo "$OMNI_SOURCE" --plan "$PLAN" --cases "$CASES" --out "$PREVIEW"
```

Review the staged source, manifest, and the input files. After measurement is authorized, use a different new output directory and append the execution switch.

```bash
python scripts/campaign.py --repo "$OMNI_SOURCE" --plan "$PLAN" --cases "$CASES" --out "$RUN" --execute
```

The controller calls the unmodified scheduling path and instruments the pipeline on both sides. It times Omni.generate through extraction of the host array. Model startup, hashing, file writing and encoding are excluded. The framework can issue initialization requests. The driver adds no warmup video. It records both rank identities and synchronized per-rank stages for each named request. Keep the first-use and order effects visible.

## Select candidates

Combine flags with underscores. Choose the ordered subset that matches the diagnosis.

- `kv` memoizes projected text and cross-attention K, V and normalized K by input identity. Limit the lifetime to one immutable request and retain the input object.
- `branch` encodes just the local positive or negative text. Use only when each rank consumes one branch and both enter the same CFG collective.
- `tables` expands the half-width rotary tables once per input pair for MindIE SD. `native` instead feeds the expanded interleaved tables to torch_npu. These flags are mutually exclusive.
- `retain` skips the pipeline's pre-decode allocator flush within this request. Use only with sufficient memory headroom and a serialized worker. Check peak memory separately before proposing sustained deployment.

Keep mismatches and their arrays. Never rank a mismatched output as equivalent. The controller chooses the fastest exact positive developer result, locks it and checks the two validation cases independently. Run `python verify.py` from the execution directory containing results/*.npy to recalculate byte discrepancies. Review rank coverage, health.csv, both stage logs and host latency. Report missing rows as incomplete. A change in host latency can come from initialization, IPC or decode time. Do not attribute it entirely to DiT or claim stable best performance from one observation.
