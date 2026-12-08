# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal
- Team lead: @Chinteyley
- Branch of the public fork that holds the final code: work

## What changed and why

Replaced Nemotron-H's eager fp32 PyTorch Mamba-2 chunk scan and Python per-document splitting loop with a fused Triton SSD chunk-scan forward and analytical backward kernel featuring native `seq_idx` document isolation. Keeping state contractions and chunk passes inside Triton kernels eliminates large intermediate `[B, C, L, L, H]` materializations and removes Python loop overhead on packed batches while preserving numerical equivalence and gradient fidelity. Load-time kernel warm-up compiles the forward and backward variants before step 1 so training steps incur no mid-run JIT stalls.

## Result

<!-- Measurements pending GPU run (Modal / Brev Hopper or Blackwell). -->

## How to reproduce

```bash
# Pending GPU run with scripts/benchmarks/reference/compare.py
```

<!-- GPUs it needs: 8 (on one node). -->

## What it builds on

nothing

## Limits

<!-- Pending GPU measurement and verification. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Chinteyley, 2026-12-08
