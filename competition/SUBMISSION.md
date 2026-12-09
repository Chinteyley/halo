# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category: sft-step-time
- Reference row: nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal
- Team lead: @Chinteyley
- Branch of the public fork that holds the final code: work

## What changed and why

Nemotron 3.5 Lightning combines 24 Mamba-2 linear-attention layers, 23 EP MoE layers, and 5 full-attention layers. At `base_commit`, Mamba-2 ran an eager fp32 PyTorch chunk scan inside a Python per-document loop. The EP MoE layers issued 115 blocking gradient all-reduces per step and ran their shared expert sequentially after DeepEP combine.

We added four modular changes in Halo with zero dependency changes and full load-time kernel warming:

1. **Fused Triton Mamba-2 SSD kernels**: `halo/kernels/mamba_ssd.py` and `halo/models/families/nemotron_h.py` replace the eager chunk scan with 5 forward and 6 analytical backward Triton kernels with zero atomics, Blelloch segmented `tl.associative_scan` for native `seq_idx` document isolation, head-major bf16 inter-chunk states, fused diagonal `ddt` and `ddA_cs` partial sums, and load-time warming under `HALO_MAMBA_SSD_KERNEL`.
2. **Fused Triton gated RMSNorm and ReLU^2**: `halo/kernels/rms_norm_gated.py` and `halo/kernels/relu_squared.py` replace eager grouped gated RMSNorm in Mamba-2 and eager squared ReLU in both routed and shared Nemotron-H MoE experts.
3. **Fused Triton sigmoid top-k MoE routing**: `halo/kernels/moe_routing.py` and `halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py` fuse sigmoid, optional bias, top-k, gather, renormalization, and scaling for single-group sigmoid routers on CUDA with load-time warming.
4. **Async EP grad hooks and shared-expert stream overlap**: `halo/distributed/grad_reduce.py`, `grad_sync.py`, and `layer.py` overlap replicated EP gradient all-reduces with backward compute under `HALO_EP_ASYNC_GRAD_HOOKS` and run `shared_experts` on a side CUDA stream when `moe_shared_expert_overlap` is true and determinism is off.

## Result

Measured on 8x NVIDIA H200 using `scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8 --base d18283633f241412d888c2d9a3c3858698be38bd --points all --repeats 3` in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with seed 42. Every check (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`) passed on every repeat, and every rank stepped all 378 parameters identically to the first base repeat.

Headline geometric mean over all 11 unique points: **6,638.3 to 10,765.8 tokens/s/GPU**, a **1.6218x** gain, or **+62.18%**, with all 11 points outside noise.

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Base / Head Peak GiB |
|---|---:|---:|---:|
| seq 1k, batch 1 | 2,678.0 | 3,267.4 | 36.0 / 36.1 |
| seq 1k, batch 32 | 8,148.5 | 14,311.4 | 71.9 / 65.5 |
| seq 2k, batch 1 | 4,893.0 | 6,472.9 | 36.0 / 36.0 |
| seq 2k, batch 20 | 8,187.9 | 14,294.0 | 82.6 / 74.7 |
| seq 4k, batch 1 | 6,427.2 | 10,365.3 | 36.4 / 36.0 |
| seq 4k, batch 11 | 8,126.4 | 14,175.3 | 88.0 / 79.5 |
| seq 8k, batch 1 | 7,266.9 | 12,230.6 | 39.6 / 37.8 |
| seq 8k, batch 6 | 7,955.2 | 13,874.3 | 93.4 / 84.1 |
| seq 16k, batch 1 | 7,482.9 | 12,758.9 | 50.3 / 47.1 |
| seq 16k, batch 3 | 7,675.4 | 13,330.4 | 93.5 / 84.2 |
| seq 32k, batch 1 | 7,275.9 | 12,272.5 | 72.0 / 65.7 |

Artifact: `competition/artifacts/nemotron-3.5-lightning-sft-ep8-h200-result.json`.

## How to reproduce

On an 8x H200 node inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

Needs 8 GPUs on one node. Runtime from an empty cache is about 3 minutes.

## What it builds on

Dao and Gu, 2024, Mamba-2 State Space Duality chunked scan formulation. All Triton kernels were written from scratch inside Halo with zero external kernel dependencies.

## Writeup

https://huggingface.co/spaces/kimteyley/halo-opt-nemotron-writeup

## Limits

Fused sigmoid top-k routing runs for single-group sigmoid routers on CUDA with at most 256 experts and top-k at most 16 when routing replay is off; other layouts use the existing PyTorch path. Automatic shared-expert stream overlap activates only when `moe_shared_expert_overlap` is true and deterministic algorithms are off. Async EP grad hooks apply to single-domain EP backward hooks on CUDA with `ep_group_size > 1` and fall back to synchronous `reduce_grad` under CPU/Gloo or deferred cross-node DP. The full 12-point 3-repeat sweep ran on 8x H200; B200 coverage is 1-GPU kernel tests and a 5-point preview.

## Acknowledgment

- Rules read and accepted by: @Chinteyley, 2026-12-08
