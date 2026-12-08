#!/usr/bin/env python
"""Fused Triton Mamba-2 SSD kernel verification: fp32/bf16 parity with all 7 analytical parameter gradients,
initial/final state propagation, native ``seq_idx`` isolation on partial chunks, warmup, and NemotronHBlock speedup."""

import functools
import gc
import os
import statistics
import time

import torch
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.mamba_ssd import _warmed_signatures, mamba_ssd_chunk_scan, warm_mamba_ssd_kernels
from halo.kernels.moe_routing import (
    _warmed_signatures as _warmed_routing_signatures,
)
from halo.kernels.moe_routing import (
    sigmoid_topk_routing,
    warm_sigmoid_topk_routing_kernels,
)
from halo.kernels.relu_squared import relu_squared
from halo.kernels.rms_norm_gated import (
    _warmed_signatures as _warmed_norm_signatures,
)
from halo.kernels.rms_norm_gated import (
    rms_norm_gated,
    warm_rms_norm_gated_kernels,
)
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import _grouped_chunk_scan, apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_SEED = 2026
_FP32_TOL = 1e-5
_BF16_TOL = 1e-2
_PACKED_BF16_TOL = 2e-2
_TIMED_PASSES = 5

_TINY_SHAPES = ((1, 1, 8), (1, 7, 8), (1, 8, 8), (1, 9, 8), (2, 37, 8))
_PACKED_CASES = (
    ("partial_single_tail", (4, 1), 8, 8, 2, 8, 8),
    ("partial_multi_chunk", (5, 3, 2, 11, 1), 8, 8, 2, 8, 8),
)


def _make_inputs(
    batch: int,
    seqlen: int,
    n_heads: int,
    head_dim: int,
    n_groups: int,
    state_size: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = _SEED,
    dt_shift: float = -2.0,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed + seqlen + batch)
    tensors = {
        "hidden_states": torch.randn(batch, seqlen, n_heads, head_dim, generator=gen, device=device, dtype=dtype),
        "dt": torch.randn(batch, seqlen, n_heads, generator=gen, device=device, dtype=dtype) + dt_shift,
        "A": -0.1 * torch.arange(1, n_heads + 1, device=device, dtype=torch.float32),
        "B": torch.randn(batch, seqlen, n_groups, state_size, generator=gen, device=device, dtype=dtype),
        "C": torch.randn(batch, seqlen, n_groups, state_size, generator=gen, device=device, dtype=dtype),
        "D": torch.linspace(0.5, 1.5, n_heads, device=device, dtype=dtype),
        "dt_bias": torch.linspace(-0.5, 0.5, n_heads, device=device, dtype=dtype),
    }
    return {k: v.clone().requires_grad_(True) for k, v in tensors.items()}


def _clone_grad_inputs(inputs: dict[str, torch.Tensor], dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
    out = {}
    for key, val in inputs.items():
        cloned = val.detach().clone()
        if dtype is not None and key != "A":
            cloned = cloned.to(dtype)
        out[key] = cloned.requires_grad_(True)
    return out


def _assert_close(
    ours: torch.Tensor,
    ref: torch.Tensor,
    our_grads: dict[str, torch.Tensor],
    ref_grads: dict[str, torch.Tensor],
    out_tol: float,
    grad_tol: float,
    label: str,
) -> None:
    err_out = max_abs_rel_err(ours, ref)
    assert err_out <= out_tol, f"{label} output rel err {err_out:.3e} > {out_tol:.3e}"
    for key, ref_g in ref_grads.items():
        if ref_g.double().norm().item() == 0.0:
            actual_max = our_grads[key].abs().max().item()
            assert actual_max <= grad_tol, f"{label} grad[{key}] expected 0, got max {actual_max:.3e}"
        else:
            err_g = fro_rel_err(our_grads[key], ref_g)
            assert err_g <= grad_tol, f"{label} grad[{key}] fro rel err {err_g:.3e} > {grad_tol:.3e}"


def _run_parity(
    batch: int,
    seqlen: int,
    n_heads: int,
    head_dim: int,
    n_groups: int,
    state_size: int,
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype,
    tol: float,
    *,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    dt_shift: float = -2.0,
) -> None:
    base = _make_inputs(batch, seqlen, n_heads, head_dim, n_groups, state_size, device, dtype, dt_shift=dt_shift)
    ref_in = _clone_grad_inputs(base)
    our_in = _clone_grad_inputs(base)

    gen = torch.Generator(device=device).manual_seed(_SEED + 99)
    dy = torch.randn(batch, seqlen, n_heads, head_dim, generator=gen, device=device, dtype=torch.float32)

    ref_out, _ = _grouped_chunk_scan(
        chunk_size=chunk_size, dt_softplus=dt_softplus, dt_limit=dt_limit, initial_states=None, **ref_in
    )
    ref_grads = dict(zip(ref_in.keys(), torch.autograd.grad((ref_out * dy).sum(), list(ref_in.values())), strict=True))

    our_out = mamba_ssd_chunk_scan(
        chunk_size=chunk_size,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        return_final_states=False,
        seq_idx=None,
        **our_in,
    )
    our_grads = dict(zip(our_in.keys(), torch.autograd.grad((our_out * dy).sum(), list(our_in.values())), strict=True))

    _assert_close(
        our_out,
        ref_out,
        our_grads,
        ref_grads,
        tol,
        tol,
        f"parity(B={batch},S={seqlen},H={n_heads},P={head_dim},G={n_groups},N={state_size},Q={chunk_size},{dtype})",
    )


def check_tiny_odd_and_dt_modes(device: torch.device) -> None:
    for batch, seqlen, chunk_size in _TINY_SHAPES:
        _run_parity(batch, seqlen, 8, 8, 2, 8, chunk_size, device, torch.float32, _FP32_TOL)
    _run_parity(
        2, 19, 8, 8, 2, 8, 8, device, torch.float32, _FP32_TOL, dt_softplus=False, dt_limit=(0.05, 0.35), dt_shift=0.2
    )
    _run_parity(
        1, 21, 8, 8, 2, 8, 8, device, torch.float32, _FP32_TOL, dt_softplus=True, dt_limit=(0.1, 0.45), dt_shift=-1.0
    )


def check_release_shapes(device: torch.device) -> None:
    for seqlen in (256, 2048):
        _run_parity(1, seqlen, 64, 64, 8, 128, 128, device, torch.float32, _FP32_TOL)
        _run_parity(1, seqlen, 64, 64, 8, 128, 128, device, torch.bfloat16, _BF16_TOL)
    _run_parity(1, 1024, 128, 64, 8, 128, 128, device, torch.bfloat16, _BF16_TOL)


def _check_state_carry_case(
    batch: int,
    seqlen: int,
    n_heads: int,
    head_dim: int,
    n_groups: int,
    state_size: int,
    chunk_size: int,
    device: torch.device,
    *,
    use_final_grad: bool,
) -> None:
    base = _make_inputs(batch, seqlen, n_heads, head_dim, n_groups, state_size, device, torch.float32)
    gen = torch.Generator(device=device).manual_seed(_SEED + 77)
    init = torch.randn(batch, n_heads, head_dim, state_size, generator=gen, device=device, dtype=torch.float32)
    dy = torch.randn(batch, seqlen, n_heads, head_dim, generator=gen, device=device, dtype=torch.float32)
    dfinal = torch.randn(batch, n_heads, head_dim, state_size, generator=gen, device=device, dtype=torch.float32)

    ref_in = _clone_grad_inputs(base)
    our_in = _clone_grad_inputs(base)
    ref_init = init.clone().requires_grad_(True)
    our_init = init.clone().requires_grad_(True)

    ref_out, ref_final = _grouped_chunk_scan(
        chunk_size=chunk_size, initial_states=ref_init, dt_softplus=True, dt_limit=(0.0, float("inf")), **ref_in
    )
    our_out, our_final = mamba_ssd_chunk_scan(
        chunk_size=chunk_size,
        initial_states=our_init,
        dt_softplus=True,
        dt_limit=(0.0, float("inf")),
        return_final_states=True,
        **our_in,
    )

    ref_loss = (ref_out * dy).sum() + ((ref_final * dfinal).sum() if use_final_grad else 0.0)
    our_loss = (our_out * dy).sum() + ((our_final * dfinal).sum() if use_final_grad else 0.0)

    ref_vars = [*ref_in.values(), ref_init]
    our_vars = [*our_in.values(), our_init]
    ref_g = dict(zip([*ref_in.keys(), "initial_states"], torch.autograd.grad(ref_loss, ref_vars), strict=True))
    our_g = dict(zip([*our_in.keys(), "initial_states"], torch.autograd.grad(our_loss, our_vars), strict=True))

    _assert_close(
        our_out, ref_out, our_g, ref_g, _FP32_TOL, _FP32_TOL, f"state_carry_out(S={seqlen},df={use_final_grad})"
    )
    err_final = max_abs_rel_err(our_final, ref_final)
    assert err_final <= _FP32_TOL, f"state_carry final_states rel err {err_final:.3e} > {_FP32_TOL:.3e}"


def check_initial_and_final_states(device: torch.device) -> None:
    _check_state_carry_case(2, 37, 8, 8, 2, 8, 8, device, use_final_grad=True)
    _check_state_carry_case(2, 37, 8, 8, 2, 8, 8, device, use_final_grad=False)
    _check_state_carry_case(1, 256, 64, 64, 8, 128, 128, device, use_final_grad=True)


def _seq_idx_rows(rows: tuple[tuple[int, ...], ...], device: torch.device) -> torch.Tensor:
    seqs = [
        torch.cat([torch.full((length,), doc_id, device=device, dtype=torch.int32) for doc_id, length in enumerate(r)])
        for r in rows
    ]
    return torch.stack(seqs, dim=0)


def _row_spans(lengths: tuple[int, ...]) -> list[tuple[int, int]]:
    edges = torch.tensor([0, *lengths]).cumsum(0).tolist()
    return list(zip(edges[:-1], edges[1:], strict=True))


def _check_packed_isolation(
    rows: tuple[tuple[int, ...], ...],
    n_heads: int,
    head_dim: int,
    n_groups: int,
    state_size: int,
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype,
    tol: float,
    label: str,
) -> None:
    batch = len(rows)
    seqlen = sum(rows[0])
    assert all(sum(r) == seqlen for r in rows)
    base = _make_inputs(batch, seqlen, n_heads, head_dim, n_groups, state_size, device, dtype, dt_shift=-1.0)
    gen = torch.Generator(device=device).manual_seed(_SEED + 55)
    dy = torch.randn(batch, seqlen, n_heads, head_dim, generator=gen, device=device, dtype=torch.float32)

    our_in = _clone_grad_inputs(base)
    seq_idx = _seq_idx_rows(rows, device)
    our_out = mamba_ssd_chunk_scan(
        chunk_size=chunk_size,
        dt_softplus=True,
        dt_limit=(0.0, float("inf")),
        return_final_states=False,
        seq_idx=seq_idx,
        **our_in,
    )
    our_g = dict(zip(our_in.keys(), torch.autograd.grad((our_out * dy).sum(), list(our_in.values())), strict=True))

    ref_outs = []
    ref_g: dict[str, torch.Tensor] = {k: torch.zeros_like(v) for k, v in base.items()}
    seq_keys = ("hidden_states", "dt", "B", "C")
    shared_keys = ("A", "D", "dt_bias")

    for row_idx, lengths in enumerate(rows):
        row_pieces = []
        for start, stop in _row_spans(lengths):
            doc_in = {
                k: (base[k][row_idx : row_idx + 1, start:stop] if k in seq_keys else base[k])
                .detach()
                .clone()
                .requires_grad_(True)
                for k in base
            }
            doc_out, _ = _grouped_chunk_scan(
                chunk_size=chunk_size, dt_softplus=True, dt_limit=(0.0, float("inf")), initial_states=None, **doc_in
            )
            row_pieces.append(doc_out.detach())
            doc_g = dict(
                zip(
                    doc_in.keys(),
                    torch.autograd.grad(
                        (doc_out * dy[row_idx : row_idx + 1, start:stop]).sum(), list(doc_in.values())
                    ),
                    strict=True,
                )
            )
            for k in seq_keys:
                ref_g[k][row_idx : row_idx + 1, start:stop] = doc_g[k]
            for k in shared_keys:
                ref_g[k] += doc_g[k]
        ref_outs.append(torch.cat(row_pieces, dim=1))

    ref_out = torch.cat(ref_outs, dim=0)
    _assert_close(our_out, ref_out, our_g, ref_g, tol, tol, label)


def check_packed_document_isolation(device: torch.device) -> None:
    for name, lengths, h, p, g, n, q in _PACKED_CASES:
        _check_packed_isolation((lengths,), h, p, g, n, q, device, torch.float32, _FP32_TOL, name)
    _check_packed_isolation(((9, 15), (3, 12, 9)), 8, 8, 2, 8, 8, device, torch.float32, _FP32_TOL, "multi_row_fp32")
    _check_packed_isolation(
        ((4096, 2048, 1024, 512, 256, 128, 64, 64),),
        64,
        64,
        8,
        128,
        128,
        device,
        torch.bfloat16,
        _PACKED_BF16_TOL,
        "release_skewed_bf16",
    )
    _check_packed_isolation(
        ((128,) * 16,),
        64,
        64,
        8,
        128,
        128,
        device,
        torch.bfloat16,
        _PACKED_BF16_TOL,
        "release_short_bf16",
    )


def check_rms_norm_gated_parity(device: torch.device) -> None:
    for dtype, tol in ((torch.float32, _FP32_TOL), (torch.bfloat16, _BF16_TOL)):
        for batch, seqlen, hidden, group_size, noncontig in (
            (1, 37, 64, 16, False),
            (2, 128, 8192, 1024, True),
            (1, 256, 4096, 2048, False),
        ):
            gen = torch.Generator(device=device).manual_seed(_SEED + seqlen + group_size)
            x_base = torch.randn(batch, seqlen, hidden, generator=gen, device=device, dtype=dtype)
            w_base = torch.randn(hidden, generator=gen, device=device, dtype=dtype)
            dy = torch.randn(batch, seqlen, hidden, generator=gen, device=device, dtype=dtype)

            for has_gate in (True, False):
                if has_gate:
                    if noncontig:
                        proj = torch.randn(batch, seqlen, hidden + 256, generator=gen, device=device, dtype=dtype)
                        g_ref = proj[..., :hidden].detach().clone().requires_grad_(True)
                        proj_our = proj.detach().clone().requires_grad_(True)
                        g_our = proj_our[..., :hidden]
                    else:
                        g_base = torch.randn(batch, seqlen, hidden, generator=gen, device=device, dtype=dtype)
                        g_ref = g_base.clone().requires_grad_(True)
                        g_our = g_base.clone().requires_grad_(True)
                        proj_our = None
                else:
                    g_ref = g_our = proj_our = None

                x_ref = x_base.clone().requires_grad_(True)
                w_ref = w_base.clone().requires_grad_(True)
                mod = nemotron_modeling.NemotronHRMSNormGated(hidden, group_size).to(device=device, dtype=dtype)
                with torch.no_grad():
                    mod.weight.copy_(w_ref)
                ref_out = nemotron_h.UPSTREAM_RMS_NORM_GATED_FORWARD(mod, x_ref, gate=g_ref)
                ref_vars = [x_ref, mod.weight] + ([g_ref] if has_gate else [])
                ref_g_list = torch.autograd.grad((ref_out * dy).sum(), ref_vars)
                ref_g = {"x": ref_g_list[0], "w": ref_g_list[1]}
                if has_gate:
                    ref_g["g"] = ref_g_list[2]

                x_our = x_base.clone().requires_grad_(True)
                w_our = w_base.clone().requires_grad_(True)
                our_out = rms_norm_gated(x_our, w_our, group_size, eps=mod.variance_epsilon, gate=g_our)
                our_vars = [x_our, w_our] + ([proj_our if proj_our is not None else g_our] if has_gate else [])
                our_g_list = torch.autograd.grad((our_out * dy).sum(), our_vars)
                our_g = {"x": our_g_list[0], "w": our_g_list[1]}
                if has_gate:
                    our_g["g"] = our_g_list[2][..., :hidden] if proj_our is not None else our_g_list[2]

                _assert_close(
                    our_out,
                    ref_out,
                    our_g,
                    ref_g,
                    tol,
                    tol,
                    f"rms_norm_gated(B={batch},S={seqlen},H={hidden},G={group_size},gate={has_gate},{dtype})",
                )


def check_relu_squared_parity(device: torch.device) -> None:
    for dtype, tol in ((torch.float32, _FP32_TOL), (torch.bfloat16, _BF16_TOL)):
        gen = torch.Generator(device=device).manual_seed(_SEED + 33)
        base = torch.randn(4099, 1856, generator=gen, device=device, dtype=dtype)
        dy = torch.randn_like(base)
        x_ref = base.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=False):
            ref_out = torch.nn.functional.relu(x_ref).square()
        (ref_dx,) = torch.autograd.grad((ref_out * dy).sum(), [x_ref])
        x_our = base.clone().requires_grad_(True)
        our_out = relu_squared(x_our)
        (our_dx,) = torch.autograd.grad((our_out * dy).sum(), [x_our])
        _assert_close(our_out, ref_out, {"x": our_dx}, {"x": ref_dx}, tol, tol, f"relu_squared({dtype})")


def check_sigmoid_topk_routing_parity(device: torch.device) -> None:
    for n_tokens, num_experts, top_k, norm_topk, has_bias, scale in (
        (37, 19, 3, True, False, 1.0),
        (128, 128, 6, True, True, 2.5),
        (512, 128, 6, False, True, 1.0),
        (2048, 128, 6, True, False, 2.5),
    ):
        gen = torch.Generator(device=device).manual_seed(_SEED + n_tokens + num_experts)
        base = torch.randn(n_tokens, num_experts, generator=gen, device=device, dtype=torch.float32)
        bias = torch.randn(num_experts, generator=gen, device=device, dtype=torch.float32) * 0.2 if has_bias else None
        grad_w = torch.randn(n_tokens, top_k, generator=gen, device=device, dtype=torch.float32)

        x_ref = base.clone().requires_grad_(True)
        scores = x_ref.sigmoid()
        sel = scores + bias if bias is not None else scores
        ref_idx = torch.topk(sel, k=top_k, dim=-1, sorted=True)[1]
        ref_w = scores.gather(1, ref_idx)
        if norm_topk:
            ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20)
        ref_w = ref_w * scale
        (ref_dx,) = torch.autograd.grad((ref_w * grad_w).sum(), [x_ref])

        x_our = base.clone().requires_grad_(True)
        our_idx, our_w = sigmoid_topk_routing(
            x_our,
            top_k,
            bias=bias,
            norm_topk_prob=norm_topk,
            norm_eps=1e-20,
            routed_scaling_factor=scale,
        )
        (our_dx,) = torch.autograd.grad((our_w * grad_w).sum(), [x_our])

        assert torch.equal(our_idx, ref_idx), f"routing index mismatch for T={n_tokens}, E={num_experts}, K={top_k}"
        _assert_close(
            our_w,
            ref_w,
            {"logits": our_dx},
            {"logits": ref_dx},
            _FP32_TOL,
            _FP32_TOL,
            f"sigmoid_topk(T={n_tokens},E={num_experts},K={top_k},norm={norm_topk},bias={has_bias})",
        )


def check_warmup(device: torch.device) -> None:
    warm_mamba_ssd_kernels(64, 64, 8, 128, 128, device, torch.bfloat16)
    assert (64, 64, 8, 128, 128, device.index, torch.bfloat16) in _warmed_signatures
    warm_rms_norm_gated_kernels(8192, 1024, device, torch.bfloat16)
    assert (1024, 8, True, device.index, torch.bfloat16, torch.bfloat16) in _warmed_norm_signatures
    warm_sigmoid_topk_routing_kernels(128, 6, True, device)
    assert (128, 6, True, device.index) in _warmed_routing_signatures


def _build_block(device: torch.device) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(_SEED)
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=0).to(device=device, dtype=torch.bfloat16).train()
    block.gradient_checkpointing = True
    block._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)
    return block


def _benchmark_block(device: torch.device, seqlen: int, use_kernel: bool) -> tuple[float, float]:
    prev = os.environ.get("HALO_MAMBA_SSD_KERNEL")
    prev_norm = os.environ.get("HALO_RMS_NORM_GATED_KERNEL")
    os.environ["HALO_MAMBA_SSD_KERNEL"] = "1" if use_kernel else "0"
    os.environ["HALO_RMS_NORM_GATED_KERNEL"] = "1" if use_kernel else "0"
    block = _build_block(device)
    hidden = torch.randn(
        1,
        seqlen,
        NEMOTRON_H_RELEASE_TEXT_CONFIG["hidden_size"],
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    times = []
    peak_mb = 0.0
    try:
        for i in range(_TIMED_PASSES + 1):
            block.zero_grad(set_to_none=True)
            hidden.grad = None
            torch.cuda.synchronize()
            if i == 1:
                base_mem = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            block(hidden).float().pow(2).mean().backward()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
            if i == 1:
                peak_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / 2**20
    finally:
        if prev is None:
            os.environ.pop("HALO_MAMBA_SSD_KERNEL", None)
        else:
            os.environ["HALO_MAMBA_SSD_KERNEL"] = prev
        if prev_norm is None:
            os.environ.pop("HALO_RMS_NORM_GATED_KERNEL", None)
        else:
            os.environ["HALO_RMS_NORM_GATED_KERNEL"] = prev_norm
        del block, hidden
        gc.collect()
        torch.cuda.empty_cache()
    return statistics.median(times[1:]), peak_mb


@gpu_test_main(exact_world_size=1, prefix="mamba_ssd")
def run(ctx):
    apply_nemotron_h_patches()
    device = ctx.device
    checks: dict[str, bool] = {}

    record_check(checks, "tiny_odd_and_dt_modes", lambda: check_tiny_odd_and_dt_modes(device))
    record_check(checks, "release_shapes_fp32_bf16", lambda: check_release_shapes(device))
    record_check(checks, "initial_and_final_states", lambda: check_initial_and_final_states(device))
    record_check(checks, "packed_document_isolation", lambda: check_packed_document_isolation(device))
    record_check(checks, "rms_norm_gated_parity", lambda: check_rms_norm_gated_parity(device))
    record_check(checks, "relu_squared_parity", lambda: check_relu_squared_parity(device))
    record_check(checks, "sigmoid_topk_routing_parity", lambda: check_sigmoid_topk_routing_parity(device))
    record_check(checks, "kernel_warmup", lambda: check_warmup(device))

    metrics: dict[str, float] = {}
    for seqlen in (8192, 32768):
        eager_ms, eager_mb = _benchmark_block(device, seqlen, use_kernel=False)
        ssd_ms, ssd_mb = _benchmark_block(device, seqlen, use_kernel=True)
        speedup = eager_ms / ssd_ms if ssd_ms > 0 else 0.0
        log(
            f"  NemotronHBlock S={seqlen}: eager={eager_ms:.2f}ms ({eager_mb:.1f}MB), "
            f"ssd={ssd_ms:.2f}ms ({ssd_mb:.1f}MB), speedup={speedup:.2f}x"
        )
        metrics[f"eager_ms[S={seqlen}]"] = eager_ms
        metrics[f"ssd_ms[S={seqlen}]"] = ssd_ms
        metrics[f"speedup[S={seqlen}]"] = speedup
        metrics[f"eager_peak_mb[S={seqlen}]"] = eager_mb
        metrics[f"ssd_peak_mb[S={seqlen}]"] = ssd_mb

    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
