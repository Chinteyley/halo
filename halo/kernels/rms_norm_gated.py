"""Fused Triton grouped gated RMSNorm forward and backward kernels, CUDA only. Supports non-contiguous row strides so
projected gate slices run without copying, and accumulates weight gradients without atomics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_MAX_BLOCK_G = 1024
_MAX_BWD_ROW_BLOCKS = 128
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# (group_size, n_groups, has_gate, device_index, x_dtype, weight_dtype) of warmed binaries.
_warmed_signatures: set[tuple[int, int, bool, int | None, torch.dtype, torch.dtype]] = set()


@triton.jit(do_not_specialize=["num_rows", "stride_xr", "stride_gr", "eps"])
def _rms_norm_gated_fwd_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    num_rows,
    stride_xr,
    stride_gr,
    eps,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    HAS_GATE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // N_GROUPS
    g = pid % N_GROUPS
    g_base = g * GROUP_SIZE
    x_base = row * stride_xr + g_base
    out_base = row * (N_GROUPS * GROUP_SIZE) + g_base
    if HAS_GATE:
        gate_base = row * stride_gr + g_base

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_G)
        mask = offs < GROUP_SIZE
        x_val = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g_val = tl.load(gate_ptr + gate_base + offs, mask=mask, other=0.0).to(tl.float32)
            y = x_val * (g_val * tl.sigmoid(g_val))
        else:
            y = x_val
        rstd = tl.math.rsqrt(tl.sum(y * y, axis=0) / GROUP_SIZE + eps)
        tl.store(rstd_ptr + pid, rstd)
        w = tl.load(weight_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
        y_norm = (y * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
        tl.store(out_ptr + out_base + offs, (y_norm * w).to(out_ptr.dtype.element_ty), mask=mask)
    else:
        sum_sq = tl.zeros((BLOCK_G,), dtype=tl.float32)
        for start in range(0, GROUP_SIZE, BLOCK_G):
            offs = start + tl.arange(0, BLOCK_G)
            mask = offs < GROUP_SIZE
            x_val = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                g_val = tl.load(gate_ptr + gate_base + offs, mask=mask, other=0.0).to(tl.float32)
                y = x_val * (g_val * tl.sigmoid(g_val))
            else:
                y = x_val
            sum_sq += y * y
        rstd = tl.math.rsqrt(tl.sum(sum_sq, axis=0) / GROUP_SIZE + eps)
        tl.store(rstd_ptr + pid, rstd)
        for start in range(0, GROUP_SIZE, BLOCK_G):
            offs = start + tl.arange(0, BLOCK_G)
            mask = offs < GROUP_SIZE
            x_val = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                g_val = tl.load(gate_ptr + gate_base + offs, mask=mask, other=0.0).to(tl.float32)
                y = x_val * (g_val * tl.sigmoid(g_val))
            else:
                y = x_val
            w = tl.load(weight_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
            y_norm = (y * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
            tl.store(out_ptr + out_base + offs, (y_norm * w).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["num_rows", "stride_xr", "stride_gr", "stride_dyr", "rows_per_block"])
def _rms_norm_gated_bwd_kernel(
    dout_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dw_partial_ptr,
    num_rows,
    stride_xr,
    stride_gr,
    stride_dyr,
    rows_per_block,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    HAS_GATE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    row_block = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    g_base = g * GROUP_SIZE
    hidden = N_GROUPS * GROUP_SIZE
    row_start = row_block * rows_per_block
    row_end = tl.minimum(row_start + rows_per_block, num_rows)

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_G)
        mask = offs < GROUP_SIZE
        w = tl.load(weight_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

        for row in range(row_start, row_end):
            x_base = row * stride_xr + g_base
            dy_base = row * stride_dyr + g_base
            out_base = row * hidden + g_base
            rstd = tl.load(rstd_ptr + row * N_GROUPS + g)

            x_val = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
            dout_val = tl.load(dout_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                g_val = tl.load(gate_ptr + row * stride_gr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
                sig = tl.sigmoid(g_val)
                silu_g = g_val * sig
                y = x_val * silu_g
            else:
                y = x_val

            y_norm = y * rstd
            dw_acc += dout_val * y_norm
            dy_hat = dout_val * w
            coeff = tl.sum(dy_hat * y_norm, axis=0) / GROUP_SIZE
            dy = rstd * (dy_hat - y_norm * coeff)

            if HAS_GATE:
                dx_val = dy * silu_g
                dg_val = dy * x_val * sig * (1.0 + g_val * (1.0 - sig))
                tl.store(dx_ptr + out_base + offs, dx_val.to(dx_ptr.dtype.element_ty), mask=mask)
                tl.store(dgate_ptr + out_base + offs, dg_val.to(dgate_ptr.dtype.element_ty), mask=mask)
            else:
                tl.store(dx_ptr + out_base + offs, dy.to(dx_ptr.dtype.element_ty), mask=mask)

        tl.store(dw_partial_ptr + row_block * hidden + g_base + offs, dw_acc, mask=mask)
    else:
        for start in range(0, GROUP_SIZE, BLOCK_G):
            offs = start + tl.arange(0, BLOCK_G)
            mask = offs < GROUP_SIZE
            tl.store(
                dw_partial_ptr + row_block * hidden + g_base + offs, tl.zeros((BLOCK_G,), dtype=tl.float32), mask=mask
            )

        for row in range(row_start, row_end):
            x_base = row * stride_xr + g_base
            dy_base = row * stride_dyr + g_base
            out_base = row * hidden + g_base
            rstd = tl.load(rstd_ptr + row * N_GROUPS + g)

            dot_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)
            for start in range(0, GROUP_SIZE, BLOCK_G):
                offs = start + tl.arange(0, BLOCK_G)
                mask = offs < GROUP_SIZE
                w = tl.load(weight_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
                x_val = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
                dout_val = tl.load(dout_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_GATE:
                    g_val = tl.load(gate_ptr + row * stride_gr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
                    y = x_val * (g_val * tl.sigmoid(g_val))
                else:
                    y = x_val
                dot_acc += (dout_val * w) * (y * rstd)
            coeff = tl.sum(dot_acc, axis=0) / GROUP_SIZE

            for start in range(0, GROUP_SIZE, BLOCK_G):
                offs = start + tl.arange(0, BLOCK_G)
                mask = offs < GROUP_SIZE
                w = tl.load(weight_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
                x_val = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
                dout_val = tl.load(dout_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_GATE:
                    g_val = tl.load(gate_ptr + row * stride_gr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
                    sig = tl.sigmoid(g_val)
                    silu_g = g_val * sig
                    y = x_val * silu_g
                else:
                    y = x_val
                y_norm = y * rstd
                dw_cur = tl.load(dw_partial_ptr + row_block * hidden + g_base + offs, mask=mask, other=0.0)
                tl.store(dw_partial_ptr + row_block * hidden + g_base + offs, dw_cur + dout_val * y_norm, mask=mask)
                dy = rstd * (dout_val * w - y_norm * coeff)
                if HAS_GATE:
                    tl.store(dx_ptr + out_base + offs, (dy * silu_g).to(dx_ptr.dtype.element_ty), mask=mask)
                    tl.store(
                        dgate_ptr + out_base + offs,
                        (dy * x_val * sig * (1.0 + g_val * (1.0 - sig))).to(dgate_ptr.dtype.element_ty),
                        mask=mask,
                    )
                else:
                    tl.store(dx_ptr + out_base + offs, dy.to(dx_ptr.dtype.element_ty), mask=mask)


def _as_2d_row_strided(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Flatten leading dims to 2D without copying when the tensor is a contiguous or row-strided slice."""
    last_dim = tensor.shape[-1]
    if tensor.ndim == 2 and tensor.stride(-1) == 1:
        return tensor, tensor.stride(0)
    if tensor.ndim == 3 and tensor.stride(-1) == 1 and tensor.stride(0) == tensor.shape[1] * tensor.stride(1):
        return tensor.as_strided((tensor.shape[0] * tensor.shape[1], last_dim), (tensor.stride(1), 1)), tensor.stride(
            1
        )
    if tensor.is_contiguous():
        return tensor.view(-1, last_dim), last_dim
    contig = tensor.contiguous()
    return contig.view(-1, last_dim), last_dim


class _RMSNormGated(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate: torch.Tensor | None,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden = orig_shape[-1]
        n_groups = hidden // group_size

        x_2d, stride_xr = _as_2d_row_strided(hidden_states)
        num_rows = x_2d.shape[0]
        has_gate = gate is not None
        if has_gate:
            gate_2d, stride_gr = _as_2d_row_strided(gate)
        else:
            gate_2d, stride_gr = x_2d, stride_xr
        w_contig = weight.contiguous()
        out_dtype = torch.promote_types(hidden_states.dtype, weight.dtype)

        out = torch.empty((num_rows, hidden), device=x_2d.device, dtype=out_dtype)
        rstd = torch.empty((num_rows, n_groups), device=x_2d.device, dtype=torch.float32)

        if num_rows > 0:
            block_g = min(_MAX_BLOCK_G, max(16, triton.next_power_of_2(group_size)))
            single_pass = group_size <= _MAX_BLOCK_G
            num_warps = 8 if block_g >= 1024 else 4
            _rms_norm_gated_fwd_kernel[(num_rows * n_groups,)](
                x_2d,
                gate_2d,
                w_contig,
                out,
                rstd,
                num_rows,
                stride_xr,
                stride_gr,
                eps,
                N_GROUPS=n_groups,
                GROUP_SIZE=group_size,
                BLOCK_G=block_g,
                HAS_GATE=has_gate,
                SINGLE_PASS=single_pass,
                num_warps=num_warps,
            )

        ctx.save_for_backward(x_2d, gate_2d if has_gate else None, w_contig, rstd)
        ctx.orig_shape = orig_shape
        ctx.stride_xr = stride_xr
        ctx.stride_gr = stride_gr
        ctx.group_size = group_size
        ctx.has_gate = has_gate
        ctx.weight_dtype = weight.dtype
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        x_2d, gate_2d, w_contig, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        hidden = orig_shape[-1]
        group_size = ctx.group_size
        n_groups = hidden // group_size
        has_gate = ctx.has_gate

        dout_2d, stride_dyr = _as_2d_row_strided(dout)
        num_rows = x_2d.shape[0]
        dx = torch.empty((num_rows, hidden), device=x_2d.device, dtype=x_2d.dtype)
        dgate = torch.empty((num_rows, hidden), device=x_2d.device, dtype=gate_2d.dtype) if has_gate else None

        if num_rows == 0:
            dw = torch.zeros_like(w_contig, dtype=ctx.weight_dtype) if ctx.needs_input_grad[2] else None
            return (
                dx.view(orig_shape) if ctx.needs_input_grad[0] else None,
                dgate.view(orig_shape) if has_gate and ctx.needs_input_grad[1] else None,
                dw,
                None,
                None,
            )

        block_g = min(_MAX_BLOCK_G, max(16, triton.next_power_of_2(group_size)))
        single_pass = group_size <= _MAX_BLOCK_G
        num_warps = 8 if block_g >= 1024 else 4
        num_row_blocks = min(num_rows, _MAX_BWD_ROW_BLOCKS)
        rows_per_block = triton.cdiv(num_rows, num_row_blocks)
        num_row_blocks = triton.cdiv(num_rows, rows_per_block)
        dw_partial = torch.empty((num_row_blocks, hidden), device=x_2d.device, dtype=torch.float32)

        _rms_norm_gated_bwd_kernel[(num_row_blocks, n_groups)](
            dout_2d,
            x_2d,
            gate_2d if has_gate else x_2d,
            w_contig,
            rstd,
            dx,
            dgate if has_gate else dx,
            dw_partial,
            num_rows,
            ctx.stride_xr,
            ctx.stride_gr,
            stride_dyr,
            rows_per_block,
            N_GROUPS=n_groups,
            GROUP_SIZE=group_size,
            BLOCK_G=block_g,
            HAS_GATE=has_gate,
            SINGLE_PASS=single_pass,
            num_warps=num_warps,
        )

        dw = dw_partial.sum(dim=0).to(ctx.weight_dtype) if ctx.needs_input_grad[2] else None
        return (
            dx.view(orig_shape) if ctx.needs_input_grad[0] else None,
            dgate.view(orig_shape) if has_gate and ctx.needs_input_grad[1] else None,
            dw,
            None,
            None,
        )


def supports_rms_norm_gated(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    gate: torch.Tensor | None = None,
) -> bool:
    """Whether the CUDA grouped gated RMSNorm kernel supports these tensors and group width."""
    if not hidden_states.is_cuda or hidden_states.dtype not in _KERNEL_DTYPES:
        return False
    if not weight.is_cuda or weight.dtype not in _KERNEL_DTYPES:
        return False
    if gate is not None and (
        not gate.is_cuda or gate.dtype not in _KERNEL_DTYPES or gate.shape != hidden_states.shape
    ):
        return False
    hidden = hidden_states.shape[-1]
    return group_size >= 1 and hidden >= 1 and hidden % group_size == 0 and weight.shape == (hidden,)


def rms_norm_gated(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused grouped RMSNorm with optional SiLU gate before normalization, on CUDA."""
    if not supports_rms_norm_gated(hidden_states, weight, group_size, gate=gate):
        raise ValueError(
            f"rms_norm_gated unsupported for shape {tuple(hidden_states.shape)}, weight={tuple(weight.shape)}, "
            f"group_size={group_size}, dtype={hidden_states.dtype}, device={hidden_states.device}"
        )
    return _RMSNormGated.apply(hidden_states, gate, weight, int(group_size), float(eps))


def warm_rms_norm_gated_kernels(
    hidden_size: int,
    group_size: int,
    device: torch.device,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype | None = None,
    has_gate: bool = True,
) -> None:
    """Compile forward and backward binaries once at load for this group layout and dtype pair."""
    w_dtype = x_dtype if weight_dtype is None else weight_dtype
    if device.type != "cuda" or x_dtype not in _KERNEL_DTYPES or w_dtype not in _KERNEL_DTYPES:
        return
    if group_size < 1 or hidden_size < 1 or hidden_size % group_size != 0:
        return
    n_groups = hidden_size // group_size
    key = (group_size, n_groups, has_gate, device.index, x_dtype, w_dtype)
    if key in _warmed_signatures:
        return
    _warmed_signatures.add(key)

    x = torch.zeros((1, 4, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
    w = torch.ones((hidden_size,), device=device, dtype=w_dtype, requires_grad=True)
    gate = torch.zeros((1, 4, hidden_size), device=device, dtype=x_dtype, requires_grad=True) if has_gate else None
    out = rms_norm_gated(x, w, group_size, eps=1e-6, gate=gate)
    out.sum().backward()
