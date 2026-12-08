"""Fused Triton squared-ReLU (``relu(x)^2``) forward and backward kernels, CUDA only. Cuts memory traffic in half and
avoids saving the intermediate ``relu(x)`` tensor across MoE expert activations."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_BLOCK_SIZE = 2048
_NUM_WARPS = 8
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit(do_not_specialize=["n_elements"])
def _relu_squared_fwd_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    pos = tl.maximum(x, 0.0)
    tl.store(out_ptr + offs, (pos * pos).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu_squared_bwd_kernel(dout_ptr, x_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx = tl.where(x > 0.0, 2.0 * x * dout, 0.0)
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _ReLUSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_contig = x if x.is_contiguous() else x.contiguous()
        out = torch.empty_like(x_contig)
        n_elements = x_contig.numel()
        if n_elements > 0:
            _relu_squared_fwd_kernel[(triton.cdiv(n_elements, _BLOCK_SIZE),)](
                x_contig, out, n_elements, BLOCK=_BLOCK_SIZE, num_warps=_NUM_WARPS
            )
        ctx.save_for_backward(x_contig)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        (x_contig,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        dout_contig = dout if dout.is_contiguous() else dout.contiguous()
        dx = torch.empty_like(x_contig)
        n_elements = x_contig.numel()
        if n_elements > 0:
            _relu_squared_bwd_kernel[(triton.cdiv(n_elements, _BLOCK_SIZE),)](
                dout_contig, x_contig, dx, n_elements, BLOCK=_BLOCK_SIZE, num_warps=_NUM_WARPS
            )
        return dx


def relu_squared(x: torch.Tensor) -> torch.Tensor:
    """Fused ``relu(x).square()`` on CUDA for bf16, fp16 and fp32."""
    if not x.is_cuda or x.dtype not in _KERNEL_DTYPES:
        raise ValueError(f"relu_squared unsupported for dtype={x.dtype}, device={x.device}")
    return _ReLUSquared.apply(x)
