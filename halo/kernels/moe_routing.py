"""Fused Triton sigmoid top-k MoE routing forward and backward kernels, CUDA only. Replaces the multi-kernel
``sigmoid -> bias add -> topk -> gather -> renorm -> scale`` sequence for single-group routers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_MAX_EXPERTS = 256
_MAX_TOP_K = 16
_KERNEL_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

_warmed_signatures: set[tuple[int, int, bool, int]] = set()


@triton.jit(do_not_specialize=["n_tokens", "norm_eps", "scale"])
def _sigmoid_topk_fwd_kernel(
    logits_ptr,
    bias_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    raw_scores_ptr,
    n_tokens,
    norm_eps,
    scale,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return

    e_offs = tl.arange(0, E_PAD)
    in_e = e_offs < E
    logits = tl.load(logits_ptr + t * E + e_offs, mask=in_e, other=0.0).to(tl.float32)
    scores = tl.sigmoid(logits)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + e_offs, mask=in_e, other=0.0).to(tl.float32)
        sel = tl.where(in_e, scores + bias, float("-inf"))
    else:
        sel = tl.where(in_e, scores, float("-inf"))

    k_offs = tl.arange(0, K_PAD)
    in_k = k_offs < K
    idx_vec = tl.zeros((K_PAD,), dtype=tl.int64)
    raw_vec = tl.zeros((K_PAD,), dtype=tl.float32)

    for k in tl.static_range(K):
        idx = tl.argmax(sel, axis=0, tie_break_left=True)
        w_k = tl.sum(tl.where(e_offs == idx, scores, 0.0), axis=0)
        idx_vec = tl.where(k_offs == k, idx.to(tl.int64), idx_vec)
        raw_vec = tl.where(k_offs == k, w_k, raw_vec)
        sel = tl.where(e_offs == idx, float("-inf"), sel)

    if NORM_TOPK:
        w_sum = tl.sum(tl.where(in_k, raw_vec, 0.0), axis=0)
        scale_factor = scale / (w_sum + norm_eps)
    else:
        scale_factor = scale

    out_base = t * K + k_offs
    tl.store(topk_indices_ptr + out_base, idx_vec, mask=in_k)
    tl.store(raw_scores_ptr + out_base, raw_vec, mask=in_k)
    tl.store(topk_weights_ptr + out_base, raw_vec * scale_factor, mask=in_k)


@triton.jit(do_not_specialize=["n_tokens", "norm_eps", "scale"])
def _sigmoid_topk_bwd_kernel(
    grad_weights_ptr,
    topk_indices_ptr,
    raw_scores_ptr,
    dlogits_ptr,
    n_tokens,
    norm_eps,
    scale,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    NORM_TOPK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return

    k_offs = tl.arange(0, K_PAD)
    in_k = k_offs < K
    in_base = t * K + k_offs
    idx_vec = tl.load(topk_indices_ptr + in_base, mask=in_k, other=-1)
    s_vec = tl.load(raw_scores_ptr + in_base, mask=in_k, other=0.0)
    dw_vec = tl.load(grad_weights_ptr + in_base, mask=in_k, other=0.0).to(tl.float32)

    if NORM_TOPK:
        inv_denom = 1.0 / (tl.sum(tl.where(in_k, s_vec, 0.0), axis=0) + norm_eps)
        dot = tl.sum(tl.where(in_k, dw_vec * s_vec, 0.0), axis=0)
        ds_vec = (scale * inv_denom) * (dw_vec - dot * inv_denom)
    else:
        ds_vec = scale * dw_vec

    dlogit_vec = tl.where(in_k, ds_vec * s_vec * (1.0 - s_vec), 0.0)

    e_offs = tl.arange(0, E_PAD)
    drow = tl.zeros((E_PAD,), dtype=tl.float32)
    for k in tl.static_range(K):
        idx_k = tl.sum(tl.where(k_offs == k, idx_vec, 0), axis=0)
        dl_k = tl.sum(tl.where(k_offs == k, dlogit_vec, 0.0), axis=0)
        drow = tl.where(e_offs == idx_k, dl_k, drow)

    tl.store(dlogits_ptr + t * E + e_offs, drow.to(dlogits_ptr.dtype.element_ty), mask=e_offs < E)


class _SigmoidTopkRouting(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        norm_eps: float,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_contig = logits if logits.is_contiguous() else logits.contiguous()
        n_tokens, num_experts = logits_contig.shape
        dev = logits_contig.device

        has_bias = bias is not None
        if has_bias:
            bias_contig = bias if (bias.is_contiguous() and bias.dtype == torch.float32) else bias.contiguous().float()
        else:
            bias_contig = logits_contig

        topk_indices = torch.empty((n_tokens, top_k), device=dev, dtype=torch.int64)
        topk_weights = torch.empty((n_tokens, top_k), device=dev, dtype=torch.float32)
        raw_scores = torch.empty((n_tokens, top_k), device=dev, dtype=torch.float32)

        e_pad = max(2, triton.next_power_of_2(num_experts))
        k_pad = max(2, triton.next_power_of_2(top_k))
        if n_tokens > 0:
            _sigmoid_topk_fwd_kernel[(n_tokens,)](
                logits_contig,
                bias_contig,
                topk_indices,
                topk_weights,
                raw_scores,
                n_tokens,
                norm_eps,
                routed_scaling_factor,
                E=num_experts,
                E_PAD=e_pad,
                K=top_k,
                K_PAD=k_pad,
                HAS_BIAS=has_bias,
                NORM_TOPK=norm_topk_prob,
                num_warps=2,
            )

        ctx.save_for_backward(topk_indices, raw_scores)
        ctx.num_experts = num_experts
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.norm_eps = norm_eps
        ctx.routed_scaling_factor = routed_scaling_factor
        ctx.logits_dtype = logits_contig.dtype
        ctx.mark_non_differentiable(topk_indices)
        return topk_indices, topk_weights

    @staticmethod
    @once_differentiable
    def backward(ctx, _grad_indices: torch.Tensor | None, grad_weights: torch.Tensor | None):
        if not ctx.needs_input_grad[0] or grad_weights is None:
            return None, None, None, None, None, None
        topk_indices, raw_scores = ctx.saved_tensors
        grad_w = grad_weights if grad_weights.is_contiguous() else grad_weights.contiguous()
        n_tokens = topk_indices.shape[0]
        num_experts = ctx.num_experts
        top_k = ctx.top_k

        dlogits = torch.empty((n_tokens, num_experts), device=topk_indices.device, dtype=ctx.logits_dtype)
        e_pad = max(2, triton.next_power_of_2(num_experts))
        k_pad = max(2, triton.next_power_of_2(top_k))
        if n_tokens > 0:
            _sigmoid_topk_bwd_kernel[(n_tokens,)](
                grad_w,
                topk_indices,
                raw_scores,
                dlogits,
                n_tokens,
                ctx.norm_eps,
                ctx.routed_scaling_factor,
                E=num_experts,
                E_PAD=e_pad,
                K=top_k,
                K_PAD=k_pad,
                NORM_TOPK=ctx.norm_topk_prob,
                num_warps=2,
            )
        return dlogits, None, None, None, None, None


def supports_sigmoid_topk_routing(logits: torch.Tensor, top_k: int) -> bool:
    """Whether the CUDA sigmoid top-k routing kernel supports this logits shape and dtype."""
    return (
        logits.is_cuda
        and logits.ndim == 2
        and logits.dtype in _KERNEL_DTYPES
        and 1 <= logits.shape[1] <= _MAX_EXPERTS
        and 1 <= top_k <= min(_MAX_TOP_K, logits.shape[1])
    )


def sigmoid_topk_routing(
    logits: torch.Tensor,
    top_k: int,
    *,
    bias: torch.Tensor | None = None,
    norm_topk_prob: bool = True,
    norm_eps: float = 1e-20,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid + selection-only bias + top-k + optional renormalization + scaling on CUDA."""
    if not supports_sigmoid_topk_routing(logits, top_k):
        raise ValueError(
            f"sigmoid_topk_routing unsupported for shape={tuple(logits.shape)}, top_k={top_k}, "
            f"dtype={logits.dtype}, device={logits.device}"
        )
    return _SigmoidTopkRouting.apply(
        logits,
        bias,
        int(top_k),
        bool(norm_topk_prob),
        float(norm_eps),
        float(routed_scaling_factor),
    )


def warm_sigmoid_topk_routing_kernels(
    num_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    device: torch.device,
) -> None:
    """Compile forward and backward routing kernels once per device for both biased and unbiased selection."""
    if device.type != "cuda" or not (1 <= num_experts <= _MAX_EXPERTS and 1 <= top_k <= min(_MAX_TOP_K, num_experts)):
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (num_experts, top_k, bool(norm_topk_prob), dev_idx)
    if key in _warmed_signatures:
        return
    _warmed_signatures.add(key)

    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        logits = torch.zeros((4, num_experts), device=device, dtype=torch.float32, requires_grad=True)
        bias = torch.zeros((num_experts,), device=device, dtype=torch.float32)
        for bias_arg in (None, bias):
            _, weights = sigmoid_topk_routing(
                logits, top_k, bias=bias_arg, norm_topk_prob=norm_topk_prob, norm_eps=1e-20
            )
            torch.autograd.grad(weights.sum(), logits)
