"""Fused Triton Mamba-2 SSD chunk-scan forward and backward kernels with native ``seq_idx`` document isolation,
CUDA only. Eliminates eager fp32 intermediate materializations and Python document-splitting loops for packed rows."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_MIN_DOT_SIZE = 16
_MAX_HEAD_DIM = 128
_SOFTPLUS_THRESHOLD = tl.constexpr(20.0)
_KERNEL_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

# (n_heads, head_dim, n_groups, state_size, chunk_size, device_index, dtype) of warmed binaries.
_warmed_signatures: set[tuple[int, int, int, int, int, int | None, torch.dtype]] = set()


def _triton_dot_dtype(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float16:
        return tl.float16
    return tl.float32


@triton.jit
def _seg_cumsum_combine(a_val, a_flag, b_val, b_flag):
    """Blelloch segmented prefix-sum combine operator for forward and reverse segmented scans."""
    return tl.where(b_flag != 0, b_val, a_val + b_val), a_flag | b_flag


@triton.jit
def _mm_dot(a, b, acc, USE_IEEE: tl.constexpr, DOT_DTYPE: tl.constexpr):
    if USE_IEEE:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee")
    return tl.dot(a.to(DOT_DTYPE), b.to(DOT_DTYPE), acc)


@triton.jit(do_not_specialize=["dt_min", "dt_max", "seqlen", "nchunks", "stride_dtb", "stride_dts"])
def _ssd_cumsum_fwd_kernel(
    dt_raw_ptr,
    dt_bias_ptr,
    a_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    da_cs_ptr,
    dt_min,
    dt_max,
    seqlen,
    nchunks,
    stride_dtb,
    stride_dts,
    H: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    DA_FP64: tl.constexpr,
):
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bc // nchunks
    c = bc % nchunks

    q_offs = tl.arange(0, Q_PAD)
    pos = c * Q + q_offs
    in_q = q_offs < Q
    valid = in_q & (pos < seqlen)
    pos_c = tl.minimum(pos, seqlen - 1)

    dt_raw = tl.load(dt_raw_ptr + b * stride_dtb + pos_c * stride_dts + h, mask=valid, other=0.0)
    dt_b = tl.load(dt_bias_ptr + h).to(dt_raw.dtype)
    dt_pre = (dt_raw + dt_b).to(tl.float32)
    dt_soft = tl.where(
        dt_pre > _SOFTPLUS_THRESHOLD, dt_pre, tl.log(1.0 + tl.exp(tl.minimum(dt_pre, _SOFTPLUS_THRESHOLD)))
    )
    dt_val = tl.where(valid, tl.minimum(tl.maximum(dt_soft if DT_SOFTPLUS else dt_pre, dt_min), dt_max), 0.0)

    if DA_FP64:
        a_val = tl.load(a_ptr + h).to(tl.float64)
        da = dt_val.to(tl.float64) * a_val
    else:
        a_val = tl.load(a_ptr + h).to(tl.float32)
        da = dt_val * a_val

    if HAS_SEQ_IDX:
        s = tl.load(seq_idx_ptr + b * seqlen + pos_c)
        prev_pos = tl.maximum(pos_c - 1, c * Q)
        s_prev = tl.load(seq_idx_ptr + b * seqlen + prev_pos)
        start_flag = ((q_offs == 0) | (q_offs >= Q) | (valid & (s != s_prev))).to(tl.int32)
        da_cs, _ = tl.associative_scan((da, start_flag), axis=0, combine_fn=_seg_cumsum_combine)
    else:
        da_cs = tl.cumsum(da, axis=0)

    chunk_base = ((b * H + h) * nchunks + c) * Q
    tl.store(dt_out_ptr + chunk_base + q_offs, dt_val, mask=in_q)
    tl.store(da_cs_ptr + chunk_base + q_offs, da_cs, mask=in_q)


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "stride_xb",
        "stride_xs",
        "stride_xh",
        "stride_bb",
        "stride_bs",
        "stride_bg",
    ]
)
def _ssd_chunk_state_fwd_kernel(
    x_ptr,
    b_ptr,
    dt_out_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    seqlen,
    nchunks,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_bb,
    stride_bs,
    stride_bg,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_IEEE: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
):
    pid_pn = tl.program_id(0)
    bc = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    b = bc // nchunks
    c = bc % nchunks
    g = h // HPG

    n_blocks_n = tl.cdiv(N, BLOCK_N)
    p_offs = (pid_pn // n_blocks_n) * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = (pid_pn % n_blocks_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    in_p = p_offs < P
    in_n = n_offs < N

    chunk_base = ((b * H + h) * nchunks + c) * Q
    da_cs_last = tl.load(da_cs_ptr + chunk_base + (Q - 1))
    if HAS_SEQ_IDX:
        end_pos = tl.minimum((c + 1) * Q - 1, seqlen - 1)
        seq_end = tl.load(seq_idx_ptr + b * seqlen + end_pos)

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, Q, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        pos = c * Q + k_offs
        in_k = (k_offs < Q) & (pos < seqlen)
        pos_c = tl.minimum(pos, seqlen - 1)

        dt_k = tl.load(dt_out_ptr + chunk_base + k_offs, mask=k_offs < Q, other=0.0)
        da_cs_k = tl.load(da_cs_ptr + chunk_base + k_offs, mask=k_offs < Q, other=0.0)
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + b * seqlen + pos_c)
            active_k = in_k & (seq_k == seq_end)
        else:
            active_k = in_k

        diff_da = (da_cs_last - da_cs_k).to(tl.float32)
        scale_k = tl.where(active_k, dt_k * tl.exp(tl.where(active_k, diff_da, 0.0)), 0.0)
        x_k = tl.load(
            x_ptr + b * stride_xb + pos_c[:, None] * stride_xs + h * stride_xh + p_offs[None, :],
            mask=active_k[:, None] & in_p[None, :],
            other=0.0,
        ).to(tl.float32)
        b_k = tl.load(
            b_ptr + b * stride_bb + pos_c[:, None] * stride_bs + g * stride_bg + n_offs[None, :],
            mask=active_k[:, None] & in_n[None, :],
            other=0.0,
        )
        acc = _mm_dot(tl.trans(x_k * scale_k[:, None]), b_k, acc, USE_IEEE, DOT_DTYPE)

    state_base = ((b * H + h) * nchunks + c) * (P * N)
    tl.store(
        states_ptr + state_base + p_offs[:, None] * N + n_offs[None, :],
        acc.to(states_ptr.dtype.element_ty),
        mask=in_p[:, None] & in_n[None, :],
    )


@triton.jit(do_not_specialize=["seqlen", "nchunks"])
def _ssd_state_passing_fwd_kernel(
    states_in_ptr,
    states_out_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    init_ptr,
    final_ptr,
    seqlen,
    nchunks,
    H: tl.constexpr,
    D_SIZE: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EXACT_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_INIT_STATES: tl.constexpr,
    HAS_FINAL_STATES: tl.constexpr,
):
    d_offs = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    b = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    in_d = d_offs < D_SIZE
    head_base = b * H + h

    if HAS_INIT_STATES:
        state = tl.load(init_ptr + head_base * D_SIZE + d_offs, mask=in_d, other=0.0).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for c in tl.range(0, nchunks, num_stages=4):
        c_i64 = c + (b * 0)
        if HAS_SEQ_IDX:
            c_start = c_i64 * Q
            c_end = tl.minimum((c_i64 + 1) * Q - 1, seqlen - 1)
            s_start = tl.load(seq_idx_ptr + b * seqlen + c_start)
            s_end = tl.load(seq_idx_ptr + b * seqlen + c_end)
            if c > 0:
                s_prev = tl.load(seq_idx_ptr + b * seqlen + tl.maximum(c_start - 1, 0))
                state = tl.where(s_start == s_prev, state, 0.0)
            same_whole = s_start == s_end
        else:
            same_whole = True

        state_off = (head_base * nchunks + c_i64) * D_SIZE + d_offs
        if EXACT_D:
            cs = tl.load(states_in_ptr + state_off).to(tl.float32)
            tl.store(states_out_ptr + state_off, state.to(states_out_ptr.dtype.element_ty))
        else:
            cs = tl.load(states_in_ptr + state_off, mask=in_d, other=0.0).to(tl.float32)
            tl.store(states_out_ptr + state_off, state.to(states_out_ptr.dtype.element_ty), mask=in_d)
        da_cs_last = tl.load(da_cs_ptr + (head_base * nchunks + c_i64) * Q + (Q - 1)).to(tl.float32)
        decay = tl.where(same_whole, tl.exp(tl.where(same_whole, da_cs_last, 0.0)), 0.0)
        state = decay * state + cs

    if HAS_FINAL_STATES:
        tl.store(final_ptr + head_base * D_SIZE + d_offs, state, mask=in_d)


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "stride_cb",
        "stride_cs",
        "stride_cg",
        "stride_bb",
        "stride_bs",
        "stride_bg",
    ]
)
def _ssd_bmm_cb_fwd_kernel(
    c_ptr,
    b_ptr,
    cb_ptr,
    seqlen,
    nchunks,
    stride_cb,
    stride_cs,
    stride_cg,
    stride_bb,
    stride_bs,
    stride_bg,
    G: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_IEEE: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    bc = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)
    b = bc // nchunks
    c = bc % nchunks

    n_blocks_q = tl.cdiv(Q, BLOCK_N)
    m_block = pid_mn // n_blocks_q
    n_block = pid_mn % n_blocks_q
    if m_block * BLOCK_M + BLOCK_M - 1 < n_block * BLOCK_N:
        return

    m_offs = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    pos_m = c * Q + m_offs
    pos_n = c * Q + n_offs
    in_m = (m_offs < Q) & (pos_m < seqlen)
    in_n = (n_offs < Q) & (pos_n < seqlen)
    pos_m_c = tl.minimum(pos_m, seqlen - 1)
    pos_n_c = tl.minimum(pos_n, seqlen - 1)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, N, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        in_k = k_offs < N
        c_tile = tl.load(
            c_ptr + b * stride_cb + pos_m_c[:, None] * stride_cs + g * stride_cg + k_offs[None, :],
            mask=in_m[:, None] & in_k[None, :],
            other=0.0,
        )
        b_tile = tl.load(
            b_ptr + b * stride_bb + pos_n_c[:, None] * stride_bs + g * stride_bg + k_offs[None, :],
            mask=in_n[:, None] & in_k[None, :],
            other=0.0,
        )
        acc = _mm_dot(c_tile, tl.trans(b_tile), acc, USE_IEEE, DOT_DTYPE)

    cb_base = ((b * nchunks + c) * G + g) * (Q * Q)
    tl.store(
        cb_ptr + cb_base + m_offs[:, None] * Q + n_offs[None, :],
        acc.to(cb_ptr.dtype.element_ty),
        mask=(m_offs[:, None] < Q) & (n_offs[None, :] < Q),
    )


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "stride_xb",
        "stride_xs",
        "stride_xh",
        "stride_cb",
        "stride_cs",
        "stride_cg",
    ]
)
def _ssd_chunk_scan_fwd_kernel(
    x_ptr,
    c_ptr,
    cb_ptr,
    dt_out_ptr,
    da_cs_ptr,
    states_ptr,
    d_ptr,
    seq_idx_ptr,
    out_ptr,
    seqlen,
    nchunks,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    stride_cg,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K_N: tl.constexpr,
    BLOCK_K_Q: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_IEEE: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    bc = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    b = bc // nchunks
    c = bc % nchunks
    g = h // HPG

    n_blocks_p = tl.cdiv(P, BLOCK_N)
    m_block = pid_mn // n_blocks_p
    n_block = pid_mn % n_blocks_p
    m_offs = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    pos_m = c * Q + m_offs
    in_m = (m_offs < Q) & (pos_m < seqlen)
    in_n = n_offs < P
    pos_m_c = tl.minimum(pos_m, seqlen - 1)

    chunk_base = ((b * H + h) * nchunks + c) * Q
    state_base = ((b * H + h) * nchunks + c) * (P * N)
    cb_base = ((b * nchunks + c) * G + g) * (Q * Q)

    da_cs_m = tl.load(da_cs_ptr + chunk_base + m_offs, mask=m_offs < Q, other=0.0)
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + b * seqlen + pos_m_c)
        seq_start = tl.load(seq_idx_ptr + b * seqlen + c * Q)
        same_start = in_m & (seq_m == seq_start)
    else:
        same_start = in_m

    acc_off = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, N, BLOCK_K_N):
        k_offs = k_start + tl.arange(0, BLOCK_K_N)
        in_k = k_offs < N
        c_tile = tl.load(
            c_ptr + b * stride_cb + pos_m_c[:, None] * stride_cs + g * stride_cg + k_offs[None, :],
            mask=same_start[:, None] & in_k[None, :],
            other=0.0,
        )
        s_tile = tl.load(
            states_ptr + state_base + n_offs[:, None] * N + k_offs[None, :],
            mask=in_n[:, None] & in_k[None, :],
            other=0.0,
        )
        acc_off = _mm_dot(c_tile, tl.trans(s_tile), acc_off, USE_IEEE, DOT_DTYPE)
    scale_off = tl.where(same_start, tl.exp(tl.where(same_start, da_cs_m.to(tl.float32), 0.0)), 0.0)
    acc = acc_off * scale_off[:, None]

    d_val = tl.load(d_ptr + h).to(tl.float32)
    max_k = tl.minimum(Q, m_block * BLOCK_M + BLOCK_M)
    for k_start in range(0, max_k, BLOCK_K_Q):
        k_offs = k_start + tl.arange(0, BLOCK_K_Q)
        pos_k = c * Q + k_offs
        in_k = (k_offs < Q) & (pos_k < seqlen)
        pos_k_c = tl.minimum(pos_k, seqlen - 1)
        causal_base = in_m[:, None] & in_k[None, :] & (m_offs[:, None] >= k_offs[None, :])

        cb_tile = tl.load(
            cb_ptr + cb_base + m_offs[:, None] * Q + k_offs[None, :],
            mask=causal_base,
            other=0.0,
        ).to(tl.float32)
        da_cs_k = tl.load(da_cs_ptr + chunk_base + k_offs, mask=k_offs < Q, other=0.0)
        dt_k = tl.load(dt_out_ptr + chunk_base + k_offs, mask=k_offs < Q, other=0.0)
        causal = causal_base
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + b * seqlen + pos_k_c)
            causal = causal & (seq_m[:, None] == seq_k[None, :])
        decay = tl.where(
            causal, tl.exp(tl.where(causal, (da_cs_m[:, None] - da_cs_k[None, :]).to(tl.float32), 0.0)), 0.0
        )
        m_tile = cb_tile * decay * dt_k[None, :]

        x_k = tl.load(
            x_ptr + b * stride_xb + pos_k_c[:, None] * stride_xs + h * stride_xh + n_offs[None, :],
            mask=in_k[:, None] & in_n[None, :],
            other=0.0,
        )
        acc = _mm_dot(m_tile, x_k, acc, USE_IEEE, DOT_DTYPE)
        if BLOCK_M == BLOCK_K_Q and k_start == m_block * BLOCK_M:
            acc += d_val * x_k.to(tl.float32)

    if BLOCK_M != BLOCK_K_Q:
        x_m = tl.load(
            x_ptr + b * stride_xb + pos_m_c[:, None] * stride_xs + h * stride_xh + n_offs[None, :],
            mask=in_m[:, None] & in_n[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += d_val * x_m

    tl.store(
        out_ptr + ((b * seqlen + pos_m_c[:, None]) * H + h) * P + n_offs[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=in_m[:, None] & in_n[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "stride_dyb",
        "stride_dys",
        "stride_dyh",
        "stride_cb",
        "stride_cs",
        "stride_cg",
    ]
)
def _ssd_chunk_scan_bwd_dstates_kernel(
    dout_ptr,
    c_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dstates_ptr,
    seqlen,
    nchunks,
    stride_dyb,
    stride_dys,
    stride_dyh,
    stride_cb,
    stride_cs,
    stride_cg,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_IEEE: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
):
    pid_pn = tl.program_id(0)
    bc = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    b = bc // nchunks
    c = bc % nchunks
    g = h // HPG

    n_blocks_n = tl.cdiv(N, BLOCK_N)
    p_offs = (pid_pn // n_blocks_n) * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = (pid_pn % n_blocks_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    in_p = p_offs < P
    in_n = n_offs < N
    chunk_base = ((b * H + h) * nchunks + c) * Q

    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + b * seqlen + c * Q)

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, Q, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        pos = c * Q + k_offs
        in_k = (k_offs < Q) & (pos < seqlen)
        pos_c = tl.minimum(pos, seqlen - 1)

        da_cs_k = tl.load(da_cs_ptr + chunk_base + k_offs, mask=k_offs < Q, other=0.0).to(tl.float32)
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + b * seqlen + pos_c)
            active_k = in_k & (seq_k == seq_start)
        else:
            active_k = in_k
        scale_k = tl.where(active_k, tl.exp(tl.where(active_k, da_cs_k, 0.0)), 0.0)

        dy_k = tl.load(
            dout_ptr + b * stride_dyb + pos_c[:, None] * stride_dys + h * stride_dyh + p_offs[None, :],
            mask=active_k[:, None] & in_p[None, :],
            other=0.0,
        ).to(tl.float32)
        c_k = tl.load(
            c_ptr + b * stride_cb + pos_c[:, None] * stride_cs + g * stride_cg + n_offs[None, :],
            mask=active_k[:, None] & in_n[None, :],
            other=0.0,
        )
        acc = _mm_dot(tl.trans(dy_k * scale_k[:, None]), c_k, acc, USE_IEEE, DOT_DTYPE)

    state_base = ((b * H + h) * nchunks + c) * (P * N)
    tl.store(
        dstates_ptr + state_base + p_offs[:, None] * N + n_offs[None, :],
        acc.to(dstates_ptr.dtype.element_ty),
        mask=in_p[:, None] & in_n[None, :],
    )


@triton.jit(do_not_specialize=["seqlen", "nchunks"])
def _ssd_state_passing_bwd_kernel(
    states_ptr,
    dstates_in_ptr,
    dstates_out_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dfinal_ptr,
    dinit_ptr,
    dda_cs_scale_partial_ptr,
    seqlen,
    nchunks,
    H: tl.constexpr,
    D_SIZE: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EXACT_D: tl.constexpr,
    N_D_BLOCKS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_DFINAL_STATES: tl.constexpr,
    HAS_DINIT_STATES: tl.constexpr,
):
    d_block = tl.program_id(0).to(tl.int64)
    d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    b = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    in_d = d_offs < D_SIZE
    head_base = b * H + h

    if HAS_DFINAL_STATES:
        dstate_out = tl.load(dfinal_ptr + head_base * D_SIZE + d_offs, mask=in_d, other=0.0).to(tl.float32)
    else:
        dstate_out = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for step in tl.range(0, nchunks, num_stages=4):
        c_i64 = nchunks - 1 - step + (b * 0)
        state_off = (head_base * nchunks + c_i64) * D_SIZE + d_offs
        if EXACT_D:
            dstates_y = tl.load(dstates_in_ptr + state_off).to(tl.float32)
            state_in = tl.load(states_ptr + state_off).to(tl.float32)
            tl.store(dstates_out_ptr + state_off, dstate_out.to(dstates_out_ptr.dtype.element_ty))
        else:
            dstates_y = tl.load(dstates_in_ptr + state_off, mask=in_d, other=0.0).to(tl.float32)
            state_in = tl.load(states_ptr + state_off, mask=in_d, other=0.0).to(tl.float32)
            tl.store(dstates_out_ptr + state_off, dstate_out.to(dstates_out_ptr.dtype.element_ty), mask=in_d)

        if HAS_SEQ_IDX:
            c_start = c_i64 * Q
            c_end = tl.minimum((c_i64 + 1) * Q - 1, seqlen - 1)
            s_start = tl.load(seq_idx_ptr + b * seqlen + c_start)
            s_end = tl.load(seq_idx_ptr + b * seqlen + c_end)
            same_whole = s_start == s_end
        else:
            same_whole = True

        da_cs_last = tl.load(da_cs_ptr + (head_base * nchunks + c_i64) * Q + (Q - 1)).to(tl.float32)
        decay = tl.where(same_whole, tl.exp(tl.where(same_whole, da_cs_last, 0.0)), 0.0)
        scale_grad = tl.sum(tl.where(in_d, dstate_out * decay * state_in, 0.0), axis=0)
        tl.store(
            dda_cs_scale_partial_ptr + (head_base * nchunks + c_i64) * N_D_BLOCKS + d_block,
            scale_grad,
        )

        dstate_in_total = dstates_y + decay * dstate_out
        if c_i64 > 0:
            if HAS_SEQ_IDX:
                s_prev = tl.load(seq_idx_ptr + b * seqlen + tl.maximum(c_i64 * Q - 1, 0))
                dstate_out = tl.where(s_start == s_prev, dstate_in_total, 0.0)
            else:
                dstate_out = dstate_in_total
        else:
            if HAS_DINIT_STATES:
                tl.store(
                    dinit_ptr + head_base * D_SIZE + d_offs,
                    dstate_in_total.to(dinit_ptr.dtype.element_ty),
                    mask=in_d,
                )


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "stride_dyb",
        "stride_dys",
        "stride_dyh",
        "stride_xb",
        "stride_xs",
        "stride_xh",
    ]
)
def _ssd_chunk_scan_bwd_dcb_kernel(
    dout_ptr,
    x_ptr,
    cb_ptr,
    dt_out_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dcb_ptr,
    diag_col_partial_ptr,
    dda_cs_pos_partial_ptr,
    seqlen,
    nchunks,
    stride_dyb,
    stride_dys,
    stride_dyh,
    stride_xb,
    stride_xs,
    stride_xh,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    Q: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    N_BLOCKS_Q: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_IEEE: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    bc = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)
    b = bc // nchunks
    c = bc % nchunks

    m_block = pid_mn // N_BLOCKS_Q
    n_block = pid_mn % N_BLOCKS_Q
    if m_block * BLOCK_M + BLOCK_M - 1 < n_block * BLOCK_N:
        return

    m_offs = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    pos_m = c * Q + m_offs
    pos_n = c * Q + n_offs
    in_m = (m_offs < Q) & (pos_m < seqlen)
    in_n = (n_offs < Q) & (pos_n < seqlen)
    pos_m_c = tl.minimum(pos_m, seqlen - 1)
    pos_n_c = tl.minimum(pos_n, seqlen - 1)

    causal = in_m[:, None] & in_n[None, :] & (m_offs[:, None] >= n_offs[None, :])
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + b * seqlen + pos_m_c)
        seq_n = tl.load(seq_idx_ptr + b * seqlen + pos_n_c)
        causal = causal & (seq_m[:, None] == seq_n[None, :])

    cb_base = ((b * nchunks + c) * G + g) * (Q * Q)
    cb_mn = tl.load(
        cb_ptr + cb_base + m_offs[:, None] * Q + n_offs[None, :],
        mask=causal,
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    m_block_i64 = m_block + (b * 0)
    n_block_i64 = n_block + (b * 0)
    for h_local in range(0, HPG):
        h = g * HPG + h_local
        chunk_base = ((b * H + h) * nchunks + c) * Q
        da_cs_m = tl.load(da_cs_ptr + chunk_base + m_offs, mask=m_offs < Q, other=0.0)
        da_cs_n = tl.load(da_cs_ptr + chunk_base + n_offs, mask=n_offs < Q, other=0.0)
        dt_n = tl.load(dt_out_ptr + chunk_base + n_offs, mask=n_offs < Q, other=0.0)

        p_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for p_start in range(0, P, BLOCK_P):
            p_offs = p_start + tl.arange(0, BLOCK_P)
            in_p = p_offs < P
            dy_m = tl.load(
                dout_ptr + b * stride_dyb + pos_m_c[:, None] * stride_dys + h * stride_dyh + p_offs[None, :],
                mask=in_m[:, None] & in_p[None, :],
                other=0.0,
            )
            x_n = tl.load(
                x_ptr + b * stride_xb + pos_n_c[:, None] * stride_xs + h * stride_xh + p_offs[None, :],
                mask=in_n[:, None] & in_p[None, :],
                other=0.0,
            )
            p_acc = _mm_dot(dy_m, tl.trans(x_n), p_acc, USE_IEEE, DOT_DTYPE)

        decay = tl.where(
            causal, tl.exp(tl.where(causal, (da_cs_m[:, None] - da_cs_n[None, :]).to(tl.float32), 0.0)), 0.0
        )
        p_decay = p_acc * decay
        acc += p_decay * dt_n[None, :]

        # Emit diagonal row/column reductions from the already-computed dy @ x^T tile so dx_ddt avoids recomputing it.
        t_mn = cb_mn * p_decay
        partial_head_base = ((b * H + h) * nchunks + c) * (N_BLOCKS_Q * Q)
        tl.store(
            diag_col_partial_ptr + partial_head_base + m_block_i64 * Q + n_offs,
            tl.sum(t_mn, axis=0),
            mask=n_offs < Q,
        )
        tl.store(
            dda_cs_pos_partial_ptr + partial_head_base + n_block_i64 * Q + m_offs,
            tl.sum(t_mn * dt_n[None, :], axis=1),
            mask=m_offs < Q,
        )

    tl.store(
        dcb_ptr + cb_base + m_offs[:, None] * Q + n_offs[None, :],
        acc.to(dcb_ptr.dtype.element_ty),
        mask=(m_offs[:, None] < Q) & (n_offs[None, :] < Q),
    )


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "stride_dyb",
        "stride_dys",
        "stride_dyh",
        "stride_xb",
        "stride_xs",
        "stride_xh",
        "stride_bb",
        "stride_bs",
        "stride_bg",
        "stride_cb",
        "stride_cs",
        "stride_cg",
    ]
)
def _ssd_chunk_scan_bwd_dx_ddt_kernel(
    dout_ptr,
    x_ptr,
    b_ptr,
    c_ptr,
    cb_ptr,
    dt_out_ptr,
    da_cs_ptr,
    states_ptr,
    dchunk_states_ptr,
    d_ptr,
    seq_idx_ptr,
    diag_col_partial_ptr,
    dda_cs_pos_partial_ptr,
    dx_ptr,
    ddt_ptr,
    dda_cs_ptr,
    dda_cs_last_vec_ptr,
    dd_partial_ptr,
    seqlen,
    nchunks,
    stride_dyb,
    stride_dys,
    stride_dyh,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_bb,
    stride_bs,
    stride_bg,
    stride_cb,
    stride_cs,
    stride_cg,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    P_PAD: tl.constexpr,
    N_M_BLOCKS: tl.constexpr,
    BLOCK_Q_DCB: tl.constexpr,
    N_BLOCKS_Q_DCB: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_IEEE: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
):
    m_block_i32 = tl.program_id(0)
    m_block = m_block_i32.to(tl.int64)
    bc = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    b = bc // nchunks
    c = bc % nchunks
    g = h // HPG

    s_offs = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    p_offs = tl.arange(0, P_PAD)
    pos_s = c * Q + s_offs
    in_s = (s_offs < Q) & (pos_s < seqlen)
    in_p = p_offs < P
    pos_s_c = tl.minimum(pos_s, seqlen - 1)

    chunk_base = ((b * H + h) * nchunks + c) * Q
    state_base = ((b * H + h) * nchunks + c) * (P * N)
    cb_base = ((b * nchunks + c) * G + g) * (Q * Q)
    partial_base = ((b * H + h) * nchunks + c) * N_M_BLOCKS + m_block

    da_cs_s = tl.load(da_cs_ptr + chunk_base + s_offs, mask=s_offs < Q, other=0.0)
    dt_s = tl.load(dt_out_ptr + chunk_base + s_offs, mask=s_offs < Q, other=0.0)

    if HAS_SEQ_IDX:
        seq_s = tl.load(seq_idx_ptr + b * seqlen + pos_s_c)
        seq_start = tl.load(seq_idx_ptr + b * seqlen + c * Q)
        end_pos = tl.minimum((c + 1) * Q - 1, seqlen - 1)
        seq_end = tl.load(seq_idx_ptr + b * seqlen + end_pos)
        same_start = in_s & (seq_s == seq_start)
        same_end = in_s & (seq_s == seq_end)
    else:
        same_start = in_s
        same_end = in_s

    dx_diag_acc = tl.zeros((BLOCK_M, P_PAD), dtype=tl.float32)

    # 1. Diagonal dx_diag (l >= s). Diagonal ddt and ddA_cs sums are reused from _ssd_chunk_scan_bwd_dcb_kernel.
    l_base = (m_block_i32 * BLOCK_M) // BLOCK_K * BLOCK_K
    for l_start in range(l_base, Q, BLOCK_K):
        l_offs = l_start + tl.arange(0, BLOCK_K)
        pos_l = c * Q + l_offs
        in_l = (l_offs < Q) & (pos_l < seqlen)
        pos_l_c = tl.minimum(pos_l, seqlen - 1)
        causal_ls_base = in_s[:, None] & in_l[None, :] & (l_offs[None, :] >= s_offs[:, None])

        cb_ls = tl.load(
            cb_ptr + cb_base + l_offs[:, None] * Q + s_offs[None, :],
            mask=in_l[:, None] & in_s[None, :] & (l_offs[:, None] >= s_offs[None, :]),
            other=0.0,
        ).to(tl.float32)
        cb_sl = tl.trans(cb_ls)
        da_cs_l = tl.load(da_cs_ptr + chunk_base + l_offs, mask=l_offs < Q, other=0.0)
        dy_l = tl.load(
            dout_ptr + b * stride_dyb + pos_l_c[:, None] * stride_dys + h * stride_dyh + p_offs[None, :],
            mask=in_l[:, None] & in_p[None, :],
            other=0.0,
        )

        causal_ls = causal_ls_base
        if HAS_SEQ_IDX:
            seq_l = tl.load(seq_idx_ptr + b * seqlen + pos_l_c)
            causal_ls = causal_ls & (seq_s[:, None] == seq_l[None, :])
        decay_ls = tl.where(
            causal_ls, tl.exp(tl.where(causal_ls, (da_cs_l[None, :] - da_cs_s[:, None]).to(tl.float32), 0.0)), 0.0
        )
        w_sl = cb_sl * decay_ls
        dx_diag_acc = _mm_dot(w_sl, dy_l, dx_diag_acc, USE_IEEE, DOT_DTYPE)

    dx_acc = dt_s[:, None] * dx_diag_acc

    # 2. Reduce diagonal column/row partial sums emitted by _ssd_chunk_scan_bwd_dcb_kernel.
    q_blk_dcb = (m_block_i32 * BLOCK_M) // BLOCK_Q_DCB
    partial_head_base = ((b * H + h) * nchunks + c) * (N_BLOCKS_Q_DCB * Q)
    diag_col_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for l_blk in range(q_blk_dcb, N_BLOCKS_Q_DCB):
        l_blk_i64 = l_blk + (b * 0)
        diag_col_sum += tl.load(
            diag_col_partial_ptr + partial_head_base + l_blk_i64 * Q + s_offs, mask=s_offs < Q, other=0.0
        )
    dda_cs_pos = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k_blk in range(0, q_blk_dcb + 1):
        k_blk_i64 = k_blk + (b * 0)
        dda_cs_pos += tl.load(
            dda_cs_pos_partial_ptr + partial_head_base + k_blk_i64 * Q + s_offs, mask=s_offs < Q, other=0.0
        )
    ddt_acc = diag_col_sum
    dda_cs_acc = dda_cs_pos - dt_s * diag_col_sum

    # 3. Off-diagonal y_off -> positive ddA_cs[s] (separate from x_proj to cut register pressure).
    y_off_no_exp = tl.zeros((BLOCK_M, P_PAD), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        in_n = n_offs < N
        c_tile = tl.load(
            c_ptr + b * stride_cb + pos_s_c[:, None] * stride_cs + g * stride_cg + n_offs[None, :],
            mask=same_start[:, None] & in_n[None, :],
            other=0.0,
        )
        s_tile = tl.load(
            states_ptr + state_base + p_offs[:, None] * N + n_offs[None, :],
            mask=in_p[:, None] & in_n[None, :],
            other=0.0,
        )
        y_off_no_exp = _mm_dot(c_tile, tl.trans(s_tile), y_off_no_exp, USE_IEEE, DOT_DTYPE)

    dy_f = tl.load(
        dout_ptr + b * stride_dyb + pos_s_c[:, None] * stride_dys + h * stride_dyh + p_offs[None, :],
        mask=in_s[:, None] & in_p[None, :],
        other=0.0,
    ).to(tl.float32)
    dda_cs_acc += tl.where(
        same_start,
        tl.exp(tl.where(same_start, da_cs_s.to(tl.float32), 0.0)) * tl.sum(dy_f * y_off_no_exp, axis=1),
        0.0,
    )

    # 4. Chunk-state S_chunk -> dx, ddt, ddA_cs, ddA_cs_last.
    x_proj = tl.zeros((BLOCK_M, P_PAD), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        in_n = n_offs < N
        b_tile = tl.load(
            b_ptr + b * stride_bb + pos_s_c[:, None] * stride_bs + g * stride_bg + n_offs[None, :],
            mask=same_end[:, None] & in_n[None, :],
            other=0.0,
        )
        ds_tile = tl.load(
            dchunk_states_ptr + state_base + p_offs[:, None] * N + n_offs[None, :],
            mask=in_p[:, None] & in_n[None, :],
            other=0.0,
        )
        x_proj = _mm_dot(b_tile, tl.trans(ds_tile), x_proj, USE_IEEE, DOT_DTYPE)

    x_f = tl.load(
        x_ptr + b * stride_xb + pos_s_c[:, None] * stride_xs + h * stride_xh + p_offs[None, :],
        mask=in_s[:, None] & in_p[None, :],
        other=0.0,
    ).to(tl.float32)
    da_cs_last = tl.load(da_cs_ptr + chunk_base + (Q - 1))
    scale_cs = tl.where(same_end, tl.exp(tl.where(same_end, (da_cs_last - da_cs_s).to(tl.float32), 0.0)), 0.0)
    dx_acc += (dt_s * scale_cs)[:, None] * x_proj
    cs_dot = scale_cs * tl.sum(x_f * x_proj, axis=1)
    ddt_acc += cs_dot
    cs_grad = dt_s * cs_dot
    dda_cs_acc -= cs_grad
    tl.store(dda_cs_last_vec_ptr + chunk_base + s_offs, tl.where(in_s, cs_grad, 0.0), mask=s_offs < Q)

    # 5. Skip connection D[h].
    d_val = tl.load(d_ptr + h).to(tl.float32)
    dx_acc += d_val * dy_f
    tl.store(dd_partial_ptr + partial_base, tl.sum(dy_f * x_f))

    tl.store(
        dx_ptr + ((b * seqlen + pos_s_c[:, None]) * H + h) * P + p_offs[None, :],
        dx_acc.to(dx_ptr.dtype.element_ty),
        mask=in_s[:, None] & in_p[None, :],
    )
    tl.store(ddt_ptr + chunk_base + s_offs, tl.where(in_s, ddt_acc, 0.0), mask=s_offs < Q)
    tl.store(dda_cs_ptr + chunk_base + s_offs, tl.where(in_s, dda_cs_acc, 0.0), mask=s_offs < Q)


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "nchunks",
        "stride_bb",
        "stride_bs",
        "stride_bg",
        "stride_cb",
        "stride_cs",
        "stride_cg",
        "stride_dyb",
        "stride_dys",
        "stride_dyh",
        "stride_xb",
        "stride_xs",
        "stride_xh",
    ]
)
def _ssd_chunk_scan_bwd_dc_db_kernel(
    dcb_ptr,
    b_ptr,
    c_ptr,
    dout_ptr,
    x_ptr,
    states_ptr,
    dchunk_states_ptr,
    da_cs_ptr,
    dt_out_ptr,
    seq_idx_ptr,
    dc_ptr,
    db_ptr,
    seqlen,
    nchunks,
    stride_bb,
    stride_bs,
    stride_bg,
    stride_cb,
    stride_cs,
    stride_cg,
    stride_dyb,
    stride_dys,
    stride_dyh,
    stride_xb,
    stride_xs,
    stride_xh,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_IEEE: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    bc = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)
    b = bc // nchunks
    c = bc % nchunks

    n_blocks_n = tl.cdiv(N, BLOCK_N)
    m_block = pid_mn // n_blocks_n
    m_offs = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = (pid_mn % n_blocks_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    pos_m = c * Q + m_offs
    in_m = (m_offs < Q) & (pos_m < seqlen)
    in_n = n_offs < N
    pos_m_c = tl.minimum(pos_m, seqlen - 1)
    dcb_base = ((b * nchunks + c) * G + g) * (Q * Q)

    dc_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    db_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_block in range(0, m_block + 1):
        k_offs = k_block * BLOCK_M + tl.arange(0, BLOCK_M)
        pos_k = c * Q + k_offs
        in_k = (k_offs < Q) & (pos_k < seqlen)
        pos_k_c = tl.minimum(pos_k, seqlen - 1)
        dcb_tile = tl.load(
            dcb_ptr + dcb_base + m_offs[:, None] * Q + k_offs[None, :],
            mask=in_m[:, None] & in_k[None, :] & (m_offs[:, None] >= k_offs[None, :]),
            other=0.0,
        )
        b_k = tl.load(
            b_ptr + b * stride_bb + pos_k_c[:, None] * stride_bs + g * stride_bg + n_offs[None, :],
            mask=in_k[:, None] & in_n[None, :],
            other=0.0,
        )
        dc_acc = _mm_dot(dcb_tile, b_k, dc_acc, USE_IEEE, DOT_DTYPE)

    n_blocks_q = tl.cdiv(Q, BLOCK_M)
    for l_block in range(m_block, n_blocks_q):
        l_offs = l_block * BLOCK_M + tl.arange(0, BLOCK_M)
        pos_l = c * Q + l_offs
        in_l = (l_offs < Q) & (pos_l < seqlen)
        pos_l_c = tl.minimum(pos_l, seqlen - 1)
        dcb_lm = tl.load(
            dcb_ptr + dcb_base + l_offs[:, None] * Q + m_offs[None, :],
            mask=in_l[:, None] & in_m[None, :] & (l_offs[:, None] >= m_offs[None, :]),
            other=0.0,
        )
        c_l = tl.load(
            c_ptr + b * stride_cb + pos_l_c[:, None] * stride_cs + g * stride_cg + n_offs[None, :],
            mask=in_l[:, None] & in_n[None, :],
            other=0.0,
        )
        db_acc = _mm_dot(tl.trans(dcb_lm), c_l, db_acc, USE_IEEE, DOT_DTYPE)

    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + b * seqlen + pos_m_c)
        seq_start = tl.load(seq_idx_ptr + b * seqlen + c * Q)
        end_pos = tl.minimum((c + 1) * Q - 1, seqlen - 1)
        seq_end = tl.load(seq_idx_ptr + b * seqlen + end_pos)
        same_start = in_m & (seq_m == seq_start)
        same_end = in_m & (seq_m == seq_end)
    else:
        same_start = in_m
        same_end = in_m

    for h_local in range(0, HPG):
        h = g * HPG + h_local
        chunk_base = ((b * H + h) * nchunks + c) * Q
        state_base = ((b * H + h) * nchunks + c) * (P * N)
        da_cs_m = tl.load(da_cs_ptr + chunk_base + m_offs, mask=m_offs < Q, other=0.0)
        da_cs_last = tl.load(da_cs_ptr + chunk_base + (Q - 1))
        dt_m = tl.load(dt_out_ptr + chunk_base + m_offs, mask=m_offs < Q, other=0.0)
        scale_c = tl.where(same_start, tl.exp(tl.where(same_start, da_cs_m.to(tl.float32), 0.0)), 0.0)
        scale_b = tl.where(
            same_end, dt_m * tl.exp(tl.where(same_end, (da_cs_last - da_cs_m).to(tl.float32), 0.0)), 0.0
        )

        for p_start in range(0, P, BLOCK_P):
            p_offs = p_start + tl.arange(0, BLOCK_P)
            in_p = p_offs < P

            dy_m = tl.load(
                dout_ptr + b * stride_dyb + pos_m_c[:, None] * stride_dys + h * stride_dyh + p_offs[None, :],
                mask=same_start[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.float32)
            s_tile = tl.load(
                states_ptr + state_base + p_offs[:, None] * N + n_offs[None, :],
                mask=in_p[:, None] & in_n[None, :],
                other=0.0,
            )
            dc_acc = _mm_dot(dy_m * scale_c[:, None], s_tile, dc_acc, USE_IEEE, DOT_DTYPE)

            x_m = tl.load(
                x_ptr + b * stride_xb + pos_m_c[:, None] * stride_xs + h * stride_xh + p_offs[None, :],
                mask=same_end[:, None] & in_p[None, :],
                other=0.0,
            ).to(tl.float32)
            ds_tile = tl.load(
                dchunk_states_ptr + state_base + p_offs[:, None] * N + n_offs[None, :],
                mask=in_p[:, None] & in_n[None, :],
                other=0.0,
            )
            db_acc = _mm_dot(x_m * scale_b[:, None], ds_tile, db_acc, USE_IEEE, DOT_DTYPE)

    out_base = ((b * seqlen + pos_m_c[:, None]) * G + g) * N + n_offs[None, :]
    tl.store(dc_ptr + out_base, dc_acc.to(dc_ptr.dtype.element_ty), mask=in_m[:, None] & in_n[None, :])
    tl.store(db_ptr + out_base, db_acc.to(db_ptr.dtype.element_ty), mask=in_m[:, None] & in_n[None, :])


@triton.jit(do_not_specialize=["dt_min", "dt_max", "seqlen", "nchunks", "stride_dtb", "stride_dts"])
def _ssd_cumsum_bwd_kernel(
    ddt_ptr,
    dda_cs_ptr,
    dda_cs_last_vec_ptr,
    dda_cs_scale_partial_ptr,
    dt_raw_ptr,
    dt_bias_ptr,
    a_ptr,
    dt_out_ptr,
    seq_idx_ptr,
    ddt_raw_ptr,
    da_partial_ptr,
    ddt_bias_partial_ptr,
    dt_min,
    dt_max,
    seqlen,
    nchunks,
    stride_dtb,
    stride_dts,
    H: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    N_D_BLOCKS: tl.constexpr,
    N_D_BLOCKS_PAD: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
):
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bc // nchunks
    c = bc % nchunks

    q_offs = tl.arange(0, Q_PAD)
    pos = c * Q + q_offs
    in_q = q_offs < Q
    valid = in_q & (pos < seqlen)
    pos_c = tl.minimum(pos, seqlen - 1)
    chunk_base = ((b * H + h) * nchunks + c) * Q
    scalar_off = (b * H + h) * nchunks + c

    dda_cs_vec = tl.load(dda_cs_ptr + chunk_base + q_offs, mask=in_q, other=0.0)
    cs_grad_vec = tl.load(dda_cs_last_vec_ptr + chunk_base + q_offs, mask=valid, other=0.0)
    d_blk_offs = tl.arange(0, N_D_BLOCKS_PAD)
    scale_partials = tl.load(
        dda_cs_scale_partial_ptr + scalar_off * N_D_BLOCKS + d_blk_offs,
        mask=d_blk_offs < N_D_BLOCKS,
        other=0.0,
    )
    extra_last = tl.sum(cs_grad_vec, axis=0) + tl.sum(scale_partials, axis=0)
    dda_cs_vec = tl.where(q_offs == (Q - 1), dda_cs_vec + extra_last, dda_cs_vec)

    if HAS_SEQ_IDX:
        s = tl.load(seq_idx_ptr + b * seqlen + pos_c)
        next_pos = tl.minimum(pos + 1, tl.minimum((c + 1) * Q - 1, seqlen - 1))
        s_next = tl.load(seq_idx_ptr + b * seqlen + next_pos)
        end_flag = ((q_offs >= Q - 1) | (valid & (s != s_next))).to(tl.int32)
        dda, _ = tl.associative_scan((dda_cs_vec, end_flag), axis=0, combine_fn=_seg_cumsum_combine, reverse=True)
    else:
        dda = tl.cumsum(dda_cs_vec, axis=0, reverse=True)

    dda = tl.where(valid, dda, 0.0)
    dt_clamped = tl.load(dt_out_ptr + chunk_base + q_offs, mask=valid, other=0.0)
    tl.store(da_partial_ptr + scalar_off, tl.sum(dda * dt_clamped, axis=0))

    ddt_val = tl.load(ddt_ptr + chunk_base + q_offs, mask=valid, other=0.0)
    a_val = tl.load(a_ptr + h).to(tl.float32)
    ddt_clamped = ddt_val + dda * a_val

    dt_raw = tl.load(dt_raw_ptr + b * stride_dtb + pos_c * stride_dts + h, mask=valid, other=0.0)
    dt_b = tl.load(dt_bias_ptr + h).to(dt_raw.dtype)
    dt_pre = (dt_raw + dt_b).to(tl.float32)
    if DT_SOFTPLUS:
        dt_soft = tl.where(
            dt_pre > _SOFTPLUS_THRESHOLD, dt_pre, tl.log(1.0 + tl.exp(tl.minimum(dt_pre, _SOFTPLUS_THRESHOLD)))
        )
        in_bounds = (dt_soft >= dt_min) & (dt_soft <= dt_max)
        softplus_grad = tl.sigmoid(dt_pre)
    else:
        in_bounds = (dt_pre >= dt_min) & (dt_pre <= dt_max)
        softplus_grad = 1.0

    ddt_raw_val = tl.where(valid & in_bounds, ddt_clamped * softplus_grad, 0.0)
    tl.store(ddt_raw_ptr + (b * seqlen + pos_c) * H + h, ddt_raw_val.to(ddt_raw_ptr.dtype.element_ty), mask=valid)
    tl.store(ddt_bias_partial_ptr + scalar_off, tl.sum(ddt_raw_val, axis=0))


def _ensure_inner_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _tile_sizes(head_dim: int, state_size: int, chunk_size: int) -> tuple[int, int, int, int, int, int]:
    p_pad = max(_MIN_DOT_SIZE, triton.next_power_of_2(head_dim))
    q_pad = max(2, triton.next_power_of_2(chunk_size))
    block_p = min(64, p_pad)
    block_n = min(64, max(_MIN_DOT_SIZE, triton.next_power_of_2(state_size)))
    block_q = min(64, max(_MIN_DOT_SIZE, q_pad))
    bwd_block_m = min(32, block_q) if p_pad > 64 else block_q
    return p_pad, q_pad, block_p, block_n, block_q, bwd_block_m


class _MambaSSDChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_min: float,
        dt_max: float,
        return_final_states: bool,
    ):
        batch, seqlen, n_heads, head_dim = hidden_states.shape
        _, _, n_groups, state_size = B.shape
        heads_per_group = n_heads // n_groups
        nchunks = math.ceil(seqlen / chunk_size)

        ctx_b_dtype, ctx_c_dtype = B.dtype, C.dtype
        hidden_states = _ensure_inner_contiguous(hidden_states)
        dt = _ensure_inner_contiguous(dt)
        B = _ensure_inner_contiguous(B.to(hidden_states.dtype))
        C = _ensure_inner_contiguous(C.to(hidden_states.dtype))
        a_fp32 = A if (A.is_contiguous() and A.dtype == torch.float32) else A.contiguous().float()
        d_fp32 = D if (D.is_contiguous() and D.dtype == torch.float32) else D.contiguous().float()
        dt_bias_d = (
            dt_bias if (dt_bias.is_contiguous() and dt_bias.dtype == dt.dtype) else dt_bias.contiguous().to(dt.dtype)
        )
        init_contig = initial_states.contiguous() if initial_states is not None else None
        seq_contig = seq_idx.contiguous() if seq_idx is not None else None

        has_seq = seq_contig is not None
        has_init = init_contig is not None
        use_ieee = hidden_states.dtype == torch.float32
        dot_dtype = _triton_dot_dtype(hidden_states.dtype)

        _, q_pad, block_p, block_n, block_q, _ = _tile_sizes(head_dim, state_size, chunk_size)
        gemm_warps = 4
        dev = hidden_states.device
        dt_out = torch.empty((batch, n_heads, nchunks, chunk_size), device=dev, dtype=torch.float32)
        da_cs = torch.empty(
            (batch, n_heads, nchunks, chunk_size), device=dev, dtype=torch.float64 if use_ieee else torch.float32
        )
        chunk_states = torch.empty(
            (batch, n_heads, nchunks, head_dim, state_size), device=dev, dtype=hidden_states.dtype
        )
        states = torch.empty((batch, n_heads, nchunks, head_dim, state_size), device=dev, dtype=hidden_states.dtype)
        cb = torch.empty((batch, nchunks, n_groups, chunk_size, chunk_size), device=dev, dtype=hidden_states.dtype)
        out = torch.empty((batch, seqlen, n_heads, head_dim), device=dev, dtype=hidden_states.dtype)
        final_states = (
            torch.empty((batch, n_heads, head_dim, state_size), device=dev, dtype=torch.float32)
            if return_final_states
            else None
        )

        seq_ptr = seq_contig if has_seq else out
        init_ptr = init_contig if has_init else out
        final_ptr = final_states if return_final_states else out

        _ssd_cumsum_fwd_kernel[(batch * nchunks, n_heads)](
            dt,
            dt_bias_d,
            a_fp32,
            seq_ptr,
            dt_out,
            da_cs,
            dt_min,
            dt_max,
            seqlen,
            nchunks,
            dt.stride(0),
            dt.stride(1),
            H=n_heads,
            Q=chunk_size,
            Q_PAD=q_pad,
            DT_SOFTPLUS=dt_softplus,
            HAS_SEQ_IDX=has_seq,
            DA_FP64=use_ieee,
        )

        grid_state = (triton.cdiv(head_dim, block_p) * triton.cdiv(state_size, block_n), batch * nchunks, n_heads)
        _ssd_chunk_state_fwd_kernel[grid_state](
            hidden_states,
            B,
            dt_out,
            da_cs,
            seq_ptr,
            chunk_states,
            seqlen,
            nchunks,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            H=n_heads,
            P=head_dim,
            N=state_size,
            Q=chunk_size,
            HPG=heads_per_group,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            BLOCK_K=block_q,
            HAS_SEQ_IDX=has_seq,
            USE_IEEE=use_ieee,
            DOT_DTYPE=dot_dtype,
            num_warps=gemm_warps,
            num_stages=3,
        )

        d_size = head_dim * state_size
        block_d = min(1024, max(16, triton.next_power_of_2(d_size)))
        _ssd_state_passing_fwd_kernel[(triton.cdiv(d_size, block_d), batch, n_heads)](
            chunk_states,
            states,
            da_cs,
            seq_ptr,
            init_ptr,
            final_ptr,
            seqlen,
            nchunks,
            H=n_heads,
            D_SIZE=d_size,
            Q=chunk_size,
            BLOCK_D=block_d,
            EXACT_D=(d_size % block_d == 0),
            HAS_SEQ_IDX=has_seq,
            HAS_INIT_STATES=has_init,
            HAS_FINAL_STATES=return_final_states,
            num_warps=4,
        )
        del chunk_states

        grid_cb = (triton.cdiv(chunk_size, block_q) * triton.cdiv(chunk_size, block_q), batch * nchunks, n_groups)
        _ssd_bmm_cb_fwd_kernel[grid_cb](
            C,
            B,
            cb,
            seqlen,
            nchunks,
            C.stride(0),
            C.stride(1),
            C.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            G=n_groups,
            N=state_size,
            Q=chunk_size,
            BLOCK_M=block_q,
            BLOCK_N=block_q,
            BLOCK_K=block_n,
            USE_IEEE=use_ieee,
            DOT_DTYPE=dot_dtype,
            num_warps=gemm_warps,
            num_stages=3,
        )

        grid_scan = (triton.cdiv(chunk_size, block_q) * triton.cdiv(head_dim, block_p), batch * nchunks, n_heads)
        _ssd_chunk_scan_fwd_kernel[grid_scan](
            hidden_states,
            C,
            cb,
            dt_out,
            da_cs,
            states,
            d_fp32,
            seq_ptr,
            out,
            seqlen,
            nchunks,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            H=n_heads,
            G=n_groups,
            P=head_dim,
            N=state_size,
            Q=chunk_size,
            HPG=heads_per_group,
            BLOCK_M=block_q,
            BLOCK_N=block_p,
            BLOCK_K_N=block_n,
            BLOCK_K_Q=block_q,
            HAS_SEQ_IDX=has_seq,
            USE_IEEE=use_ieee,
            DOT_DTYPE=dot_dtype,
            num_warps=gemm_warps,
            num_stages=3,
        )

        ctx.save_for_backward(
            hidden_states, dt, a_fp32, B, C, d_fp32, dt_bias_d, dt_out, da_cs, states, cb, seq_contig
        )
        ctx.a_dtype = A.dtype
        ctx.d_dtype = D.dtype
        ctx.dt_bias_dtype = dt_bias.dtype
        ctx.b_dtype = ctx_b_dtype
        ctx.c_dtype = ctx_c_dtype
        ctx.init_dtype = initial_states.dtype if initial_states is not None else None
        ctx.has_init = has_init
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_min = dt_min
        ctx.dt_max = dt_max

        return (out, final_states) if return_final_states else out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor, dfinal_states: torch.Tensor | None = None):
        hidden_states, dt, a_fp32, B, C, d_fp32, dt_bias_d, dt_out, da_cs, states, cb, seq_contig = ctx.saved_tensors
        batch, seqlen, n_heads, head_dim = hidden_states.shape
        _, _, n_groups, state_size = B.shape
        heads_per_group = n_heads // n_groups
        chunk_size = ctx.chunk_size
        nchunks = math.ceil(seqlen / chunk_size)

        dout = _ensure_inner_contiguous(dout)
        dfinal_contig = dfinal_states.contiguous() if dfinal_states is not None else None
        has_seq = seq_contig is not None
        has_dfinal = dfinal_contig is not None
        has_dinit = ctx.has_init and ctx.needs_input_grad[7]
        use_ieee = hidden_states.dtype == torch.float32
        dot_dtype = _triton_dot_dtype(hidden_states.dtype)

        p_pad, q_pad, block_p, block_n, block_q, bwd_block_m = _tile_sizes(head_dim, state_size, chunk_size)
        gemm_warps = 4
        dx_warps = 4
        d_size = head_dim * state_size
        block_d = min(1024, max(16, triton.next_power_of_2(d_size)))
        n_d_blocks = triton.cdiv(d_size, block_d)
        n_m_blocks = triton.cdiv(chunk_size, bwd_block_m)
        dev = hidden_states.device

        n_blocks_q_dcb = triton.cdiv(chunk_size, block_q)
        dstates_in = torch.empty(
            (batch, n_heads, nchunks, head_dim, state_size), device=dev, dtype=hidden_states.dtype
        )
        dstates = torch.empty((batch, n_heads, nchunks, head_dim, state_size), device=dev, dtype=hidden_states.dtype)
        dcb = torch.empty((batch, nchunks, n_groups, chunk_size, chunk_size), device=dev, dtype=hidden_states.dtype)
        diag_col_partial = torch.empty(
            (batch, n_heads, nchunks, n_blocks_q_dcb, chunk_size), device=dev, dtype=torch.float32
        )
        dda_cs_pos_partial = torch.empty(
            (batch, n_heads, nchunks, n_blocks_q_dcb, chunk_size), device=dev, dtype=torch.float32
        )
        dx = torch.empty((batch, seqlen, n_heads, head_dim), device=dev, dtype=hidden_states.dtype)
        ddt = torch.empty((batch, n_heads, nchunks, chunk_size), device=dev, dtype=torch.float32)
        dda_cs = torch.empty((batch, n_heads, nchunks, chunk_size), device=dev, dtype=torch.float32)
        dda_cs_scale_partial = torch.empty((batch, n_heads, nchunks, n_d_blocks), device=dev, dtype=torch.float32)
        dda_cs_last_vec = torch.empty((batch, n_heads, nchunks, chunk_size), device=dev, dtype=torch.float32)
        dd_partial = torch.empty((batch, n_heads, nchunks, n_m_blocks), device=dev, dtype=torch.float32)
        dc = torch.empty((batch, seqlen, n_groups, state_size), device=dev, dtype=ctx.c_dtype)
        db = torch.empty((batch, seqlen, n_groups, state_size), device=dev, dtype=ctx.b_dtype)
        ddt_raw = torch.empty((batch, seqlen, n_heads), device=dev, dtype=dt.dtype)
        da_partial = torch.empty((batch, n_heads, nchunks), device=dev, dtype=torch.float32)
        ddt_bias_partial = torch.empty((batch, n_heads, nchunks), device=dev, dtype=torch.float32)
        dinit = (
            torch.empty((batch, n_heads, head_dim, state_size), device=dev, dtype=ctx.init_dtype)
            if has_dinit
            else None
        )

        seq_ptr = seq_contig if has_seq else ddt
        dfinal_ptr = dfinal_contig if has_dfinal else ddt
        dinit_ptr = dinit if has_dinit else ddt

        grid_dstates = (triton.cdiv(head_dim, block_p) * triton.cdiv(state_size, block_n), batch * nchunks, n_heads)
        _ssd_chunk_scan_bwd_dstates_kernel[grid_dstates](
            dout,
            C,
            da_cs,
            seq_ptr,
            dstates_in,
            seqlen,
            nchunks,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            H=n_heads,
            P=head_dim,
            N=state_size,
            Q=chunk_size,
            HPG=heads_per_group,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            BLOCK_K=block_q,
            HAS_SEQ_IDX=has_seq,
            USE_IEEE=use_ieee,
            DOT_DTYPE=dot_dtype,
            num_warps=gemm_warps,
            num_stages=3,
        )

        _ssd_state_passing_bwd_kernel[(n_d_blocks, batch, n_heads)](
            states,
            dstates_in,
            dstates,
            da_cs,
            seq_ptr,
            dfinal_ptr,
            dinit_ptr,
            dda_cs_scale_partial,
            seqlen,
            nchunks,
            H=n_heads,
            D_SIZE=d_size,
            Q=chunk_size,
            BLOCK_D=block_d,
            EXACT_D=(d_size % block_d == 0),
            N_D_BLOCKS=n_d_blocks,
            HAS_SEQ_IDX=has_seq,
            HAS_DFINAL_STATES=has_dfinal,
            HAS_DINIT_STATES=has_dinit,
            num_warps=4,
        )
        del dstates_in

        grid_dcb = (n_blocks_q_dcb * n_blocks_q_dcb, batch * nchunks, n_groups)
        _ssd_chunk_scan_bwd_dcb_kernel[grid_dcb](
            dout,
            hidden_states,
            cb,
            dt_out,
            da_cs,
            seq_ptr,
            dcb,
            diag_col_partial,
            dda_cs_pos_partial,
            seqlen,
            nchunks,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            H=n_heads,
            G=n_groups,
            P=head_dim,
            Q=chunk_size,
            HPG=heads_per_group,
            BLOCK_M=block_q,
            BLOCK_N=block_q,
            BLOCK_P=block_p,
            N_BLOCKS_Q=n_blocks_q_dcb,
            HAS_SEQ_IDX=has_seq,
            USE_IEEE=use_ieee,
            DOT_DTYPE=dot_dtype,
            num_warps=gemm_warps,
            num_stages=3,
        )

        _ssd_chunk_scan_bwd_dx_ddt_kernel[(n_m_blocks, batch * nchunks, n_heads)](
            dout,
            hidden_states,
            B,
            C,
            cb,
            dt_out,
            da_cs,
            states,
            dstates,
            d_fp32,
            seq_ptr,
            diag_col_partial,
            dda_cs_pos_partial,
            dx,
            ddt,
            dda_cs,
            dda_cs_last_vec,
            dd_partial,
            seqlen,
            nchunks,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            H=n_heads,
            G=n_groups,
            P=head_dim,
            N=state_size,
            Q=chunk_size,
            HPG=heads_per_group,
            BLOCK_M=bwd_block_m,
            BLOCK_K=bwd_block_m,
            BLOCK_N=block_n,
            P_PAD=p_pad,
            N_M_BLOCKS=n_m_blocks,
            BLOCK_Q_DCB=block_q,
            N_BLOCKS_Q_DCB=n_blocks_q_dcb,
            HAS_SEQ_IDX=has_seq,
            USE_IEEE=use_ieee,
            DOT_DTYPE=dot_dtype,
            num_warps=dx_warps,
            num_stages=3,
        )

        grid_dcdb = (triton.cdiv(chunk_size, block_q) * triton.cdiv(state_size, block_n), batch * nchunks, n_groups)
        _ssd_chunk_scan_bwd_dc_db_kernel[grid_dcdb](
            dcb,
            B,
            C,
            dout,
            hidden_states,
            states,
            dstates,
            da_cs,
            dt_out,
            seq_ptr,
            dc,
            db,
            seqlen,
            nchunks,
            B.stride(0),
            B.stride(1),
            B.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            H=n_heads,
            G=n_groups,
            P=head_dim,
            N=state_size,
            Q=chunk_size,
            HPG=heads_per_group,
            BLOCK_M=block_q,
            BLOCK_N=block_n,
            BLOCK_P=block_p,
            HAS_SEQ_IDX=has_seq,
            USE_IEEE=use_ieee,
            DOT_DTYPE=dot_dtype,
            num_warps=gemm_warps,
            num_stages=3,
        )

        n_d_blocks_pad = max(2, triton.next_power_of_2(n_d_blocks))
        _ssd_cumsum_bwd_kernel[(batch * nchunks, n_heads)](
            ddt,
            dda_cs,
            dda_cs_last_vec,
            dda_cs_scale_partial,
            dt,
            dt_bias_d,
            a_fp32,
            dt_out,
            seq_ptr,
            ddt_raw,
            da_partial,
            ddt_bias_partial,
            ctx.dt_min,
            ctx.dt_max,
            seqlen,
            nchunks,
            dt.stride(0),
            dt.stride(1),
            H=n_heads,
            Q=chunk_size,
            Q_PAD=q_pad,
            N_D_BLOCKS=n_d_blocks,
            N_D_BLOCKS_PAD=n_d_blocks_pad,
            DT_SOFTPLUS=ctx.dt_softplus,
            HAS_SEQ_IDX=has_seq,
        )

        da = da_partial.sum(dim=(0, 2)).to(ctx.a_dtype) if ctx.needs_input_grad[2] else None
        dd = dd_partial.sum(dim=(0, 2, 3)).to(ctx.d_dtype) if ctx.needs_input_grad[5] else None
        ddt_bias = ddt_bias_partial.sum(dim=(0, 2)).to(ctx.dt_bias_dtype) if ctx.needs_input_grad[6] else None
        return (
            dx if ctx.needs_input_grad[0] else None,
            ddt_raw if ctx.needs_input_grad[1] else None,
            da,
            db if ctx.needs_input_grad[3] else None,
            dc if ctx.needs_input_grad[4] else None,
            dd,
            ddt_bias,
            dinit,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def supports_mamba_ssd_shape(
    hidden_states: torch.Tensor,
    B: torch.Tensor,
    chunk_size: int,
) -> bool:
    """Whether the CUDA SSD kernel supports this tensor dtype, group layout, chunk size and head width."""
    if not hidden_states.is_cuda or hidden_states.dtype not in _KERNEL_DTYPES:
        return False
    _, seqlen, n_heads, head_dim = hidden_states.shape
    n_groups = B.shape[2]
    return (
        seqlen >= 1
        and chunk_size >= 1
        and n_heads >= 1
        and n_groups >= 1
        and n_heads % n_groups == 0
        and 1 <= head_dim <= _MAX_HEAD_DIM
    )


def mamba_ssd_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
):
    """Fused Mamba-2 grouped chunk scan on CUDA with native ``seq_idx`` isolation. Returns ``output`` in
    ``hidden_states.dtype``, or ``(output, final_states)`` when ``return_final_states`` is true."""
    if not supports_mamba_ssd_shape(hidden_states, B, chunk_size):
        raise ValueError(
            f"mamba_ssd_chunk_scan unsupported for shape {tuple(hidden_states.shape)}, "
            f"B={tuple(B.shape)}, chunk_size={chunk_size}, dtype={hidden_states.dtype}, device={hidden_states.device}"
        )
    if seq_idx is not None and seq_idx.shape[:2] != hidden_states.shape[:2]:
        raise ValueError(
            f"seq_idx shape {tuple(seq_idx.shape)} does not match batch/sequence {hidden_states.shape[:2]}"
        )
    return _MambaSSDChunkScan.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        int(chunk_size),
        bool(dt_softplus),
        float(dt_limit[0]),
        float(dt_limit[1]),
        bool(return_final_states),
    )


def warm_mamba_ssd_kernels(
    n_heads: int,
    head_dim: int,
    n_groups: int,
    state_size: int,
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Compile forward and backward binaries once at load for packed and unpacked shapes on CUDA."""
    if device.type != "cuda" or dtype not in _KERNEL_DTYPES or head_dim > _MAX_HEAD_DIM:
        return
    key = (n_heads, head_dim, n_groups, state_size, chunk_size, device.index, dtype)
    if key in _warmed_signatures:
        return
    _warmed_signatures.add(key)

    seqlen = max(4, min(chunk_size * 2, 16))
    x = torch.zeros((1, seqlen, n_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    dt = torch.zeros((1, seqlen, n_heads), device=device, dtype=dtype, requires_grad=True)
    A = torch.full((n_heads,), -0.1, device=device, dtype=torch.float32, requires_grad=True)
    B = torch.zeros((1, seqlen, n_groups, state_size), device=device, dtype=dtype, requires_grad=True)
    C = torch.zeros((1, seqlen, n_groups, state_size), device=device, dtype=dtype, requires_grad=True)
    D = torch.ones((n_heads,), device=device, dtype=dtype, requires_grad=True)
    dt_bias = torch.zeros((n_heads,), device=device, dtype=dtype, requires_grad=True)
    packed = (
        torch.arange(seqlen, device=device, dtype=torch.int32).div(seqlen // 2, rounding_mode="floor").unsqueeze(0)
    )

    for seq_arg in (None, packed):
        out = mamba_ssd_chunk_scan(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            dt_softplus=True,
            dt_limit=(0.0, float("inf")),
            return_final_states=False,
            seq_idx=seq_arg,
        )
        out.sum().backward()
        for tensor in (x, dt, A, B, C, D, dt_bias):
            tensor.grad = None
