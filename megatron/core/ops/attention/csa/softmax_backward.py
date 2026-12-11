# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Experimental FP32 softmax-derivative fusion with existing ACBLAS GEMMs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _normalize(
    P,
    DS,
    IDS,
    LENGTHS,
    SINK,
    SP,
    H: tl.constexpr,
    R: tl.constexpr,
    I0: tl.constexpr,
    I1: tl.constexpr,
    L0: tl.constexpr,
    S0: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
    SCALE: tl.constexpr,
    BR: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    keys = tl.arange(0, BR)
    index = tl.load(IDS + token * I0 + keys * I1, mask=keys < R, other=-1)
    valid = (keys < R) & (index >= 0)
    if HAS_LENGTHS:
        length = tl.load(LENGTHS + token * L0)
        valid = valid & (keys < length)
    offset = (token * H + head) * R + keys
    scores = tl.load(P + offset, mask=keys < R, other=0) * SCALE
    scores = tl.where(valid, scores, -float('inf'))
    dprob = tl.load(DS + offset, mask=keys < R, other=0)
    sink = tl.load(SINK + head * S0).to(tl.float32)
    maximum = tl.maximum(tl.max(scores, 0), sink)
    exp = tl.exp(scores - maximum)
    sink_exp = tl.exp(sink - maximum)
    denominator = tl.sum(exp, 0) + sink_exp
    prob = exp / denominator
    delta = tl.sum(prob * dprob, 0)
    tl.store(P + offset, prob, mask=keys < R)
    tl.store(DS + offset, (prob * (dprob - delta)) * SCALE, mask=keys < R)
    tl.store(SP + token * H + head, -(sink_exp / denominator) * delta)


def fused_attention_gradients(q, kv, d_out, sink, indices, scale, lengths):
    """FP32 library GEMMs with one fused probability/score-gradient kernel.

    Return the same per-edge gradients as the existing native KV-fusion path.
    The caller owns repeated-index accumulation and final dtype conversion.
    """
    t, h, d = q.shape
    r = indices.shape[-1]
    indices = indices.contiguous()
    if lengths is not None:
        positions = torch.arange(r, device=indices.device)
        indices = indices.masked_fill(positions[None, :] >= lengths[:, None], -1)
    selected = kv.float().index_select(0, indices.clamp_min(0).long().reshape(-1)).view(t, r, d)
    query = q.float()
    grad = d_out.float()
    probability = torch.bmm(query, selected.transpose(1, 2))
    dscore = torch.bmm(grad, selected.transpose(1, 2))
    partial = torch.empty((t, h), dtype=torch.float32, device=q.device)
    _normalize[(t, h)](
        probability,
        dscore,
        indices,
        indices if lengths is None else lengths,
        sink,
        partial,
        h,
        r,
        *indices.stride(),
        0 if lengths is None else lengths.stride(0),
        sink.stride(0),
        lengths is not None,
        scale,
        triton.next_power_of_2(r),
        num_warps=4,
    )
    dv = torch.bmm(probability.transpose(1, 2), grad)
    dq = torch.bmm(dscore, selected)
    del selected, probability
    dk = torch.bmm(dscore.transpose(1, 2), query)
    dsink = partial.sum(0)
    return dq, dk, dv, dsink, indices
