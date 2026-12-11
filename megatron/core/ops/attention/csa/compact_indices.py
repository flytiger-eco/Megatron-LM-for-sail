# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Stable sparse-index compaction using one scan/scatter instead of sorting."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compact_rows(
    INDICES, OUTPUT, LENGTHS, R: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, B)
    values = tl.load(INDICES + row * S0 + columns * S1, mask=columns < R, other=-1)
    valid = (columns < R) & (values >= 0)
    prefix = tl.cumsum(valid.to(tl.int32), 0)
    length = tl.sum(valid.to(tl.int32), 0)
    # Valid/invalid destinations are disjoint, so no initialization or barrier
    # is needed. Invalid payloads all become -1, matching the native helper.
    destination = tl.where(valid, prefix - 1, length + columns - prefix)
    tl.store(OUTPUT + row * R + destination, tl.where(valid, values, -1), mask=columns < R)
    tl.store(LENGTHS + row, length)


def compact_indices(indices):
    """Return contiguous stable-packed indices and int32 lengths for each row."""
    if indices.ndim != 2 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Sparse-index compaction expects a 2D int32/int64 tensor")
    rows, width = indices.shape
    if width > 8192:
        raise ValueError("Fused sparse-index compaction supports at most 8192 entries per row")
    output = torch.empty(indices.shape, dtype=indices.dtype, device=indices.device)
    lengths = torch.empty((rows,), dtype=torch.int32, device=indices.device)
    if rows and width:
        block = triton.next_power_of_2(width)
        _compact_rows[(rows,)](
            indices,
            output,
            lengths,
            width,
            *indices.stride(),
            block,
            num_warps=4 if block <= 2048 else 8,
        )
    elif rows:
        lengths.zero_()
    return output, lengths
