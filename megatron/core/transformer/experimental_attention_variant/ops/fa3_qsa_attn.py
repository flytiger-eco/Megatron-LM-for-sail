# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PPU FlashAttention-3 QSA backend.

``ppu_fa3_forward`` is the Bridge-side implementation: it expands each query's
selected document-local blocks (and its causal tail) into a page table and calls
the QSA-enabled ``flash_attn_3`` wheel.  ``fa3_qsa_sparse_attention`` adapts the
Megatron QSA selection to that representation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from megatron.core.transformer.experimental_attention_variant.qsa import QSASelection


def _token_table(selection: QSASelection, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand selected document-relative blocks and their causal tail into physical KV rows."""
    positions = selection.positions.reshape(-1)
    tokens = positions.numel()
    bits = selection.selected_bits.reshape(tokens, selection.bits_per_row)
    ratio = selection.compress_ratio
    width = min(selection.positions.shape[1], budget + ratio - 1)
    table = positions.new_zeros((tokens, width), dtype=torch.int32)
    lengths = torch.empty_like(positions, dtype=torch.int32)
    block_ids = torch.arange(bits.shape[1] * 8, device=bits.device)
    lanes = torch.arange(ratio, device=bits.device)
    rows_per_chunk = max(1, (1 << 18) // max(block_ids.numel(), width))
    for start in range(0, tokens, rows_per_chunk):
        end = min(tokens, start + rows_per_chunk)
        pos = positions[start:end].long()
        origins = torch.arange(start, end, device=bits.device) - pos
        selected = ((bits[start:end, block_ids // 8] >> (block_ids % 8)) & 1).bool()
        rows, blocks = torch.where(selected)
        counts = selected.sum(1)
        first = counts.cumsum(0) - counts
        rank = torch.arange(rows.numel(), device=bits.device) - first[rows]
        table[start + rows[:, None], rank[:, None] * ratio + lanes] = (
            origins[rows, None] + blocks[:, None] * ratio + lanes
        ).int()
        tail = (pos + 1) % ratio
        rows, offsets = torch.where(lanes[None, :] < tail[:, None])
        table[start + rows, counts[rows] * ratio + offsets] = (
            origins[rows] + pos[rows] + 1 - tail[rows] + offsets
        ).int()
        lengths[start:end] = counts * ratio + tail
    return table.unsqueeze(1), lengths


def ppu_fa3_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    selection: QSASelection,
    is_thd: bool,
    budget: int,
    scale: float,
) -> torch.Tensor:
    """Apply sparse attention to THD or SBHD tensors and preserve the Megatron output layout."""
    from flash_attn_interface import flash_attn_with_kvcache

    if query.dtype not in (torch.float16, torch.bfloat16) or query.shape[-1] != 256:
        raise ValueError("PPU FA3 QSA requires BF16/FP16 main attention with head_dim=256")
    if not hasattr(torch.ops.flash_attn_3, "qsa_bwd"):
        raise RuntimeError("PPU FA3 training requires a QSA-enabled build with flash_attn_3::qsa_bwd")

    def flatten(x):
        return x if is_thd else x.transpose(0, 1).reshape(-1, *x.shape[-2:])

    q, k, v = (flatten(x).contiguous() for x in (query, key, value))
    table, lengths = _token_table(selection, budget)
    cu = torch.arange(q.shape[0] + 1, device=q.device, dtype=torch.int32)
    out = flash_attn_with_kvcache(
        q,
        k.unsqueeze(0),
        v.unsqueeze(0),
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        max_seqlen_q=1,
        causal=True,
        softmax_scale=scale,
        pack_gqa=True,
        qsa_allow_aiu=False,
        num_splits=1,
    )
    if is_thd:
        return out.flatten(1)
    s, b = query.shape[:2]
    return out.reshape(b, s, -1).transpose(0, 1).contiguous()


def _selection_for_fa3(selection, block_indices, block_counts, tokens, compress_ratio):
    """Build the ``positions``/``selected_bits`` view the page-table builder expects.

    ``block_indices`` hold the query's own block first (doc-local plus the per-token
    document offset); the own block's causal tail is added by ``_token_table``, so
    only the top-k entries (slots 1..counts-1) become bits.
    """
    device = block_indices.device
    if selection.token_offsets is None:
        token_offsets = torch.zeros(tokens, dtype=torch.long, device=device)
        positions = torch.arange(tokens, device=device)
    else:
        token_offsets = selection.token_offsets.reshape(tokens).to(torch.long)
        positions = torch.arange(tokens, device=device) - token_offsets
    if selection.attn_block_offsets is None:
        block_offsets = torch.zeros(tokens, dtype=torch.long, device=device)
    else:
        block_offsets = selection.attn_block_offsets.reshape(tokens).to(torch.long)

    ids = block_indices.reshape(tokens, -1).to(torch.long)
    counts = block_counts.reshape(tokens).to(torch.long)
    local = ids - block_offsets[:, None]
    slots = torch.arange(ids.shape[1], device=device)[None, :]
    valid = (slots > 0) & (slots < counts[:, None]) & (local >= 0)
    nblocks = int(positions.max().item()) // compress_ratio + 1
    bits_per_row = (nblocks + 7) // 8
    rows = torch.arange(tokens, device=device)[:, None].expand_as(ids)
    bits = torch.zeros(tokens, bits_per_row, dtype=torch.uint8, device=device)
    if valid.any():
        sel_rows = rows[valid]
        sel_local = local[valid]
        sel_bits = (1 << (sel_local % 8)).to(torch.uint8)
        bits.index_put_((sel_rows, sel_local // 8), sel_bits, accumulate=True)

    class _FA3Selection:
        pass

    view = _FA3Selection()
    view.positions = positions.unsqueeze(0)
    view.selected_bits = bits
    view.bits_per_row = bits_per_row
    view.compress_ratio = compress_ratio
    return view


def fa3_qsa_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selection,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    scale: float,
    budget: int,
    compress_ratio: int,
    is_thd: bool,
) -> torch.Tensor:
    """QSA sparse attention on the PPU FA3 wheel; returns ``[b, s, h, d]``."""
    b, s, hq, d = q.shape
    if b != 1:
        raise NotImplementedError("the PPU FA3 QSA backend serves one sequence; got batch %d" % b)
    if is_thd:
        q_in, k_in, v_in = q.squeeze(0), k.squeeze(0), v.squeeze(0)
    else:
        q_in, k_in, v_in = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    view = _selection_for_fa3(selection, block_indices, block_counts, s, compress_ratio)
    out = ppu_fa3_forward(q_in, k_in, v_in, view, is_thd, budget, scale)
    if is_thd:
        return out.view(b, s, hq, d)
    return out.reshape(s, b, hq, d).permute(1, 0, 2, 3)