# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Opt-in SAIL Qwen3.5-VL model implementation.

Select with ``--qwen35-implementation sail``. The native encoder remains the
reference implementation. This module owns the tensor-based position interpolation
used by SAIL recipes. Shared vision decoder extension points stay in the native
base class. The model inherits
the native decoder, MRoPE and checkpoint layout; it adds no parameter wrappers.
"""

from typing import List

import torch
from torch import Tensor

from examples.multimodal_dev.models.qwen35_vl.model import Qwen35VLModel
from examples.multimodal_dev.models.qwen35_vl.vision_encoder import Qwen35VLVisionEncoder


class SailQwen35VLVisionEncoder(Qwen35VLVisionEncoder):
    """SAIL vision path; shared layers and parameters are constructed by the native encoder."""

    def _fast_pos_embed_interpolate(self, grid_thw: Tensor) -> Tensor:
        """Bilinear interpolation of the learned 2D position table.

        Matches HF ``Qwen3VLVisionModel.fast_pos_embed_interpolate``.

        Args:
            grid_thw: ``[num_images, 3]`` (T, H, W) in patch-grid units.

        Returns:
            ``[total_patches, hidden_size]`` position embeddings in
            block-merge order.
        """
        grid_thw_list = grid_thw.tolist()
        grid_ts = [int(row[0]) for row in grid_thw_list]
        grid_hs = [int(row[1]) for row in grid_thw_list]
        grid_ws = [int(row[2]) for row in grid_thw_list]
        device = self.pos_embed.weight.device
        n = self.num_grid_per_side
        interpolation_device = self._position_interpolation_device()

        idx_list: List[List[Tensor]] = [[] for _ in range(4)]
        weight_list: List[List[Tensor]] = [[] for _ in range(4)]

        for t, h, w in grid_thw_list:
            t, h, w = int(t), int(h), int(w)
            h_idxs = torch.linspace(0, n - 1, h, device=interpolation_device)
            w_idxs = torch.linspace(0, n - 1, w, device=interpolation_device)

            h_floor = h_idxs.int()
            w_floor = w_idxs.int()
            h_ceil = (h_floor + 1).clip(max=n - 1)
            w_ceil = (w_floor + 1).clip(max=n - 1)

            dh = h_idxs - h_floor.float()
            dw = w_idxs - w_floor.float()

            base_h = h_floor * n
            base_h_ceil = h_ceil * n

            indices = [
                (base_h[None].T + w_floor[None]).flatten(),
                (base_h[None].T + w_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_floor[None]).flatten(),
                (base_h_ceil[None].T + w_ceil[None]).flatten(),
            ]
            weights = [
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]

            for i in range(4):
                idx_list[i].append(indices[i])
                weight_list[i].append(weights[i])

        # Keep interpolation metadata on the device. Converting every patch
        # index and weight to Python lists serializes the full image grid on CPU.
        idx_tensor = torch.stack([torch.cat(parts) for parts in idx_list]).to(
            device=device, dtype=torch.long
        )
        weight_tensor = torch.stack([torch.cat(parts) for parts in weight_list]).to(
            device=device, dtype=self.pos_embed.weight.dtype
        )
        pos_embeds = self.pos_embed(idx_tensor).to(device) * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])

        merge = self.spatial_merge_size
        result = []
        for pe, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
            pe = pe.repeat(t, 1)
            pe = (
                pe.view(t, h // merge, merge, w // merge, merge, -1)
                .permute(0, 1, 3, 2, 4, 5)
                .flatten(0, 4)
            )
            result.append(pe)

        return torch.cat(result)


class SailQwen35VLModel(Qwen35VLModel):
    """Use the SAIL vision encoder with the native language model and state-dict names."""

    def _build_vision_encoder(self, **kwargs):
        return SailQwen35VLVisionEncoder(**kwargs)
