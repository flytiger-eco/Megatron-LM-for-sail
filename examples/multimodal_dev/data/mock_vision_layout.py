# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Image grids and token spans for synthetic Qwen3.5 training batches."""

import torch


def make_mock_image_layout(height, width, num_images, patch_size, spatial_merge_size):
    """Return grid_thw, merged tokens per image, and patches per image."""
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"image size {(height, width)} must be a multiple of patch_size={patch_size}"
        )
    h_patches = height // patch_size
    w_patches = width // patch_size
    # A still image occupies one grid cell along time. The temporal patch size
    # is counted in the channels of each flattened patch.
    grid_thw = (
        torch.tensor([[1, h_patches, w_patches]] * num_images)
        if num_images > 0
        else torch.zeros((0, 3), dtype=torch.long)
    )
    merged = (h_patches // spatial_merge_size) * (w_patches // spatial_merge_size)
    return grid_thw, merged, h_patches * w_patches


def interleave_image_spans(
    text_tokens, num_images, tokens_per_image, vision_start_token_id, image_token_id
):
    """Place each image span between balanced chunks of text tokens."""
    text_length = len(text_tokens)
    num_chunks = num_images + 1
    chunk_len = text_length // num_chunks
    remainder = text_length - chunk_len * num_chunks
    text_chunks = []
    offset = 0
    for chunk_idx in range(num_chunks):
        end = offset + chunk_len + (1 if chunk_idx < remainder else 0)
        text_chunks.append(text_tokens[offset:end])
        offset = end

    parts = [text_chunks[0]]
    for image_idx in range(num_images):
        parts.append(torch.tensor([vision_start_token_id], dtype=torch.long))
        parts.append(torch.full((tokens_per_image,), image_token_id, dtype=torch.long))
        parts.append(text_chunks[image_idx + 1])
    return torch.cat(parts)
