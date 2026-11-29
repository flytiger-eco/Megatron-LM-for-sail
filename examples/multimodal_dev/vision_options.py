# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Optional context parallelism and offload for the multimodal vision encoder."""

import os

import torch


def encode_vision_over_cp(vision_model, pixel_values, image_grid_thw, cp_group, merge, out_dim):
    """Encode contiguous image slices and gather embeddings in image order."""
    group_size = cp_group.size() if cp_group is not None else 1
    if group_size <= 1:
        return vision_model(pixel_values, image_grid_thw)

    grids = image_grid_thw.tolist()
    num_images = len(grids)
    if num_images == 0:
        return None

    patches_per_image = [int(t) * int(h) * int(w) for t, h, w in grids]
    merged_per_image = [int(t) * (int(h) // merge) * (int(w) // merge) for t, h, w in grids]

    cp_rank = cp_group.rank()
    base_count, remainder = divmod(num_images, group_size)
    start = cp_rank * base_count + min(cp_rank, remainder)
    count = base_count + (1 if cp_rank < remainder else 0)
    end = start + count

    patch_start = sum(patches_per_image[:start])
    patch_end = patch_start + sum(patches_per_image[start:end])
    local_tokens = sum(merged_per_image[start:end])

    dtype = next(vision_model.parameters()).dtype
    device = pixel_values.device

    if local_tokens > 0:
        local_embeddings = vision_model(
            pixel_values[patch_start:patch_end], image_grid_thw[start:end]
        )
    else:
        # Keep the encoder in autograd/FSDP hooks even when this rank owns
        # no images. The empty slice sends zero gradients through it.
        local_embeddings = vision_model(pixel_values[: patches_per_image[0]], image_grid_thw[:1])[
            :0
        ]

    local_size = torch.tensor([local_tokens], dtype=torch.long, device=device)
    sizes = [torch.zeros_like(local_size) for _ in range(group_size)]
    torch.distributed.all_gather(sizes, local_size, group=cp_group)

    max_tokens = max(int(size.item()) for size in sizes)
    padded = torch.zeros(max_tokens, out_dim, dtype=dtype, device=device)
    padded[:local_tokens] = local_embeddings

    # The ordinary c10d all_gather drops the encoder's autograd history.
    # Its differentiable counterpart sums every CP consumer in backward.
    from torch.distributed.nn.functional import all_gather

    gathered = all_gather(padded, group=cp_group)

    return torch.cat([chunk[: int(size.item())] for chunk, size in zip(gathered, sizes)], dim=0)


def configure_vision_offload(vision_config, offload_layers, *, recompute_vision):
    """Enable vision activation offload with the requested layer count."""
    if not 0 < offload_layers <= vision_config.num_layers:
        raise ValueError("--vision-offload-num-layers must not exceed the vision backbone depth")
    if offload_layers == vision_config.num_layers:
        if os.environ.get("NVTE_CPU_OFFLOAD_V1") != "1":
            raise ValueError("Offloading every vision layer requires NVTE_CPU_OFFLOAD_V1=1")
    if recompute_vision:
        raise ValueError("Vision activation offload is incompatible with --recompute-vision")
    vision_config.cpu_offloading = True
    vision_config.cpu_offloading_num_layers = offload_layers
    vision_config.cpu_offloading_activations = True
    vision_config.cpu_offloading_weights = False
