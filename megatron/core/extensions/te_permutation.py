# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Configure the existing TE permutation kernels without changing their arithmetic."""

import triton
from transformer_engine.common.triton import permutation as common
from transformer_engine.pytorch.triton import permutation as pytorch


def configure_permutation_block_size(block_size: int):
    """Limit TE permutation autotuning to one of its existing tile sizes.

    Call before the first permutation. This is an explicit tuning choice for
    installations where benchmarking kernels delays live distributed collectives.
    """
    if block_size not in (64, 128, 256, 512, 1024, 2048, 4096):
        raise ValueError("Choose an existing TE permutation block size")
    for name in ("_permute_kernel", "_unpermute_kernel", "_sort_chunks_by_map_kernel"):
        original = getattr(common, name)
        function = original.fn if hasattr(original, "configs") else original
        fixed = triton.autotune(
            configs=[triton.Config({"BLOCK_SIZE": block_size})], key=["hidden_size"]
        )(function)
        for module in (common, pytorch):
            setattr(module, name, fixed)
