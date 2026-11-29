# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Opt-in launch policy for dense BF16 tensor parallelism on PPU."""

import os
from importlib.metadata import version

from megatron.training.utils import warn_rank_0


def use_ppu_tp_connections8(args):
    """Permit eight connections on the validated PPU TP2/CP1/PP1 topology."""
    enabled = (
        os.environ.get("MEGATRON_PPU_TP_CONNECTIONS8") == "1"
        and os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") == "8"
        and args.tensor_model_parallel_size == 2
        and args.context_parallel_size == 1
        and args.pipeline_model_parallel_size == 1
        and args.num_experts in (None, 0)
        and args.bf16
        and "ppu" in version("torch").lower()
    )
    if enabled:
        warn_rank_0(
            "Using the explicit PPU dense BF16 TP2/CP1 connection setting (8). "
            "Set CUDA_DEVICE_MAX_CONNECTIONS=1 to retain the upstream launch policy.",
            args.rank,
        )
    return enabled
