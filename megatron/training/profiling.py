# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Trace output and optional step profiling for the training loop."""

import os
from pathlib import Path

import torch


def get_iteration_profiler():
    """Return the Asight callback when its launcher opts into step profiling."""
    if os.environ.get("MODEL_PROFILE") == "1":
        from model_prof import prof_iter

        return prof_iter
    return None


def make_pytorch_trace_handler(tensorboard_dir):
    """Export each profiled rank's Chrome trace and optional allocator snapshot."""
    snapshot_path = os.environ.get("MEGATRON_TORCH_MEMORY_SNAPSHOT")
    if snapshot_path:
        torch.cuda.memory._record_memory_history(max_entries=100_000)

    profile_dir = Path(
        os.environ.get("MEGATRON_TORCH_PROFILE_DIR") or f"{tensorboard_dir}/../torch_profile"
    )

    def trace_handler(profiler):
        rank = torch.distributed.get_rank()
        profile_dir.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(f"{profile_dir}/rank-{rank}.json.gz")
        if snapshot_path:
            snapshot = Path(snapshot_path)
            if rank != 0:
                snapshot = snapshot.with_name(f"{snapshot.stem}_rank{rank}{snapshot.suffix}")
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            torch.cuda.memory._dump_snapshot(str(snapshot))
            torch.cuda.memory._record_memory_history(enabled=None)

    return trace_handler
