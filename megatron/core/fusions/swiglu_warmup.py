# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Optional one-time warmup for the weighted SwiGLU forward and backward graphs."""

import random

import numpy as np
import torch

from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl

_warmed = {}


def prewarm_weighted_bias_swiglu(hidden, intermediate_size, clamp_value):
    """Prime dynamic and zero/single-row graphs without consuming training RNG.

    The cache contains metadata only, never model tensors or optimizer state.
    A device/width/clamp combination is warmed once even when experts are split
    across multiple module instances. Call before CUDA graph capture.
    """
    # The MoE input may be an FP32 residual; FC1 produces the BF16 activation
    # being warmed. Use the input only for its device and routed-token count.
    if hidden.device.type != "cuda":
        raise ValueError("Weighted SwiGLU prewarm requires a CUDA device")
    device = hidden.device.index
    key = (device, intermediate_size, clamp_value)
    if key in _warmed:
        return _warmed[key]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Run weighted SwiGLU prewarm before CUDA graph capture")
    count = max(2, hidden.shape[0])
    rows = [count, count + 1, 0, 1, 2]
    cpu_random = random.getstate()
    numpy_random = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device]), torch.enable_grad():
            for count in rows:
                inputs = torch.randn(
                    count,
                    2 * intermediate_size,
                    device=hidden.device,
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                weights = torch.rand(
                    count, 1, device=hidden.device, dtype=torch.float32, requires_grad=True
                )
                output = weighted_bias_swiglu_impl(inputs, None, weights, clamp_value=clamp_value)
                output.backward(torch.randn_like(output))
                torch.cuda.synchronize(device)
                assert inputs.grad.isfinite().all() and weights.grad.isfinite().all()
                del inputs, weights, output
    finally:
        random.setstate(cpu_random)
        np.random.set_state(numpy_random)
    result = dict(
        complete=True,
        input_width=2 * intermediate_size,
        input_dtype="torch.bfloat16",
        probability_dtype="torch.float32",
        clamp=clamp_value,
        cases=[dict(rows=n) for n in rows],
    )
    _warmed[key] = result
    return result
