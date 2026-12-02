# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Startup tuning of DeepEP's legacy dispatch and combine chunk sizes."""

import inspect
import logging
from statistics import mean

import torch
import torch.distributed as dist

from megatron.core.tuning.policy import use_deterministic_mode

logger = logging.getLogger(__name__)
_WORKLOAD_TOKENS = 4096
_TIMED_ITERATIONS = 20


def _recv_buffer_tokens(group_size):
    if group_size <= 8:
        return 256
    if group_size <= 64:
        return 288
    if group_size <= 128:
        return 560
    return 720


def _measure(fn, kwargs, config, group, sync_token, cache, internode):
    dist.all_reduce(sync_token, group=group)
    torch.cuda.synchronize()
    if not internode:
        for _ in range(20):
            fn(config=config, **kwargs)
    cache.zero_()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(_TIMED_ITERATIONS)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in starts]
    for start, end in zip(starts, ends):
        dist.all_reduce(sync_token, group=group)
        start.record()
        fn(config=config, **kwargs)
        end.record()
    torch.cuda.synchronize()
    return mean(start.elapsed_time(end) for start, end in list(zip(starts, ends))[1:])


def _select(fn, kwargs, candidates, buffer, sync_token, cache, internode):
    timings = [
        _measure(fn, kwargs, config, buffer.group, sync_token, cache, internode)
        for _, config in candidates
    ]
    best = min(range(len(timings)), key=timings.__getitem__)
    index = torch.tensor([best], dtype=torch.int64, device=sync_token.device)
    dist.broadcast(index, src=dist.get_global_rank(buffer.group, 0), group=buffer.group)
    best = int(index.item())
    chunks, config = candidates[best]
    if buffer.rank == 0:
        logger.info(
            "DeepEP autotune %s: NVL chunk=%d, RDMA chunk=%s, %.3f ms",
            fn.__name__,
            chunks[0],
            chunks[1] if internode else "n/a",
            timings[best],
        )
    return config


def _tune(buffer, x, topk, num_experts):
    from deep_ep import Config

    if "config" not in inspect.signature(buffer.dispatch).parameters:
        raise RuntimeError("DeepEP autotune requires Buffer.dispatch with a config parameter")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("DeepEP autotune must run before CUDA graph capture")
    if x.dtype != torch.bfloat16:
        raise ValueError("DeepEP autotune currently requires BF16 activations")

    group_size = buffer.group_size
    rdma_ranks = buffer.runtime.get_num_rdma_ranks()
    internode = rdma_ranks > 1
    hidden = x.shape[-1]
    hidden_bytes = hidden * x.element_size()
    nvl_recv = _recv_buffer_tokens(group_size)

    def make_config(chunks):
        if internode:
            nvl, rdma = chunks
            return Config(buffer.num_sms, nvl, nvl_recv, rdma, 128)
        return Config(buffer.num_sms, chunks[0], nvl_recv)

    def fitting_configs(chunks):
        candidates = []
        for chunk in chunks:
            config = make_config(chunk)
            if config.get_nvl_buffer_size_hint(hidden_bytes, group_size) > buffer.num_nvl_bytes:
                continue
            if internode and (
                config.get_rdma_buffer_size_hint(hidden_bytes, group_size) > buffer.num_rdma_bytes
            ):
                continue
            candidates.append((chunk, config))
        if not candidates:
            raise RuntimeError("No DeepEP autotune candidates fit the allocated buffer")
        return candidates

    if internode:
        dispatch_chunks = [(n, r) for n in range(4, 45, 4) for r in range(4, 33, 4)]
        rdma_start = 12 if rdma_ranks == 2 else 8
        combine_chunks = [(n, r) for n in range(1, 8) for r in range(rdma_start, 33, 4)]
    else:
        dispatch_chunks = [(n,) for n in range(4, 65, 4)]
        combine_chunks = [(n,) for n in range(2, 33, 2)]

    dispatch_candidates = fitting_configs(dispatch_chunks)
    combine_candidates = fitting_configs(combine_chunks)
    rng = torch.Generator(device=x.device).manual_seed(1234 + buffer.rank)
    tokens = torch.randn(_WORKLOAD_TOKENS, hidden, device=x.device, dtype=x.dtype, generator=rng)
    scores = torch.rand(_WORKLOAD_TOKENS, num_experts, device=x.device, generator=rng)
    indices = scores.topk(topk, sorted=False).indices
    nvl, rdma, experts, rank_mask, _ = buffer.get_dispatch_layout(indices, num_experts)
    dispatch = dict(
        x=tokens, num_tokens_per_rank=nvl, num_tokens_per_expert=experts, is_token_in_rank=rank_mask
    )
    if internode:
        dispatch["num_tokens_per_rdma_rank"] = rdma
    _, _, _, _, handle, _ = buffer.dispatch(config=dispatch_candidates[0][1], **dispatch)
    sync_token = torch.zeros(1, device=x.device, dtype=torch.float32)
    cache = torch.empty(64_000_000, device=x.device, dtype=torch.int32)

    dispatch_config = _select(
        buffer.dispatch,
        dict(x=tokens, handle=handle),
        dispatch_candidates,
        buffer,
        sync_token,
        cache,
        internode,
    )
    recv_x, _, _, _, handle, _ = buffer.dispatch(config=dispatch_config, **dispatch)
    combine_config = _select(
        buffer.combine,
        dict(x=recv_x, handle=handle),
        combine_candidates,
        buffer,
        sync_token,
        cache,
        internode,
    )
    return dispatch_config, combine_config


def get_tuned_configs(buffer, x, *, topk=None, num_experts=None):
    """Reuse the tuned sizes associated with this production buffer and tensor layout."""
    if use_deterministic_mode():
        return None, None
    key = (x.shape[-1], x.dtype, buffer.num_sms)
    configs = getattr(buffer, "_megatron_tuned_configs", None)
    if configs is None:
        configs = buffer._megatron_tuned_configs = {}
    if key not in configs and topk is not None:
        configs[key] = _tune(buffer, x, topk, num_experts)
    return configs.get(key, (None, None))
