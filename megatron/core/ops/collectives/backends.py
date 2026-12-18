# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Collective selection of the optional Transformer Engine MoE transport."""

import inspect
import os
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from megatron.core.ops._backends import require

_MODE = "NVTE_MOE_FUSED_TRANSPORT"
# All ranks agree on the launch-time mode once per EP group at bootstrap
# (initialize_model_parallel or agree_moe_transport_mode), keeping disabled
# MoE layer construction noncollective. TE transports reference their group
# weakly so destroyed custom groups can expire automatically.
_modes = WeakKeyDictionary()
_transports = WeakKeyDictionary()


def _close_transport(transport):
    if transport is None:
        return
    close = getattr(transport, "close", None)
    if callable(close):
        close()


def clear_moe_transports(group=None):
    """Release cached TE transports and workspaces for one EP group or all groups."""
    if group is not None:
        try:
            _modes.pop(group, None)
            transport = _transports.pop(group, None)
        except TypeError:
            return
        _close_transport(transport)
        return
    _modes.clear()
    transports = list(_transports.values())
    _transports.clear()
    first_error = None
    for transport in transports:
        try:
            _close_transport(transport)
        except Exception as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def _release_failed_init(api, transport, group):
    """Release any workspace allocated during a partially failed collective init."""
    if isinstance(transport, api):
        _close_transport(transport)
    else:
        release = getattr(api, "release", None)
        if callable(release):
            release(group)


def _is_simulated_group(group) -> bool:
    """Return True for fake or non-c10d groups that have no real EP peers."""
    if not isinstance(group, dist.ProcessGroup):
        return True
    try:
        return dist.get_backend(group) == "fake"
    except (RuntimeError, ValueError):
        return True


def _validate_config(config, groups):
    """Validate local prerequisites before any rank enters TE's collectives."""
    if not (
        config.moe_token_dispatcher_type == "alltoall"
        and config.moe_megakernel_backend is None
        and config.tensor_model_parallel_size == groups.tp.size() == 1
        and groups.expt_tp.size() == 1
        and config.expert_model_parallel_size == groups.ep.size() == 8
        and config.num_moe_experts == 256
        and config.moe_router_topk == 8
        and config.hidden_size == 2048
        and config.bf16
        and config.moe_router_dtype == "fp32"
        and config.moe_permute_fusion
        and config.cuda_graph_impl == "none"
        and config.moe_expert_capacity_factor is None
        and config.transformer_impl != "inference_optimized"
    ):
        raise ValueError(
            f"{_MODE}=1 requires BF16 alltoall with fused permutation, FP32 routing, "
            "EP8, TP=ETP=1, 256 experts, top-8, hidden size 2048, no capacity or CUDA graphs"
        )
    if (
        config.fp8
        or config.fp4
        or config.moe_latent_size
        or config.moe_router_padding_for_quantization
        or config.moe_pad_expert_input_to_capacity
        or config.moe_shared_expert_overlap
        or config.overlap_moe_expert_parallel_comm
        or config.overlap_dispatch_backward_with_experts_wgrad
        or config.moe_shortcut_parallel
        or config.moe_virtual_expert_load_balance
        or config.batch_invariant_mode
        or config.moe_ep_invariant_combine
        or config.moe_training_matches_inference
        or config.moe_apply_probs_on_input
    ):
        raise ValueError(f"{_MODE}=1 does not support this MoE configuration")


def _prepare(config, groups):
    _validate_config(config, groups)
    api = require(
        "transformer_engine.pytorch.ep", "FusedMoETransport", needed_by=_MODE
    ).FusedMoETransport

    if api.API_VERSION != 2:
        raise RuntimeError("Expected Transformer Engine FusedMoETransport API v2")
    shape = dict(
        device=torch.device("cuda"),
        num_experts=config.num_moe_experts,
        top_k=config.moe_router_topk,
        hidden_size=config.hidden_size,
        dtype=torch.bfloat16,
    )
    options = dict(shape, ep_group=groups.ep, mode="1")
    # Reject incompatible wheels before peers can enter try_create's own vote.
    inspect.signature(api.try_create).bind(**options)
    inspect.signature(api.try_dispatch).bind(None, None, routing_map=None, probs=None)
    inspect.signature(api.combine).bind(None, None, handle=None)
    if not api.is_supported(**shape, ep_size=groups.ep.size()):
        raise RuntimeError("TE does not support this SAIL EP8 transport")
    return api, options


def _agree(group, value):
    """Include disabled ranks and ranks without TE in the same bootstrap vote."""
    if hasattr(group, "get_group_store"):
        store = group.get_group_store()
    else:
        store = dist.distributed_c10d._get_process_group_store(group)
    rank = group.rank()
    prefix = "mcore/moe_transport"
    attempt = store.add(f"{prefix}/attempt/{rank}", 1)
    keys = [f"{prefix}/{attempt}/{i}" for i in range(group.size())]
    store.set(keys[rank], value)
    return store.multi_get(keys)


def agree_moe_transport_mode(group) -> str:
    """Coordinate NVTE_MOE_FUSED_TRANSPORT across all ranks in an EP group."""
    mode = os.environ.get(_MODE, "0")
    if (
        group is None
        or not dist.is_initialized()
        or group.size() == 1
        or _is_simulated_group(group)
    ):
        if mode == "0":
            return "0"
        raise RuntimeError(f"{_MODE}={mode} requires an initialized EP8 group")
    if group in _modes:
        if _modes[group] != mode:
            raise RuntimeError(f"{_MODE} cannot change on a live EP group")
        return mode

    error = None
    if mode not in ("0", "1"):
        error = ValueError(f"{_MODE} must be 0 or 1")
    votes = _agree(group, b"error" if error is not None else mode.encode())
    if error is not None:
        raise RuntimeError(f"Cannot initialize {_MODE}: {error}") from error
    if any(vote != votes[0] for vote in votes) or b"error" in votes:
        raise RuntimeError(f"Inconsistent or unsupported {_MODE} across EP ranks")
    _modes[group] = mode
    return mode


def select_moe_transport(config, pg_collection):
    """Bind the launch-time transport policy once per EP group.

    Disabled mode (``0`` or unset) is noncollective so a rank can construct a
    native MoE layer independently. Launch-time policy agreement runs in
    :func:`agree_moe_transport_mode` during ``initialize_model_parallel``.
    When enabled (``1``), all ranks construct the same layers and settings
    must remain fixed until the group is destroyed.
    """
    group = pg_collection.ep
    mode = os.environ.get(_MODE, "0")
    if (
        group is None
        or not dist.is_initialized()
        or group.size() == 1
        or _is_simulated_group(group)
    ):
        if mode == "0":
            return None
        raise RuntimeError(f"{_MODE}={mode} requires an initialized EP8 group")
    if group in _modes and _modes[group] != mode:
        raise RuntimeError(f"{_MODE} cannot change on a live EP group")
    if group in _transports:
        transport = _transports[group]
        if mode != ("0" if transport is None else "1"):
            raise RuntimeError(f"{_MODE} cannot change on a live EP group")
        if transport is not None:
            error = None
            try:
                _validate_config(config, pg_collection)
            except Exception as exc:
                error = exc
            votes = _agree(group, b"error" if error is not None else b"ok")
            if error is not None:
                raise RuntimeError(f"Cannot initialize {_MODE}: {error}") from error
            if b"error" in votes:
                raise RuntimeError(f"An EP rank rejected the {_MODE} configuration")
        return transport
    if mode == "0":
        return None
    if mode != "1":
        raise ValueError(f"{_MODE} must be 0 or 1")
    if group not in _modes:
        raise RuntimeError(
            f"{_MODE}=1 requires calling agree_moe_transport_mode(group) on every EP rank "
            "before selecting a transport for a custom group"
        )

    error = None
    try:
        api, options = _prepare(config, pg_collection)
    except Exception as exc:
        # A missing optional module can fail at import time on only one rank.
        error = exc

    votes = _agree(group, b"error" if error is not None else mode.encode())
    if error is not None:
        raise RuntimeError(f"Cannot initialize {_MODE}: {error}") from error
    if any(vote != votes[0] for vote in votes) or b"error" in votes:
        raise RuntimeError(f"Inconsistent or unsupported {_MODE} across EP ranks")

    transport = None
    if mode == "1":
        try:
            transport = api.try_create(**options)
            if not isinstance(transport, api):
                raise RuntimeError(f"{_MODE}=1 requires an active TE transport")
        except Exception as exc:
            error = exc
        # Never publish a successful result if another rank failed to initialize.
        failures = _agree(group, b"error" if error is not None else b"ok")
        if b"error" in failures:
            try:
                _release_failed_init(api, transport, group)
            except Exception:
                pass
            if error is not None:
                raise error
            raise RuntimeError(f"An EP rank failed to initialize {_MODE}")

    _modes[group] = mode
    _transports[group] = transport
    return transport
