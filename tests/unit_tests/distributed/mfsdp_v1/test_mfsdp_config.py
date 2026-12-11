# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import inspect
from types import SimpleNamespace

import pytest

from megatron.core.distributed import DistributedDataParallelConfig as MCoreFSDPConfig
from megatron.core.distributed.fsdp.mcore_adapter_v1 import FullyShardedDataParallelV1
from megatron.core.distributed.fsdp.src.megatron_fsdp.distributed_data_parallel_config import (
    DistributedDataParallelConfig as StandaloneFSDPConfig,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.fully_shard import (
    fully_shard,
    fully_shard_model,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.megatron_fsdp import MegatronFSDP


def _make_config(config_cls, **kwargs):
    """Construct a config and apply the class's resolve-and-validate step.

    MCore's DistributedDataParallelConfig resolves defaults and validates in
    finalize() since #8205; the standalone Megatron-FSDP config still does both
    in __post_init__.
    """
    config = config_cls(**kwargs)
    if config_cls is MCoreFSDPConfig:
        config.finalize()
    return config


@pytest.mark.parametrize("config_cls", [MCoreFSDPConfig, StandaloneFSDPConfig])
def test_fsdp_persistent_buffer_config_validation(config_cls):
    """Persistent buffer capacity must agree with the pool enable flag."""
    assert _make_config(config_cls).fsdp_double_buffer is False

    config = _make_config(config_cls, fsdp_double_buffer=True, fsdp_buffer_count=3)
    assert config.fsdp_buffer_count == 3

    with pytest.raises(ValueError, match="must be at least 2"):
        _make_config(config_cls, fsdp_double_buffer=True, fsdp_buffer_count=1)

    with pytest.raises(ValueError, match="may only be changed"):
        _make_config(config_cls, fsdp_double_buffer=False, fsdp_buffer_count=3)


@pytest.mark.parametrize("config_cls", [MCoreFSDPConfig, StandaloneFSDPConfig])
@pytest.mark.parametrize("enabling_option", ["nccl_ub", "megatron_fsdp_max_pool_double_buffer"])
def test_fsdp_persistent_buffer_automatic_enablement(config_cls, enabling_option, monkeypatch):
    """Options that require persistent buffers enable the pool before validation."""
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    config = _make_config(config_cls, **{enabling_option: True, "fsdp_buffer_count": 3})
    assert config.fsdp_double_buffer is True


@pytest.mark.parametrize(
    ("api", "previous_last_parameter"),
    [
        (fully_shard_model, "maxpool_double_buffer"),
        (fully_shard, "maxpool_double_buffer"),
        (MegatronFSDP.__init__, "report_nan_in_param_grad"),
    ],
)
def test_fsdp_buffer_count_preserves_positional_api_compatibility(api, previous_last_parameter):
    """New options must follow all parameters accepted by the previous public API."""
    parameters = inspect.signature(api).parameters
    assert list(parameters).index("fsdp_buffer_count") > list(parameters).index(
        previous_last_parameter
    )
    assert parameters["fsdp_buffer_count"].default == 2


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ("megatron_fsdp_cuda_graph_mode", "CUDA graph mode"),
        ("fsdp_double_buffer", "unpooled gradient buffers"),
        ("nccl_ub", "unpooled gradient buffers"),
        ("megatron_fsdp_max_pool_double_buffer", "unpooled gradient buffers"),
    ],
)
def test_grad_usage_rejects_graph_and_persistent_pools(option, message):
    """Tracking cannot retain every full gradient in a finite persistent pool."""
    with pytest.raises(ValueError, match=message):
        _make_config(
            MCoreFSDPConfig,
            use_megatron_fsdp=True,
            data_parallel_sharding_strategy="optim_grads",
            megatron_fsdp_track_grad_usage=True,
            **{option: True},
        )


def test_grad_usage_rejects_full_iteration_graph_before_model_setup():
    """Fail before capture or group setup rather than synchronizing flags during capture."""
    ddp = _make_config(
        MCoreFSDPConfig,
        use_megatron_fsdp=True,
        data_parallel_sharding_strategy="optim_grads",
        megatron_fsdp_track_grad_usage=True,
    )
    cfg = SimpleNamespace(moe_virtual_expert_load_balance=False, cuda_graph_impl="full_iteration")
    with pytest.raises(ValueError, match="full-iteration CUDA graphs"):
        FullyShardedDataParallelV1(cfg, ddp, module=None)


@pytest.mark.parametrize(
    ("tp_size", "cp_size", "dynamic", "runtime_sizes", "early"),
    [
        (1, 1, False, (), True),
        (2, 1, False, (), False),
        (1, 2, False, (), False),
        (1, 1, True, (), False),
        (1, 1, False, (1, 2), False),
    ],
)
def test_ordered_reductions_defer_in_parallel_backwards(
    monkeypatch, tp_size, cp_size, dynamic, runtime_sizes, early
):
    cfg = SimpleNamespace(
        moe_virtual_expert_load_balance=False,
        cuda_graph_impl="none",
        config_logger_dir="",
        pipeline_model_parallel_size=1,
        tensor_model_parallel_size=tp_size,
        expert_model_parallel_size=1,
        context_parallel_size=cp_size,
        dynamic_context_parallel=dynamic,
    )
    ddp = _make_config(
        MCoreFSDPConfig,
        use_megatron_fsdp=True,
        data_parallel_sharding_strategy="optim_grads",
        overlap_grad_reduce=True,
        megatron_fsdp_track_grad_usage=True,
        megatron_fsdp_ordered_grad_reduce=True,
    )

    class ReachedMeshSetup(Exception):
        pass

    def check_policy(adapter, groups):
        assert adapter.ddp_config.megatron_fsdp_track_grad_usage
        assert adapter.ddp_config.megatron_fsdp_ordered_grad_reduce is early
        raise ReachedMeshSetup

    groups = SimpleNamespace(
        tp=SimpleNamespace(size=lambda: tp_size),
        dp_cp=object(),
        dynamic_cp=dict.fromkeys(runtime_sizes, object()),
    )
    monkeypatch.setattr(FullyShardedDataParallelV1, "_init_dist_index", check_policy)
    with pytest.raises(ReachedMeshSetup):
        FullyShardedDataParallelV1(cfg, ddp, module=None, pg_collection=groups)
    assert ddp.megatron_fsdp_ordered_grad_reduce


def test_ep1_moe_rejects_early_ordered_reduction():
    cfg = SimpleNamespace(
        num_moe_experts=4,
        moe_virtual_expert_load_balance=False,
        cuda_graph_impl="none",
        config_logger_dir="",
        pipeline_model_parallel_size=1,
        tensor_model_parallel_size=1,
        expert_model_parallel_size=1,
        context_parallel_size=1,
        dynamic_context_parallel=False,
    )
    ddp = _make_config(
        MCoreFSDPConfig,
        use_megatron_fsdp=True,
        data_parallel_sharding_strategy="optim_grads",
        overlap_grad_reduce=True,
        megatron_fsdp_track_grad_usage=True,
        megatron_fsdp_ordered_grad_reduce=True,
    )
    with pytest.raises(ValueError, match="dense replica pools"):
        FullyShardedDataParallelV1(
            cfg, ddp, module=None, pg_collection=SimpleNamespace(dp_cp=object())
        )


@pytest.mark.parametrize(
    "expert_tp,expert_dp,compatible",
    [([0], [0, 2], False), ([0, 2], [0, 1], False), ([0, 1], [0, 2], True)],
)
def test_tracked_moe_requires_matching_expert_shards(monkeypatch, expert_tp, expert_dp, compatible):
    cfg = SimpleNamespace(
        num_moe_experts=4,
        moe_virtual_expert_load_balance=False,
        cuda_graph_impl="none",
        config_logger_dir="",
        pipeline_model_parallel_size=1,
        tensor_model_parallel_size=2,
        expert_model_parallel_size=1,
        context_parallel_size=1,
    )
    ddp = _make_config(
        MCoreFSDPConfig,
        use_megatron_fsdp=True,
        data_parallel_sharding_strategy="optim_grads",
        megatron_fsdp_track_grad_usage=True,
    )
    groups = SimpleNamespace(
        tp=SimpleNamespace(size=lambda: 2, ranks=[0, 1]),
        dp_cp=SimpleNamespace(ranks=[0, 2]),
        expt_tp=SimpleNamespace(ranks=expert_tp),
        expt_dp=SimpleNamespace(ranks=expert_dp),
    )
    monkeypatch.setattr("torch.distributed.get_process_group_ranks", lambda group: group.ranks)

    class ReachedMeshSetup(Exception):
        pass

    def reached_mesh_setup(adapter, groups):
        raise ReachedMeshSetup

    monkeypatch.setattr(FullyShardedDataParallelV1, "_init_dist_index", reached_mesh_setup)
    if compatible:
        with pytest.raises(ReachedMeshSetup):
            FullyShardedDataParallelV1(cfg, ddp, module=None, pg_collection=groups)
    else:
        with pytest.raises(ValueError, match="matching dense and expert groups"):
            FullyShardedDataParallelV1(cfg, ddp, module=None, pg_collection=groups)
