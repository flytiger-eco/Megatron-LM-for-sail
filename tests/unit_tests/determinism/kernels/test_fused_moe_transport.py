# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Selection, lifecycle and bitwise checks for the optional alltoall transport."""

import copy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.ops.collectives import backends
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
from megatron.core.transformer.moe.token_dispatcher import (
    MoEAlltoAllTokenDispatcher,
    MoEFusedTransportDispatcher,
)
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import bytes_equal, seeded
from tests.unit_tests.test_utilities import Utils

_MODE = "NVTE_MOE_FUSED_TRANSPORT"


def _config(fused=True):
    return TransformerConfig(
        num_layers=1,
        hidden_size=2048,
        ffn_hidden_size=128,
        num_attention_heads=16,
        num_moe_experts=256,
        expert_model_parallel_size=8,
        moe_router_topk=8,
        moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall",
        moe_permute_fusion=fused,
        moe_grouped_gemm=True,
        moe_router_load_balancing_type="none",
        activation_func=torch.nn.functional.silu,
        gated_linear_unit=True,
        bias_activation_fusion=fused,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        deterministic_mode=True,
    )


def _groups():
    groups = SimpleNamespace(ep=Mock(), tp=Mock(), expt_tp=Mock(), tp_ep=Mock())
    groups.ep.size.return_value = 8
    groups.tp.size.return_value = groups.expt_tp.size.return_value = 1
    return groups


@pytest.fixture
def policy(monkeypatch):
    # Exercise construction even on hosts with no optional TE import.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    config = _config(fused=False)
    config.moe_permute_fusion = True
    return config


@pytest.mark.parametrize("mode", [None, "0"])
def test_disabled_without_te(monkeypatch, mode, policy):
    monkeypatch.delenv(_MODE, raising=False)
    if mode is not None:
        monkeypatch.setenv(_MODE, mode)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.ep", None)
    agree = Mock(return_value=[b"0"] * 8)
    monkeypatch.setattr(backends, "_agree", agree)
    config, groups = policy, _groups()
    for _ in range(2):
        assert backends.select_moe_transport(copy.copy(config), groups) is None
    agree.assert_called_once_with(groups.ep, b"0")


def test_required_api_and_remote_failure(monkeypatch, policy):
    config, groups = policy, _groups()
    monkeypatch.setenv(_MODE, "1")
    monkeypatch.setattr(backends, "_agree", lambda group, value: [value] * 8)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.ep", None)
    with pytest.raises(RuntimeError, match=_MODE):
        backends.select_moe_transport(config, groups)
    monkeypatch.setenv(_MODE, "0")
    monkeypatch.setattr(backends, "_agree", lambda group, value: [value, b"1"])
    with pytest.raises(RuntimeError, match="Inconsistent"):
        backends.select_moe_transport(config, groups)


def test_six_stages_and_cleanup():
    transport = Mock()
    dispatcher = MoEFusedTransportDispatcher(transport, Mock(), _groups())
    x = torch.randn(2, 3, 2048, dtype=torch.bfloat16)
    mask = torch.ones(6, 256, dtype=torch.bool)
    probs = torch.zeros_like(mask, dtype=torch.float32)
    batch = SimpleNamespace(
        tokens=x.view(6, -1).clone(),
        tokens_per_expert=torch.tensor([6]),
        probs=torch.ones(6),
        handle=object(),
    )
    transport.try_dispatch.return_value = batch
    transport.combine.side_effect = [RuntimeError("combine failed"), batch.tokens]
    transport.try_dispatch.side_effect = RuntimeError("dispatch failed")
    with pytest.raises(RuntimeError, match="dispatch failed"):
        dispatcher.token_dispatch(*dispatcher.dispatch_preprocess(x, mask, probs))
    transport.try_dispatch.side_effect = None
    for attempt in range(2):
        a, b = dispatcher.dispatch_preprocess(x, mask, probs)
        with pytest.raises(RuntimeError, match="active"):
            dispatcher.dispatch_preprocess(x, mask, probs)
        y, p = dispatcher.token_dispatch(a, b)
        transport.try_dispatch.assert_called_with(a, routing_map=mask, probs=probs)
        z, counts, weights = dispatcher.dispatch_postprocess(y, p)
        assert z is batch.tokens and counts is batch.tokens_per_expert and weights is batch.probs
        weighted = dispatcher.combine_preprocess(z)
        assert weighted is z
        if attempt == 0:
            with pytest.raises(RuntimeError, match="combine failed"):
                dispatcher.token_combine(weighted)
            batch.handle = object()
        else:
            combined = dispatcher.token_combine(weighted)
            transport.combine.assert_called_with(weighted, handle=batch.handle)
            assert bytes_equal(dispatcher.combine_postprocess(combined), x)
        assert dispatcher._handle is None


def test_selected_zero_weight_matches_fused_permute():
    dispatcher = MoEFusedTransportDispatcher(Mock(), Mock(), _groups())
    x = torch.ones(3, 2048, dtype=torch.bfloat16, requires_grad=True)
    probs = torch.tensor([0.0, -0.0, 0.25], requires_grad=True)
    dispatcher._counts = torch.tensor([3])
    tokens, counts, weights = dispatcher.dispatch_postprocess(x.clone(), probs)
    assert counts.tolist() == [3] and weights is probs
    assert bytes_equal(tokens[:2], torch.zeros_like(x[:2]))
    assert bytes_equal(tokens[2], x[2])
    tokens.sum().backward()
    assert bytes_equal(x.grad, torch.ones_like(x))


@pytest.fixture
def sail_ep8():
    if Utils.world_size != 8 or not torch.cuda.is_available():
        pytest.skip("Requires eight SAIL devices")
    previous = torch.get_deterministic_debug_mode()
    Utils.initialize_model_parallel(expert_model_parallel_size=8)
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        try:
            from transformer_engine.pytorch.ep import FusedMoETransport

            available = (
                FusedMoETransport.API_VERSION == 2
                and torch.cuda.get_device_name().startswith("ZW-")
            )
        except (ImportError, RuntimeError, OSError, AttributeError):
            available = False
        ready = torch.tensor(int(available), device="cuda")
        dist.all_reduce(ready, op=dist.ReduceOp.MIN)
        if not ready.item():
            pytest.skip("Requires TE transport API v2 on all SAIL ranks")
        seeded()
        model_parallel_cuda_manual_seed(1234)
        yield get_default_pg_collection()
    finally:
        torch.set_deterministic_debug_mode(previous)
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.timeout(180)
def test_collective_selection(sail_ep8, monkeypatch):
    config = _config()
    monkeypatch.setenv(_MODE, "0" if dist.get_rank() == 3 else "1")
    with pytest.raises(RuntimeError, match=_MODE):
        backends.select_moe_transport(config, sail_ep8)
    monkeypatch.setenv(_MODE, "1")
    with monkeypatch.context() as patch:
        if dist.get_rank() == 3:
            patch.setitem(sys.modules, "transformer_engine.pytorch.ep", None)
        with pytest.raises(RuntimeError, match=_MODE):
            backends.select_moe_transport(config, sail_ep8)
    with monkeypatch.context() as patch:
        if dist.get_rank() == 3:
            from transformer_engine.pytorch.ep import FusedMoETransport

            patch.setattr(FusedMoETransport, "try_create", lambda: None)
        with pytest.raises(RuntimeError, match=_MODE):
            backends.select_moe_transport(config, sail_ep8)
    transport = backends.select_moe_transport(config, sail_ep8)
    if dist.get_rank() == 3:
        config = copy.copy(config)
    assert transport is not None
    assert backends.select_moe_transport(config, sail_ep8) is transport


@pytest.mark.internal
@pytest.mark.timeout(300)
def test_alltoall_layer_bitwise(sail_ep8, monkeypatch):
    spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=256, moe_grouped_gemm=True
    ).submodules.mlp
    # Distinct sources catch a wrong origin rank even when the shapes match.
    inputs = torch.Generator(device="cuda").manual_seed(1234 + sail_ep8.ep.rank())
    hidden = torch.randn(2048, 1, 2048, device="cuda", dtype=torch.bfloat16, generator=inputs)
    dy = torch.randn(hidden.shape, device="cuda", dtype=hidden.dtype, generator=inputs)
    padding = torch.arange(2048, device="cuda").view(1, -1) >= 2000

    def build(mode):
        monkeypatch.setenv(_MODE, mode)
        seeded()
        layer = MoELayer(_config(), get_submodules(spec), pg_collection=sail_ep8).cuda()
        layer.set_layer_number(1)
        expected = MoEFusedTransportDispatcher if mode == "1" else MoEAlltoAllTokenDispatcher
        assert isinstance(layer.token_dispatcher, expected)
        return layer

    def run(layer, recompute):
        layer.zero_grad(set_to_none=True)
        x = hidden.detach().requires_grad_()

        def forward(tensor):
            return layer(tensor, padding_mask=padding)[0]

        y = checkpoint(forward, x, use_reentrant=True) if recompute else forward(x)
        y.backward(dy)
        return [y.detach(), x.grad] + [p.grad for p in layer.parameters() if p.requires_grad]

    native = build("0")
    # Checkpoint's first forward runs without grad. Compare like-for-like:
    # a native no-grad forward can round differently from a grad-enabled one.
    references = {mode: run(native, mode) for mode in (False, True)}
    backends.clear_moe_transports()
    fused = build("1")
    fused.load_state_dict(native.state_dict())

    def return_bias(module, inputs, outputs):
        if dist.get_rank() == 3:
            return outputs[0], outputs[0].new_zeros(1)

    hook = fused.experts.register_forward_hook(return_bias)
    try:
        with pytest.raises(ValueError, match="bias-free|matching EP8"):
            run(fused, False)
    finally:
        hook.remove()
    for recompute in (False, False, True, True):
        reference = references[recompute]
        actual = run(fused, recompute)
        equal = len(reference) == len(actual) and all(
            a is not None and b is not None and bytes_equal(a, b) for a, b in zip(reference, actual)
        )
        # No rank may enter the next replay after a peer failed the comparison.
        passed = torch.tensor(int(equal), device="cuda")
        dist.all_reduce(passed, op=dist.ReduceOp.MIN, group=sail_ep8.ep)
        assert passed.item(), f"Bitwise MoE comparison failed (recompute={recompute})"
