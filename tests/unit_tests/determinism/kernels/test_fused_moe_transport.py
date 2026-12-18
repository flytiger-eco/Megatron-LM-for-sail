# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Selection, lifecycle and bitwise checks for the optional alltoall transport."""

import copy
import gc
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from megatron.core import parallel_state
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
from tools.checkpoint.utils import _ConverterFakeProcessGroup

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


def _groups(ep=None):
    if ep is None:
        ep = Mock(spec=dist.ProcessGroup)
        ep.size.return_value = 8
    groups = SimpleNamespace(ep=ep, tp=Mock(), expt_tp=Mock(), tp_ep=Mock())
    groups.tp.size.return_value = groups.expt_tp.size.return_value = 1
    return groups


@pytest.fixture
def policy(monkeypatch):
    # Exercise construction even on hosts with no optional TE import.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda group: "nccl")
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
    # Default disabled construction must stay noncollective across all dispatcher types.
    for dispatcher in ("alltoall", "allgather", "flex"):
        candidate = copy.copy(config)
        candidate.moe_token_dispatcher_type = dispatcher
        assert backends.select_moe_transport(candidate, groups) is None
    agree.assert_not_called()
    # Bootstrap mode agreement runs once per EP group and keeps layer init noncollective.
    for _ in range(2):
        assert backends.agree_moe_transport_mode(groups.ep) == "0"
    agree.assert_called_once_with(groups.ep, b"0")
    assert backends.select_moe_transport(copy.copy(config), groups) is None
    monkeypatch.setenv(_MODE, "1")
    with pytest.raises(RuntimeError, match="cannot change"):
        backends.select_moe_transport(copy.copy(config), groups)


def test_required_api_and_remote_failure(monkeypatch, policy):
    config, groups = policy, _groups()
    monkeypatch.setenv(_MODE, "1")
    agree = Mock(side_effect=AssertionError("unagreed group entered rendezvous"))
    monkeypatch.setattr(backends, "_agree", agree)
    with pytest.raises(RuntimeError, match="agree_moe_transport_mode"):
        backends.select_moe_transport(config, groups)
    agree.assert_not_called()
    monkeypatch.setattr(backends, "_agree", lambda group, value: [value] * 8)
    assert backends.agree_moe_transport_mode(groups.ep) == "1"
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.ep", None)
    with pytest.raises(RuntimeError, match=_MODE):
        backends.select_moe_transport(config, groups)
    shortcut_cfg = copy.copy(config)
    shortcut_cfg.moe_shortcut_parallel = True
    with pytest.raises(RuntimeError, match="does not support"):
        backends.select_moe_transport(shortcut_cfg, groups)
    backends.clear_moe_transports(groups.ep)
    monkeypatch.setenv(_MODE, "0")
    monkeypatch.setattr(backends, "_agree", lambda group, value: [value, b"1"])
    with pytest.raises(RuntimeError, match="Inconsistent"):
        backends.agree_moe_transport_mode(groups.ep)


def test_peer_init_failure_closes_local_transport(monkeypatch, policy):
    config, groups = policy, _groups()
    monkeypatch.setenv(_MODE, "1")

    class _FakeTransport:
        API_VERSION = 2

        def __init__(self):
            self.closed = False

        @staticmethod
        def is_supported(**kwargs):
            return True

        @classmethod
        def try_create(cls, **kwargs):
            return created

        def try_dispatch(self, tokens, *, routing_map, probs):
            return None

        def combine(self, expert_output, *, handle):
            return None

        def close(self):
            self.closed = True

    created = _FakeTransport()
    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.pytorch.ep",
        SimpleNamespace(FusedMoETransport=_FakeTransport),
    )
    votes = iter([[b"1"] * 8, [b"1"] * 8, [b"ok"] * 7 + [b"error"]])
    monkeypatch.setattr(backends, "_agree", lambda group, value: next(votes))
    assert backends.agree_moe_transport_mode(groups.ep) == "1"
    with pytest.raises(RuntimeError, match=_MODE):
        backends.select_moe_transport(config, groups)
    assert created.closed
    assert groups.ep not in backends._transports


@pytest.mark.parametrize("kind", ["converter_fake", "fake_backend"])
def test_simulated_groups_skip_rendezvous(monkeypatch, policy, kind):
    config = policy
    agree = Mock(side_effect=AssertionError("simulated group entered store rendezvous"))
    monkeypatch.setattr(backends, "_agree", agree)
    if kind == "converter_fake":
        groups = _groups(ep=_ConverterFakeProcessGroup(rank=0, size=8))
    else:
        fake_pg = Mock(spec=dist.ProcessGroup)
        fake_pg.size.return_value = 8
        monkeypatch.setattr(dist, "get_backend", lambda group: "fake")
        groups = _groups(ep=fake_pg)
    for mode in (None, "0"):
        monkeypatch.delenv(_MODE, raising=False)
        if mode is not None:
            monkeypatch.setenv(_MODE, mode)
        assert backends.agree_moe_transport_mode(groups.ep) == "0"
        assert backends.select_moe_transport(config, groups) is None
    monkeypatch.setenv(_MODE, "1")
    with pytest.raises(RuntimeError, match=_MODE):
        backends.agree_moe_transport_mode(groups.ep)
    with pytest.raises(RuntimeError, match=_MODE):
        backends.select_moe_transport(config, groups)
    agree.assert_not_called()


def test_clear_moe_transports_is_group_scoped_and_closes():
    group_a = Mock(spec=dist.ProcessGroup)
    group_b = Mock(spec=dist.ProcessGroup)
    transport_a = Mock()
    transport_b = Mock()
    try:
        backends._transports[group_a] = transport_a
        backends._transports[group_b] = transport_b
        backends.clear_moe_transports(group_a)
        transport_a.close.assert_called_once_with()
        transport_b.close.assert_not_called()
        assert group_a not in backends._transports
        assert backends._transports[group_b] is transport_b
        backends.clear_moe_transports()
        transport_b.close.assert_called_once_with()
        assert group_b not in backends._transports

        # Entries whose value does not strongly reference the key expire on GC.
        ephemeral = Mock(spec=dist.ProcessGroup)
        backends._transports[ephemeral] = Mock()
        assert ephemeral in backends._transports
        del ephemeral
        gc.collect()
        assert len(backends._transports) == 0
    finally:
        backends._transports.pop(group_a, None)
        backends._transports.pop(group_b, None)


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
def sail_ep8(monkeypatch):
    if Utils.world_size != 8 or not torch.cuda.is_available():
        pytest.skip("Requires eight SAIL devices")
    previous = torch.get_deterministic_debug_mode()
    monkeypatch.setenv(_MODE, "0")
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
def test_initialize_model_parallel_rejects_mixed_mode(monkeypatch):
    if Utils.world_size != 8 or not torch.cuda.is_available():
        pytest.skip("Requires eight CUDA devices")
    Utils.initialize_distributed()
    dist.barrier()
    parallel_state.destroy_model_parallel()
    monkeypatch.setenv(_MODE, "0" if dist.get_rank() == 3 else "1")
    try:
        with pytest.raises(RuntimeError, match="Inconsistent"):
            parallel_state.initialize_model_parallel(
                expert_model_parallel_size=8,
                create_gloo_process_groups=Utils.create_gloo_process_groups,
            )
        assert not parallel_state.model_parallel_is_initialized()
    finally:
        parallel_state.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.timeout(180)
def test_collective_selection(sail_ep8, monkeypatch):
    config = _config()
    # A single rank can construct a disabled native MoE layer without peers.
    monkeypatch.setenv(_MODE, "0")
    if dist.get_rank() == 0:
        assert backends.select_moe_transport(config, sail_ep8) is None
    dist.barrier(group=sail_ep8.ep)
    # Switching mode on an EP group already bound to disabled fails locally.
    monkeypatch.setenv(_MODE, "1")
    with pytest.raises(RuntimeError, match="cannot change"):
        backends.select_moe_transport(config, sail_ep8)
    backends.clear_moe_transports(sail_ep8.ep)
    monkeypatch.setenv(_MODE, "1")
    with pytest.raises(RuntimeError, match="agree_moe_transport_mode"):
        backends.select_moe_transport(config, sail_ep8)
    monkeypatch.setenv(_MODE, "0" if dist.get_rank() == 3 else "1")
    with pytest.raises(RuntimeError, match=_MODE):
        backends.agree_moe_transport_mode(sail_ep8.ep)
    monkeypatch.setenv(_MODE, "1")
    assert backends.agree_moe_transport_mode(sail_ep8.ep) == "1"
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
    with monkeypatch.context() as patch:
        if dist.get_rank() == 3:
            from transformer_engine.pytorch.ep import FusedMoETransport

            original_try_create = FusedMoETransport.try_create

            def fail_after_create(**kwargs):
                original_try_create(**kwargs)
                return None

            patch.setattr(FusedMoETransport, "try_create", staticmethod(fail_after_create))
        with pytest.raises(RuntimeError, match=_MODE):
            backends.select_moe_transport(config, sail_ep8)
    transport = backends.select_moe_transport(config, sail_ep8)
    if dist.get_rank() == 3:
        config = copy.copy(config)
    assert transport is not None
    assert backends.select_moe_transport(config, sail_ep8) is transport
    bad_config = copy.copy(config)
    if dist.get_rank() == 3:
        bad_config.moe_shortcut_parallel = True
    with pytest.raises(RuntimeError, match=_MODE):
        backends.select_moe_transport(bad_config, sail_ep8)
    backends.clear_moe_transports(sail_ep8.ep)
    assert sail_ep8.ep not in backends._transports
    assert backends.agree_moe_transport_mode(sail_ep8.ep) == "1"
    recreated = backends.select_moe_transport(config, sail_ep8)
    assert recreated is not None and recreated is not transport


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

    def run(layer, x_in, dy_in, pad_in, recompute):
        layer.zero_grad(set_to_none=True)
        x = x_in.detach().requires_grad_()

        def forward(tensor):
            return layer(tensor, padding_mask=pad_in)[0]

        y = checkpoint(forward, x, use_reentrant=True) if recompute else forward(x)
        y.backward(dy_in)
        return [y.detach(), x.grad] + [p.grad for p in layer.parameters() if p.requires_grad]

    def compare(references, x_in, dy_in, pad_in, recomputes, label):
        for recompute in recomputes:
            reference = references[recompute]
            actual = run(fused, x_in, dy_in, pad_in, recompute)
            equal = (
                len(reference) == len(actual)
                and reference[0] is not None
                and actual[0] is not None
                and reference[1] is not None
                and actual[1] is not None
                and all(
                    (a is None and b is None)
                    or (a is not None and b is not None and bytes_equal(a, b))
                    for a, b in zip(reference, actual)
                )
            )
            # No rank may enter the next replay after a peer failed the comparison.
            passed = torch.tensor(int(equal), device="cuda")
            dist.all_reduce(passed, op=dist.ReduceOp.MIN, group=sail_ep8.ep)
            assert passed.item(), f"Bitwise MoE comparison failed ({label}, recompute={recompute})"

    native = build("0")
    # Checkpoint's first forward runs without grad. Compare like-for-like:
    # a native no-grad forward can round differently from a grad-enabled one.
    references = {mode: run(native, hidden, dy, padding, mode) for mode in (False, True)}
    backends.clear_moe_transports(sail_ep8.ep)
    monkeypatch.setenv(_MODE, "1")
    assert backends.agree_moe_transport_mode(sail_ep8.ep) == "1"
    fused = build("1")
    fused.load_state_dict(native.state_dict())

    def return_bias(module, inputs, outputs):
        if dist.get_rank() == 3:
            return outputs[0], outputs[0].new_zeros(1)

    hook = fused.experts.register_forward_hook(return_bias)
    try:
        with pytest.raises(ValueError, match="bias-free|matching EP8"):
            run(fused, hidden, dy, padding, False)
    finally:
        hook.remove()
    compare(references, hidden, dy, padding, (False, False, True, True), "symmetric")

    # Asymmetric replay: rank 0 has no source rows, rank 1 receives no expert rows
    # (experts 32..63 are never selected), and rank 2 supplies 2048 rows.
    asym_counts = (0, 64, 2048, 128, 32, 96, 16, 48)
    local_tokens = asym_counts[sail_ep8.ep.rank()]
    asym_hidden = torch.randn(
        local_tokens, 1, 2048, device="cuda", dtype=torch.bfloat16, generator=inputs
    )
    if local_tokens:
        asym_hidden[..., 0] = 1.0
    asym_dy = torch.randn(
        asym_hidden.shape, device="cuda", dtype=asym_hidden.dtype, generator=inputs
    )
    asym_padding = torch.arange(local_tokens, device="cuda").view(1, -1) >= max(
        local_tokens - 16, 0
    )
    with torch.no_grad():
        for layer in (native, fused):
            layer.router.weight[32:64].zero_()
            layer.router.weight[32:64, 0] = -1e4
    asym_references = {
        mode: run(native, asym_hidden, asym_dy, asym_padding, mode) for mode in (False, True)
    }
    received_rows = []

    def record_received(module, module_inputs):
        received_rows.append(int(module_inputs[1].sum().item()))

    recv_hook = fused.experts.register_forward_pre_hook(record_received)
    try:
        compare(asym_references, asym_hidden, asym_dy, asym_padding, (False, True), "asymmetric")
    finally:
        recv_hook.remove()
    if sail_ep8.ep.rank() == 1:
        assert received_rows and all(count == 0 for count in received_rows)
