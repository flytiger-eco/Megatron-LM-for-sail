# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks with a recording NVTX sink and real autograd."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn

from megatron.core.module_nvtx import module_function, module_nvtx
from megatron.core.pipeline_parallel.schedules import deallocate_output_tensor


@pytest.fixture
def events(monkeypatch):
    stack = []
    result = []

    def push(name):
        stack.append(name)
        result.append(name)

    def pop():
        result.append("/" + stack.pop())

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", push)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", pop)
    yield result
    assert not stack


def test_decoder_boundaries_only_during_capture(events):
    class MambaMixer(nn.Linear):
        pass

    class YarnRotaryEmbedding(nn.Module):
        def forward(self):
            return torch.ones(2, 4)

    model = nn.Module()
    model.rotary_pos_emb = YarnRotaryEmbedding()
    model.decoder = nn.Module()
    model.encoder = nn.Module()
    model.encoder.layers = nn.ModuleList([nn.Module()])
    model.encoder.layers[0].input_layernorm = nn.LayerNorm(4)
    layer = nn.Module()
    model.decoder.layers = nn.ModuleList([layer])
    layer.mixer = MambaMixer(4, 4)
    layer.input_layernorm = nn.LayerNorm(4)
    layer.pre_mlp_layernorm = nn.LayerNorm(4)
    other = nn.Module()
    model.decoder.layers.append(other)
    other.self_attention = nn.Module()
    other.self_attention.rotary_pos_emb = YarnRotaryEmbedding()
    other.mixer = nn.Linear(4, 4)
    other.pre_mlp_layernorm = nn.Identity()

    def run():
        x = model.rotary_pos_emb()
        return layer.pre_mlp_layernorm(layer.mixer(layer.input_layernorm(x)))

    reference = run()
    reference.square().sum().backward()
    expected = layer.mixer.weight.grad.clone()
    model.zero_grad()
    assert not events
    with module_nvtx([model]):
        assert not model.encoder.layers[0].input_layernorm._forward_hooks
        assert not other.self_attention.rotary_pos_emb._forward_hooks
        assert not other.mixer._forward_hooks
        assert not other.pre_mlp_layernorm._forward_hooks
        output = run()
        output.square().sum().backward()
    torch.testing.assert_close(output, reference)
    torch.testing.assert_close(layer.mixer.weight.grad, expected)
    events = [e.partition("@")[0] for e in events]
    assert events.count("mcore.module:decoder.yarn") == 1
    assert "mcore.bwd:decoder.yarn" not in events
    for role in ("input_norm", "mamba", "pre_mlp_norm"):
        assert events.count(f"mcore.module:decoder.{role}") == 1
        assert f"mcore.bwd:decoder.{role}" in events
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_first_call_and_viewless_output(events):
    model = nn.Module()
    layer = nn.Linear(8, 8)
    model.layers = nn.ModuleList([layer])
    x = torch.randn(2, 8, requires_grad=True)
    with module_nvtx([model, model]):
        output = layer(input=x)
        assert output._base is None
        output.sum().backward()
        label = "scope.decoder_linear.layer@torch.nn.modules.linear.Linear"
        assert events.count("mcore.module:" + label) == 1
        assert "mcore.bwd:" + label in events
        deallocate_output_tensor(layer(x), True)
    expected = x.grad.clone()
    events.clear()
    x.grad = None
    layer(x).sum().backward()
    torch.testing.assert_close(x.grad, expected)
    assert not events


def test_embedding_backward_contains_lookup(events):
    model = nn.Module()
    model.embedding = nn.Embedding(8, 4)
    with module_nvtx([model]):
        out = model.embedding(input=torch.tensor([1, 3]))
        out.grad_fn.register_prehook(lambda _: events.append("lookup"))
        out.sum().backward()
    label = "mcore.bwd:model.embedding@torch.nn.modules.sparse.Embedding"
    assert events[-3:] == [label, "lookup", "/" + label]


def test_function_and_nested_ownership(events):
    @module_function("decoder.cross_entropy")
    def loss(x):
        return x.sum()

    model = nn.Module()
    model.layers = nn.ModuleList([nn.Sequential()])
    model.layers[0].add_module("mlp", nn.Linear(4, 4))
    with module_nvtx([model]):
        loss(model.layers[0](torch.randn(2, 4))).backward()
    assert f"mcore.bwd:decoder.cross_entropy@{loss.__module__}.{loss.__qualname__}()" in events
    assert "mcore.bwd:decoder.mlp@torch.nn.modules.linear.Linear" in events
    assert not any(e.startswith("mcore.bwd:scope.") for e in events)


def test_cleanup_after_exception(events):
    model = nn.Module()
    model.mlp = nn.Linear(4, 4)
    with pytest.raises(RuntimeError), module_nvtx([model]):
        model.mlp(torch.ones(2, 8))
    label = "mcore.module:decoder.mlp@torch.nn.modules.linear.Linear"
    assert events == [label, "/" + label]
    assert not model.mlp._forward_hooks and not model.mlp._forward_pre_hooks


def test_parent_claims_work_before_child_and_stops_at_input(events):
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Linear(4, 4)

        def forward(self, x):
            return self.mlp(x.sin()).cos()

    model = nn.Module()
    model.layers = nn.ModuleList([Layer()])
    x = torch.randn(2, 4, requires_grad=True).relu()
    with module_nvtx([model]):
        model.layers[0](x).sum().backward()
    # Both cos and sin, excluding the caller's relu and the child's nodes.
    label = f"scope.decoder_layer.layer@{Layer.__module__}.{Layer.__qualname__}"
    assert events.count("mcore.bwd:" + label) == 2


def test_hybrid_layer_scopes_keep_distinct_bindings(events):
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Linear(4, 4), nn.ReLU()])
    with module_nvtx([model]):
        model.layers[1](model.layers[0](torch.randn(2, 4))).sum().backward()
    for label in (
        "scope.decoder_linear.layer@torch.nn.modules.linear.Linear",
        "scope.decoder_relu.layer@torch.nn.modules.activation.ReLU",
    ):
        assert "mcore.module:" + label in events
        assert "mcore.bwd:" + label in events


def test_existing_pre_hook_raises(events):
    def fail(*args):
        raise ValueError("existing hook")

    model = nn.Module()
    model.mlp = nn.Linear(4, 4)
    model.mlp.register_forward_pre_hook(fail)
    with pytest.raises(ValueError, match="existing hook"), module_nvtx([model]):
        model.mlp(torch.ones(2, 4))
    label = "mcore.module:decoder.mlp@torch.nn.modules.linear.Linear"
    assert events == [label, "/" + label]


def test_worker_sync_is_limited_to_active_step(events):
    @module_function("training.grad_sync")
    def sync():
        return None

    with ThreadPoolExecutor(1) as worker:
        worker.submit(sync).result()
        with module_nvtx([]):
            with pytest.raises(RuntimeError, match="already active"), module_nvtx([]):
                pass
            worker.submit(sync).result()
        worker.submit(sync).result()
    assert events == ["mcore.module:training.grad_sync", "/mcore.module:training.grad_sync"]


class _Dispatcher:
    def dispatch_postprocess(self, x):
        return x.cos()

    def combine_preprocess(self, x):
        return x.sin()


class _MoE(nn.Module):
    def __init__(self, shared) -> None:
        super().__init__()
        self.experts = nn.Linear(4, 4)
        self.shared_experts = nn.Linear(4, 4) if shared else None
        self.token_dispatcher = _Dispatcher()

    def route(self, x):
        return x.sin()

    def preprocess(self, x):
        return x.cos()

    def dispatch(self, x):
        return x.sin()

    def combine(self, x):
        return x.cos()

    def postprocess(self, x):
        return x.sin()

    def forward(self, x):
        y = self.token_dispatcher.dispatch_postprocess(
            self.dispatch(self.preprocess(self.route(x)))
        )
        y = self.combine(self.token_dispatcher.combine_preprocess(self.experts(y)))
        if self.shared_experts:
            y = y + self.shared_experts(x)
        return self.postprocess(y)


@pytest.mark.parametrize("shared", [False, True])
def test_moe_partition_and_backward_evidence(events, shared):
    model = nn.Module()
    moe = model.mlp = _MoE(shared)
    x = torch.randn(2, 4, requires_grad=True)
    reference = moe(x)
    grad = torch.autograd.grad(reference.sum(), x)[0]
    assert not events
    with module_nvtx([model, model]):
        output = moe(x)
        torch.testing.assert_close(output, reference)
        torch.testing.assert_close(torch.autograd.grad(output.sum(), x)[0], grad)
        children = ["router", "dispatch", "experts", "combine", "postprocess"]
        if shared:
            children.append("shared")
        assert (
            events.count(
                "mcore.group:decoder.moe=" + ",".join("decoder.moe." + key for key in children)
            )
            == 1
        )
        for key in children:
            prefix = f"decoder.moe.{key}@"
            labels = [e[13:] for e in events if e.startswith("mcore.module:" + prefix)]
            assert labels
            for label in labels:
                assert events[events.index("mcore.bwd:" + label) - 1] == "mcore.parent:decoder.moe"
        events.clear()
        moe.experts(x).sum().backward()
        assert "mcore.parent:decoder.moe" not in events
    assert not vars(moe.token_dispatcher)
    assert "route" not in vars(moe)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


@pytest.mark.parametrize(
    "flag", ["shared_expert_overlap", "overlap_dispatch_backward_with_experts_wgrad"]
)
def test_incomplete_moe_does_not_advertise_a_partition(events, flag):
    model = nn.Module()
    model.mlp = _MoE(False)
    model.mlp.config = type("Config", (), {})()
    setattr(model.mlp if flag == "shared_expert_overlap" else model.mlp.config, flag, True)
    with module_nvtx([model]):
        model.mlp(torch.ones(2, 4)).sum().backward()
    assert all("decoder.moe@" in e for e in events)
    assert events


def test_inconsistent_moe_restores_methods(events):
    first, second = nn.Module(), nn.Module()
    first.mlp = _MoE(False)
    first.mlp.route = torch.sin
    second.mlp = _MoE(True)
    with pytest.raises(ValueError, match="Inconsistent MoE"), module_nvtx([first, second]):
        pytest.fail("mixed partition was accepted")
    assert first.mlp.route is torch.sin
    assert "dispatch" not in vars(first.mlp)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in first.modules())


def test_residual_methods_only_shadow_the_captured_instance(events):
    class Layer(nn.Module):
        def _apply_mlp_bda_step(self, x):
            return x.sin()

        _apply_self_attn_bda_step = _apply_mixer_bda = _apply_mlp_bda_step

    layer, other = Layer(), Layer()
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    x = torch.ones(2, requires_grad=True)
    with module_nvtx([model]):
        other._apply_mlp_bda_step(x)
        assert not events
        layer._apply_self_attn_bda_step(
            layer._apply_mixer_bda(layer._apply_mlp_bda_step(x))
        ).sum().backward()
    for name in ("mamba", "attention", "ffn"):
        assert any(e.startswith(f"mcore.bwd:decoder.{name}_residual@") for e in events)
    assert not any(k.startswith("_apply") for k in vars(layer))
