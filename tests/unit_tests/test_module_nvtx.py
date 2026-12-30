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
        assert events.count("mcore.module:decoder.layer") == 1
        assert "mcore.bwd:decoder.layer" in events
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
    assert events[-3:] == ["mcore.bwd:model.embedding", "lookup", "/mcore.bwd:model.embedding"]


def test_function_and_nested_ownership(events):
    @module_function("decoder.cross_entropy")
    def loss(x):
        return x.sum()

    model = nn.Module()
    model.layers = nn.ModuleList([nn.Sequential()])
    model.layers[0].add_module("mlp", nn.Linear(4, 4))
    with module_nvtx([model]):
        loss(model.layers[0](torch.randn(2, 4))).backward()
    assert "mcore.bwd:decoder.cross_entropy" in events
    assert "mcore.bwd:decoder.mlp" in events
    assert "mcore.bwd:decoder.layer" not in events


def test_cleanup_after_exception(events):
    model = nn.Module()
    model.mlp = nn.Linear(4, 4)
    with pytest.raises(RuntimeError), module_nvtx([model]):
        model.mlp(torch.ones(2, 8))
    assert events == ["mcore.module:decoder.mlp", "/mcore.module:decoder.mlp"]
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
    assert events.count("mcore.bwd:decoder.layer") == 2


def test_existing_pre_hook_raises(events):
    def fail(*args):
        raise ValueError("existing hook")

    model = nn.Module()
    model.mlp = nn.Linear(4, 4)
    model.mlp.register_forward_pre_hook(fail)
    with pytest.raises(ValueError, match="existing hook"), module_nvtx([model]):
        model.mlp(torch.ones(2, 4))
    assert events == ["mcore.module:decoder.mlp", "/mcore.module:decoder.mlp"]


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
