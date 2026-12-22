# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay the MCore BF16 MegaMoE adapter against a dense, unsharded reference."""

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core.transformer.moe.megakernel.factory import build_megakernel_backend
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded
from tests.unit_tests.test_utilities import Utils


def _reference(x, probs, routes, padding, fc1, fc2, limit):
    """Use the boolean mask directly, without compacting routes or calling TE."""
    scores = probs * routes * ~padding.T.reshape(-1, 1)
    flat = x.flatten(0, 1)
    result = torch.zeros_like(flat, dtype=torch.float32)
    for i, (w1, w2) in enumerate(zip(fc1, fc2)):
        gate, up = F.linear(flat, w1).float().chunk(2, dim=-1)
        act = F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
        result = result + F.linear((act * scores[:, i : i + 1]).bfloat16(), w2).float()
    return result.bfloat16().view_as(x)


def test_te_bf16_ep8_replay():
    """Check outputs and all gradients, including a selected zero-probability route."""
    if not torch.cuda.is_available() or Utils.world_size != 8:
        pytest.skip("BF16 MegaMoE requires eight devices")
    te = pytest.importorskip("transformer_engine.pytorch")
    if not hasattr(te, "bf16_mega_moe") or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Transformer Engine with SM89 BF16 MegaMoE")
    Utils.initialize_distributed()
    group = dist.group.WORLD
    rank = group.rank()
    hidden, width, count, topk = 256, 256, 16, 6
    local = count // group.size()
    limit = 10.0
    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=hidden,
        num_attention_heads=4,
        num_moe_experts=count,
        moe_ffn_hidden_size=width,
        moe_router_topk=topk,
        moe_grouped_gemm=True,
        gated_linear_unit=True,
        activation_func=F.silu,
        activation_func_clamp_value=limit,
        moe_megakernel_backend="te_bf16",
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
    )
    # Same global weights on every rank. Scale FC1 to exercise both clamp boundaries.
    seeded(410)
    fc1 = (torch.randn(count, 2 * width, hidden, device="cuda") * (6 / hidden**0.5)).bfloat16()
    fc2 = (torch.randn(count, hidden, width, device="cuda") / width**0.5).bfloat16()
    seeded(411 + rank)
    x = torch.randn(512, 2, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    padding = torch.zeros(2, 512, device="cuda", dtype=torch.bool)
    padding[1, -3:] = True
    # Expert 0 sees every token, experts 1..14 share five slots, and 15 is empty.
    rows = torch.arange(1024, device="cuda")[:, None]
    slots = torch.arange(topk - 1, device="cuda")
    routes = torch.zeros(1024, count, device="cuda", dtype=torch.bool)
    routes[:, 0] = True
    routes.scatter_(1, 1 + (rows + slots + rank) % (count - 2), True)
    probs = torch.rand(routes.shape, device="cuda") * routes
    probs[0, 0] = 0
    probs = (probs / probs.sum(dim=1, keepdim=True)).requires_grad_()

    def run(x, probs, w1, w2):
        experts = torch.nn.Module()
        for name, weights in (("linear_fc1", w1), ("linear_fc2", w2)):
            linear = torch.nn.Module()
            for i, weight in enumerate(weights):
                setattr(linear, f"weight{i}", weight)
            setattr(experts, name, linear)
        backend = build_megakernel_backend(
            config=cfg,
            ep_group=group,
            routed_experts=experts,
            shared_experts=None,
            num_local_experts=local,
        )
        return backend(x, probs, routes, padding)

    owned = slice(rank * local, (rank + 1) * local)
    inputs = dict(x=x, probs=probs, w1=fc1[owned].requires_grad_(), w2=fc2[owned].requires_grad_())
    outputs, grads = assert_replays_bit_exact(
        run, inputs, grad_outputs={"out": dy}, what="TE BF16 MegaMoE EP8"
    )
    ref = _reference(x, probs, routes, padding, fc1.requires_grad_(), fc2.requires_grad_(), limit)
    dx, dp, dw1, dw2 = torch.autograd.grad(ref, (x, probs, fc1, fc2), dy)
    # Each dense reference sees just its source tokens. Owners receive gradients from all ranks.
    dw1, dw2 = dw1.float(), dw2.float()
    dist.all_reduce(dw1)
    dist.all_reduce(dw2)
    assert grads["in.probs"][0, 0] != 0
    assert torch.count_nonzero(grads["in.probs"][dp == 0]) == 0
    for actual, expected in (
        (outputs["out"], ref),
        (grads["in.x"], dx),
        (grads["in.probs"], dp),
        (grads["in.w1"], dw1[owned]),
        (grads["in.w2"], dw2[owned]),
    ):
        # The reference rounds partial expert gradients to BF16 before the EP reduction.
        diff = (actual.float() - expected.float()).flatten(1).norm(dim=1)
        scale = expected.float().flatten(1).norm(dim=1)
        assert torch.all(diff <= 0.025 * scale)
