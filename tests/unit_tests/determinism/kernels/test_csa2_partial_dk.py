# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Numerical and replay checks for the optional CSA2 BF16 score backward."""

import os
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from megatron.core.ops.attention.csa import dsv41_partial, sparse
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


@pytest.fixture(scope="module")
def score_backward(tmp_path_factory):
    """Build once per worker without changing the checkout or racing other ranks."""
    major, minor = torch.cuda.get_device_capability()
    if major < 8:
        pytest.skip("BF16 tensor cores require SM80 or newer")
    library = tmp_path_factory.mktemp("partial_dk") / "dsv41_partial_dk.so"
    build = Path(dsv41_partial.__file__).with_name("build_partial.sh")
    subprocess.run(
        ["bash", str(build), str(library)],
        env={**os.environ, "ARCH": f"sm_{major}{minor}"},
        check=True,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dsv41_partial, "_LIBRARY", library)
        yield dsv41_partial.score_backward


def _fp32_reference(q, k, weights, ids, starts, visible, ds):
    """Differentiate dense scores on the CPU to avoid TF32 and device scatter atomics."""
    q, k, weights = (x.cpu().float().requires_grad_() for x in (q, k, weights))
    ids, starts, visible, ds = (x.cpu() for x in (ids, starts, visible, ds))
    scores = ((q @ k.T).relu() * weights.unsqueeze(-1)).sum(dim=1) / 64
    valid = (ids >= 0) & (ids < visible[:, None])
    keys = (starts[:, None] + ids).masked_fill(~valid, 0).long()
    selected = scores.gather(1, keys).masked_fill(~valid, 0)
    return torch.autograd.grad(selected, (q, k, weights), ds)


def test_partial_dk_shared_keys_replay(monkeypatch, score_backward):
    """All eight warps reduce shared keys, with a tail in the second iteration."""
    seeded()
    t, n = 257, 520
    ids = torch.arange(512, device="cuda", dtype=torch.int32).repeat(t, 1)
    ids[0] = -1
    starts = torch.arange(t, device="cuda", dtype=torch.int32) % 5
    visible = torch.full_like(starts, 512)
    visible[1] = 0
    visible[2] = 31
    ds = torch.randn(t, 512, device="cuda")
    # Exact dot products keep the ReLU mask independent of reduction order.
    q = torch.randint(-8, 9, (t, 32, 128), device="cuda").bfloat16()
    k = torch.randint(-8, 9, (n, 128), device="cuda").bfloat16()
    weights = torch.randn(t, 32, device="cuda", dtype=torch.bfloat16)
    inputs = (q, k, weights, ids, starts, visible, ds)
    # Match the model call so index checks cannot synchronize away the contention.
    outputs, _ = assert_replays_bit_exact(
        partial(score_backward, check_indices=False),
        inputs,
        backward=False,
        contention=True,
        what="CSA2 partial dK",
    )
    grads = tuple(outputs[f"out[{i}]"] for i in range(3))
    assert grads[0][:2].count_nonzero() == 0
    assert grads[1][516:].count_nonzero() == 0
    for grad, ref in zip(grads, _fp32_reference(*inputs)):
        assert grad.dtype == torch.float32
        assert (grad.cpu() - ref).norm() < 3e-6 * ref.norm()

    ctx = SimpleNamespace(saved_tensors=inputs)
    dy = torch.ones((), device="cuda")
    monkeypatch.setenv("V41_PARTIAL_DK", "1")
    actual = sparse._SparseLoss.backward(ctx, dy)[:3]
    assert all(bytes_equal(a, b.bfloat16()) for a, b in zip(actual, grads))
    monkeypatch.setenv("V41_PARTIAL_DK", "0")
    expected = sparse._SparseLoss.backward(ctx, dy)[:3]
    for a, b in zip(actual, expected):
        assert (a.float() - b.float()).norm() < 3e-3 * b.float().norm()
    ids[3, 0] = ids[3, 1]
    with pytest.raises(ValueError, match="duplicate valid key"):
        score_backward(*inputs)


def test_partial_dk_three_terms(score_backward):
    """One positive edge needs three BF16 terms even though its BF16 result rounds to 1."""
    q = torch.zeros(1, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.zeros(1, 32, device="cuda", dtype=torch.bfloat16)
    q[0, 0, 0] = k[0, 0] = 1
    weights[0, 0] = 64
    ids = torch.full((1, 512), -1, device="cuda", dtype=torch.int32)
    ids[0, -1] = 0
    ds = torch.zeros_like(ids, dtype=torch.float32)
    ds[0, -1] = 1 + 2**-10 + 2**-20
    inputs = (q, k, weights, ids, ids.new_zeros(1), ids.new_ones(1), ds)
    for grad, ref in zip(score_backward(*inputs), _fp32_reference(*inputs)):
        torch.testing.assert_close(grad.cpu(), ref, rtol=0, atol=0)


def test_partial_dk_misaligned_topk(monkeypatch):
    """A contiguous int32 slice can start four bytes past an aligned address."""
    ids = torch.arange(513, device="cuda", dtype=torch.int32)[1:].view(1, 512)
    assert ids.is_contiguous() and ids.data_ptr() % 16 == 4
    q = torch.ones(1, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.ones(4, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.ones(1, 32, device="cuda", dtype=torch.bfloat16)
    ds = torch.ones_like(ids, dtype=torch.float32)
    inputs = (q, k, weights, ids, ids.new_zeros(1), ids.new_full((1,), 4), ds)
    with pytest.raises(ValueError, match="16-byte aligned"):
        dsv41_partial.score_backward(*inputs)
    ctx = SimpleNamespace(saved_tensors=inputs)
    dy = torch.tensor(2.0, device="cuda")
    monkeypatch.setenv("V41_PARTIAL_DK", "0")
    expected = sparse._SparseLoss.backward(ctx, dy)[:3]
    monkeypatch.setenv("V41_PARTIAL_DK", "1")
    actual = sparse._SparseLoss.backward(ctx, dy)[:3]
    assert all(bytes_equal(a, b) for a, b in zip(actual, expected))
