"""Reference checks for the packed CSA2 indexer."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_native import (
    ChunkedDenseLoss,
    ChunkedScores,
)
from megatron.core.transformer.experimental_attention_variant.dsa import compute_dsa_indexer_loss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires accelerator")
def test_chunked_indexer_gradients():
    # Cross a 256-row tile boundary and use a non-power-of-two key count.
    torch.manual_seed(17)
    n, k = 259, 127
    q = torch.randn(n, 32, 128, device="cuda", requires_grad=True)
    key = torch.randn(k, 128, device="cuda", requires_grad=True)
    weights = torch.randn(n, 32, device="cuda", requires_grad=True)
    scores = ChunkedScores.apply(q, key, weights)
    expected = (torch.einsum("thd,kd->thk", q, key).relu() * weights[..., None]).sum(1)
    upstream = torch.randn_like(scores) * 1e-4
    torch.testing.assert_close(scores, expected, atol=1e-4, rtol=1e-4)
    params = q, key, weights
    actual_grads = torch.autograd.grad(scores, params, upstream)
    expected_grads = torch.autograd.grad(expected, params, upstream)
    for actual, ref in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires accelerator")
def test_chunked_dense_loss_masked_rows():
    torch.manual_seed(19)
    n, k = 12, 128
    q = torch.randn(n, 1, 64, 512, dtype=torch.bfloat16, device="cuda")
    key = torch.randn(k, 1, 512, dtype=torch.bfloat16, device="cuda")
    scores = torch.randn(n, k, device="cuda")
    scores[0] = -torch.inf
    scores[:, ::7] = -torch.inf
    scores.requires_grad_()
    idx = scores.topk(8).indices.int()
    valid = torch.arange(n, device="cuda") != 1
    lse = torch.randn(1, 64, n, device="cuda")
    lse[:, :, 2] = 150.0
    pg = SimpleNamespace(tp=SimpleNamespace(size=lambda: 1))
    scale = 512**-0.5
    actual = ChunkedDenseLoss.apply(scores, idx, q, key, valid, lse, scale, 0.01, pg)
    ref = compute_dsa_indexer_loss(
        scores.clone()[None],
        idx[None],
        q,
        key.unsqueeze(2).expand(-1, -1, 64, -1),
        scale,
        0.01,
        False,
        pg,
        mask=torch.zeros_like(scores).masked_fill(scores.isneginf(), -torch.inf),
        query_valid_rows=valid,
        calculate_per_token_loss=True,
        non_compressed_lse=lse,
    )
    torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-4)
    (grad,) = torch.autograd.grad(actual, scores)
    (expected,) = torch.autograd.grad(ref, scores)
    torch.testing.assert_close(grad, expected, atol=1e-5, rtol=1e-4)
    assert not torch.count_nonzero(grad[:2])
