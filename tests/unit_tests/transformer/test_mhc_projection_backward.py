"""Compare TE and Triton through the real single-pass mHC autograd graph."""

from unittest.mock import patch

import pytest
import torch

from megatron.core.transformer import hyper_connection as hc
from megatron.core.transformer.transformer_config import TransformerConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires device execution")
@pytest.mark.parametrize("n,entry", [(65, False), (128, True), (4096, False), (8192, False)])
def test_te_mhc_backward(monkeypatch, n, entry):
    """Both the first-stream selection and the normal aggregation must preserve bits."""
    te = pytest.importorskip("transformer_engine.pytorch")
    available = getattr(te, "is_mhc_projection_backward_available", None)
    if available is None or not available():
        pytest.skip("Fused mHC projection backward is unavailable")

    monkeypatch.setenv("V41_MHC_TRITON", "1")
    monkeypatch.setenv("V41_MHC_TE_BWD", "1")
    monkeypatch.setattr(hc, "_SINGLE_PASS_FUSED_GRAD_ADD", "exact")
    torch.manual_seed(410)
    config = TransformerConfig(
        num_layers=2,
        hidden_size=5120,
        num_attention_heads=40,
        enable_mhc_connections=True,
        mhc_single_pass=True,
        mhc_num_residual_streams=4,
        mhc_sinkhorn_iterations=20,
        use_fused_mhc=False,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    module = hc.HyperConnectionModule(config, 1).cuda()
    assert module._te_mhc_backward
    x = torch.randn(n, 1, 20480, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    previous = torch.randn(n, 1, 4, device="cuda", requires_grad=True)
    inputs = (x, *module.parameters()) + (() if entry else (previous,))

    def forward(enabled):
        module._te_mhc_backward = enabled
        state = hc.SinglePassMHCState(None if entry else previous)
        result = module(x, mhc_state=state, return_residual=True)
        return (*result, state.pre_mix)

    reference = forward(False)
    dy = tuple(torch.randn_like(t) for t in reference)
    expected = torch.autograd.grad(reference, inputs, dy)
    with patch.object(te, "mhc_projection_backward", wraps=te.mhc_projection_backward) as call:
        actual = forward(True)
        gradients = torch.autograd.grad(actual, inputs, dy)
        assert call.call_count == int(n % 64 == 0)
    for left, right in zip((*reference, *expected), (*actual, *gradients)):
        assert left.dtype == right.dtype
        assert torch.equal(
            left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)
        )
