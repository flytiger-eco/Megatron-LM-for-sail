# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.tensor_parallel import layers as tp_layers


class _FakeDeepGemm:
    """Minimal reference implementation of DeepGEMM BF16 GEMM entrypoints for unit testing."""

    def __init__(self):
        self.calls = []

    def bf16_gemm_nt(self, a: torch.Tensor, b: torch.Tensor, d: torch.Tensor) -> None:
        self.calls.append(("nt", tuple(a.shape), tuple(b.shape), tuple(d.shape), d.dtype))
        d.copy_(torch.matmul(a.float(), b.float().t()).to(d.dtype))

    def bf16_gemm_nn(self, a: torch.Tensor, b: torch.Tensor, d: torch.Tensor) -> None:
        self.calls.append(("nn", tuple(a.shape), tuple(b.shape), tuple(d.shape), d.dtype))
        d.copy_(torch.matmul(a.float(), b.float()).to(d.dtype))

    def bf16_gemm_tn(
        self, a: torch.Tensor, b: torch.Tensor, d: torch.Tensor, c: torch.Tensor = None
    ) -> None:
        self.calls.append(
            ("tn", tuple(a.shape), tuple(b.shape), tuple(d.shape), d.dtype, c is d)
        )
        res = torch.matmul(a.float().t(), b.float())
        if c is not None:
            res = res + c.float()
        d.copy_(res.to(d.dtype))


def _patch_fake_env(monkeypatch, fake_dg=None, min_out_features=32, capturing=False):
    monkeypatch.setenv("NVTE_DEEPGEMM_BACKEND", "1")
    monkeypatch.delenv("NVTE_DEEPGEMM_BF16", raising=False)
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_LMHEAD_MIN_OUT_FEATURES", min_out_features)
    monkeypatch.setattr(tp_layers, "_tensors_on_same_cuda_device", lambda tensors: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_IMPORT_CHECKED", True)
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_MODULE", fake_dg)


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("NVTE_DEEPGEMM_BACKEND", raising=False)
    monkeypatch.delenv("NVTE_DEEPGEMM_BF16", raising=False)
    fake_dg = _FakeDeepGemm()
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_LMHEAD_MIN_OUT_FEATURES", 16)
    monkeypatch.setattr(tp_layers, "_tensors_on_same_cuda_device", lambda tensors: True)
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_IMPORT_CHECKED", True)
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_MODULE", fake_dg)

    x = torch.randn(4, 4, 16, dtype=torch.bfloat16)
    w = torch.randn(32, 16, dtype=torch.bfloat16)
    dy = torch.randn(4, 4, 32, dtype=torch.bfloat16)
    main_grad = torch.zeros(32, 16, dtype=torch.float32)

    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x, w, None, None) is None
    assert tp_layers._try_lmhead_deepgemm_bf16_dgrad(dy, w) is None
    assert tp_layers._try_lmhead_deepgemm_bf16_wgrad_accum(x.reshape(-1, 16), dy.reshape(-1, 32), main_grad) is False
    assert fake_dg.calls == []


def test_disabled_when_bf16_gate_off(monkeypatch):
    monkeypatch.setenv("NVTE_DEEPGEMM_BACKEND", "1")
    monkeypatch.setenv("NVTE_DEEPGEMM_BF16", "0")
    fake_dg = _FakeDeepGemm()
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_LMHEAD_MIN_OUT_FEATURES", 16)
    monkeypatch.setattr(tp_layers, "_tensors_on_same_cuda_device", lambda tensors: True)
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_IMPORT_CHECKED", True)
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_MODULE", fake_dg)

    x = torch.randn(4, 4, 16, dtype=torch.bfloat16)
    w = torch.randn(32, 16, dtype=torch.bfloat16)
    dy = torch.randn(4, 4, 32, dtype=torch.bfloat16)
    main_grad = torch.zeros(32, 16, dtype=torch.float32)

    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x, w, None, None) is None
    assert tp_layers._try_lmhead_deepgemm_bf16_dgrad(dy, w) is None
    assert tp_layers._try_lmhead_deepgemm_bf16_wgrad_accum(x.reshape(-1, 16), dy.reshape(-1, 32), main_grad) is False
    assert fake_dg.calls == []


@pytest.mark.parametrize("output_dtype", [None, torch.bfloat16, torch.float32])
def test_forward_dispatch_and_parity(monkeypatch, output_dtype):
    fake_dg = _FakeDeepGemm()
    _patch_fake_env(monkeypatch, fake_dg=fake_dg, min_out_features=32)

    x = torch.randn(4, 4, 16, dtype=torch.bfloat16)
    w = torch.randn(32, 16, dtype=torch.bfloat16)
    out = tp_layers._linear_forward(x, w, bias=None, output_dtype=output_dtype)

    expected_dtype = torch.bfloat16 if output_dtype is None else output_dtype
    expected = torch.matmul(x.float(), w.float().t()).to(expected_dtype)
    assert out.shape == (4, 4, 32)
    assert out.dtype == expected_dtype
    assert torch.allclose(out, expected, atol=1e-2, rtol=1e-2)
    assert len(fake_dg.calls) == 1
    assert fake_dg.calls[0][0] == "nt"


def test_forward_fallbacks(monkeypatch):
    fake_dg = _FakeDeepGemm()
    _patch_fake_env(monkeypatch, fake_dg=fake_dg, min_out_features=32)

    x = torch.randn(4, 4, 16, dtype=torch.bfloat16)
    w = torch.randn(32, 16, dtype=torch.bfloat16)
    bias = torch.randn(32, dtype=torch.bfloat16)

    # Bias present -> fallback
    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x, w, bias, None) is None
    # Below minimum vocab threshold -> fallback
    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x, w[:16].contiguous(), None, None) is None
    # Unaligned M -> fallback
    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x[:3, :1], w, None, None) is None
    # Non-BF16 dtype -> fallback
    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x.float(), w.float(), None, None) is None
    # Unsupported output dtype -> fallback
    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x, w, None, torch.float16) is None
    # Missing deep_gemm module -> fallback
    _patch_fake_env(monkeypatch, fake_dg=None, min_out_features=32)
    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x, w, None, None) is None
    # CUDA graph stream capture -> fallback
    _patch_fake_env(monkeypatch, fake_dg=fake_dg, min_out_features=32, capturing=True)
    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x, w, None, None) is None
    assert fake_dg.calls == []


def test_dgrad_dispatch_and_fallbacks(monkeypatch):
    fake_dg = _FakeDeepGemm()
    _patch_fake_env(monkeypatch, fake_dg=fake_dg, min_out_features=32)

    dy = torch.randn(4, 4, 32, dtype=torch.bfloat16)
    w = torch.randn(32, 16, dtype=torch.bfloat16)

    gi = tp_layers._try_lmhead_deepgemm_bf16_dgrad(dy, w)
    expected = torch.matmul(dy.float(), w.float()).to(torch.bfloat16)
    assert gi is not None
    assert gi.shape == (4, 4, 16)
    assert torch.allclose(gi, expected, atol=1e-2, rtol=1e-2)
    assert len(fake_dg.calls) == 1
    assert fake_dg.calls[0][0] == "nn"

    # Non-contiguous weight -> fallback
    w_nc = w.t().contiguous().t()
    assert not w_nc.is_contiguous()
    assert tp_layers._try_lmhead_deepgemm_bf16_dgrad(dy, w_nc) is None
    # Small vocab -> fallback
    assert tp_layers._try_lmhead_deepgemm_bf16_dgrad(dy[..., :16], w[:16].contiguous()) is None


def test_wgrad_accum_dispatch_and_fallbacks(monkeypatch):
    fake_dg = _FakeDeepGemm()
    _patch_fake_env(monkeypatch, fake_dg=fake_dg, min_out_features=32)

    x_2d = torch.randn(16, 16, dtype=torch.bfloat16)
    dy_2d = torch.randn(16, 32, dtype=torch.bfloat16)
    init_grad = torch.randn(32, 16, dtype=torch.float32)
    main_grad = init_grad.clone()

    used = tp_layers._try_lmhead_deepgemm_bf16_wgrad_accum(x_2d, dy_2d, main_grad)
    expected = init_grad + torch.matmul(dy_2d.float().t(), x_2d.float())
    assert used is True
    assert torch.allclose(main_grad, expected, atol=1e-3, rtol=1e-3)
    assert len(fake_dg.calls) == 1
    assert fake_dg.calls[0] == ("tn", (16, 32), (16, 16), (32, 16), torch.float32, True)

    # Non-contiguous main_grad -> fallback
    mg_nc = main_grad.t().contiguous().t()
    assert not mg_nc.is_contiguous()
    assert tp_layers._try_lmhead_deepgemm_bf16_wgrad_accum(x_2d, dy_2d, mg_nc) is False
    # Wrong dtype -> fallback
    assert (
        tp_layers._try_lmhead_deepgemm_bf16_wgrad_accum(x_2d, dy_2d, main_grad.bfloat16())
        is False
    )
    # Missing entrypoint -> fallback
    _patch_fake_env(monkeypatch, fake_dg=SimpleNamespace(), min_out_features=32)
    assert tp_layers._try_lmhead_deepgemm_bf16_wgrad_accum(x_2d, dy_2d, main_grad) is False


def test_cpu_tensors_rejected_without_cuda(monkeypatch):
    monkeypatch.setenv("NVTE_DEEPGEMM_BACKEND", "1")
    monkeypatch.delenv("NVTE_DEEPGEMM_BF16", raising=False)
    monkeypatch.setattr(tp_layers, "_DEEPGEMM_LMHEAD_MIN_OUT_FEATURES", 16)
    x = torch.randn(8, 16, dtype=torch.bfloat16)
    w = torch.randn(32, 16, dtype=torch.bfloat16)
    assert tp_layers._try_lmhead_deepgemm_bf16_forward(x, w, None, None) is None
