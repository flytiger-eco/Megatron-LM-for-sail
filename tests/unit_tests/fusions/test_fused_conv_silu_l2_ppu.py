# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import os

import pytest
import torch
import torch.nn.functional as F

from megatron.core.fusions.fused_pre_gated_delta_rule import _L2NORM_EPS
from megatron.core.fusions.fused_pre_kda import fused_streamed_pre_kda
from megatron.core.ops.ssm import fused_conv_silu_l2_ppu as fused_conv_mod
from megatron.core.ops.ssm.fused_conv_silu_l2_ppu import (
    _choose_fwd_nt,
    can_use_fused_pre_gdn_ppu_bwd,
    can_use_fused_pre_gdn_ppu_fwd,
    can_use_fused_pre_kda_ppu_bwd,
    can_use_fused_pre_kda_ppu_fwd,
    fused_conv_silu_l2_ppu_fwd,
    fused_pre_kda_conv_ppu_bwd,
    fused_pre_kda_conv_ppu_fwd,
)


def _select_local_device() -> torch.device:
    if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count())
    return (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )


def _has_sm90_v900p() -> bool:
    if not torch.cuda.is_available():
        return False
    return fused_conv_mod._is_supported_device(_select_local_device())


requires_sm90_v900p = pytest.mark.skipif(
    not _has_sm90_v900p(), reason="PPU fused conv+SiLU+L2Norm kernel requires sm_90 900-series PPU."
)


def _fp64_conv_silu_l2_bwd_ref(qkv, weight, dq, dk, dv, H, D=128, eps=_L2NORM_EPS):
    T, B, C = qkv.shape
    x = qkv.detach().to(torch.float64).permute(1, 2, 0).requires_grad_(True)
    w = weight.detach().to(torch.float64).requires_grad_(True)
    u = F.conv1d(x, w, bias=None, padding=3, groups=C)[..., :T]
    s = F.silu(u).permute(0, 2, 1).view(B, T, 3, H, D)
    sq, sk, sv = s[:, :, 0], s[:, :, 1], s[:, :, 2]
    q = sq * torch.rsqrt((sq * sq).sum(dim=-1, keepdim=True) + eps)
    k = sk * torch.rsqrt((sk * sk).sum(dim=-1, keepdim=True) + eps)
    loss = (
        (q * dq.to(torch.float64)).sum()
        + (k * dk.to(torch.float64)).sum()
        + (sv * dv.to(torch.float64)).sum()
    )
    dx, dw = torch.autograd.grad(loss, (x, w))
    return dx.permute(2, 0, 1).contiguous(), dw.contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
@pytest.mark.parametrize(
    "cap,name,expected",
    [
        ((9, 0), "ZW-V900P", True),
        ((9, 0), "PPU-900S", True),
        ((8, 0), "PPU-890P", False),
        ((8, 0), "ZW-V900P", False),
        ((10, 0), "NVIDIA B200", False),
        ((10, 0), "ZW-V900P", False),
        ((9, 0), "NVIDIA H100 80GB HBM3", False),
    ],
)
def test_sm90_device_gating(monkeypatch, cap, name, expected):
    """Framework admission must restrict the PPU fused kernel to sm_90 900-series devices."""
    dev = _select_local_device()
    qkv = torch.randn(64, 1, 3 * 4 * 128, dtype=torch.bfloat16, device=dev)
    w = torch.randn(3 * 4 * 128, 1, 4, dtype=torch.bfloat16, device=dev)

    monkeypatch.delenv("MEGATRON_FUSED_CONV_USE_PPU", raising=False)
    monkeypatch.setattr(fused_conv_mod, "_supported_device_cache", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=None: cap)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=None: name)
    if expected:
        monkeypatch.setattr(fused_conv_mod, "_get_extension", lambda _dev=None: object())

    assert fused_conv_mod._is_supported_device(dev) is expected
    assert can_use_fused_pre_kda_ppu_fwd(qkv, w, num_heads=4, head_dim=128) is expected
    assert can_use_fused_pre_kda_ppu_bwd(qkv, w, num_heads=4, head_dim=128) is expected
    assert can_use_fused_pre_gdn_ppu_fwd(qkv, w, 4, 4, 128, 128) is expected
    assert can_use_fused_pre_gdn_ppu_bwd(qkv, w, 4, 4, 128, 128) is expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
def test_env_var_emergency_fallback(monkeypatch):
    """MEGATRON_FUSED_CONV_USE_PPU=0 must disable PPU admission and fall back cleanly."""
    dev = _select_local_device()
    qkv = torch.randn(64, 1, 3 * 4 * 128, dtype=torch.bfloat16, device=dev)
    w = torch.randn(3 * 4 * 128, 1, 4, dtype=torch.bfloat16, device=dev)

    monkeypatch.setattr(fused_conv_mod, "_is_supported_device", lambda _dev: True)
    monkeypatch.setattr(fused_conv_mod, "_get_extension", lambda _dev=None: object())

    monkeypatch.delenv("MEGATRON_FUSED_CONV_USE_PPU", raising=False)
    assert fused_conv_mod._is_enabled() is True
    assert can_use_fused_pre_kda_ppu_fwd(qkv, w, num_heads=4, head_dim=128) is True
    assert can_use_fused_pre_kda_ppu_bwd(qkv, w, num_heads=4, head_dim=128) is True
    assert can_use_fused_pre_gdn_ppu_fwd(qkv, w, 4, 4, 128, 128) is True
    assert can_use_fused_pre_gdn_ppu_bwd(qkv, w, 4, 4, 128, 128) is True

    monkeypatch.setenv("MEGATRON_FUSED_CONV_USE_PPU", "1")
    assert fused_conv_mod._is_enabled() is True
    assert can_use_fused_pre_kda_ppu_fwd(qkv, w, num_heads=4, head_dim=128) is True

    def _fail_if_called(_dev=None):
        raise AssertionError("Extension must not be built when disabled via env var")

    monkeypatch.setenv("MEGATRON_FUSED_CONV_USE_PPU", "0")
    monkeypatch.setattr(fused_conv_mod, "_get_extension", _fail_if_called)
    assert fused_conv_mod._is_enabled() is False
    assert can_use_fused_pre_kda_ppu_fwd(qkv, w, num_heads=4, head_dim=128) is False
    assert can_use_fused_pre_kda_ppu_bwd(qkv, w, num_heads=4, head_dim=128) is False
    assert can_use_fused_pre_gdn_ppu_fwd(qkv, w, 4, 4, 128, 128) is False
    assert can_use_fused_pre_gdn_ppu_bwd(qkv, w, 4, 4, 128, 128) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
def test_extension_error_caches_message_only(monkeypatch):
    """Build failure must cache only a string message so no traceback retains CUDA tensors."""
    dev = _select_local_device()
    qkv = torch.randn(16, 1, 3 * 2 * 32, dtype=torch.bfloat16, device=dev)
    w = torch.randn(3 * 2 * 32, 1, 4, dtype=torch.bfloat16, device=dev)

    monkeypatch.setattr(fused_conv_mod, "_is_supported_device", lambda _dev: True)
    monkeypatch.setattr(fused_conv_mod, "_extension", None)
    monkeypatch.setattr(fused_conv_mod, "_extension_error", None)

    def fail_build(_dev=None):
        raise RuntimeError("simulated build failure")

    monkeypatch.setattr(fused_conv_mod, "_get_extension", fail_build)
    with pytest.warns(RuntimeWarning, match="simulated build failure"):
        assert not can_use_fused_pre_kda_ppu_bwd(qkv, w, num_heads=2, head_dim=32)
    assert isinstance(fused_conv_mod._extension_error, str)
    assert "simulated build failure" in fused_conv_mod._extension_error


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
def test_large_batch_forward_splits_qk_and_v(monkeypatch):
    """B > 21845 must avoid unified grid.z = 3 * B > 65535 and launch QK/V separately."""
    dev = _select_local_device()
    B, T, H, D = 21846, 1, 1, 32
    C = 3 * H * D
    qkv = torch.empty(T, B, C, dtype=torch.bfloat16, device=dev)
    w = torch.empty(C, 1, 4, dtype=torch.bfloat16, device=dev)

    modes = []

    class _FakeExt:
        def launch_conv_fwd(self, *args):
            modes.append(args[-1])

    monkeypatch.setattr(fused_conv_mod, "_get_extension", lambda _dev=None: _FakeExt())
    monkeypatch.setattr(fused_conv_mod, "_get_sm_count", lambda _dev: 142)

    fused_conv_silu_l2_ppu_fwd(
        qkv, w, num_key_heads=H, num_value_heads=H, key_head_dim=D, value_head_dim=D
    )
    assert modes == [1, 0]


@requires_sm90_v900p
@pytest.mark.parametrize(
    "B,T,H,w_dtype",
    [
        (1, 1, 1, torch.bfloat16),
        (1, 2, 3, torch.bfloat16),
        (1, 3, 4, torch.bfloat16),
        (1, 4, 5, torch.bfloat16),
        (1, 7, 4, torch.bfloat16),
        (1, 65, 6, torch.bfloat16),
        (2, 129, 5, torch.bfloat16),
        (2, 513, 8, torch.float32),
        (1, 8192, 96, torch.bfloat16),
    ],
)
def test_fused_pre_kda_conv_ppu_bwd_vs_fp64(B, T, H, w_dtype):
    torch.manual_seed(1234 + T + H)
    dev = _select_local_device()
    D, W = 128, 4
    C = 3 * H * D
    qkv = torch.randn(T, B, C, dtype=torch.bfloat16, device=dev) * 0.5
    weight = torch.randn(C, 1, W, dtype=w_dtype, device=dev) * 0.5
    dq = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5
    dk = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5
    dv = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5

    ref_dx, ref_dw = _fp64_conv_silu_l2_bwd_ref(qkv, weight, dq, dk, dv, H, D)
    got_dx, got_dw = fused_pre_kda_conv_ppu_bwd(qkv, weight, dq, dk, dv, eps=_L2NORM_EPS)

    assert got_dx.shape == qkv.shape and got_dx.dtype == qkv.dtype
    assert got_dw.shape == weight.shape and got_dw.dtype == weight.dtype

    cos_x = F.cosine_similarity(got_dx.float().flatten(), ref_dx.float().flatten(), dim=0).item()
    cos_w = F.cosine_similarity(got_dw.float().flatten(), ref_dw.float().flatten(), dim=0).item()
    assert cos_x > 0.9999, f"d_qkv cos too low: {cos_x}"
    assert cos_w > 0.9999, f"d_weight cos too low: {cos_w}"


@requires_sm90_v900p
@pytest.mark.parametrize("D", [32, 64, 128])
def test_fused_streamed_pre_kda_e2e_parity_and_determinism(monkeypatch, D):
    torch.manual_seed(2026)
    dev = _select_local_device()
    B, T, H, W = 1, 1024, 16, 4
    C = 3 * H * D

    big = torch.randn(T, B, C + 256, dtype=torch.bfloat16, device=dev) * 0.5
    qkv_base = big[:, :, :C]
    raw_g_base = torch.randn(T, B, H * D, dtype=torch.bfloat16, device=dev) * 0.5
    gate_base = torch.randn(T, B, H * D, dtype=torch.bfloat16, device=dev) * 0.5
    beta_base = torch.randn(T, B, H, dtype=torch.bfloat16, device=dev) * 0.5
    w_base = torch.randn(C, 1, W, dtype=torch.bfloat16, device=dev) * 0.5

    gq = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5
    gk = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5
    gv = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5
    ggate = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5
    gbeta = torch.randn(B, T, H, dtype=torch.bfloat16, device=dev) * 0.5
    graw = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5

    def run(enabled: bool):
        monkeypatch.setattr(fused_conv_mod, "_is_supported_device", lambda _dev: enabled)
        qkv = qkv_base.clone().detach().requires_grad_(True)
        raw_g = raw_g_base.clone().detach().requires_grad_(True)
        gate = gate_base.clone().detach().requires_grad_(True)
        beta = beta_base.clone().detach().requires_grad_(True)
        w = w_base.clone().detach().requires_grad_(True)
        outs = fused_streamed_pre_kda(qkv, raw_g, gate, beta, w, None, num_heads=H, head_dim=D)
        torch.autograd.backward(outs, (gq, gk, gv, ggate, gbeta, graw))
        return outs, (qkv.grad, raw_g.grad, gate.grad, beta.grad, w.grad)

    outs_ref, grads_ref = run(False)
    outs_opt, grads_opt = run(True)
    outs_opt2, grads_opt2 = run(True)

    for idx in (3, 4, 5):
        assert torch.equal(outs_ref[idx], outs_opt[idx]), f"Forward tail output {idx} mismatch!"
    for idx, name in ((0, "q"), (1, "k"), (2, "v")):
        assert torch.equal(outs_opt[idx], outs_opt2[idx]), f"Forward {name} not deterministic!"
        cos_f = F.cosine_similarity(
            outs_opt[idx].float().flatten(), outs_ref[idx].float().flatten(), dim=0
        ).item()
        assert cos_f > 0.99999, f"Forward {name} parity cos={cos_f}"
        torch.testing.assert_close(outs_opt[idx], outs_ref[idx], rtol=1e-2, atol=1e-2)

    for idx in (1, 2, 3):
        assert torch.equal(grads_ref[idx], grads_opt[idx]), f"Tail grad {idx} mismatch!"

    for idx, name in ((0, "d_qkv"), (4, "d_weight")):
        cos = F.cosine_similarity(
            grads_opt[idx].float().flatten(), grads_ref[idx].float().flatten(), dim=0
        ).item()
        assert cos > 0.99999, f"{name} parity cos={cos}"
        assert torch.equal(grads_opt[idx], grads_opt2[idx]), f"{name} is not deterministic!"


@requires_sm90_v900p
def test_lazy_negative_upstream_grads():
    """Aligned lazy negative views (is_neg=True) must resolve their sign before kernel launch."""
    torch.manual_seed(777)
    dev = _select_local_device()
    B, T, H, D = 2, 65, 4, 128
    C = 3 * H * D
    qkv = torch.randn(T, B, C, dtype=torch.bfloat16, device=dev) * 0.5
    w = torch.randn(C, 1, 4, dtype=torch.bfloat16, device=dev) * 0.5
    dq = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5
    dk = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5
    dv = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5

    neg_dq, neg_dk, neg_dv = dq._neg_view(), dk._neg_view(), dv._neg_view()
    assert neg_dq.is_neg() and neg_dk.is_neg() and neg_dv.is_neg()

    dx_neg, dw_neg = fused_pre_kda_conv_ppu_bwd(qkv, w, neg_dq, neg_dk, neg_dv)
    dx_mat, dw_mat = fused_pre_kda_conv_ppu_bwd(qkv, w, -dq, -dk, -dv)
    assert torch.equal(dx_neg, dx_mat)
    assert torch.equal(dw_neg, dw_mat)


@requires_sm90_v900p
def test_parallel_grad_bf16_roundtrip_consistency():
    """Upstream Q/K grads parallel to BF16-rounded forward outputs must yield near-zero grads."""
    torch.manual_seed(888)
    dev = _select_local_device()
    B, T, H, D = 1, 128, 8, 128
    C = 3 * H * D
    qkv = torch.randn(T, B, C, dtype=torch.bfloat16, device=dev) * 0.5
    w = torch.randn(C, 1, 4, dtype=torch.bfloat16, device=dev) * 0.5

    q_fwd, k_fwd, _ = fused_pre_kda_conv_ppu_fwd(qkv, w, num_heads=H, head_dim=D, eps=_L2NORM_EPS)
    zeros_v = torch.zeros_like(q_fwd)
    dx, dw = fused_pre_kda_conv_ppu_bwd(qkv, w, q_fwd, k_fwd, zeros_v, eps=_L2NORM_EPS)

    # Compare against the exact BF16-rounded forward Jacobian reference.
    x = qkv.detach().float().permute(1, 2, 0)
    wf = w.detach().float()
    u = F.conv1d(x, wf, padding=3, groups=C)[..., :T]
    ub = u.to(torch.bfloat16).float()
    s_rt = F.silu(ub).to(torch.bfloat16).float().permute(0, 2, 1).view(B, T, 3, H, D)
    sq, sk = s_rt[:, :, 0], s_rt[:, :, 1]
    lns_q = (sq * sq).sum(dim=-1, keepdim=True)
    lns_k = (sk * sk).sum(dim=-1, keepdim=True)
    rstd_q = torch.rsqrt(lns_q + _L2NORM_EPS)
    rstd_k = torch.rsqrt(lns_k + _L2NORM_EPS)
    dq_in = rstd_q * (
        q_fwd.float() - (rstd_q * rstd_q * (q_fwd.float() * sq).sum(-1, keepdim=True)) * sq
    )
    dk_in = rstd_k * (
        k_fwd.float() - (rstd_k * rstd_k * (k_fwd.float() * sk).sum(-1, keepdim=True)) * sk
    )
    assert dx.float().norm().item() < 0.05 * q_fwd.float().norm().item()
    assert dq_in.norm().item() < 0.05 * q_fwd.float().norm().item()
    assert dk_in.norm().item() < 0.05 * k_fwd.float().norm().item()
    assert torch.isfinite(dw).all()


@requires_sm90_v900p
def test_strided_upstream_grads():
    dev = _select_local_device()
    B, T, H, D, W = 2, 131, 8, 128, 4
    C = 3 * H * D
    qkv = torch.randn(T, B, C, dtype=torch.bfloat16, device=dev) * 0.5
    w = torch.randn(C, 1, W, dtype=torch.bfloat16, device=dev) * 0.5
    dq = torch.randn(B, T, D, H, dtype=torch.bfloat16, device=dev).transpose(2, 3)
    dk = torch.randn(B, T, D, H, dtype=torch.bfloat16, device=dev).transpose(2, 3)
    dv = torch.randn(B, T, D, H, dtype=torch.bfloat16, device=dev).transpose(2, 3)
    ref_dx, ref_dw = _fp64_conv_silu_l2_bwd_ref(qkv, w, dq, dk, dv, H, D)
    got_dx, got_dw = fused_pre_kda_conv_ppu_bwd(qkv, w, dq, dk, dv)
    assert (
        F.cosine_similarity(got_dx.float().flatten(), ref_dx.float().flatten(), dim=0).item()
        > 0.9999
    )
    assert (
        F.cosine_similarity(got_dw.float().flatten(), ref_dw.float().flatten(), dim=0).item()
        > 0.9999
    )


@requires_sm90_v900p
@pytest.mark.parametrize("D", [32, 64, 128])
@pytest.mark.parametrize("B,T,H", [(1, 1, 1), (1, 17, 3), (2, 65, 5), (3, 131, 7)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_pre_kda_subwarp_tail_and_offset(B, T, H, D, dtype):
    """Tail warps, non-dense projection rows, and contiguous but unaligned gradients."""
    torch.manual_seed(T + H + D)
    C = 3 * H * D
    qkv = torch.randn(T, B, C + 12, dtype=torch.bfloat16, device="cuda")[..., :C]
    weight = torch.randn(C, 1, 4, dtype=dtype, device="cuda")
    grads = [
        torch.randn(B * T * H * D + 1, dtype=torch.bfloat16, device="cuda")[1:].view(B, T, H, D)
        for _ in range(3)
    ]
    assert can_use_fused_pre_kda_ppu_bwd(qkv, weight, num_heads=H, head_dim=D)
    expected = _fp64_conv_silu_l2_bwd_ref(qkv, weight, *grads, H, D)
    actual = fused_pre_kda_conv_ppu_bwd(qkv, weight, *grads)
    repeated = fused_pre_kda_conv_ppu_bwd(qkv, weight, *grads, v_stream=torch.cuda.current_stream())
    for result, repeat, reference in zip(actual, repeated, expected):
        assert torch.equal(result, repeat)
        assert (result.double() - reference).norm() <= 0.005 * reference.norm()


@requires_sm90_v900p
@pytest.mark.parametrize("T,B", [(0, 2), (11, 0)])
def test_pre_kda_empty(T, B):
    x = torch.empty(T, B, 384, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(384, 1, 4, device="cuda")
    g = torch.empty(B, T, 4, 32, device="cuda", dtype=torch.bfloat16)
    dx, dw = fused_pre_kda_conv_ppu_bwd(x, w, g, g, g)
    assert dx.shape == x.shape and torch.count_nonzero(dw) == 0


@requires_sm90_v900p
def test_pre_kda_invalid_gradient_type():
    x = torch.empty(5, 1, 384, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(384, 1, 4, device="cuda")
    g = torch.empty(1, 5, 1, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="BF16 gradients"):
        fused_pre_kda_conv_ppu_bwd(x, w, g.float(), g, g)


@requires_sm90_v900p
@pytest.mark.parametrize(
    "T,H", [(129, 8), (8192, 2), (1023, 64), (1024, 64), (1025, 63), (2051, 24)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_paired_warp_reduction(T, H, dtype):
    """Exercise both dispatch paths with different statistics in the two half warps."""
    torch.manual_seed(T + H)
    C = 3 * H * 128
    x = torch.randn(T, 1, C + 64, device="cuda", dtype=torch.bfloat16)[..., :C]
    w = torch.randn(C, 1, 4, device="cuda", dtype=dtype) * 0.25
    grad = torch.randn(3, 1, T, H, 128, device="cuda", dtype=torch.bfloat16)
    x.view(T, 1, 3, H, 128)[:, :, 0, :, :64] *= 0.125
    grad[0, ..., 64:] = 0
    grad[1, ..., :64] = 0
    expected = _fp64_conv_silu_l2_bwd_ref(x, w, *grad, H)
    got = fused_pre_kda_conv_ppu_bwd(x, w, *grad)
    repeat = fused_pre_kda_conv_ppu_bwd(x, w, *grad, v_stream=torch.cuda.current_stream())
    for actual, other, ref in zip(got, repeat, expected):
        assert torch.equal(actual, other)
        assert (actual.double() - ref).norm() <= 0.005 * ref.norm()


@requires_sm90_v900p
def test_fallback_gating(monkeypatch):
    dev = _select_local_device()
    qkv = torch.randn(64, 1, 3 * 4 * 128, dtype=torch.bfloat16, device=dev)
    w = torch.randn(3 * 4 * 128, 1, 4, dtype=torch.bfloat16, device=dev)
    monkeypatch.setattr(fused_conv_mod, "_is_supported_device", lambda _dev: False)
    assert not can_use_fused_pre_kda_ppu_bwd(qkv, w, num_heads=4, head_dim=128)
    monkeypatch.setattr(fused_conv_mod, "_is_supported_device", lambda _dev: True)
    assert can_use_fused_pre_kda_ppu_bwd(qkv, w, num_heads=4, head_dim=128)
    assert not can_use_fused_pre_kda_ppu_bwd(qkv, w, num_heads=4, head_dim=128, cp_active=True)
    assert not can_use_fused_pre_kda_ppu_bwd(
        qkv,
        w,
        num_heads=4,
        head_dim=128,
        cu_seqlens=torch.tensor([0, 64], dtype=torch.int32, device=dev),
    )


@requires_sm90_v900p
@pytest.mark.parametrize(
    "B,T,H,D,w_dtype",
    [
        (1, 1, 1, 128, torch.bfloat16),
        (1, 3, 3, 128, torch.bfloat16),
        (1, 7, 5, 64, torch.bfloat16),
        (2, 129, 7, 32, torch.float32),
        (2, 513, 8, 128, torch.float32),
        (1, 8192, 96, 128, torch.bfloat16),
    ],
)
def test_fused_pre_kda_conv_ppu_fwd_vs_fp64(B, T, H, D, w_dtype):
    torch.manual_seed(4321 + T + H + D)
    dev = _select_local_device()
    C = 3 * H * D
    qkv = torch.randn(T, B, C, dtype=torch.bfloat16, device=dev) * 0.5
    weight = torch.randn(C, 1, 4, dtype=w_dtype, device=dev) * 0.5
    x = qkv.to(torch.float64).permute(1, 2, 0)
    u = F.conv1d(x, weight.to(torch.float64), padding=3, groups=C)[..., :T]
    s = F.silu(u).permute(0, 2, 1).view(B, T, 3, H, D)
    q_ref = s[:, :, 0] * torch.rsqrt((s[:, :, 0] ** 2).sum(dim=-1, keepdim=True) + _L2NORM_EPS)
    k_ref = s[:, :, 1] * torch.rsqrt((s[:, :, 1] ** 2).sum(dim=-1, keepdim=True) + _L2NORM_EPS)
    v_ref = s[:, :, 2]

    q, k, v = fused_pre_kda_conv_ppu_fwd(qkv, weight, num_heads=H, head_dim=D, eps=_L2NORM_EPS)
    q2, k2, v2 = fused_pre_kda_conv_ppu_fwd(qkv, weight, num_heads=H, head_dim=D, eps=_L2NORM_EPS)
    for a, b, ref, nm in ((q, q2, q_ref, "q"), (k, k2, k_ref, "k"), (v, v2, v_ref, "v")):
        assert torch.equal(a, b), f"Forward {nm} not deterministic"
        cos = F.cosine_similarity(a.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"Forward {nm} vs FP64 cos={cos}"


@pytest.mark.parametrize("length,blocks,slots,waves", [(617, 15, 128, 1), (5003, 45, 320, 3)])
def test_pre_kda_fwd_wave_budget(length, blocks, slots, waves):
    """One- and three-wave grids must cover the last token without spilling."""
    budget = waves * slots
    old_nt, _ = _choose_fwd_nt(length, blocks, slots)
    nt, tile = _choose_fwd_nt(length, blocks, slots, fit_waves=True)
    assert nt * blocks <= budget < old_nt * blocks
    assert tile % 4 == 0
    assert (nt - 1) * tile < length <= nt * tile


@pytest.mark.parametrize("length,blocks,slots", [(17, 12, 96), (513, 12, 96), (911, 54, 96)])
def test_pre_kda_fwd_preserves_grid(length, blocks, slots):
    """Keep the grid for short sequences, full waves and large channel grids."""
    original = _choose_fwd_nt(length, blocks, slots)
    assert _choose_fwd_nt(length, blocks, slots, fit_waves=True) == original


@requires_sm90_v900p
@pytest.mark.parametrize("dim,offset", [(32, 0), (64, 0), (128, 0), (128, 4)])
def test_pre_kda_fwd_tile_parity(dim, offset):
    """Check both vector widths, causal halos and a short final time tile."""
    t, b, h = 2053, 2, 64
    channels = 3 * h * dim
    x = torch.randn(t, b, channels + offset, device="cuda", dtype=torch.bfloat16)[..., offset:]
    w = torch.randn(channels, 1, 4, device="cuda", dtype=torch.bfloat16)
    ref = fused_conv_silu_l2_ppu_fwd(
        x, w, num_key_heads=h, num_value_heads=h, key_head_dim=dim, value_head_dim=dim
    )
    got = fused_pre_kda_conv_ppu_fwd(x, w, num_heads=h, head_dim=dim)
    for actual, expected in zip(got, ref):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
def test_direct_entrypoints_reject_lazy_negative_weight():
    """Direct forward and backward entry points must reject lazy negative weights."""
    dev = _select_local_device()
    T, B, H, D = 8, 1, 2, 32
    C = 3 * H * D
    qkv = torch.randn(T, B, C, dtype=torch.bfloat16, device=dev)
    w_neg = torch.randn(C, 1, 4, dtype=torch.bfloat16, device=dev)._neg_view()
    dq = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)
    dk = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)
    dv = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)

    with pytest.raises(ValueError, match="weights"):
        fused_conv_silu_l2_ppu_fwd(
            qkv, w_neg, num_key_heads=H, num_value_heads=H, key_head_dim=D, value_head_dim=D
        )
    with pytest.raises(ValueError, match="weights"):
        fused_pre_kda_conv_ppu_bwd(qkv, w_neg, dq, dk, dv)


@requires_sm90_v900p
def test_v_only_bwd_matches_bf16_preactivation_near_silu_turning_point():
    """V-only backward must BF16-round conv preactivation before SiLU derivative like forward."""
    dev = _select_local_device()
    T, B, H, D = 1, 1, 1, 32
    C = 3 * H * D
    qkv = torch.ones(T, B, C, dtype=torch.bfloat16, device=dev)
    w = torch.full((C, 1, 4), -1.278, dtype=torch.float32, device=dev)
    dq = torch.zeros(B, T, H, D, dtype=torch.bfloat16, device=dev)
    dk = torch.zeros(B, T, H, D, dtype=torch.bfloat16, device=dev)
    dv = torch.ones(B, T, H, D, dtype=torch.bfloat16, device=dev)

    _, dw = fused_pre_kda_conv_ppu_bwd(qkv, w, dq, dk, dv)
    v_start = 2 * H * D
    # Forward rounds u = -1.278 to BF16 (-1.28125), where d/du SiLU(u) ≈ -6.06e-4 < 0.
    u_bf16 = torch.tensor(-1.278, dtype=torch.bfloat16, device=dev).float().requires_grad_(True)
    expected = torch.autograd.grad(F.silu(u_bf16), u_bf16)[0].item()
    got = dw[v_start:, 0, 3].float()
    assert expected < 0.0
    assert (got < 0.0).all()
    torch.testing.assert_close(got, torch.full_like(got, expected), atol=1e-4, rtol=5e-2)
