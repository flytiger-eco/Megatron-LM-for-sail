# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Independent convolution oracle and public GDN autograd coverage."""

import os

import pytest
import torch
import torch.nn.functional as F

from megatron.core.fusions.fused_pre_gated_delta_rule import (
    causal_conv1d_bwd_function,
    fused_streamed_pre_gated_delta_rule,
)
from megatron.core.ops.ssm import fused_conv_silu_l2_ppu as fused_conv_mod
from megatron.core.ops.ssm.fused_conv_silu_l2_ppu import (
    can_use_fused_pre_gdn_ppu_bwd,
    fused_conv_silu_l2_ppu_bwd,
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


def _rand(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, device=_select_local_device(), dtype=dtype) * 0.5


def _oracle(x, w, grads, h, j, d, v):
    t, b, c = x.shape
    x = x.detach().double().requires_grad_()
    w = w.detach().double().requires_grad_()
    y = F.conv1d(x.permute(1, 2, 0), w, padding=3, groups=c)[..., :t]
    q, k, value = F.silu(y).transpose(1, 2).split([h * d, h * d, j * v], -1)

    def norm(z):
        z = z.reshape(b, t, h, d)
        z = z * torch.rsqrt(z.square().sum(-1, keepdim=True) + 1e-6)
        return z.repeat_interleave(j // h, 2)

    outputs = norm(q), norm(k), value.reshape(b, t, j, v)
    return torch.autograd.grad(outputs, (x, w), tuple(g.double() for g in grads))


# Representative matrix covering all (d, v) in {32, 64, 128} including asymmetric pairs,
# repeat in {1, 2, 4, 8}, BF16/FP32 weights, direct_dw vs partial_dw reductions,
# short/odd/multi-tile time lengths, and V8 QK / V4 QK / V4 V backward fast paths.
_SHARED_CONV_ORACLE_CASES = [
    # Edge time lengths (T=1, 17) across d/v widths and weight dtypes
    (1, 1, 2, 1, 32, 32, torch.bfloat16),
    (1, 1, 4, 2, 64, 128, torch.float32),
    (1, 1, 4, 1, 128, 128, torch.bfloat16),
    (1, 17, 4, 1, 128, 128, torch.float32),
    (1, 17, 3, 2, 32, 64, torch.bfloat16),
    (1, 17, 2, 4, 64, 32, torch.float32),
    (1, 17, 2, 8, 128, 64, torch.bfloat16),
    # Asymmetric (d, v) pairs with repeat=1..8 and multi-batch partial_dw reduction
    (2, 131, 3, 1, 32, 128, torch.bfloat16),
    (2, 131, 3, 2, 128, 32, torch.float32),
    (2, 131, 4, 1, 128, 128, torch.bfloat16),
    (2, 131, 2, 4, 64, 128, torch.bfloat16),
    (2, 131, 1, 8, 32, 64, torch.float32),
    (2, 131, 2, 8, 64, 64, torch.bfloat16),
    (2, 131, 3, 4, 128, 64, torch.float32),
    # Longer multi-tile T=513 across V8 QK (repeat=1, H%4==0, D=128) and grouped V4
    (1, 513, 4, 1, 128, 128, torch.bfloat16),
    (1, 513, 4, 1, 128, 128, torch.float32),
    (1, 513, 2, 2, 64, 64, torch.bfloat16),
    (1, 513, 2, 4, 32, 32, torch.float32),
    (1, 513, 2, 8, 128, 128, torch.bfloat16),
    (1, 513, 3, 2, 64, 32, torch.bfloat16),
]


@requires_sm90_v900p
@pytest.mark.parametrize("b,t,h,repeat,d,v,dtype", _SHARED_CONV_ORACLE_CASES)
def test_shared_conv_oracle(b, t, h, repeat, d, v, dtype):
    torch.manual_seed(211 + t + h + d + v + repeat)
    j = h * repeat
    c = 2 * h * d + j * v
    # Pad an odd-head projection to make the physical pitch vector-aligned.
    full = _rand(t, b, c + j * v + 2 * j + 2 * (j % 2))
    x = full[..., :c]
    w = _rand(c, 1, 4, dtype=dtype)
    grads = (
        _rand(b, t, j * 2, d)[:, :, ::2],
        _rand(b, t, d, j).transpose(-1, -2),
        _rand(b * t * j * v + 1)[1:].view(b, t, j, v),
    )
    ref = _oracle(x, w, grads, h, j, d, v)
    out = torch.full_like(full, 7)
    actual = fused_conv_silu_l2_ppu_bwd(x, w, *grads, num_key_heads=h, out=out[..., :c])
    assert torch.all(out[..., c:] == 7)
    again = fused_conv_silu_l2_ppu_bwd(
        x, w, *grads, num_key_heads=h, v_stream=torch.cuda.current_stream()
    )
    for got, want, second in zip(actual, ref, again):
        assert torch.equal(got, second)
        assert (got.double() - want).norm() <= 0.005 * want.norm()


@requires_sm90_v900p
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_grouped_long_sequence_independent_qk_v_tiling(monkeypatch, dtype):
    """Exercise the T >= 1024 grouped-head branch with distinct nt_qk != nt_v reductions."""
    torch.manual_seed(1025 + (0 if dtype == torch.bfloat16 else 1))
    b, t, h, repeat, d, v = 2, 1025, 4, 4, 128, 128
    j = h * repeat
    c = 2 * h * d + j * v
    x = _rand(t, b, c)
    w = _rand(c, 1, 4, dtype=dtype)
    grads = (_rand(b, t, j, d), _rand(b, t, j, d), _rand(b, t, j, v))

    ext = fused_conv_mod._get_extension(x.device)
    launched_nts = []
    orig_launch = ext.launch_conv_bwd

    class _SpyExt:
        def launch_conv_bwd(self, *args):
            launched_nts.append((args[11], args[9]))
            return orig_launch(*args)

        def reduce_dw(self, *args):
            return ext.reduce_dw(*args)

    monkeypatch.setattr(fused_conv_mod, "_get_extension", lambda _dev=None: _SpyExt())
    actual = fused_conv_silu_l2_ppu_bwd(x, w, *grads, num_key_heads=h)
    qk_nt = next(nt for is_qk, nt in launched_nts if is_qk)
    v_nt = next(nt for is_qk, nt in launched_nts if not is_qk)
    assert qk_nt != v_nt, f"Expected independent QK/V tiling, got nt_qk={qk_nt}, nt_v={v_nt}"

    again = fused_conv_silu_l2_ppu_bwd(
        x, w, *grads, num_key_heads=h, v_stream=torch.cuda.current_stream()
    )
    ref = _oracle(x, w, grads, h, j, d, v)
    for got, want, second in zip(actual, ref, again):
        assert torch.equal(got, second)
        assert (got.double() - want).norm() <= 0.005 * want.norm()


@requires_sm90_v900p
@pytest.mark.parametrize(
    "h,j,d,v", [(4, 4, 64, 128), (3, 6, 128, 64), (2, 8, 64, 64), (1, 8, 32, 64)]
)
def test_public_gdn(monkeypatch, h, j, d, v):
    torch.manual_seed(990 + j)
    c = 2 * h * d + j * v
    args = [
        _rand(129, 2, c + j * v + 2 * j),
        _rand(c, 1, 4),
        _rand(j, dtype=torch.float32),
        _rand(j, dtype=torch.float32),
    ]

    def run(on: bool, grad=None):
        monkeypatch.setattr(fused_conv_mod, "_is_supported_device", lambda _dev: on)
        x, w, a, dt = [p.detach().requires_grad_() for p in args]
        y = fused_streamed_pre_gated_delta_rule(
            x, w, None, a, dt, num_key_heads=h, num_value_heads=j, key_head_dim=d, value_head_dim=v
        )
        assert (y[0].grad_fn.saved_tensors[4] is None) == on
        # Flip eligibility before backward to verify forward's decision is fixed.
        monkeypatch.setattr(fused_conv_mod, "_is_supported_device", lambda _dev: not on)
        if grad is None:
            grad = tuple(torch.randn_like(z) for z in y)
        return y, torch.autograd.grad(y, (x, w, a, dt), grad), grad

    ref, old, grad = run(False)
    y, new, _ = run(True, grad)
    for idx in (3, 4, 5):
        assert torch.equal(y[idx], ref[idx])
    for idx in (0, 1, 2):
        torch.testing.assert_close(y[idx], ref[idx], rtol=1e-2, atol=1e-2)
        assert (y[idx].float() - ref[idx].float()).norm() < 0.005 * ref[idx].float().norm()
    assert torch.equal(new[0][..., c:], old[0][..., c:])
    # Unchanged g/beta kernels accumulate parameters with FP32 atomic_add.
    for i in (2, 3):
        torch.testing.assert_close(new[i], old[i], atol=2e-5, rtol=2e-5)
    for u, z in [(new[0][..., :c], old[0][..., :c]), (new[1], old[1])]:
        assert (u.float() - z.float()).norm() < 0.01 * z.float().norm()


@pytest.mark.skipif(
    not torch.cuda.is_available() or causal_conv1d_bwd_function is None,
    reason="GDN fallback regression requires CUDA and causal-conv1d.",
)
@pytest.mark.parametrize("h,j,width,packed", [(3, 3, 4, False), (2, 4, 2, False), (2, 4, 4, True)])
def test_public_gdn_fallback(h, j, width, packed):
    """Check the actual dispatch and gradient layout for ineligible projections."""
    d, t = 64, 33
    c = (2 * h + j) * d
    x = _rand(t, 1, c + j * (d + 2)).requires_grad_()
    w = _rand(c, 1, width).requires_grad_()
    cu = torch.tensor([0, 3, 17, t], dtype=torch.int32, device=x.device) if packed else None
    y = fused_streamed_pre_gated_delta_rule(
        x,
        w,
        None,
        _rand(j, dtype=torch.float32),
        _rand(j, dtype=torch.float32),
        num_key_heads=h,
        num_value_heads=j,
        key_head_dim=d,
        value_head_dim=d,
        cu_seqlens=cu,
    )
    assert y[0].grad_fn.saved_tensors[4] is not None
    grads = tuple(torch.randn_like(z) for z in y)
    dx, dw = torch.autograd.grad(y, (x, w), grads)
    assert torch.isfinite(dx).all() and torch.isfinite(dw).all()
    if width == 4 and not packed:
        rx, rw = _oracle(x[..., :c], w, grads[:3], h, j, d, d)
        for got, ref in [(dx[..., :c], rx), (dw, rw)]:
            assert (got.double() - ref).norm() <= 0.01 * ref.norm()


@requires_sm90_v900p
def test_gdn_reject_invalid_layouts():
    for h, j, d, v, width in [
        (2, 6, 64, 64, 4),
        (3, 3, 64, 64, 4),
        (2, 4, 96, 64, 4),
        (4, 8, 128, 128, 2),
    ]:
        c = 2 * h * d + j * v
        x = _rand(33, 1, c + j * v + 2 * j)
        assert not can_use_fused_pre_gdn_ppu_bwd(x, _rand(c, 1, width), h, j, d, v)
