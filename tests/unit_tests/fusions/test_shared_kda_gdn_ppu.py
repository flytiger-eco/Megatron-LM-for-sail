# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Independent convolution oracle and public GDN autograd coverage."""

import pytest
import torch
import torch.nn.functional as F

from megatron.core.fusions.fused_pre_gated_delta_rule import fused_streamed_pre_gated_delta_rule
from megatron.core.ops.ssm import fused_conv_silu_l2_ppu as fused_conv_mod
from megatron.core.ops.ssm.fused_conv_silu_l2_ppu import (
    can_use_fused_pre_gdn_ppu_bwd,
    fused_conv_silu_l2_ppu_bwd,
)


def _has_sm90_v900p() -> bool:
    if not torch.cuda.is_available():
        return False
    return fused_conv_mod._is_supported_device(torch.device("cuda"))


requires_sm90_v900p = pytest.mark.skipif(
    not _has_sm90_v900p(), reason="PPU fused conv+SiLU+L2Norm kernel requires sm_90 ZW-V900P."
)


def _rand(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, device="cuda", dtype=dtype) * 0.5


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


@requires_sm90_v900p
@pytest.mark.parametrize("d,v", [(d, v) for d in (32, 64, 128) for v in (32, 64, 128)])
@pytest.mark.parametrize("repeat", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("b,t,h", [(1, 1, 2), (1, 17, 4), (2, 131, 3), (1, 513, 2)])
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


@requires_sm90_v900p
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
