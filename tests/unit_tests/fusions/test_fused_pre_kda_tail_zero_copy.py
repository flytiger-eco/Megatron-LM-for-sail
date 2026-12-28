# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch
import triton

from megatron.core.fusions.fused_pre_kda import (
    _prepare_kda_tail_backward_kernel,
    _prepare_kda_tail_kernel,
    _triton_prepare_kda_tail,
    _triton_prepare_kda_tail_backward,
    fused_streamed_pre_kda,
)

try:
    from causal_conv1d.cpp_functions import causal_conv1d_bwd_function
except ImportError:
    HAVE_CAUSAL_CONV1D_BWD = False
else:
    HAVE_CAUSAL_CONV1D_BWD = callable(causal_conv1d_bwd_function)


def _ref_tail_fwd(raw_g, gate, beta, num_heads, head_dim):
    seq_len, batch, _ = raw_g.shape
    raw_g_out = torch.empty(
        (batch, seq_len, num_heads, head_dim), dtype=raw_g.dtype, device=raw_g.device
    )
    gate_out = torch.empty_like(raw_g_out, dtype=gate.dtype)
    beta_out = torch.empty((batch, seq_len, num_heads), dtype=torch.float32, device=raw_g.device)
    grid = lambda meta: (batch * num_heads, triton.cdiv(seq_len, meta["BLOCK_S"]))
    _prepare_kda_tail_kernel[grid](
        raw_g,
        gate,
        beta,
        raw_g_out,
        gate_out,
        beta_out,
        seq_len,
        num_heads,
        raw_g.stride(0),
        raw_g.stride(1),
        raw_g.stride(2),
        gate.stride(0),
        gate.stride(1),
        gate.stride(2),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        raw_g_out.stride(0),
        raw_g_out.stride(1),
        raw_g_out.stride(2),
        gate_out.stride(0),
        gate_out.stride(1),
        gate_out.stride(2),
        beta_out.stride(0),
        beta_out.stride(1),
        beta_out.stride(2),
        HEAD_DIM=head_dim,
    )
    return raw_g_out, gate_out, beta_out


def _ref_tail_bwd(
    beta, d_raw_g_out, d_gate_out, d_beta_out, raw_g_dtype, gate_dtype, num_heads, head_dim
):
    batch, seq_len, _, _ = d_raw_g_out.shape
    d_raw_g = torch.empty(
        (seq_len, batch, num_heads * head_dim), dtype=raw_g_dtype, device=beta.device
    )
    d_gate = torch.empty(
        (seq_len, batch, num_heads * head_dim), dtype=gate_dtype, device=beta.device
    )
    d_beta = torch.empty_like(beta)
    grid = lambda meta: (batch * num_heads, triton.cdiv(seq_len, meta["BLOCK_S"]))
    _prepare_kda_tail_backward_kernel[grid](
        beta,
        d_raw_g_out,
        d_gate_out,
        d_beta_out,
        d_raw_g,
        d_gate,
        d_beta,
        seq_len,
        num_heads,
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        d_raw_g_out.stride(0),
        d_raw_g_out.stride(1),
        d_raw_g_out.stride(2),
        d_gate_out.stride(0),
        d_gate_out.stride(1),
        d_gate_out.stride(2),
        d_beta_out.stride(0),
        d_beta_out.stride(1),
        d_beta_out.stride(2),
        d_raw_g.stride(0),
        d_raw_g.stride(1),
        d_raw_g.stride(2),
        d_gate.stride(0),
        d_gate.stride(1),
        d_gate.stride(2),
        d_beta.stride(0),
        d_beta.stride(1),
        d_beta.stride(2),
        HEAD_DIM=head_dim,
    )
    return d_raw_g, d_gate, d_beta


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
@pytest.mark.parametrize("seq_len,num_heads", [(17, 3), (1024, 16)])
def test_kda_tail_mbs1_zero_copy_bitwise_parity(seq_len, num_heads):
    """Verify MBS=1 contiguous tail FWD/BWD uses zero-copy views and matches reference bitwise."""
    torch.manual_seed(2026 + seq_len)
    dev = torch.device("cuda")
    head_dim = 128
    channels = num_heads * head_dim

    raw_g = torch.randn(seq_len, 1, channels, dtype=torch.bfloat16, device=dev)
    gate = torch.randn(seq_len, 1, channels, dtype=torch.bfloat16, device=dev)
    beta = torch.randn(seq_len, 1, num_heads, dtype=torch.bfloat16, device=dev)
    d_raw_g_out = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
    d_gate_out = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
    d_beta_out = torch.randn(1, seq_len, num_heads, dtype=torch.float32, device=dev)

    rg_ref, g_ref, b_ref = _ref_tail_fwd(raw_g, gate, beta, num_heads, head_dim)
    drg_ref, dg_ref, db_ref = _ref_tail_bwd(
        beta, d_raw_g_out, d_gate_out, d_beta_out, raw_g.dtype, gate.dtype, num_heads, head_dim
    )

    rg_opt, g_opt, b_opt = _triton_prepare_kda_tail(
        raw_g, gate, beta, num_heads=num_heads, head_dim=head_dim
    )
    drg_opt, dg_opt, db_opt = _triton_prepare_kda_tail_backward(
        beta,
        d_raw_g_out,
        d_gate_out,
        d_beta_out,
        raw_g_dtype=raw_g.dtype,
        gate_dtype=gate.dtype,
        num_heads=num_heads,
        head_dim=head_dim,
    )

    assert rg_opt.data_ptr() == raw_g.data_ptr()
    assert g_opt.data_ptr() == gate.data_ptr()
    assert drg_opt.data_ptr() == d_raw_g_out.data_ptr()
    assert dg_opt.data_ptr() == d_gate_out.data_ptr()

    assert torch.equal(rg_ref, rg_opt)
    assert torch.equal(g_ref, g_opt)
    assert torch.equal(b_ref, b_opt)
    assert torch.equal(drg_ref, drg_opt)
    assert torch.equal(dg_ref, dg_opt)
    assert torch.equal(db_ref, db_opt)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
def test_kda_tail_mbs1_half_zero_copy_and_strided_beta():
    """Verify mixed-dtype backward (FP32 d_raw_g + BF16 d_gate) and non-contiguous beta paths."""
    torch.manual_seed(2027)
    dev = torch.device("cuda")
    seq_len, num_heads, head_dim = 513, 12, 128
    channels = num_heads * head_dim

    raw_g_big = torch.randn(seq_len, 1, channels + 64, dtype=torch.bfloat16, device=dev)
    raw_g_nc = raw_g_big[:, :, :channels]
    gate = torch.randn(seq_len, 1, channels, dtype=torch.bfloat16, device=dev)
    beta_nc = torch.randn(seq_len, 1, num_heads + 4, dtype=torch.bfloat16, device=dev)[
        :, :, :num_heads
    ]
    d_raw_g_fp32 = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.float32, device=dev)
    d_gate_bf16 = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
    d_beta_nc = torch.randn(1, seq_len, num_heads + 4, dtype=torch.float32, device=dev)[
        :, :, :num_heads
    ]
    assert not raw_g_nc.is_contiguous()
    assert not beta_nc.is_contiguous() and not d_beta_nc.is_contiguous()

    rg_ref, g_ref, b_ref = _ref_tail_fwd(raw_g_nc, gate, beta_nc, num_heads, head_dim)
    rg_opt, g_opt, b_opt = _triton_prepare_kda_tail(
        raw_g_nc, gate, beta_nc, num_heads=num_heads, head_dim=head_dim
    )
    assert g_opt.data_ptr() == gate.data_ptr()
    assert rg_opt.is_contiguous()
    assert torch.equal(rg_ref, rg_opt) and torch.equal(g_ref, g_opt) and torch.equal(b_ref, b_opt)

    drg_ref, dg_ref, db_ref = _ref_tail_bwd(
        beta_nc,
        d_raw_g_fp32,
        d_gate_bf16,
        d_beta_nc,
        torch.bfloat16,
        torch.bfloat16,
        num_heads,
        head_dim,
    )
    drg_opt, dg_opt, db_opt = _triton_prepare_kda_tail_backward(
        beta_nc,
        d_raw_g_fp32,
        d_gate_bf16,
        d_beta_nc,
        raw_g_dtype=torch.bfloat16,
        gate_dtype=torch.bfloat16,
        num_heads=num_heads,
        head_dim=head_dim,
    )
    assert dg_opt.data_ptr() == d_gate_bf16.data_ptr()
    assert torch.equal(drg_ref, drg_opt)
    assert torch.equal(dg_ref, dg_opt)
    assert torch.equal(db_ref, db_opt)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
@pytest.mark.skipif(not HAVE_CAUSAL_CONV1D_BWD, reason="causal-conv1d backward is not installed.")
@pytest.mark.parametrize("batch_size", [1, 2])
def test_fused_streamed_pre_kda_autograd_with_zero_copy_tail(batch_size):
    """Verify autograd parity for non-leaf Linear projections (MBS=1 zero-copy & MBS=2)."""
    torch.manual_seed(2028 + batch_size)
    dev = torch.device("cuda")
    seq_len, num_heads, head_dim = 512, 8, 128
    channels = num_heads * head_dim

    qkv = (
        torch.randn(seq_len, batch_size, 3 * channels, dtype=torch.bfloat16, device=dev) * 0.5
    ).requires_grad_(True)
    x = (
        torch.randn(seq_len, batch_size, 64, dtype=torch.bfloat16, device=dev) * 0.5
    ).requires_grad_(True)
    lin_rg = torch.nn.Linear(64, channels, bias=False, device=dev, dtype=torch.bfloat16)
    lin_g = torch.nn.Linear(64, channels, bias=False, device=dev, dtype=torch.bfloat16)
    beta = (
        torch.randn(seq_len, batch_size, num_heads, dtype=torch.bfloat16, device=dev) * 0.5
    ).requires_grad_(True)
    weight = (
        torch.randn(3 * channels, 1, 4, dtype=torch.bfloat16, device=dev) * 0.5
    ).requires_grad_(True)

    raw_g = lin_rg(x)
    gate = lin_g(x)
    outs = fused_streamed_pre_kda(
        qkv, raw_g, gate, beta, weight, None, num_heads=num_heads, head_dim=head_dim
    )
    if batch_size == 1:
        assert outs[3].data_ptr() == gate.data_ptr()
        assert outs[5].data_ptr() == raw_g.data_ptr()
    else:
        assert outs[3].data_ptr() != gate.data_ptr()
        assert outs[5].data_ptr() != raw_g.data_ptr()

    gq = (
        torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
        * 0.5
    )
    gk = (
        torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
        * 0.5
    )
    gv = (
        torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
        * 0.5
    )
    ggate = (
        torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
        * 0.5
    )
    gbeta = torch.randn(batch_size, seq_len, num_heads, dtype=torch.float32, device=dev) * 0.5
    graw = (
        torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
        * 0.5
    )
    torch.autograd.backward(outs, (gq, gk, gv, ggate, gbeta, graw))

    x_ref = x.detach().clone().requires_grad_(True)
    rg_ref = (
        torch.nn.functional.linear(x_ref, lin_rg.weight.detach())
        .permute(1, 0, 2)
        .reshape(batch_size, seq_len, num_heads, head_dim)
    )
    g_ref = (
        torch.nn.functional.linear(x_ref, lin_g.weight.detach())
        .permute(1, 0, 2)
        .reshape(batch_size, seq_len, num_heads, head_dim)
    )
    b_in_ref = beta.detach().clone().requires_grad_(True)
    b_ref = b_in_ref.permute(1, 0, 2).float().sigmoid()

    assert torch.equal(outs[3], g_ref)
    assert torch.equal(outs[5], rg_ref)
    assert torch.allclose(outs[4], b_ref, atol=1e-6, rtol=1e-6)
    torch.autograd.backward((rg_ref, g_ref, b_ref), (graw, ggate, gbeta))
    assert torch.equal(x.grad, x_ref.grad)
    assert torch.allclose(beta.grad.float(), b_in_ref.grad.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
@pytest.mark.parametrize("copy_target", ["raw_g", "gate"])
def test_kda_tail_mbs1_partial_zero_copy_side_stream_and_strided_cast(copy_target):
    """Verify side-stream output lifetime tracking and single-pass strided FP32->BF16 cast."""
    torch.manual_seed(2029 if copy_target == "raw_g" else 2030)
    dev = torch.device("cuda")
    seq_len, num_heads, head_dim = 513, 12, 128
    channels = num_heads * head_dim

    raw_g = torch.randn(seq_len, 1, channels, dtype=torch.bfloat16, device=dev)
    gate = torch.randn(seq_len, 1, channels, dtype=torch.bfloat16, device=dev)
    if copy_target == "raw_g":
        raw_g = torch.randn(seq_len, 1, channels + 64, dtype=torch.bfloat16, device=dev)[
            :, :, :channels
        ]
    else:
        gate = torch.randn(seq_len, 1, channels + 64, dtype=torch.bfloat16, device=dev)[
            :, :, :channels
        ]
    beta = torch.randn(seq_len, 1, num_heads, dtype=torch.bfloat16, device=dev)

    # Dense non-contiguous FP32 gradient on the copied branch, contiguous BF16 on the view branch.
    d_raw_g_out = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
    d_gate_out = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=dev)
    if copy_target == "raw_g":
        d_raw_g_out = torch.randn(
            1, num_heads, seq_len, head_dim, dtype=torch.float32, device=dev
        ).transpose(1, 2)
        assert not d_raw_g_out.is_contiguous()
    else:
        d_gate_out = torch.randn(
            1, num_heads, seq_len, head_dim, dtype=torch.float32, device=dev
        ).transpose(1, 2)
        assert not d_gate_out.is_contiguous()
    d_beta_out = torch.randn(1, seq_len, num_heads, dtype=torch.float32, device=dev)

    rg_ref, g_ref, b_ref = _ref_tail_fwd(raw_g, gate, beta, num_heads, head_dim)
    drg_ref, dg_ref, db_ref = _ref_tail_bwd(
        beta,
        d_raw_g_out,
        d_gate_out,
        d_beta_out,
        torch.bfloat16,
        torch.bfloat16,
        num_heads,
        head_dim,
    )

    caller_stream = torch.cuda.current_stream(dev)
    side_stream = torch.cuda.Stream(device=dev)

    # Exercise repeated cross-stream handoff + immediate side-stream reallocation to catch
    # missing caller-stream record_stream tracking on copied outputs.
    for _ in range(4):
        side_stream.wait_stream(caller_stream)
        rg_opt, g_opt, b_opt = _triton_prepare_kda_tail(
            raw_g, gate, beta, num_heads=num_heads, head_dim=head_dim, stream=side_stream
        )
        caller_stream.wait_stream(side_stream)
        if copy_target == "raw_g":
            assert g_opt.data_ptr() == gate.data_ptr()
            assert rg_opt.is_contiguous()
            copied_fwd, ref_fwd = rg_opt, rg_ref
        else:
            assert rg_opt.data_ptr() == raw_g.data_ptr()
            assert g_opt.is_contiguous()
            copied_fwd, ref_fwd = g_opt, g_ref

        # Queue consumer work on caller_stream, drop Python ref, then clobber on side_stream.
        consumed_fwd = (copied_fwd + 0.0).clone()
        del rg_opt, g_opt, copied_fwd
        with torch.cuda.stream(side_stream):
            clobber = torch.empty_like(ref_fwd)
            clobber.fill_(-999.0)
            del clobber
        torch.cuda.synchronize(dev)
        assert torch.equal(consumed_fwd, ref_fwd)
        assert torch.equal(b_opt, b_ref)

        side_stream.wait_stream(caller_stream)
        drg_opt, dg_opt, db_opt = _triton_prepare_kda_tail_backward(
            beta,
            d_raw_g_out,
            d_gate_out,
            d_beta_out,
            raw_g_dtype=torch.bfloat16,
            gate_dtype=torch.bfloat16,
            num_heads=num_heads,
            head_dim=head_dim,
            stream=side_stream,
        )
        caller_stream.wait_stream(side_stream)
        if copy_target == "raw_g":
            assert dg_opt.data_ptr() == d_gate_out.data_ptr()
            assert drg_opt.is_contiguous() and drg_opt.dtype == torch.bfloat16
            copied_bwd, ref_bwd = drg_opt, drg_ref
        else:
            assert drg_opt.data_ptr() == d_raw_g_out.data_ptr()
            assert dg_opt.is_contiguous() and dg_opt.dtype == torch.bfloat16
            copied_bwd, ref_bwd = dg_opt, dg_ref

        consumed_bwd = (copied_bwd + 0.0).clone()
        del drg_opt, dg_opt, copied_bwd
        with torch.cuda.stream(side_stream):
            clobber = torch.empty_like(ref_bwd)
            clobber.fill_(-999.0)
            del clobber
        torch.cuda.synchronize(dev)
        assert torch.equal(consumed_bwd, ref_bwd)
        assert torch.equal(db_opt, db_ref)
