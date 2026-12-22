"""V4.1 training specializations. Repeated sparse keys reduce through FP32 atomics."""

import sys
from types import SimpleNamespace

import pytest
import torch

from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd
from megatron.core.ops.attention.csa import v900_sparse
from megatron.core.ops.attention.csa.v900_rope import partial_rope
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

requires_v900 = pytest.mark.skipif(not torch.cuda.is_available(), reason="V900 required")


@requires_v900
@pytest.mark.parametrize("heads,inverse", [(1, False), (64, False), (64, True)])
def test_v900_partial_rope(heads, inverse):
    seeded()
    x = torch.randn(37, 1, heads, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # Distinct halves detect a wrong transpose in the sine terms.
    f = torch.randn(37, 1, 1, 64, device="cuda")

    def run(t):
        return partial_rope(t, f, inverse)

    g = torch.randn_like(x)
    result = run(x)
    ref = torch.cat(
        [
            x[..., :448],
            _apply_rotary_pos_emb_bshd(
                x[..., 448:],
                f,
                mla_rotary_interleaved=True,
                inverse=inverse,
                mla_output_remove_interleaving=True,
            ),
        ],
        dim=-1,
    )
    assert torch.equal(result, ref)
    assert torch.equal(torch.autograd.grad(result, x, g)[0], torch.autograd.grad(ref, x, g)[0])
    assert_replays_bit_exact(run, (x,), what="V4.1 interleaved partial RoPE")


@requires_v900
@pytest.mark.parametrize(
    "flash,slots", [(None, 128), ("v41_flashmla", 128), ("flash_mla", 128), ("flash_mla", 640)]
)
@pytest.mark.parametrize("collisions", [False, True])
def test_v900_qsa(monkeypatch, flash, slots, collisions):
    if flash == "flash_mla":
        monkeypatch.setitem(sys.modules, "v41_flashmla", None)
    if flash is not None:
        module = pytest.importorskip(flash)
        if not hasattr(module, "flash_mla_sparse_fwd"):
            pytest.skip("FlashMLA package has no sparse prefill binding")
        forward = module.flash_mla_sparse_fwd

        def checked_forward(*args):
            out, aux, lse = forward(*args)
            assert out.dtype == (torch.bfloat16 if flash == "flash_mla" else torch.float32)
            assert lse.dtype == torch.float32
            return out, aux, lse

        monkeypatch.setattr(module, "flash_mla_sparse_fwd", checked_forward)
    monkeypatch.setenv("V41_FLASHMLA", str(int(flash is not None)))
    monkeypatch.setenv("V41_QSA_BWD", "1")
    seeded()
    rows = 17
    scale = 512**-0.5
    ids = torch.arange(rows * slots, device="cuda", dtype=torch.int32).view(1, rows, slots)
    ids[0, 0, :] = -1
    ids[0, 1, 1:] = -1
    ids[0, 2:, ::5] = -1
    if collisions:
        ids[0, 2:, 2:5] = 0
        ids[0, 2:, -1] = rows * slots
    q = torch.randn(rows, 1, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(rows * slots, 1, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sink = torch.linspace(-3.0, 4.0, 64, device="cuda", requires_grad=True)

    out, lse = v900_sparse.sparse_attn(q, kv, sink, ids, scale)
    if not collisions:
        # FlashMLA 2.1 on M890P can vary the raw FP32 LSE by one ULP at 17x128.
        # Check its BF16 output exactly and its normalizer against both the first
        # invocation and the reference. At the training width (512 + 128), include
        # LSE and every input gradient in the bit-exact replay.
        short_prefill = flash == "flash_mla" and slots == 128

        def run(q, kv, sink):
            y, normalizer = v900_sparse.sparse_attn(q, kv, sink, ids, scale)
            if short_prefill:
                torch.testing.assert_close(normalizer, lse, rtol=0, atol=1.0e-6)
                return y
            return y, normalizer

        assert_replays_bit_exact(
            run, (q, kv, sink), backward=not short_prefill, what="QSA V900 non-overlapping key rows"
        )
    assert not lse.requires_grad
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    torch.testing.assert_close(lse[0], sink)
    idx = ids[0].long()
    # Cast before gather so duplicate-key gradients are accumulated in FP32.
    # Casting after indexing rounds each contribution before the scatter.
    gathered = kv.float()[idx.clamp(0, len(kv) - 1), 0]
    valid = (idx >= 0) & (idx < len(kv))
    scores = (q[:, 0].float() @ gathered.transpose(-1, -2)) * scale
    logits = torch.cat(
        [scores.masked_fill(~valid[:, None], -torch.inf), sink[None, :, None].expand(rows, -1, -1)],
        -1,
    )
    ref = (torch.softmax(logits, -1)[..., :-1] @ gathered).to(q.dtype).view_as(out)
    torch.testing.assert_close(lse, logits.logsumexp(-1), atol=5e-6, rtol=1e-5)
    dy = torch.randn_like(out)
    actual = torch.autograd.grad(out, (q, kv, sink), dy)
    expect = torch.autograd.grad(ref, (q, kv, sink), dy)
    for a, b in zip((out, *actual), (ref, *expect)):
        err = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1.0e-12)
        # The BF16 epilogue rounds O before the backward delta reduction.
        tolerance = 0.01 if flash == "flash_mla" else 1.0e-3
        assert float(err.detach()) < tolerance, float(err.detach())


@pytest.mark.parametrize(
    "out_dtype,lse_dtype", [(torch.float16, torch.float32), (torch.bfloat16, torch.bfloat16)]
)
def test_flashmla_rejects_wrong_types(monkeypatch, out_dtype, lse_dtype):
    def forward(*_args):
        return torch.empty(1, dtype=out_dtype), None, torch.empty(1, dtype=lse_dtype)

    monkeypatch.setitem(sys.modules, "v41_flashmla", SimpleNamespace(flash_mla_sparse_fwd=forward))
    with pytest.raises(RuntimeError, match="FP32 LSE"):
        v900_sparse._flashmla_forward(
            None, torch.empty(1), torch.empty(1), torch.empty(1, 128), 1.0
        )
