"""FP32 CSA2 teacher normalization and weighted ReLU reductions on query tiles."""

import torch
import triton
import triton.language as tl


@triton.jit
def _relu(x):
    # Preserve NaNs from the GEMM so they remain visible to selection and debugging.
    return tl.maximum(x, 0.0, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _weighted_relu_sum(dots, weights, output, N: tl.constexpr, BLOCK: tl.constexpr):
    # One program reduces 32 heads for a row and a tile of consecutive keys.
    # Use wide offsets: at S=N=8192 the FP32 score tensor occupies 8 GiB.
    row = tl.program_id(0).to(tl.int64)
    key = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    # Match the four-way FP32 reduction order of the native PPU implementation.
    # Changing the tree or contracting mul/add can change ties at the Top-K boundary.
    a = tl.full((BLOCK,), 0.0, tl.float32)
    b = tl.full((BLOCK,), 0.0, tl.float32)
    c = tl.full((BLOCK,), 0.0, tl.float32)
    d = tl.full((BLOCK,), 0.0, tl.float32)
    for j in tl.static_range(8):
        h = row * 32 + j * 4
        p = dots + h * N + key
        a += _relu(tl.load(p)) * tl.load(weights + h)
        b += _relu(tl.load(p + N)) * tl.load(weights + h + 1)
        c += _relu(tl.load(p + 2 * N)) * tl.load(weights + h + 2)
        d += _relu(tl.load(p + 3 * N)) * tl.load(weights + h + 3)
    tl.store(output + row * N + key, ((a + b) + c) + d)


def weighted_relu_sum(dots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Reduce [rows, heads, keys] scores with [rows, heads] weights.

    Fuse only the FP32, no-grad selection step. Leave training gradients and
    unsupported layouts to PyTorch. No implicit copy of the large dots tensor.
    """
    rows, heads, keys = dots.shape
    if (
        not dots.is_cuda
        or weights.device != dots.device
        or dots.dtype != torch.float32
        or weights.dtype != torch.float32
        or weights.shape != (rows, heads)
        or heads != 32
        or keys not in (2048, 4096, 8192)
        or rows == 0
        or not dots.is_contiguous()
        or torch.is_grad_enabled()
    ):
        return (dots.relu() * weights.unsqueeze(-1)).sum(dim=1)
    output = dots.new_empty((rows, keys))
    with torch.cuda.device(dots.device):
        _weighted_relu_sum[(rows, keys // 256)](
            dots, weights.contiguous(), output, keys, 256, num_warps=4, enable_fp_fusion=False
        )
    return output


@triton.jit
def _lse(A, M, L, S: tl.constexpr, H: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    kk = tl.arange(0, B)
    valid = tl.load(M + (row // H) * K + kk, kk < K, other=1) == 0
    v = tl.load(A + row * K + kk, kk < K, other=0.0).to(tl.float32)
    v = tl.where(valid, v * S, -float('inf'))
    m = tl.max(v, 0)
    mx = tl.where(m == -float('inf'), 0.0, m)
    z = tl.sum(tl.exp(v - mx), 0)
    tl.store(L + row, mx + tl.log(tl.maximum(z, 1.0)))


@triton.jit
def _heads(A, L, W, M, T, S: tl.constexpr, H: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * N + tl.arange(0, N)
    h = tl.arange(0, H)
    lh = tl.load(L + r * H + h)
    wh = tl.load(W + r * H + h)
    v = tl.load(A + (r * H + h[:, None]) * K + c[None, :], c[None, :] < K, other=0.0).to(tl.float32)
    valid = tl.load(M + r * K + c, c < K, other=1) == 0
    v = tl.where(valid[None, :], v * S, -float('inf'))
    t = tl.sum(tl.exp(v - lh[:, None]) * wh[:, None], 0)
    tl.store(T + r * K + c, t, c < K)


@triton.jit
def _combine(A, W, T, H: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * N + tl.arange(0, N)
    h = tl.arange(0, H)
    w = tl.load(W + r * H + h)
    v = tl.load(A + (r * H + h[:, None]) * K + c[None, :], c[None, :] < K, other=0.0).to(tl.float32)
    t = tl.sum(tl.maximum(v, 0.0) * w[:, None], 0)
    tl.store(T + r * K + c, t, c < K)


def weighted_relu(a, w, dest):
    """Reduce FP32 per-head ReLU scores into the preallocated row scores."""
    n, h, k = a.shape
    assert dest.is_contiguous() and a.is_contiguous()
    _combine[(n, triton.cdiv(k, 128))](a, w.contiguous(), dest, h, k, 128, num_warps=4)


def logsumexp(a, masked, scale):
    """Compute masked compressed log-sum-exp per head, with zero for empty rows."""
    n, h, k = a.shape
    assert a.is_contiguous() and masked.is_contiguous()
    lse = a.new_empty((n, h))
    _lse[(n * h,)](a, masked, lse, scale, h, k, triton.next_power_of_2(k), num_warps=8)
    return lse


def weighted_heads(a, lse, w, mask, scale):
    """Combine per-head probabilities weighted by their compressed mass."""
    n, h, k = a.shape
    t = a.new_empty((n, k))
    _heads[(n, triton.cdiv(k, 64))](a, lse, w.contiguous(), mask, t, scale, h, k, 64, num_warps=4)
    return t


@triton.jit
def _drelu(A, W, G, DW, H: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, B)
    d = tl.load(A + row * K + k, k < K, other=0.0)
    g = tl.load(G + (row // H) * K + k, k < K, other=0.0)
    w = tl.load(W + row)
    z = tl.sum(tl.maximum(d, 0.0) * g, 0)
    tl.store(DW + row, z)
    tl.store(A + row * K + k, tl.where(d > 0, w * g, 0.0), k < K)


def weighted_relu_backward_(a, w, g, dw):
    """Write weight gradients and overwrite the logits with their gradient."""
    n, h, k = a.shape
    assert a.is_contiguous() and dw.is_contiguous()
    _drelu[(n * h,)](
        a, w.contiguous(), g.contiguous(), dw, h, k, triton.next_power_of_2(k), num_warps=8
    )
