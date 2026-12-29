"""CSA2 teacher normalization, BF16 selection scores and FP32 head reductions."""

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
def _sum_eight(x):
    # Unpack the last three binary axes in index order. A tree reduction here
    # would introduce an additional rounding change at the Top-K boundary.
    even, odd = tl.split(x)
    e0, e2 = tl.split(even)
    o1, o3 = tl.split(odd)
    x0, x4 = tl.split(e0)
    x1, x5 = tl.split(o1)
    x2, x6 = tl.split(e2)
    x3, x7 = tl.split(o3)
    return x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7


@triton.jit
def _bf16_qk_relu_sum(Q, K, W, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    # Each program owns one query and a full tile of keys. Keep all 32 head
    # scores in FP32 on chip instead of writing an [S, 32, N] tensor to HBM.
    row = tl.program_id(1)
    keys = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    heads = row * 32 + tl.arange(0, 32)
    features = tl.arange(0, 128)
    q = tl.load(Q + heads[:, None] * 128 + features[None, :])
    k = tl.load(K + keys[:, None] * 128 + features[None, :])
    weights = tl.load(W + heads)
    dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
    weighted = _relu(dots) * weights[:, None]
    # Split on the low two bits of the head index to match _weighted_relu_sum.
    groups = tl.reshape(tl.trans(weighted), (BLOCK, 2, 2, 2, 2, 2))
    even, odd = tl.split(groups)
    a, c = tl.split(even)
    b, d = tl.split(odd)
    result = ((_sum_eight(a) + _sum_eight(b)) + _sum_eight(c)) + _sum_eight(d)
    tl.store(Out + row * N + keys, result)


def bf16_selection_scores(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Score single-batch BF16 queries [S,H,D] against shared keys [N,D] for hard selection."""
    rows, heads, dim = q.shape
    keys = k.shape[0]
    if (
        q.is_cuda
        and q.device == k.device == weights.device
        and q.dtype == k.dtype == torch.bfloat16
        and weights.dtype == torch.float32
        and not torch.is_grad_enabled()
        and 0 < rows <= 65535
        and (heads, dim) == (32, 128)
        and k.shape == (keys, dim)
        and weights.shape == (rows, heads)
        and keys in (2048, 4096, 8192)
        and torch.cuda.get_device_capability(q.device)[0] >= 8
    ):
        output = weights.new_empty((rows, keys))
        with torch.cuda.device(q.device):
            _bf16_qk_relu_sum[(keys // 256, rows)](
                q.contiguous(),
                k.contiguous(),
                weights.contiguous(),
                output,
                keys,
                256,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return output

    dots = torch.einsum("shd,td->sht", q.float(), k.float())
    return weighted_relu_sum(dots, weights)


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
