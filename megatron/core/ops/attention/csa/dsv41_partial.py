"""CUDA bindings for the three-term BF16 sparse indexer score derivative."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch

_LIBRARY = Path(__file__).with_name("dsv41_partial_dk.so")


@lru_cache(maxsize=1)
def _load_kernel(path: Path):
    """Load the optional shared object only when this backward is selected."""
    try:
        kernel = ct.CDLL(str(path)).dsv41_score_backward
    except (OSError, AttributeError) as e:
        raise RuntimeError(
            "V41_PARTIAL_DK=1 requires the CUDA extension. Run "
            "bash megatron/core/ops/attention/csa/build_partial.sh on the training platform."
        ) from e
    kernel.restype = ct.c_int
    # T, N, seven inputs, three outputs, two work buffers and the current stream.
    kernel.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 13
    return kernel


def score_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    starts: torch.Tensor,
    visible: torch.Tensor,
    ds: torch.Tensor,
    *,
    check_indices: bool = True,
    allow_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compute FP32 dQ, dK and dW on the current stream for distinct Top-512 keys.

    Each row uses relative indices in [0, visible) and may share keys with other rows.
    Only skip the synchronizing index checks for the model's trusted Top-K selection.
    With allow_fallback, return None for unsupported shapes, types or layouts.
    Invalid indices, missing libraries and launch errors still raise.
    """
    t, n = len(q), len(k)
    if not (1 <= t <= 8192 and 1 <= n <= 8192):
        if allow_fallback:
            return None
        raise ValueError("T and N must be in [1, 8192]")
    inputs = (q, k, weights, ids, starts, visible, ds)
    shapes = [(t, 32, 128), (n, 128), (t, 32), (t, 512), (t,), (t,), (t, 512)]
    types = [torch.bfloat16] * 3 + [torch.int32] * 3 + [torch.float32]
    for a, shape, dtype in zip(inputs, shapes, types):
        if (
            a.shape != shape
            or a.dtype != dtype
            or not a.is_contiguous()
            or not a.is_cuda
            or a.device != q.device
            or a.data_ptr() % 16
        ):
            if allow_fallback:
                return None
            raise ValueError(
                f"Expected contiguous, 16-byte aligned {shape} {dtype} on {q.device}, "
                f"got {a.shape} {a.dtype} on {a.device}"
            )
    if check_indices:
        if ((starts < 0) | (visible < 0) | (starts.long() + visible > n)).any().item():
            raise ValueError("out of range segment")
        valid = ids.masked_fill((ids < 0) | (ids >= visible[:, None]), -1).sort(1).values
        if ((valid[:, 1:] == valid[:, :-1]) & (valid[:, 1:] >= 0)).any().item():
            raise ValueError("duplicate valid key in same top-k row")

    kernel = _load_kernel(_LIBRARY)
    with torch.cuda.device(q.device):
        outputs = tuple(torch.empty_like(a, dtype=torch.float32) for a in inputs[:3])
        partials = torch.empty((t, 512, 128), dtype=torch.float32, device=q.device)
        slots = torch.empty((n, t), dtype=torch.int16, device=q.device)
        ptrs = [a.data_ptr() for a in (*inputs, *outputs, partials, slots)]
        err = kernel(t, n, *ptrs, torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"CUDA indexer backward failed with error code {err}")
    return outputs
