# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""PPU sm_90 fused forward and backward kernels for KDA/GDN Conv1d + SiLU + QK L2Norm.

Lazily builds and caches the C++/CUDA extension on the first eligible call on
``sm_90`` 900-series PPU devices (e.g. ``ZW-V900P``). Unsupported devices,
layouts, unavailable builds, or setting ``MEGATRON_FUSED_CONV_USE_PPU=0`` fall
back cleanly to the Triton/causal-conv1d path.
"""

import hashlib
import os
import threading
import warnings
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.utils._python_dispatch import _get_current_dispatch_mode

_CSRC_DIR = Path(__file__).resolve().parent / "kernels"
_ENV_ENABLE_VAR = "MEGATRON_FUSED_CONV_USE_PPU"
_extension = None
_extension_lock = threading.Lock()
_extension_error: Optional[str] = None
_supported_device_cache = {}
_sm_count_cache = {}
_side_stream_cache = {}


def _is_enabled() -> bool:
    """Return True unless explicitly disabled via ``MEGATRON_FUSED_CONV_USE_PPU=0``."""
    return os.environ.get(_ENV_ENABLE_VAR, "1") != "0"


def _is_supported_device(device: torch.device) -> bool:
    """Return True only on sm_90 900-series PPU devices."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _supported_device_cache.get(idx)
    if cached is not None:
        return cached
    cap = torch.cuda.get_device_capability(idx)
    name = torch.cuda.get_device_name(idx)
    ok = (cap == (9, 0)) and ("900" in name)
    _supported_device_cache[idx] = ok
    return ok


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _sm_count_cache.get(idx)
    if cached is not None:
        return cached
    sm_count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    _sm_count_cache[idx] = sm_count
    return sm_count


def _get_default_v_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _side_stream_cache.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _side_stream_cache[idx] = stream
    return stream


def _get_extension(device: Optional[torch.device] = None):
    """Build and cache the PPU sm_90 fused convolution extension lazily."""
    global _extension
    if _extension is not None:
        return _extension
    with _extension_lock:
        if _extension is None:
            if not torch.cuda.is_available():
                raise RuntimeError("fused_conv_silu_l2_ppu requires a CUDA-compatible device")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up fused_conv_silu_l2_ppu before CUDA graph capture")
            cap = torch.cuda.get_device_capability(device)
            if cap != (9, 0):
                raise RuntimeError(
                    f"fused_conv_silu_l2_ppu only supports sm_90 devices, got sm_{cap[0]}{cap[1]}"
                )
            from torch.utils.cpp_extension import load

            sources = [
                _CSRC_DIR / "fused_conv_silu_l2_ppu.cpp",
                _CSRC_DIR / "fused_conv_silu_l2_ppu_bwd.cu",
                _CSRC_DIR / "fused_conv_silu_l2_ppu_fwd.cu",
            ]
            cuda_flags = [
                "-O3",
                "-use_fast_math",
                "-lineinfo",
                "-gencode=arch=compute_90,code=sm_90",
            ]
            source_hash = hashlib.sha256((torch.__version__ + repr(cuda_flags)).encode())
            for source in sources:
                source_hash.update(source.read_bytes())
            digest = source_hash.hexdigest()[:12]
            _extension = load(
                name=f"megatron_fused_conv_silu_l2_ppu_{digest}",
                sources=[str(source) for source in sources],
                extra_cflags=["-O3"],
                extra_cuda_cflags=cuda_flags,
                with_cuda=True,
            )
    return _extension


def _is_aligned_bf16_3d(t: Tensor) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.dim() == 3
        and not t.is_neg()
        and not t.is_conj()
        and t.stride(2) == 1
        and (t.data_ptr() % 8 == 0)
        and (t.stride(0) % 4 == 0)
        and (t.stride(1) % 4 == 0)
    )


def _is_aligned16_bf16_3d(t: Tensor) -> bool:
    return (
        _is_aligned_bf16_3d(t)
        and (t.data_ptr() % 16 == 0)
        and (t.stride(0) % 8 == 0)
        and (t.stride(1) % 8 == 0)
    )


def _is_aligned16_bf16_4d_contig_h(t: Tensor, dim: int) -> bool:
    return (
        (t.data_ptr() % 16 == 0)
        and (t.stride(0) % 8 == 0)
        and (t.stride(1) % 8 == 0)
        and (t.stride(2) == dim)
    )


def _ensure_aligned_bf16_4d(t: Tensor) -> Tensor:
    if (
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.dim() == 4
        and not t.is_neg()
        and not t.is_conj()
        and t.stride(3) == 1
        and (t.data_ptr() % 8 == 0)
        and (t.stride(0) % 4 == 0)
        and (t.stride(1) % 4 == 0)
        and (t.stride(2) % 4 == 0)
    ):
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _eligible(qkv: Tensor, conv1d_weight: Tensor, conv_dim: int) -> bool:
    global _extension_error
    if not _is_enabled():
        return False
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return False
    if _get_current_dispatch_mode() is not None or torch.overrides.has_torch_function_unary(qkv):
        return False
    if any(type(t) not in (torch.Tensor, torch.nn.Parameter) for t in (qkv, conv1d_weight)):
        return False
    if torch.autograd.forward_ad._current_level >= 0 or torch._C._are_functorch_transforms_active():
        return False
    if any(
        t.layout != torch.strided or t.is_nested or t.is_conj() or t.is_neg()
        for t in (qkv, conv1d_weight)
    ):
        return False
    if not qkv.is_cuda or qkv.dim() != 3:
        return False
    if not _is_supported_device(qkv.device):
        return False
    if not _is_aligned_bf16_3d(qkv) or qkv.shape[1] > 32767 or qkv.shape[2] < conv_dim:
        return False
    if (
        not conv1d_weight.is_cuda
        or conv1d_weight.device != qkv.device
        or conv1d_weight.shape != (conv_dim, 1, 4)
        or conv1d_weight.dtype not in (torch.bfloat16, torch.float32)
        or not conv1d_weight.is_contiguous()
        or conv1d_weight.data_ptr() % (4 * conv1d_weight.element_size()) != 0
    ):
        return False
    if _extension_error is not None:
        return False
    if _extension is None and torch.cuda.is_current_stream_capturing():
        return False
    try:
        _get_extension(qkv.device)
    except Exception as exc:
        # Cache only the message so no traceback frame retains CUDA tensor references.
        _extension_error = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            f"fused_conv_silu_l2_ppu unavailable ({_extension_error}); "
            "falling back to Triton/causal-conv1d.",
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    return True


def can_use_fused_pre_kda_ppu_bwd(
    qkv: Tensor,
    conv1d_weight: Tensor,
    *,
    num_heads: int,
    head_dim: int,
    cu_seqlens: Optional[Tensor] = None,
    seq_idx: Optional[Tensor] = None,
    cp_active: bool = False,
) -> bool:
    """Return True if the PPU fused KDA Conv1d backward kernel is eligible."""
    if cp_active or cu_seqlens is not None or seq_idx is not None:
        return False
    if head_dim not in (32, 64, 128) or num_heads < 1:
        return False
    return _eligible(qkv, conv1d_weight, 3 * num_heads * head_dim)


def can_use_fused_pre_kda_ppu_fwd(
    qkv: Tensor,
    conv1d_weight: Tensor,
    *,
    num_heads: int,
    head_dim: int,
    save_silu: bool = False,
    cu_seqlens: Optional[Tensor] = None,
    cp_active: bool = False,
) -> bool:
    """Return True if the PPU fused KDA Conv1d forward kernel is eligible."""
    if save_silu or cp_active or cu_seqlens is not None:
        return False
    if head_dim not in (32, 64, 128) or num_heads < 1:
        return False
    return _eligible(qkv, conv1d_weight, 3 * num_heads * head_dim)


def can_use_fused_pre_gdn_ppu_bwd(
    qkvzba: Tensor,
    conv1d_weight: Tensor,
    num_key_heads: int,
    num_value_heads: int,
    key_head_dim: int,
    value_head_dim: int,
) -> bool:
    """Return True if the dense GDN backward path can use the shared PPU fused kernel."""
    if (
        key_head_dim not in (32, 64, 128)
        or value_head_dim not in (32, 64, 128)
        or num_key_heads < 1
        or num_value_heads
        not in (num_key_heads, 2 * num_key_heads, 4 * num_key_heads, 8 * num_key_heads)
    ):
        return False
    conv_dim = 2 * num_key_heads * key_head_dim + num_value_heads * value_head_dim
    return _eligible(qkvzba, conv1d_weight, conv_dim)


def can_use_fused_pre_gdn_ppu_fwd(
    qkvzba: Tensor,
    conv1d_weight: Tensor,
    num_key_heads: int,
    num_value_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    *,
    save_silu: bool = False,
) -> bool:
    """Return True if the dense GDN forward path can use the shared PPU fused kernel."""
    if (
        save_silu
        or key_head_dim not in (32, 64, 128)
        or value_head_dim not in (32, 64, 128)
        or num_key_heads < 1
        or num_value_heads
        not in (num_key_heads, 2 * num_key_heads, 4 * num_key_heads, 8 * num_key_heads)
    ):
        return False
    conv_dim = 2 * num_key_heads * key_head_dim + num_value_heads * value_head_dim
    return _eligible(qkvzba, conv1d_weight, conv_dim)


def _choose_fwd_nt(T: int, blocks: int, slots: int, *, fit_waves: bool = False) -> Tuple[int, int]:
    if T <= 32 or blocks <= 0:
        return 1, max(T, 1)
    work = T * blocks
    waves = 1 if work < 192 * slots else 3
    budget = waves * slots
    nt = max(1, (budget + blocks - 1) // blocks)
    nt = min(nt, max(1, T // 32))
    tile_t = (T + nt - 1) // nt
    nt = (T + tile_t - 1) // tile_t
    # Avoid a partial wave only if at least two time slices fit per wave.
    # Otherwise dropping a slice can leave too many SMs idle.
    if fit_waves and 2 * blocks <= slots and nt * blocks > budget:
        nt = budget // blocks
        tile_t = (T + nt - 1) // nt
        # Both vector paths rotate four time steps per main-loop iteration.
        # Recompute the grid after rounding, including the final short tile.
        tile_t = (tile_t + 3) // 4 * 4
        nt = (T + tile_t - 1) // tile_t
    return nt, tile_t


def fused_conv_silu_l2_ppu_fwd(
    qkv: Tensor,
    conv1d_weight: Tensor,
    *,
    num_key_heads: int,
    num_value_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    eps: float = 1e-6,
    fit_waves: bool = False,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Run PPU sm_90 fused KDA/GDN Conv1d(W=4) + SiLU + QK L2Norm forward.

    Returns ``(query, key, value)`` where ``query, key`` are views of a single
    contiguous ``[2, B, T, Hv, D]`` tensor and ``value`` is ``[B, T, Hv, V]``.
    ``fit_waves`` limits the unified QKV grid to the estimated PPU wave budget.
    """
    if not _is_aligned_bf16_3d(qkv):
        raise ValueError("Expected aligned BF16 [T,B,C] qkv input")
    T, B, C = qkv.shape
    Kh, Hv, D, V = num_key_heads, num_value_heads, key_head_dim, value_head_dim
    conv_dim = 2 * Kh * D + Hv * V
    if (
        D not in (32, 64, 128)
        or V not in (32, 64, 128)
        or B > 32767
        or C != conv_dim
        or Hv not in (Kh, 2 * Kh, 4 * Kh, 8 * Kh)
    ):
        raise ValueError("Invalid fused forward convolution dimensions")
    if (
        conv1d_weight.shape != (conv_dim, 1, 4)
        or conv1d_weight.device != qkv.device
        or conv1d_weight.dtype not in (torch.bfloat16, torch.float32)
        or conv1d_weight.is_neg()
        or conv1d_weight.is_conj()
        or not conv1d_weight.is_contiguous()
        or conv1d_weight.data_ptr() % (4 * conv1d_weight.element_size()) != 0
    ):
        raise ValueError("Expected aligned contiguous BF16/FP32 [C,1,4] weights")

    device = qkv.device
    qk_out = torch.empty((2, B, T, Hv, D), dtype=qkv.dtype, device=device)
    v_out = torch.empty((B, T, Hv, V), dtype=qkv.dtype, device=device)
    if T == 0 or B == 0 or Hv == 0:
        return qk_out[0], qk_out[1], v_out

    ext = _get_extension(device)
    sms = _get_sm_count(device)
    aligned16 = _is_aligned16_bf16_3d(qkv)

    # Unified QKV launch uses grid.z = 3 * B; fall back to separate QK/V
    # launches when 3 * B exceeds CUDA's 65535 z-dimension grid limit.
    if Kh == Hv and D == V and 3 * B <= 65535:
        use_v8 = (D == 128) and aligned16
        heads_per_cta = 4 if use_v8 else (256 // D)
        slots = sms * (8 if use_v8 else 16)
        blocks = 3 * B * ((Kh + heads_per_cta - 1) // heads_per_cta)
        # A partially filled head block has a different cost from a full CTA.
        nt, tile_t = _choose_fwd_nt(
            T, blocks, slots, fit_waves=fit_waves and Kh % heads_per_cta == 0
        )
        ext.launch_conv_fwd(
            qkv, conv1d_weight, qk_out, v_out, Kh, tile_t, nt, float(eps), use_v8, 2
        )
    else:
        use_v8_qk = (D == 128) and aligned16
        hpc_qk = 4 if use_v8_qk else (256 // D)
        slots_qk = sms * (8 if use_v8_qk else 16)
        blocks_qk = 2 * B * ((Kh + hpc_qk - 1) // hpc_qk)
        nt_qk, tile_t_qk = _choose_fwd_nt(T, blocks_qk, slots_qk)
        ext.launch_conv_fwd(
            qkv, conv1d_weight, qk_out, v_out, Kh, tile_t_qk, nt_qk, float(eps), use_v8_qk, 1
        )

        use_v8_v = (V == 128) and aligned16 and ((2 * Kh * D) % 8 == 0)
        hpc_v = 4 if use_v8_v else (256 // V)
        slots_v = sms * (8 if use_v8_v else 16)
        blocks_v = B * ((Hv + hpc_v - 1) // hpc_v)
        nt_v, tile_t_v = _choose_fwd_nt(T, blocks_v, slots_v)
        ext.launch_conv_fwd(
            qkv, conv1d_weight, qk_out, v_out, Kh, tile_t_v, nt_v, float(eps), use_v8_v, 0
        )

    return qk_out[0], qk_out[1], v_out


def fused_pre_kda_conv_ppu_fwd(
    qkv: Tensor, conv1d_weight: Tensor, *, num_heads: int, head_dim: int, eps: float = 1e-6
) -> Tuple[Tensor, Tensor, Tensor]:
    """Run PPU sm_90 fused KDA Conv1d(W=4) + SiLU + QK L2Norm forward."""
    return fused_conv_silu_l2_ppu_fwd(
        qkv,
        conv1d_weight,
        num_key_heads=num_heads,
        num_value_heads=num_heads,
        key_head_dim=head_dim,
        value_head_dim=head_dim,
        eps=eps,
        fit_waves=qkv.is_cuda and _is_supported_device(qkv.device),
    )


def fused_pre_kda_conv_ppu_bwd(
    qkv: Tensor,
    conv1d_weight: Tensor,
    dq: Tensor,
    dk: Tensor,
    dv: Tensor,
    *,
    eps: float = 1e-6,
    v_stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[Tensor, Tensor]:
    """Run PPU sm_90 fused KDA Conv1d(W=4) + SiLU + QK L2Norm backward."""
    return fused_conv_silu_l2_ppu_bwd(qkv, conv1d_weight, dq, dk, dv, eps=eps, v_stream=v_stream)


def fused_conv_silu_l2_ppu_bwd(
    qkv: Tensor,
    conv1d_weight: Tensor,
    dq: Tensor,
    dk: Tensor,
    dv: Tensor,
    *,
    num_key_heads: Optional[int] = None,
    out: Optional[Tensor] = None,
    eps: float = 1e-6,
    v_stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[Tensor, Tensor]:
    """Depthwise W=4 backward. Q/K are repeated to V heads before downstream attention.

    Optional ``out`` must be a fresh, non-overlapping QKV slice of the projection gradient.
    """
    if not _is_aligned_bf16_3d(qkv) or dq.dim() != 4 or dv.dim() != 4:
        raise ValueError("Expected aligned BF16 [T,B,C] input and [B,T,H,D] gradients")
    T, B, C = qkv.shape
    H, D = dq.shape[2:]
    Kh = H if num_key_heads is None else num_key_heads
    V = dv.shape[3]
    if (
        D not in (32, 64, 128)
        or V not in (32, 64, 128)
        or B > 32767
        or C != 2 * Kh * D + H * V
        or H not in (Kh, 2 * Kh, 4 * Kh, 8 * Kh)
        or (num_key_heads is None and D != V)
    ):
        raise ValueError("Invalid fused convolution dimensions")
    if any(
        g.shape != (B, T, H, width) or g.dtype != torch.bfloat16 or g.device != qkv.device
        for g, width in ((dq, D), (dk, D), (dv, V))
    ):
        raise ValueError("Expected matching BF16 gradients on the input device")
    if out is not None and (
        out.shape != qkv.shape
        or out.device != qkv.device
        or not _is_aligned_bf16_3d(out)
        or out.stride(1) < C
        or out.stride(0) < B * out.stride(1)
    ):
        raise ValueError("Expected an aligned non-overlapping QKV gradient slice")
    if (
        conv1d_weight.shape != (C, 1, 4)
        or conv1d_weight.device != qkv.device
        or conv1d_weight.dtype not in (torch.bfloat16, torch.float32)
        or conv1d_weight.is_neg()
        or conv1d_weight.is_conj()
        or not conv1d_weight.is_contiguous()
        or conv1d_weight.data_ptr() % (4 * conv1d_weight.element_size()) != 0
    ):
        raise ValueError("Expected aligned contiguous BF16/FP32 [C,1,4] weights")
    if v_stream is not None and v_stream.device != qkv.device:
        raise ValueError("V stream must be on the input device")

    device = qkv.device
    ext = _get_extension(device)
    dq = _ensure_aligned_bf16_4d(dq)
    dk = _ensure_aligned_bf16_4d(dk)
    dv = _ensure_aligned_bf16_4d(dv)

    d_qkv = out if out is not None else torch.empty_like(qkv, memory_format=torch.contiguous_format)
    d_weight = torch.empty_like(conv1d_weight)
    if T == 0 or B == 0 or H == 0:
        d_weight.zero_()
        return d_qkv, d_weight

    sms = _get_sm_count(device)
    slots = sms * 8
    heads_per_cta = 256 // D
    v_heads_per_cta = 256 // V
    qk_blocks = 2 * B * ((Kh + heads_per_cta - 1) // heads_per_cta)
    v_blocks = B * ((H + v_heads_per_cta - 1) // v_heads_per_cta)
    blocks = qk_blocks + v_blocks
    work = T * blocks

    # Choose time tiling. For asymmetric GDN (H > Kh, long T), let QK and V pick
    # independent full-wave tile counts so QK saturates all SMs despite having
    # fewer channel blocks and H/Kh times more gradient loads.
    if num_key_heads is not None and H > Kh and T >= 1024:
        qk_budget = slots if T >= 4096 else (3 * slots // 4)
        v_budget = slots if T >= 4096 else (3 * slots // 4)
        nt_qk = max(1, min(qk_budget // qk_blocks, 192 // B, T // 16))
        nt_v = max(1, min(v_budget // v_blocks, 192 // B, T // 16))
    else:
        if work < 64 * slots:
            tile_min = 10 if work < 8 * slots else 24
            budget = 2 * slots // 3 if B >= 4 else 3 * slots // 4
            limit = min(64, budget // blocks)
            nt = max(1, min(limit, (T + tile_min - 1) // tile_min))
        else:
            threshold = 192 if 12 * blocks >= slots else 384
            waves = 1 if work < threshold * slots else 3
            nt = max(1, waves * slots // blocks)
        if num_key_heads is not None and T >= 4096 and blocks * 32 < slots:
            nt = max(1, min(3 * slots // (4 * blocks), 128 // B))
        nt_qk = nt
        nt_v = nt

    tile_t_qk = (T + nt_qk - 1) // nt_qk
    nt_qk = (T + tile_t_qk - 1) // tile_t_qk
    tile_t_v = (T + nt_v - 1) // nt_v
    nt_v = (T + tile_t_v - 1) // tile_t_v

    main_stream = torch.cuda.current_stream(device)
    side_stream = v_stream if v_stream is not None else _get_default_v_stream(device)
    use_v8_qk = (
        D == 128
        and Kh == H
        and (Kh % 4 == 0)
        and _is_aligned16_bf16_3d(qkv)
        and _is_aligned16_bf16_3d(d_qkv)
        and _is_aligned16_bf16_4d_contig_h(dq, 128)
        and _is_aligned16_bf16_4d_contig_h(dk, 128)
    )
    # When V8 QK saturates all SMs (>= 1 full wave at 4 CTAs/SM), launching V
    # concurrently on a side stream lets V4 V co-schedule into V8 QK's leftover
    # per-partition registers and contend on VMEM/L2; running V back-to-back on
    # main_stream eliminates both contention and cross-stream sync overhead.
    use_side_stream = (side_stream != main_stream) and not (
        use_v8_qk and (2 * B * (Kh // 4) * nt_qk >= 4 * sms)
    )

    if nt_qk == nt_v:
        direct_dw = B == 1 and nt_qk == 1
        partial_dw = (
            None
            if direct_dw
            else torch.empty((B * nt_qk, C, 4), dtype=torch.float32, device=device)
        )
        if use_side_stream:
            side_stream.wait_stream(main_stream)
            ext.launch_conv_bwd(
                qkv,
                conv1d_weight,
                dq,
                dk,
                dv,
                d_qkv,
                partial_dw,
                d_weight,
                tile_t_qk,
                nt_qk,
                float(eps),
                True,
            )
            with torch.cuda.stream(side_stream):
                ext.launch_conv_bwd(
                    qkv,
                    conv1d_weight,
                    dq,
                    dk,
                    dv,
                    d_qkv,
                    partial_dw,
                    d_weight,
                    tile_t_v,
                    nt_v,
                    float(eps),
                    False,
                )
            qkv.record_stream(side_stream)
            conv1d_weight.record_stream(side_stream)
            dv.record_stream(side_stream)
            d_qkv.record_stream(side_stream)
            d_weight.record_stream(side_stream)
            if partial_dw is not None:
                partial_dw.record_stream(side_stream)
            main_stream.wait_stream(side_stream)
        else:
            ext.launch_conv_bwd(
                qkv,
                conv1d_weight,
                dq,
                dk,
                dv,
                d_qkv,
                partial_dw,
                d_weight,
                tile_t_qk,
                nt_qk,
                float(eps),
                True,
            )
            ext.launch_conv_bwd(
                qkv,
                conv1d_weight,
                dq,
                dk,
                dv,
                d_qkv,
                partial_dw,
                d_weight,
                tile_t_v,
                nt_v,
                float(eps),
                False,
            )
        if partial_dw is not None:
            ext.reduce_dw(partial_dw, d_weight)
    else:
        qk_c = 2 * Kh * D
        v_c = H * V
        partial_dw_qk = (
            None
            if (B == 1 and nt_qk == 1)
            else torch.empty((B * nt_qk, qk_c, 4), dtype=torch.float32, device=device)
        )
        partial_dw_v = (
            None
            if (B == 1 and nt_v == 1)
            else torch.empty((B * nt_v, v_c, 4), dtype=torch.float32, device=device)
        )
        if use_side_stream:
            side_stream.wait_stream(main_stream)
            ext.launch_conv_bwd(
                qkv,
                conv1d_weight,
                dq,
                dk,
                dv,
                d_qkv,
                partial_dw_qk,
                d_weight,
                tile_t_qk,
                nt_qk,
                float(eps),
                True,
            )
            if partial_dw_qk is not None:
                ext.reduce_dw(partial_dw_qk, d_weight[:qk_c])
            with torch.cuda.stream(side_stream):
                ext.launch_conv_bwd(
                    qkv,
                    conv1d_weight,
                    dq,
                    dk,
                    dv,
                    d_qkv,
                    partial_dw_v,
                    d_weight,
                    tile_t_v,
                    nt_v,
                    float(eps),
                    False,
                )
                if partial_dw_v is not None:
                    ext.reduce_dw(partial_dw_v, d_weight[qk_c:])
            qkv.record_stream(side_stream)
            conv1d_weight.record_stream(side_stream)
            dv.record_stream(side_stream)
            d_qkv.record_stream(side_stream)
            d_weight.record_stream(side_stream)
            if partial_dw_v is not None:
                partial_dw_v.record_stream(side_stream)
            main_stream.wait_stream(side_stream)
        else:
            ext.launch_conv_bwd(
                qkv,
                conv1d_weight,
                dq,
                dk,
                dv,
                d_qkv,
                partial_dw_qk,
                d_weight,
                tile_t_qk,
                nt_qk,
                float(eps),
                True,
            )
            if partial_dw_qk is not None:
                ext.reduce_dw(partial_dw_qk, d_weight[:qk_c])
            ext.launch_conv_bwd(
                qkv,
                conv1d_weight,
                dq,
                dk,
                dv,
                d_qkv,
                partial_dw_v,
                d_weight,
                tile_t_v,
                nt_v,
                float(eps),
                False,
            )
            if partial_dw_v is not None:
                ext.reduce_dw(partial_dw_v, d_weight[qk_c:])

    return d_qkv, d_weight
