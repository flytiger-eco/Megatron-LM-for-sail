# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Dense BF16 SwiGLU kernel from the dev recipe, with conservative admission.

Only plain, unclamped, non-offloaded activations are dispatched by the caller.
Build and cache the C++/CUDA extension on the first eligible call. Unsupported
inputs and unavailable builds fall back to Megatron's original implementation.
Kernel execution errors propagate to the caller.
"""

import hashlib
import threading
import warnings
from pathlib import Path

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from megatron.core.jit import jit_fuser
from megatron.core.tuning import use_deterministic_mode

_CSRC_DIR = Path(__file__).resolve().parent / "kernels"
_extension = None
_extension_lock = threading.Lock()
_extension_error = None

# Benchmarked BF16 training shapes benefit from the kernel at 256 rows or more.
_MIN_BF16_ROWS = 256


_supported_device_cache = {}


def _is_supported_device(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _supported_device_cache.get(idx)
    if cached is not None:
        return cached
    name = torch.cuda.get_device_name(idx)
    ok = ("890P" in name) or ("V900P" in name)
    _supported_device_cache[idx] = ok
    return ok


def _get_extension():
    """Build the CUDA extension lazily without initializing a device on import."""
    global _extension
    if _extension is not None:
        return _extension
    with _extension_lock:
        if _extension is None:
            if not torch.cuda.is_available():
                raise RuntimeError("SwiGLU CUDA C requires an available CUDA-compatible device")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Warm up SwiGLU CUDA C with a non-empty input before CUDA graph capture"
                )
            from torch.utils.cpp_extension import load

            sources = [_CSRC_DIR / "swiglu.cpp", _CSRC_DIR / "swiglu.cu"]
            major, minor = torch.cuda.get_device_capability()
            arch = major * 10 + minor
            cuda_flags = ["-O3", "-lineinfo", f"-gencode=arch=compute_{arch},code=sm_{arch}"]
            source_hash = hashlib.sha256((torch.__version__ + repr(cuda_flags)).encode())
            for source in sources:
                source_hash.update(source.read_bytes())
            digest = source_hash.hexdigest()[:12]
            _extension = load(
                name=f"megatron_swiglu_cudac_{digest}",
                sources=[str(source) for source in sources],
                extra_cflags=["-O3"],
                extra_cuda_cflags=cuda_flags,
                with_cuda=True,
            )
    return _extension


def cuda_extension_plain(y, bias=None, grad=None):
    """Return the extension for supported BF16 inputs and optional gradient or bias."""
    global _extension_error
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return None
    if use_deterministic_mode():
        return None
    if jit_fuser is not torch.compile or _extension_error is not None:
        return None
    if _get_current_dispatch_mode() is not None or torch.overrides.has_torch_function_unary(y):
        return None
    tensors = (y,) if grad is None else (y, grad)
    if bias is not None:
        tensors = tensors + (bias,)
    if any(type(t) not in (torch.Tensor, torch.nn.Parameter) for t in tensors):
        return None
    if torch.autograd.forward_ad._current_level >= 0 or torch._C._are_functorch_transforms_active():
        return None
    # Dense uses its own autograd function and admits inputs requiring gradients.
    if any(t.layout != torch.strided or t.is_nested or t.is_conj() or t.is_neg() for t in tensors):
        return None
    if not y.is_cuda or y.dtype != torch.bfloat16:
        return None
    if not y.ndim or y.shape[-1] == 0 or y.shape[-1] % 2:
        return None
    last = y.shape[-1]
    rows = y.numel() // last
    if not y.is_contiguous() or y.data_ptr() % 16:
        return None
    # Vectorized loads require both halves to be aligned to 128 bits.
    if (last // 2) % 8 or rows < _MIN_BF16_ROWS:
        return None
    # A contiguous one-dimensional bias is broadcast over the rows.
    if bias is not None and (
        bias.dtype != y.dtype
        or bias.shape != (last,)
        or not bias.is_contiguous()
        or bias.data_ptr() % 16
        or bias.device != y.device
    ):
        return None
    if grad is not None and (
        not grad.is_contiguous()
        or grad.data_ptr() % 16
        or grad.shape != (*y.shape[:-1], last // 2)
        or grad.dtype != y.dtype
        or grad.device != y.device
    ):
        return None
    if torch.is_autocast_enabled() or not _is_supported_device(y.device):
        return None
    if _extension is None and torch.cuda.is_current_stream_capturing():
        return None
    try:
        return _get_extension()
    except (ImportError, OSError, RuntimeError) as error:
        _extension_error = error
        warnings.warn(
            f"SwiGLU CUDA C extension is unavailable, falling back to the native path: {error}",
            RuntimeWarning,
        )
        return None


def weighted_extension(inputs, weights, grad=None):
    """Select the CUDA C backend for supported token-weighted inputs."""
    if torch.compiler.is_compiling() or torch.is_grad_enabled():
        return None
    from megatron.core.extensions.transformer_engine import is_grouped_tensor_marked

    if is_grouped_tensor_marked(inputs) or is_grouped_tensor_marked(weights):
        return None
    if (
        type(weights) not in (torch.Tensor, torch.nn.Parameter)
        or weights.layout != torch.strided
        or weights.is_nested
        or weights.is_conj()
        or weights.is_neg()
        or not weights.is_contiguous()
        or weights.shape != (*inputs.shape[:-1], 1)
        or weights.device != inputs.device
        or weights.dtype not in (torch.float32, inputs.dtype)
        or weights.data_ptr() % 16
    ):
        return None
    return cuda_extension_plain(inputs, grad=grad)


class DenseSwiGLUFunction(torch.autograd.Function):
    """Run the bias-free CUDA C kernel for both dense autograd passes."""

    @staticmethod
    def forward(ctx, input_2d, extension):
        """Evaluate the activation and save its input for backward."""
        ctx.save_for_backward(input_2d)
        ctx.extension = extension
        return extension.swiglu_cuda(input_2d, None, None, None)[0]

    @staticmethod
    def backward(ctx, grad_output):
        """Use the differentiable backward when building a higher-order graph."""
        (input_2d,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            from megatron.core.fusions.fused_bias_swiglu import swiglu_back

            return swiglu_back(grad_output, input_2d), None
        return ctx.extension.swiglu_cuda(input_2d, grad_output.contiguous(), None, None)[0], None


def _check_weights_for_situlu(inputs, weights):
    from megatron.core.extensions.transformer_engine import is_grouped_tensor_marked

    if is_grouped_tensor_marked(inputs) or is_grouped_tensor_marked(weights):
        return False
    return (
        type(weights) in (torch.Tensor, torch.nn.Parameter)
        and weights.layout == torch.strided
        and not weights.is_nested
        and not weights.is_conj()
        and not weights.is_neg()
        and weights.is_contiguous()
        and weights.shape == (*inputs.shape[:-1], 1)
        and weights.device == inputs.device
        and weights.dtype in (torch.float32, inputs.dtype)
        and weights.data_ptr() % 16 == 0
    )


class DenseSiTUGLUFunction(torch.autograd.Function):
    """Run the dense CUDA C SiTU-GLU kernel for both autograd passes."""

    @staticmethod
    def forward(ctx, input_2d, beta1, beta2, extension):
        ctx.save_for_backward(input_2d)
        ctx.beta1 = beta1
        ctx.beta2 = beta2
        ctx.extension = extension
        return extension.situlu_cuda(input_2d, None, None, beta1, beta2)[0]

    @staticmethod
    def backward(ctx, grad_output):
        (input_2d,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            from megatron.core.activations import situlu

            with torch.enable_grad():
                x = input_2d.detach().requires_grad_(True)
                y = situlu(x, ctx.beta1, ctx.beta2)
                (dx,) = torch.autograd.grad(y, x, grad_output)
            return dx, None, None, None
        return (
            ctx.extension.situlu_cuda(
                input_2d, grad_output.contiguous(), None, ctx.beta1, ctx.beta2
            )[0],
            None,
            None,
            None,
        )


class WeightedSiTUGLUFunction(torch.autograd.Function):
    """Run the token-weighted CUDA C SiTU-GLU kernel for both autograd passes."""

    @staticmethod
    def forward(ctx, input_2d, weights_2d, beta1, beta2, extension):
        ctx.save_for_backward(input_2d, weights_2d)
        ctx.beta1 = beta1
        ctx.beta2 = beta2
        ctx.extension = extension
        return extension.situlu_cuda(input_2d, None, weights_2d, beta1, beta2)[0]

    @staticmethod
    def backward(ctx, grad_output):
        input_2d, weights_2d = ctx.saved_tensors
        if torch.is_grad_enabled():
            from megatron.core.activations import situlu

            with torch.enable_grad():
                x = input_2d.detach().requires_grad_(True)
                w = weights_2d.detach().requires_grad_(True)
                y = (situlu(x, ctx.beta1, ctx.beta2) * w).to(x.dtype)
                dx, dw = torch.autograd.grad(y, (x, w), grad_output)
            return dx, dw, None, None, None
        dx, dw = ctx.extension.situlu_cuda(
            input_2d, grad_output.contiguous(), weights_2d, ctx.beta1, ctx.beta2
        )
        return dx, dw, None, None, None


def maybe_fused_situlu(input_tensor, beta1, beta2):
    """Try running dense CUDA C SiTU-GLU; return None if ineligible."""
    if torch.jit.is_scripting() or not input_tensor.is_contiguous():
        return None
    ori_shape = input_tensor.shape
    if len(ori_shape) not in (2, 3):
        return None
    input_2d = input_tensor.view(-1, ori_shape[-1])
    extension = cuda_extension_plain(input_2d)
    if extension is None:
        return None
    out = DenseSiTUGLUFunction.apply(input_2d, float(beta1), float(beta2), extension)
    return out.view(*ori_shape[:-1], ori_shape[-1] // 2)


def maybe_fused_weighted_situlu(input_tensor, weights, beta1, beta2):
    """Try running token-weighted CUDA C SiTU-GLU; return None if ineligible."""
    if torch.jit.is_scripting() or not input_tensor.is_contiguous():
        return None
    ori_shape = input_tensor.shape
    if len(ori_shape) not in (2, 3):
        return None
    input_2d = input_tensor.view(-1, ori_shape[-1])
    if weights is None:
        return maybe_fused_situlu(input_tensor, beta1, beta2)
    weights_2d = weights.view(-1, 1) if weights.ndim == len(ori_shape) and weights.shape[-1] == 1 else weights
    if not _check_weights_for_situlu(input_2d, weights_2d):
        return None
    extension = cuda_extension_plain(input_2d)
    if extension is None:
        return None
    out = WeightedSiTUGLUFunction.apply(
        input_2d, weights_2d, float(beta1), float(beta2), extension
    )
    return out.view(*ori_shape[:-1], ori_shape[-1] // 2)
