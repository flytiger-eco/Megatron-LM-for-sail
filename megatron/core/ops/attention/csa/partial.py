"""On-demand PyTorch extension for the CSA2 three-term BF16 score backward."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def get_score_backward():
    """Build once at indexer construction and share the callable across layers."""
    from torch.utils.cpp_extension import load

    try:
        extension = load(
            name="megatron_csa2_partial_dk",
            sources=[str(Path(__file__).with_suffix(".cu"))],
            extra_cuda_cflags=["-O3"],
        )
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            "V41_PARTIAL_DK=1 could not load the CSA2 CUDA extension. Check the CUDA "
            "toolkit, C++ compiler, Ninja and write access to the PyTorch extension cache."
        ) from exc
    return extension.score_backward
