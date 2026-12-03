# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Launch a SAIL training worker with isolated Triton and optional TE RTC failure caches."""

import argparse
import fcntl
import hashlib
import os
import platform
import socket
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _rtc_library() -> Path | None:
    try:
        te_version = version("transformer-engine")
    except PackageNotFoundError:
        return None
    include = Path(os.environ.get("CUDA_HOME", "/usr/local/PPU_SDK/CUDA_SDK")) / "include"
    if not (include / "nvrtc.h").is_file() or te_version != "2.18.0+e5552ab5":
        return None
    source = Path(__file__).with_name("sail_rtc_failure_cache.cpp")
    signature = hashlib.sha256(source.read_bytes() + (include / "nvrtc.h").read_bytes()).hexdigest()
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "megatron-sail"
        / platform.machine()
    )
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f"rtc-{signature}.so"
    with library.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                output = Path(tmp) / "rtc.so"
                subprocess.run(
                    [
                        "g++",
                        "-std=c++20",
                        "-O2",
                        "-shared",
                        "-fPIC",
                        "-I" + str(include),
                        str(source),
                        "-ldl",
                        "-o",
                        str(output),
                    ],
                    check=True,
                )
                os.replace(output, library)
    return library


def main() -> None:
    """Set worker-local SAIL caches before importing the training application."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-namespace", required=True)
    parser.add_argument("--memoize-te-rtc", action="store_true")
    parser.add_argument("worker_script")
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if Path(args.cache_namespace).name != args.cache_namespace or args.cache_namespace in (
        "",
        ".",
        "..",
    ):
        parser.error("--cache-namespace must be one directory name")
    if "LOCAL_RANK" in os.environ:
        root = os.environ.get("TRITON_CACHE_DIR")
        if root:
            cache = (
                Path(root)
                / args.cache_namespace
                / socket.gethostname()
                / ("rank" + os.environ["LOCAL_RANK"])
            )
            cache.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_CACHE_DIR"] = str(cache)
        if args.memoize_te_rtc and os.getenv("NVTE_USE_CUTLASS_GROUPED_GEMM_RTC") == "1":
            library = _rtc_library()
            if library:
                current = os.environ.get("LD_PRELOAD")
                os.environ["LD_PRELOAD"] = str(library) + (":" + current if current else "")
    os.execv(sys.executable, [sys.executable, args.worker_script, *args.worker_args])


if __name__ == "__main__":
    main()
