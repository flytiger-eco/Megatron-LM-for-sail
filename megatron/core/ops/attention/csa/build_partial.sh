#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
args=(-std=c++17 -O3 "-arch=${ARCH:-sm_89}" --shared -Xcompiler=-fPIC)
nvcc "${args[@]}" partial.cu -o "${1:-dsv41_partial_dk.so}"
