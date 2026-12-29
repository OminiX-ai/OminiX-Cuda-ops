#!/usr/bin/env bash
# 0-GPU SM120 Native Build Script for Qwen3-TTS-12Hz-1.7B Hyperflare Engine
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="/mnt/arena/workspace/OminiX-ds4f-Cuda/engines/qwen_tts/build"
mkdir -p "${OUT_DIR}"

echo "[build_sm120] Compiling libqwen_tts_cuda.so with nvcc -O3 -std=c++17 -arch=sm_120a..."
nvcc -O3 -std=c++17 -arch=sm_120a \
  --compiler-options "-fPIC -Wall -Wextra -Wno-unused-parameter" \
  -shared \
  "${SRC_DIR}/qwen_tts_kernels.cu" \
  -lcublasLt -lcublas -cudart shared \
  -o "${OUT_DIR}/libqwen_tts_cuda.so"

echo "[build_sm120] Compiling qwen_tts_native_bench..."
g++ -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter \
  -I"${SRC_DIR}" -I/usr/local/cuda/include \
  "${SRC_DIR}/qwen_tts_native_bench.cpp" \
  -L"${OUT_DIR}" -lqwen_tts_cuda \
  -Wl,-rpath,"${OUT_DIR}" \
  -L/usr/local/cuda/lib64 -lcudart \
  -o "${OUT_DIR}/qwen_tts_native_bench"

ls -lh "${OUT_DIR}/libqwen_tts_cuda.so" "${OUT_DIR}/qwen_tts_native_bench"
echo "[build_sm120] SUCCESS"
