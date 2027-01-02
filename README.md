<div align="center">

# OminiX-Cuda-ops

**Standalone, Framework-Agnostic NVIDIA Blackwell (`SM120`) CUDA / Triton Operator Library & Hyperflare C++17 Multimodal Native Engine Suite**

**English** | [简体中文](README_CN.md)

[![Architecture](https://img.shields.io/badge/Arch-NVIDIA%20Blackwell%20(SM120)-76b900?style=flat-square&logo=nvidia)](docs/ARCHITECTURE.md)
[![Modalities](https://img.shields.io/badge/Modalities-LLM%20%2B%20ASR%20%2B%20TTS%20%2B%20Image%20%2B%20Audio--Video-8b5cf6?style=flat-square)](csrc/)
[![Zero Deps](https://img.shields.io/badge/sglang%20Imports-0%20(AST%20Enforced)-10b981?style=flat-square)](tests/test_cpu_validation.py)
[![0-GPU CI](https://img.shields.io/badge/0--GPU%20CI-4%2F4%20Passing-38bdf8?style=flat-square)](tests/test_cpu_validation.py)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square)](LICENSE-MIT)

[Highlights](#-highlights) • [Native Multimodal Engines (`csrc/`)](#-sm120-hyperflare-native-c17cuda-multimodal-engines--fp8-kdn-csrc) • [DeepSeek SM120 Operators (`python/`)](#-deepseek-v41-flash-1214-sm120-operator-catalog-pythonominix_cuda) • [8-GPU Screening](#-8-gpu-sm120-l6-screening-summary) • [Quick Start](#-quick-start) • [Repository Structure](#-repository-structure)

</div>

[Native FP8 GEMV](docs/NATIVE_FP8_GEMV.md) · Build the C ABI and optional SM120a CUDA library, then run the [numerical and graph checks](docs/GEMV_GPU_TEST.md).

---

**`OminiX-Cuda-ops`** is the shared NVIDIA Blackwell (`SM120`, `8× RTX PRO 6000 Blackwell Max-Q`) kernel and native C++17/CUDA operator foundation of the OminiX CUDA inference stack (the CUDA counterpart to `OminiX-ai/ominix-aiv-kernels` on Huawei Ascend). It consolidates two zero-lock-in layers:

1. **Hyperflare Native C++17 / CUDA Multimodal Engines & Polymorphic FP8 KDN Kernels ([`csrc/`](csrc/))**: Zero-Python-GIL, zero-runtime-`cudaMalloc` shared libraries (`lib*_cuda.so`) for **Polymorphic FP8 KDN Pack/Unpack**, **`Qwen3-ASR-1.7B`**, **`Qwen3-TTS-12Hz-1.7B`**, **`Qwen-Image-2.1 (20B MMDiT)`**, and **`MiniMax-H3 (33B Joint Audio-Video)`**, featuring AOT Static Scratch Arenas, multi-bucket / sub-graph `CUDA Graph` replay, `<2 ms` sub-graph cooperative preemption (`yield_ack_cv`), and PCIe Gen5 Pinned-RAM weight swapping.
2. **`DeepSeek-V4.1-Flash-1214` SM120 Kernel & Zero-NCCL Dual-CE NUMA Comm Suite ([`python/ominix_cuda/`](python/ominix_cuda/))**: Production-hardened MXFP8 GEMMs, block-FP8 GEMVs, and Dual-CE hierarchical PCIe-IPC / `/dev/shm` collective workspaces carrying **strictly zero `sglang` imports** (AST-enforced in [`tests/test_cpu_validation.py`](tests/test_cpu_validation.py)).

> Companion unified 5-modality serving runtime & Pure Rust OASP (`oasp/1.0-draft`) control plane: **[OminiX-ds4f-Cuda](../OminiX-ds4f-Cuda/README.md)**

---

## ✨ Highlights

- **5 Native `SM120` C++17/CUDA Shared Libraries (`csrc/`)**:
  - **`libkdn_fp8_cuda.so`**: Vectorized `BF16 <-> FP8_E4M3` per-group scale pack/unpack achieving **`921.0 GB/s`** pack and **`1,097.9 GB/s`** unpack bandwidth (`cos = 0.999755`).
  - **`libqwen_asr_cuda.so` (`Qwen3-ASR-1.7B`)**: **`5.54×`** faster than HF PyTorch BF16 (`66.92 ms` vs `370.84 ms`, `RTF 0.01334`), `-62.4%` VRAM (`5,268 MiB` vs `14,016 MiB`), `0` runtime `cudaMalloc`.
  - **`libqwen_tts_cuda.so` (`Qwen3-TTS-12Hz-1.7B`)**: **`10.50×`** faster streaming TTFA (`30.73 ms` vs `322.66 ms`), **`11.32×`** higher synthesis frame rate (`146.26 FPS` vs `12.92 FPS`), `0.0 ms` real-time 24kHz underrun.
  - **`libqwen_image21_cuda.so` (`Qwen-Image-2.1`)**: **`1.41×`** faster 512² (`464.7 ms`, DiT `1.48×`, TextEncoder `2.82×`) and **`1.15×`** faster 1024² (`2.238 s`) vs PyTorch 2.14 + Diffusers BF16, **`-55.7%`** weight VRAM (`14.0 GiB` vs `31.7 GiB`), **`1.21 ms`** (`< 2.0 ms`) sub-graph boundary preemption pause, and **`9.33 ms`** Pinned-RAM Swapper RPC.
  - **`libminimax_h3_cuda.so` (`MiniMax-H3 33B`)**: **`11.48×`** faster Joint Audio-Video E2E (`8.324 s` vs `95.530 s` on 1×96G GPU), **`-48.4%`** peak VRAM (`33.59 GiB` vs `65.14 GiB`), 25 captured FP8 DiT + BigVGAN 32kHz AudioVAE sub-graphs.
- **Phase 4+5 `DeepSeek-V4.1-Flash-1214` SM120 Kernels & Zero-NCCL Comm (`python/ominix_cuda/`)**: Contributes **`+14.28%` All-22 geomean throughput gain** (`2,811.5 tok/s` at `C=128`, `4,896.4 tok/s` at `C=384`, `GSM8K 99.5%`).

---

## 🚀 SM120 Hyperflare Native C++17/CUDA Multimodal Engines & FP8 KDN (`csrc/`)

| # | Directory & Target `.so` | Key Native SM120 Mechanisms | Silicon Benchmark (`1× RTX PRO 6000 SM120`) | Framework Baseline Gain |
| :---: | :--- | :--- | :--- | :---: |
| 1 | [`csrc/kdn_fp8/`](csrc/kdn_fp8/)<br>`libkdn_fp8_cuda.so` | Vectorized `BF16 <-> FP8_E4M3` block-scale pack/unpack kernels powering the Polymorphic 3-Tier (`HBM/RAM/NVMe O_DIRECT`) KDN | Pack `0.223 ms` (**`921.0 GB/s`**) · Unpack `0.187 ms` (**`1,097.9 GB/s`**) · `cos = 0.999755` | Lossless-grade FP8 (`50%` bandwidth/VRAM saved) |
| 2 | [`csrc/qwen_asr/`](csrc/qwen_asr/)<br>`libqwen_asr_cuda.so` | Varlen chunked AudioEncoder + warp-specialized FP8×BF16 GEMV + 6-bucket Decode `CUDA Graph` + AOT Static Scratch + Hotword FP8 KDN | **`66.92 ms`** (`RTF 0.01334`) · `5,268 MiB` VRAM (`0` runtime `cudaMalloc`) | **`5.54×` faster** (`B=4: 4.73×`) vs HF PyTorch BF16 |
| 3 | [`csrc/qwen_tts/`](csrc/qwen_tts/)<br>`libqwen_tts_cuda.so` | 28L Talker + 15-group CodePredictor + 12Hz streaming AudioVAE multi-bucket `CUDA Graph` + ICL Speaker Voice-Clone FP8 KDN | **`30.73 ms` TTFA** · **`338.43 ms` E2E** (`146.26 FPS`) · `5,476 MiB` VRAM | **`10.50×` TTFA · `11.16×` E2E** vs PyTorch BF16 |
| 4 | [`csrc/qwen_image21/`](csrc/qwen_image21/)<br>`libqwen_image21_cuda.so` | C++17 `.safetensors` mmap + `cuBLASLt` FP8 MMDiT + `N=1` Sub-Graph `CUDA Graph` + synchronous `yield_ack_cv` preemption + Pinned-RAM Swapper + Multi-Ref BlockCausal FP8 KDN | 512² **`464.65 ms`** · 1024² **`2,238.37 ms`** · Weights `14.0 GiB` · Yield **`1.21 ms`** | **`1.41×` (512²) / `1.15×` (1024²)** · **`-55.7%` weight VRAM** |
| 5 | [`csrc/minimax_h3/`](csrc/minimax_h3/)<br>`libminimax_h3_cuda.so` | AOT π-H3 LoRA fold + SM120 FP8 Joint A/V DiT (25 Sub-Graphs) + `SolH3DWDHead` + 32kHz BigVGAN `AudioVAE` + `MultimodalCondBundle` KDN (`0` VLM residency on generation replicas) | **`8,324.1 ms` E2E** (AudioVAE `30.59 ms`) · `33.59 GiB` VRAM (`32.07 GiB` KDN-driven) | **`11.48×` faster E2E** · **`-48.4%` peak VRAM** |

---

## 📦 `DeepSeek-V4.1-Flash-1214` SM120 Operator Catalog (`python/ominix_cuda/`)

| # | Module | Scope & Mechanism | Verification / Parity | Measured SM120 Impact | Status |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 1 | `mxfp8_epilogue.py` | Triton FlashInfer UE8M0 scale & 128×4 swizzle epilogue | Bitwise-exact + 0-GPU CI | Eliminates standalone quant launch | **Promoted** |
| 2 | `sm120_wo_a_mxfp8.py` | Phase 4 Swap-AB `tl.dot_scaled` MXFP8 `wo_a` (`WOA_GROUP_M`) + wire-speed `_quant_o_token_major` | `cos=0.99930`, 50× CG | **1.54×–1.56×** (`T≤64`), `-1.28 GiB/GPU` *(DP>1 gate)* | **Promoted (Phase 4)** |
| 3 | `sm120_mxfp8_splitk.py` | Phase 4 3D split-K MXFP8 GEMM for skinny-N (`wqkv_a`, `M≤80, N≤2048`) | 0-GPU AST + GPU-0 parity | Eliminates skinny-N SM tail underutilization | **Promoted (Phase 4)** |
| 4 | `sm120_p2_comm.py` | Phase 4 Dual-CE DMA overlap, 4-way striped prefill, 64-bit packed SHM AG, `blocks=32` SM pipe RS | `0.0` bit-exact, 50× CG, `0` cross-UPI P2P | **+14.28% All-22 E2E** vs Phase 3 (`2,811 tok/s` C=128) | **Promoted (Phase 4)** |
| 5 | `sm120_fp8_block_gemv.py` (+ `sm120_fp8_block_gemv_csrc/`) | Phase 5 hardened W8A16/W8A8 block-FP8 GEMV (`kMaxSlots=8` per-stream SplitState pool, `retired_ws` CG UAF guard, fused clamped SwiGLU, `sm_120a` JIT) | `cos=0.999998`, 20× 2-stream CG | `1.07×–1.50×` cold-L2 (`M≤32`); TP8/DP2 default | **Promoted (Phase 5)** |
| 6 | `gate.py` | Triton packed-weight residual gate (`residual_gate`) | `warps=4` ref parity | Opt-in reference (SGLang `fused_engram_gate` faster) | **Opt-In (OFF)** |
| 7 | `benchmarks/eight_gpu.py` | 8-GPU L6 NCCL AllReduce, HBM D2D, 4096³ BF16 GEMM | `exact=True` (8/8 GPUs) | `NCCL_P2P_READ_ENABLE=1`: **-4.6% to -15.1%** AR latency | **Verified (8-GPU)** |
| 8 | `tests/test_cpu_validation.py` | 0-GPU CI: UE8M0 rounding, 128×4 swizzle bijection, Dual-NUMA safety, AST zero-`sglang` check | **4/4 Passing** (`0.03 s`) | GPU-free CI verification | **Verified** |

---

## 📊 8-GPU SM120 L6 Screening Summary

Screened on **8× NVIDIA RTX PRO 6000 Blackwell Max-Q** (`NCCL_P2P_LEVEL=PHB`, `NCCL_IB_DISABLE=1`, `unset NCCL_IB_HCA`):

- **Per-GPU Uniformity**: HBM D2D copy **`1,464.5–1,468.8 GB/s`** (`<0.3%` spread); `4096³` BF16 GEMM **`303.3–312.6 TFLOP/s`**.

| Tensor Rows (`T × 5120`, BF16) | Baseline (`P2P_READ` unset) | **`NCCL_P2P_READ_ENABLE=1`** | **Latency Delta** |
| :---: | :---: | :---: | :---: |
| **`T = 1`** | `40.56 µs` | **`39.78 µs`** | **`-1.9%`** |
| **`T = 6`** *(decode)* | `46.31 µs` | **`44.19 µs`** | **`-4.6%`** |
| **`T = 512`** | `358.58 µs` | **`328.80 µs`** | **`-8.3%`** |
| **`T = 768`** | `510.42 µs` | **`466.02 µs`** | **`-8.7%`** |
| **`T = 8192`** *(prefill)* | `6,054.68 µs` | **`5,138.00 µs`** | **`-15.1%`** |

Full screening report: [reports/BENCHMARK_REPORT.md](reports/BENCHMARK_REPORT.md) · Raw JSONs: [reports/eight_gpu_20261221/](reports/eight_gpu_20261221/)

---

## 🚀 Quick Start

> **Dual-Socket PCIe Safety**: Never run `eight_gpu.py` or multi-GPU jobs with `NCCL_P2P_LEVEL=SYS` on dual-socket SM120 hosts (risks host PCIe hard-reboot; `NODE` is not a valid NCCL level). Always enforce official `NCCL_P2P_LEVEL=PHB`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA`.

```bash
# 1. Run 0-GPU CI validation anywhere (no CUDA required)
python3 -B tests/test_cpu_validation.py

# 2. Build SM120 Native C++17 / CUDA Multimodal & FP8 KDN Shared Libraries (-arch=sm_120a)
mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler -fPIC \
  csrc/kdn_fp8/kdn_fp8_kernels.cu -o build/libkdn_fp8_cuda.so
bash csrc/qwen_tts/build_sm120.sh
nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler "-fPIC -fopenmp" \
  csrc/qwen_asr/qwen_asr_engine.cu csrc/qwen_asr/qwen_asr_kernels.cu \
  -lcublas -lcublasLt -o build/libqwen_asr_cuda.so
nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler "-fPIC -fopenmp" \
  csrc/qwen_image21/qwen_image21_engine.cu csrc/qwen_image21/qwen_image21_kernels.cu \
  csrc/qwen_image21/bpe_tokenizer.cpp -lcublas -lcublasLt -o build/libqwen_image21_cuda.so
nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler "-fPIC -fopenmp" \
  csrc/minimax_h3/h3_engine.cu csrc/minimax_h3/h3_sm120_kernels.cu \
  csrc/minimax_h3/h3_decoders.cu -lcublas -lcublasLt -o build/libminimax_h3_cuda.so

# 3. Editable Python operator install & 8-GPU L6 screening
pip install -e . --no-build-isolation --no-deps
python3 -B tests/test_gate.py
NCCL_P2P_LEVEL=PHB NCCL_IB_DISABLE=1 NCCL_P2P_READ_ENABLE=1 \
  torchrun --nproc_per_node=8 benchmarks/eight_gpu.py
```

---

## 📁 Repository Structure

```text
OminiX-Cuda-ops/
├── csrc/                             # SM120 C++17 / CUDA Hyperflare Native Multimodal Engines & FP8 KDN
│   ├── kdn_fp8/                      #   ├── Vectorized BF16 <-> FP8_E4M3 KDN pack/unpack (921 / 1,098 GB/s)
│   ├── qwen_asr/                     #   ├── Qwen3-ASR-1.7B native engine & 6-bucket CUDA Graph (5.54x)
│   ├── qwen_tts/                     #   ├── Qwen3-TTS-12Hz-1.7B Talker/CP/AudioVAE native engine (10.5x TTFA)
│   ├── qwen_image21/                 #   ├── Qwen-Image-2.1 FP8 MMDiT, <2ms yield_ack_cv & Pinned-RAM Swapper
│   └── minimax_h3/                   #   └── MiniMax-H3 33B FP8 Joint A/V DiT, DWD & BigVGAN AudioVAE (11.48x)
├── python/ominix_cuda/               # Standalone DeepSeek-V4.1-Flash-1214 SM120 Kernels (0 sglang imports)
│   ├── mxfp8_epilogue.py             #   ├── Triton FlashInfer UE8M0 & 128x4 swizzle epilogue
│   ├── sm120_wo_a_mxfp8.py           #   ├── Phase 4 swap-AB MXFP8 wo_a & wire-speed _quant_o
│   ├── sm120_mxfp8_splitk.py         #   ├── Phase 4 3D split-K MXFP8 GEMM (skinny-N)
│   ├── sm120_p2_comm.py              #   ├── Phase 4 Dual-CE hierarchical PCIe-IPC / SHM workspaces
│   ├── sm120_fp8_block_gemv.py       #   ├── Phase 5 hardened block-FP8 GEMV wrapper
│   └── sm120_fp8_block_gemv_csrc/    #   └── SM120 PTX CUDA kernel & PyTorch C++ binding
├── benchmarks/                       # 8-GPU L6 hardware screening & operator microbenchmarks
├── reference/                        # Pure-PyTorch numerical references
├── reports/                          # Screening report & raw 8-GPU JSON archives
├── docs/ARCHITECTURE.md              # Operator design & topology architecture
└── tests/                            # 0-GPU CI & GPU parity suites
```

---

## 📄 License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
