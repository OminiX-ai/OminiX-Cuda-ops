<div align="center">

# OminiX-Cuda-ops

**Standalone, Framework-Agnostic NVIDIA Blackwell (`SM120`) CUDA & Triton Operator Library for `DeepSeek-V4.1-Flash-1214`**

[![Architecture](https://img.shields.io/badge/Arch-NVIDIA%20Blackwell%20(SM120)-76b900?style=flat-square&logo=nvidia)](docs/ARCHITECTURE.md)
[![Zero Deps](https://img.shields.io/badge/sglang%20Imports-0%20(AST%20Enforced)-10b981?style=flat-square)](tests/test_cpu_validation.py)
[![0-GPU CI](https://img.shields.io/badge/0--GPU%20CI-4%2F4%20Passing-38bdf8?style=flat-square)](tests/test_cpu_validation.py)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square)](LICENSE-MIT)

[Highlights](#-highlights) • [Operator Catalog](#-operator-catalog) • [8-GPU Screening](#-8-gpu-sm120-l6-screening-summary) • [Quick Start](#-quick-start) • [Repository Structure](#-repository-structure)

</div>

---

**`ominix-cuda-ops`** extracts and packages the production-verified **SM120 CUDA / Triton kernels, Dual-CE hierarchical NUMA communication workspaces, and 8-GPU hardware screening benchmarks** developed for **`DeepSeek-V4.1-Flash-1214`** (`8× NVIDIA RTX PRO 6000 Blackwell Max-Q`).

All modules under `python/ominix_cuda/` carry **strictly zero `sglang` imports** (continuously enforced via AST checks in [tests/test_cpu_validation.py](tests/test_cpu_validation.py)), enabling direct reuse across PyTorch, Triton, or custom C++/CUDA inference runtimes.

> Companion end-to-end engine & native Rust OASP gateway: [OminiX-ds4f-Cuda](https://github.com/OminiX-ai/OminiX-ds4f-Cuda)

---

## ✨ Highlights

- **Zero Framework Lock-In**: Every operator module is standalone Python/Triton/CUDA with AST-verified zero `sglang` dependencies.
- **Phase 4+5 SM120 Kernel Suite**: Includes 3D split-K skinny-N MXFP8 GEMM (`sm120_mxfp8_splitk.py`), `WOA_GROUP_M` swap-AB MXFP8 projection (`sm120_wo_a_mxfp8.py`), FlashInfer 128×4 swizzled UE8M0 quantization epilogue (`mxfp8_epilogue.py`), and Phase 5 hardened W8A16/W8A8 block-FP8 GEMV (`sm120_fp8_block_gemv`) with per-stream `kMaxSlots=8` SplitState pool, CUDA-Graph `retired_ws` UAF guard, and fused clamped SwiGLU.
- **Zero-NCCL Dual-NUMA PCIe Comm (`sm120_p2_comm.py`)**: `PinnedShmPairWorkspace`, `IntraNumaSparseIpcWorkspace`, and `IntraNumaSparseIpcAgWorkspace` implementing Dual-CE DMA overlap, 4-way striped prefill, and 64-bit packed SHM AllGather with `0` cross-UPI P2P traffic.
- **End-to-End Silicon Verified**: Contributes **`+14.28%` All-22 geomean throughput gain** (`2,811.5 tok/s` at `C=128`, `4,896.4 tok/s` at `C=384`, `GSM8K 99.5%`) when integrated into [OminiX-ds4f-Cuda](https://github.com/OminiX-ai/OminiX-ds4f-Cuda).

---

## 📦 Operator Catalog

| # | Module | Scope & Mechanism | Verification / Parity | Measured SM120 Impact | Status |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 1 | `mxfp8_epilogue.py` | Triton FlashInfer UE8M0 scale & 128×4 swizzle epilogue | Bitwise-exact + 0-GPU CI | Eliminates standalone quant launch | **Promoted** |
| 2 | `sm120_wo_a_mxfp8.py` | Phase 4 Swap-AB `tl.dot_scaled` MXFP8 `wo_a` (`WOA_GROUP_M`) + wire-speed `_quant_o_token_major` | `cos=0.99930`, 50× CG | **1.54×–1.56×** (`T≤64`), `-1.28 GiB/GPU` *(DP>1 gate)* | **Promoted (Phase 4)** |
| 3 | `sm120_mxfp8_splitk.py` | Phase 4 3D split-K MXFP8 GEMM for skinny-N (`wqkv_a`, `M≤80, N≤2048`) | 0-GPU AST + GPU-0 parity | Eliminates skinny-N SM tail underutilization | **Promoted (Phase 4)** |
| 4 | `sm120_p2_comm.py` | Phase 4 Dual-CE DMA overlap, 4-way striped prefill, 64-bit packed SHM AG, `blocks=32` SM pipe RS | `0.0` bit-exact, 50× CG, `0` cross-UPI P2P | **+14.28% All-22 E2E** vs Phase 3 (`2,811 tok/s` C=128) | **Promoted (Phase 4)** |
| 5 | `sm120_fp8_block_gemv.py` (+ `sm120_fp8_block_gemv_csrc/`) | Phase 5 hardened W8A16/W8A8 block-FP8 GEMV (`kMaxSlots=8` per-stream SplitState pool, `retired_ws` CG UAF guard, fused clamped SwiGLU, `sm_120a` JIT) | `cos=0.999998`, 20× 2-stream CG | `1.07×–1.50×` cold-L2 (`M≤32`); TP8 default / DP8 opt-in | **Promoted (Phase 5)** |
| 6 | `gate.py` | Triton packed-weight residual gate (`residual_gate`) | `warps=4` ref parity | Opt-in reference (SGLang `fused_engram_gate` faster) | **Opt-In (OFF)** |
| 7 | `benchmarks/eight_gpu.py` | 8-GPU L6 NCCL AllReduce, HBM D2D, 4096³ BF16 GEMM | `exact=True` (8/8 GPUs) | `NCCL_P2P_READ_ENABLE=1`: **-4.6% to -15.1%** AR latency | **Verified (8-GPU)** |
| 8 | `tests/test_cpu_validation.py` | 0-GPU CI: UE8M0 rounding, 128×4 swizzle bijection, Dual-NUMA safety, AST zero-`sglang` check | **4/4 Passing** (`0.03 s`) | GPU-free CI verification | **Verified** |

---

## 📊 8-GPU SM120 L6 Screening Summary

Screened on **8× NVIDIA RTX PRO 6000 Blackwell Max-Q** (`NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, `unset NCCL_IB_HCA`):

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

> **Dual-Socket PCIe Safety**: Never run `eight_gpu.py` with `NCCL_P2P_LEVEL=SYS` on dual-socket SM120 hosts (risks host PCIe hard-reboot). Always enforce `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA`.

```bash
# 1. Run 0-GPU CI validation anywhere (no CUDA required)
python3 -B tests/test_cpu_validation.py

# 2. Editable install on SM120 Linux host
pip install -e . --no-build-isolation --no-deps

# 3. GPU operator parity & 8-GPU L6 screening
python3 -B tests/test_gate.py
NCCL_P2P_LEVEL=NODE NCCL_IB_DISABLE=1 NCCL_P2P_READ_ENABLE=1 \
  torchrun --nproc_per_node=8 benchmarks/eight_gpu.py
```

---

## 📁 Repository Structure

```text
OminiX-Cuda-ops/
├── python/ominix_cuda/
│   ├── __init__.py                   # CPU references (UE8M0, 128x4 swizzle, Dual-NUMA topology)
│   ├── mxfp8_epilogue.py             # Triton FlashInfer UE8M0 & 128x4 swizzle epilogue
│   ├── sm120_wo_a_mxfp8.py           # Phase 4 swap-AB MXFP8 wo_a & wire-speed _quant_o
│   ├── sm120_mxfp8_splitk.py         # Phase 4 3D split-K MXFP8 GEMM (skinny-N)
│   ├── sm120_p2_comm.py              # Phase 4 Dual-CE hierarchical PCIe-IPC / SHM workspaces
│   ├── sm120_fp8_block_gemv.py       # Phase 5 hardened block-FP8 GEMV wrapper
│   ├── sm120_fp8_block_gemv_csrc/    # SM120 PTX CUDA kernel & PyTorch C++ binding
│   └── gate.py                       # Packed-weight residual gate reference
├── benchmarks/                       # 8-GPU L6 hardware screening & operator microbenchmarks
├── reference/                        # Pure-PyTorch numerical references
├── reports/                          # Screening report & raw 8-GPU JSON archives
├── docs/ARCHITECTURE.md              # Operator design & topology architecture
└── tests/                            # 0-GPU CI & GPU parity suites
```

---

## 📄 License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
