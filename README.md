# OminiX-Cuda-ops (`ominix-cuda-ops`)

Standalone, framework-agnostic **NVIDIA Blackwell (`SM120`) CUDA / Triton operator library and 8-GPU hardware screening suite** targeting **`DeepSeek-V4.1-Flash-1214`** (`8× RTX PRO 6000 Blackwell Max-Q`).

- **Architecture guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Benchmark & verification report:** [reports/BENCHMARK_REPORT.md](reports/BENCHMARK_REPORT.md)
- **8-GPU L6 raw screening data:** [reports/eight_gpu_20261221/](reports/eight_gpu_20261221/)
- **Companion model & OASP engine repo:** [OminiX-ds4f-Cuda](https://github.com/OminiX-ai/OminiX-ds4f-Cuda) · [SPEC.md](https://github.com/OminiX-ai/OminiX-ds4f-Cuda/blob/main/SPEC.md)

---

## Adaptation & Operator Status (as of 2026-12-21)

> **Scope note:** This repository holds decoupled GPU operators (`0` SGLang imports, verified by AST CI tests), pure-Python numerical references, 0-GPU CI tests, and 8-GPU hardware screening scripts (`ominix-cuda-ops`). Engine-level SGLang integration, Engram VMM, and the Rust OASP gateway live in `OminiX-ds4f-Cuda`.

| # | Module | Scope | Parity / Correctness | Hardware Verdict (`8× SM120`) | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | `python/ominix_cuda/mxfp8_epilogue.py` | Triton FlashInfer-compatible UE8M0 scale & 128×4 swizzled MXFP8 epilogue | Bitwise-exact vs FlashInfer `mxfp8_quantize` + 0-GPU CPU bijection tests | Eliminates standalone `mxfp8_quantize` pass in fused kernels | **Extracted & Verified** |
| 2 | `python/ominix_cuda/sm120_wo_a_mxfp8.py` | SM120 Triton Swap-AB `tl.dot_scaled` MXFP8 `wo_a` GEMM + fused `wo_b` swizzle | `cos=0.99930`, 50× CUDA Graph exact | Microbench `1.54×–1.56×` (`T≤64`), frees `1.28 GiB/GPU`; on 8-GPU `TP8 (G=4)` decode regressed `+0.62 ms/step` → **gated to `DP > 1` only** | **Extracted (DP-only gate)** |
| 3 | `python/ominix_cuda/sm120_p2_comm.py` | Dual-NUMA SM120 collectives: `PinnedShmPairWorkspace` (2-rank cross-NUMA `/dev/shm`) & `IntraNumaSparseIpcWorkspace` (4-rank intra-NUMA sparse IPC RS) | `0.0` bit-exact, 50× CUDA Graph exact, zero cross-UPI P2P, zero `mbind` | Cross-NUMA AG `1.13×–1.84×`, RS `1.12×–1.76×`; Intra-NUMA sparse IPC `1.92×–2.72×` vs NCCL | **Extracted & Verified** |
| 4 | `benchmarks/eight_gpu.py` | 8-GPU L6 NCCL AllReduce (`1..8192 × 5120`), D2D HBM copy, `4096³` BF16 GEMM | `exact == True` across all 8 GPUs | All 8 GPUs uniform (`1,464.5–1,468.8 GB/s`, `303.3–312.6 TFLOP/s`); `NCCL_P2P_READ_ENABLE=1` cuts AllReduce **`-4.6%` to `-15.1%`** | **8-GPU Screening Complete** |
| 5 | `python/ominix_cuda/gate.py` | Triton packed-weight residual gate (`pack_weights`, `residual_gate`) | `warps=4` matches ref; `warps=2/8` partial mismatch | `warps=4` does not beat SGLang `fused_engram_gate` | **Retained Opt-In** (`--packed-gate`, OFF) |
| 6 | `tests/test_cpu_validation.py` | 0-GPU CI suite: UE8M0 rounding, 128×4 swizzle bijection, Dual-NUMA safety, zero-SGLang AST check | `4/4` passing in `0.015s` on CPU | Enables GPU-free CI verification | **Verified (0-GPU CI)** |

---

## 8-GPU SM120 L6 Screening Highlights (`8× RTX PRO 6000 Blackwell Max-Q`)

All 8 GPUs (`GPU 0..7`) screened cleanly under `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, `unset NCCL_IB_HCA`:

- **Uniform Per-GPU Compute & HBM**: D2D copy `1,464.5–1,468.8 GB/s` (`<0.3%` variance); `4096³` BF16 GEMM `303.3–312.6 TFLOP/s`.
- **NCCL AllReduce (`T × 5120`, BF16) — `NCCL_P2P_READ_ENABLE=1` vs unset**:
  - `T = 6` (decode): `46.31 → 44.19 µs` (**`-4.6%`**)
  - `T = 512`: `358.58 → 328.80 µs` (**`-8.3%`**)
  - `T = 768`: `510.42 → 466.02 µs` (**`-8.7%`**)
  - `T = 8192` (prefill): `6,054.68 → 5,138.00 µs` (**`-15.1%`**)
- **End-to-End Engine Impact** (in `OminiX-ds4f-Cuda`): Combining `NCCL_P2P_READ_ENABLE=1` with FlashInfer 4+4 Dual-NUMA PCIe-IPC AllReduce (`SGLANG_ENABLE_PCIE_IPC_ALLREDUCE=1`) delivered **`+15.6%` to `+42.3%`** throughput gains on 8-GPU `TP8/EP8`.

---

## Safety & Quick Start

> **Dual-Socket PCIe Safety:** Never run `eight_gpu.py` with `NCCL_P2P_LEVEL=SYS` on dual-socket SM120 nodes (risks a physical host hard-reboot). Always enforce `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA`.

### 0-GPU CI Verification (Runs Anywhere)
```bash
python3 -B tests/test_cpu_validation.py
```

### GPU Operator Parity & 8-GPU L6 Screening (on SM120 Host)
```bash
pip install -e . --no-build-isolation --no-deps
python3 -B tests/test_gate.py
NCCL_P2P_LEVEL=NODE NCCL_IB_DISABLE=1 NCCL_P2P_READ_ENABLE=1 torchrun --nproc_per_node=8 benchmarks/eight_gpu.py
```
