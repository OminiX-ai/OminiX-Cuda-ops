# OminiX-Cuda-ops Benchmark & Verification Report

> **Last updated**: 2026-12-21 (CST) · **Target Model**: `DeepSeek-V4.1-Flash-1214` (`hidden_size=5120`, `hc_mult=4`) · **Target Hardware**: `8× NVIDIA RTX PRO 6000 Blackwell Max-Q` (`SM120`, 96 GiB GDDR7 ECC, Dual-NUMA 4+4 PCIe Gen5).

---

## 1. 8-GPU L6 Hardware Screening Results (`2026-12-21`)

Raw JSON artifacts: [eight_gpu_20261221/node_baseline_summary.json](eight_gpu_20261221/node_baseline_summary.json) · [eight_gpu_20261221/node_p2p_read_summary.json](eight_gpu_20261221/node_p2p_read_summary.json).

### 1.1 Per-GPU Uniformity (All 8 Ranks Healthy)

| Metric | Min (GPU) | Max (GPU) | Spread |
| :--- | ---: | ---: | ---: |
| **256 MiB HBM D2D Copy** | `1,464.48 GB/s` (GPU 3) | `1,468.84 GB/s` (GPU 7) | `0.30%` |
| **`4096³` BF16 GEMM** | `303.28 TFLOP/s` (GPU 6) | `312.63 TFLOP/s` (GPU 0) | `3.0%` |
| **CUDA Graph Kernel Count** | `1` (all 8 ranks) | `1` (all 8 ranks) | Exact |

### 1.2 8-Rank NCCL AllReduce (`T × 5120`, BF16, `NCCL_P2P_LEVEL=NODE`)

| Rows (`T`) | Baseline (`P2P_READ` unset) | `NCCL_P2P_READ_ENABLE=1` | Delta |
| ---: | ---: | ---: | ---: |
| `1` | `40.56 µs` | `39.78 µs` | **`-1.9%`** |
| `6` | `46.31 µs` | `44.19 µs` | **`-4.6%`** |
| `16` | `50.18 µs` | `49.35 µs` | **`-1.7%`** |
| `96` | `168.59 µs` | `170.03 µs` | `+0.9%` |
| `128` | `217.21 µs` | `219.37 µs` | `+1.0%` |
| `512` | `358.58 µs` | `328.80 µs` | **`-8.3%`** |
| `768` | `510.42 µs` | `466.02 µs` | **`-8.7%`** |
| `8192` | `6,054.68 µs` | `5,138.00 µs` | **`-15.1%`** |

**Conclusion**: Promoted `NCCL_P2P_READ_ENABLE=1` directly into `--sm120-opt-profile` in `OminiX-ds4f-Cuda`.

---

## 2. Extracted SM120 Standalone Operator Summary

All extracted operators live under `python/ominix_cuda/` with **zero `sglang` imports** (enforced by `tests/test_cpu_validation.py`):

| Operator | File | Parity / Correctness | Measured SM120 Gain | Production Verdict |
| :--- | :--- | :--- | :---: | :--- |
| **MXFP8 Swizzle & UE8M0 Epilogue** | `python/ominix_cuda/mxfp8_epilogue.py` | Bitwise-exact vs FlashInfer; `4/4` CPU tests pass | Eliminates standalone `mxfp8_quantize` launch | **Promoted** |
| **SM120 Swap-AB MXFP8 `wo_a` GEMM** | `python/ominix_cuda/sm120_wo_a_mxfp8.py` | `cos=0.99930`, 50× CG exact | Microbench `1.54×–1.56×` (`T≤64`), `1.14×–1.20×` (`T≤512`), frees `1.28 GiB/GPU`; 8-GPU `TP8 (G=4)` decode regressed `+0.62 ms/step` | **Promoted for `DP > 1` only** (disabled on `TP8`) |
| **Dual-NUMA Cross-Socket SHM Pair (`PinnedShmPairWorkspace`)** | `python/ominix_cuda/sm120_p2_comm.py` | `0.0` bit-exact, 50× CG exact, zero cross-UPI P2P | AG `1.13×–1.84×`, RS `1.12×–1.76×` (`GPU 0↔4`) | **Extracted** (engine TP8 uses FlashInfer 4+4 PCIe-IPC AR `+15.6%..+42.3%`) |
| **Intra-NUMA Sparse IPC RS (`IntraNumaSparseIpcWorkspace`)** | `python/ominix_cuda/sm120_p2_comm.py` | `0.0` bit-exact, 50× CG exact, skips zero/pad rows | `1.92×–2.72×` vs 4-GPU NCCL (`GPU 0..3`) | **Extracted** (available for DP8/EP8 MoE transport) |
| **Packed Residual Gate** | `python/ominix_cuda/gate.py` | `warps=4` matches ref; `warps=2/8` rounding diff | No speedup vs SGLang `fused_engram_gate` | **Retained Opt-In** (`--packed-gate`, default OFF) |

---

## 3. 0-GPU CI Validation (`tests/test_cpu_validation.py`)

Verified on C0 (`0` GPUs):
- `test_ue8m0_scale_cpu_exact_powers_and_rounding`: PASS
- `test_mxfp8_swizzle_offset_bijection`: PASS (`128×4` and `256×8` exact bijections)
- `test_dual_numa_topology_safety`: PASS (`NODE` + `P2P_READ=1` + `IPC=1`, forbids `SYS`)
- `test_extracted_operator_modules_syntax_and_zero_sglang_deps`: PASS (all 4 GPU modules parsed cleanly with 0 `sglang` dependencies)
