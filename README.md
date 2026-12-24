# OminiX-Cuda-ops (`ominix-cuda-ops`)

Standalone, framework-agnostic **NVIDIA Blackwell (`SM120`) CUDA / Triton operator library and 8-GPU hardware screening suite** targeting **`DeepSeek-V4.1-Flash-1214`** (`8× RTX PRO 6000 Blackwell Max-Q`).

- **Architecture guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Benchmark & verification report:** [reports/BENCHMARK_REPORT.md](reports/BENCHMARK_REPORT.md)
- **8-GPU L6 raw screening data:** [reports/eight_gpu_20261221/](reports/eight_gpu_20261221/)
- **Companion model & OASP engine repo:** [OminiX-ds4f-Cuda](https://github.com/OminiX-ai/OminiX-ds4f-Cuda)

---

## Operator & Screening Status

> All extracted modules under `python/ominix_cuda/` carry **zero `sglang` imports** (enforced by AST tests in `tests/test_cpu_validation.py`).

| # | Module | Scope | Parity / Correctness | SM120 Measured Gain | Status |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | `mxfp8_epilogue.py` | Triton FlashInfer UE8M0 scale & 128×4 swizzle | Bitwise-exact + 0-GPU CI | Eliminates standalone quant launch | **Promoted** |
| 2 | `sm120_wo_a_mxfp8.py` | Phase 4 Swap-AB `tl.dot_scaled` MXFP8 `wo_a` (`WOA_GROUP_M`) + wire-speed `_quant_o_token_major` | `cos=0.99930`, 50× CG | **1.54×–1.56×** (T≤64), -1.28 GiB/GPU *(DP>1 gate)* | **Promoted (Phase 4)** |
| 3 | `sm120_mxfp8_splitk.py` | Phase 4 3D split-K MXFP8 GEMM for skinny-N (`wqkv_a`, `M≤80, N≤2048`) | 0-GPU AST + GPU-0 parity | Eliminates skinny-N tail underutilization | **Promoted (Phase 4)** |
| 4 | `sm120_p2_comm.py` | Phase 4 Dual-CE DMA overlap, 4-way striped solo/skew prefill, 64-bit packed SHM pair AG, `blocks=32` SM pipe decode RS | 0.0 bit-exact, 50× CG, 0 cross-UPI P2P | **+13.76% All-22 E2E** vs Phase 3 (`2,811 tok/s` C=128, `4,896 tok/s` C=384) | **Promoted (Phase 4)** |
| 5 | `sm120_fp8_block_gemv.py` (+ `sm120_fp8_block_gemv_csrc/`) | Phase 5 hardened SM120 W8A16/W8A8 block-FP8 GEMV (`kMaxSlots=8` per-stream SplitState pool, `retired_ws` CG UAF guard, fused clamped SwiGLU) | `cos=0.999998`, 20× 2-stream CG | `1.07×–1.50×` cold-L2 (`M≤32`); TP8 promoted / DP8 opt-in | **Promoted (Phase 5)** |
| 6 | `benchmarks/eight_gpu.py` | 8-GPU L6 NCCL AllReduce, HBM D2D, 4096³ BF16 GEMM | `exact=True` (8/8 GPUs) | `NCCL_P2P_READ_ENABLE=1`: **-4.6% to -15.1%** AR latency | **Verified (8-GPU)** |
| 7 | `gate.py` | Triton packed-weight residual gate (`residual_gate`) | `warps=4` matches ref | Does not beat SGLang `fused_engram_gate` | **Opt-In (OFF)** |
| 8 | `test_cpu_validation.py` | 0-GPU CI: UE8M0 rounding, swizzle bijection, topology, AST (6 standalone modules) | 4/4 passing (0.03 s) | GPU-free CI verification | **Verified** |

---

## 8-GPU SM120 L6 Screening Summary (`8× RTX PRO 6000 Blackwell Max-Q`)

All 8 GPUs screened cleanly under `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, `unset NCCL_IB_HCA`:

- **Per-GPU Uniformity:** HBM D2D copy **1,464.5–1,468.8 GB/s** (<0.3% spread); 4096³ BF16 GEMM **303.3–312.6 TFLOP/s**.

| Rows (`T × 5120`, BF16) | Baseline (`P2P_READ` unset) | **`NCCL_P2P_READ_ENABLE=1`** | **Latency Delta** |
| :---: | :---: | :---: | :---: |
| **T=1** | 40.56 µs | **39.78 µs** | **-1.9%** |
| **T=6** (decode) | 46.31 µs | **44.19 µs** | **-4.6%** |
| **T=512** | 358.58 µs | **328.80 µs** | **-8.3%** |
| **T=768** | 510.42 µs | **466.02 µs** | **-8.7%** |
| **T=8192** (prefill) | 6,054.68 µs | **5,138.00 µs** | **-15.1%** |

---

## Safety & Quick Start

> **Dual-Socket PCIe Safety:** Never run `eight_gpu.py` with `NCCL_P2P_LEVEL=SYS` on dual-socket SM120 hosts (risks host hard-reboot). Always enforce `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA`.

```bash
# 0-GPU CI verification (runs anywhere)
python3 -B tests/test_cpu_validation.py

# GPU operator parity & 8-GPU L6 screening (on SM120 host)
pip install -e . --no-build-isolation --no-deps
python3 -B tests/test_gate.py
NCCL_P2P_LEVEL=NODE NCCL_IB_DISABLE=1 NCCL_P2P_READ_ENABLE=1 \
  torchrun --nproc_per_node=8 benchmarks/eight_gpu.py
```

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
