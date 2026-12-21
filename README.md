# OminiX-Cuda-ops (`ominix-cuda-ops`)

Standalone, framework-agnostic **NVIDIA Blackwell (`SM120`) CUDA / Triton operator library and multi-GPU hardware screening suite** targeting **`DeepSeek-V4.1-Flash-1214`** (`8× RTX PRO 6000 Blackwell Max-Q`).

- **Architecture guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Benchmark & verification report:** [reports/BENCHMARK_REPORT.md](reports/BENCHMARK_REPORT.md)
- **Companion model & OASP engine repo:** [OminiX-ds4f-Cuda](https://github.com/OminiX-ai/OminiX-ds4f-Cuda) · [SPEC.md](https://github.com/OminiX-ai/OminiX-ds4f-Cuda/blob/main/SPEC.md)

---

## Adaptation & Operator Status (as of 2026-12-21)

> **Scope note:** This repository holds decoupled GPU operators, PyTorch references, unit/CUDA-Graph parity tests, and 8-GPU hardware screening scripts (`ominix-cuda-ops`). Engine-level SGLang integration, Engram VMM, and the Rust OASP gateway live in `OminiX-ds4f-Cuda`.

| # | Module | Scope | Parity / Correctness | Hardware Verdict (`SM120`) | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | `python/ominix_cuda/gate.py` | Triton packed-weight residual gate (`pack_weights`, `residual_gate`) | `warps=4` matches ref; `warps=2/8` partial mismatch | `warps=4` does not beat SGLang `fused_engram_gate` | **Retained Opt-In** (`--packed-gate`, default OFF) |
| 2 | `benchmarks/eight_gpu.py` | 8-GPU L6 NCCL AllReduce (`1..8192 × 5120`), D2D copy, `4096³` BF16 GEMM & CG profiler | Enforces `exact == True` across all 8 ranks | Blocked while G1 exposes 7 GPUs (`0..6`) | **Pending 8-GPU window** |
| 3 | *Planned extraction* | `sm120_wo_a_mxfp8`, `sm120_mhc_bf16x3`, `sm120_routed_mxfp8_gather`, `PinnedShmPairWorkspace`, `IntraNumaSparseIpcWorkspace` | Tier 0 verified in `OminiX-ds4f-Cuda` (`cos=0.99930` / `0.0` bit-exact, 50× CG) | `1.04×–2.72×` Tier 0 gains on G1 (1/2/4 GPUs) | **Extraction queued after 8-GPU Tier 2** |

---

## Known Issues & Limitations

1. **`residual_gate` Not Promoted**: Across `tokens ∈ {1, 16, 128, 2048}` (`H=4, D=5120`, 64× CUDA Graph replay × 11 rounds), `warps=4` did not outperform upstream `fused_engram_gate`, and `warps=2 / 8` exhibited elementwise rounding differences on some inputs. It remains disabled by default.
2. **8-GPU Screening Blocked by Hardware Availability**: `benchmarks/eight_gpu.py` requires 8 exclusive SM120 GPUs (`WORLD_SIZE == device_count == 8`). During the current 7-GPU window on G1, 1/2/4-GPU microbenchmarks run via `OminiX-ds4f-Cuda/scripts/sglang_opt/microbench/`.
3. **Dual-Socket PCIe Safety**: Running `eight_gpu.py` with `NCCL_P2P_LEVEL=SYS` on dual-socket SM120 nodes risks a physical host hard-reboot; always enforce `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA`.
4. **No CPU-Only Unit Tests Yet**: `tests/test_gate.py` requires a CUDA device; CI validation without GPU hardware is not yet wired.

---

## Remaining Verification Checklist

- [ ] Run `benchmarks/eight_gpu.py` on 8 exclusive SM120 GPUs (both `NCCL_P2P_READ_ENABLE` unset and `=1`, strictly with `NCCL_P2P_LEVEL=NODE`) once GPU 7 returns, and archive `summary.json` into `reports/`.
- [ ] Extract Tier 2-approved SM120 operators (`sm120_wo_a_mxfp8`, `sm120_mhc_bf16x3`, `PinnedShmPairWorkspace`, `IntraNumaSparseIpcWorkspace`) from `OminiX-ds4f-Cuda` into `python/ominix_cuda/` with standalone PyTorch references and 50× CUDA Graph replay tests.
- [ ] Add CPU input-validation tests so `pytest` / `unittest` can run in 0-GPU CI environments.

---

## Quick Start & Reproducible Verification

### Prerequisites
- Linux with NVIDIA SM120 GPU(s), Python `>= 3.11` (tested on 3.12), CUDA-enabled PyTorch, Triton.
- `benchmarks/gate.py` additionally requires the sibling `OminiX-ds4f-Cuda` SGLang environment to import `fused_engram_gate` for side-by-side comparison.

### Install (Editable)
```bash
pip install -e . --no-build-isolation --no-deps
```

### Run Single-Operator Parity & CUDA Graph Microbenchmark
```bash
source ../OminiX-ds4f-Cuda/ops/phase1/env.sh opt
python3 -B tests/test_gate.py
python3 -B benchmarks/gate.py
```

### Run 8-GPU L6 Hardware Screening (Exclusive 8× SM120)
```bash
export NCCL_P2P_LEVEL=NODE
export NCCL_IB_DISABLE=1
unset NCCL_IB_HCA

torchrun --nproc_per_node=8 benchmarks/eight_gpu.py ./results/eight_gpu_baseline
NCCL_P2P_READ_ENABLE=1 torchrun --nproc_per_node=8 benchmarks/eight_gpu.py ./results/eight_gpu_p2p_read
```

---

## Repository Layout

| Path | Responsibility |
| :--- | :--- |
| `python/ominix_cuda/` (`__init__.py`, `gate.py`) | Standalone Triton/CUDA kernels, input validation, stream & CUDA Graph replay APIs |
| `reference/` (`gate.py`) | Pure PyTorch reference implementations for numerical parity |
| `tests/` (`test_gate.py`) | Shape, numerical parity, empty-tensor, async-stream, and CUDA Graph replay tests |
| `benchmarks/` (`gate.py`, `eight_gpu.py`) | CUDA Event microbenchmarks and 8-GPU L6 NCCL/D2D/GEMM screening harness |
| `docs/ARCHITECTURE.md` | Architecture, SM120 dual-NUMA constraints, and operator extraction roadmap |
| `reports/BENCHMARK_REPORT.md` | Hardware benchmark verdicts, known issues, and verification backlog |

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
