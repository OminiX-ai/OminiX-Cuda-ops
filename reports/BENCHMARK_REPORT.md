# OminiX-Cuda Benchmark & Verification Report

> **Last updated**: 2026-12-21 (CST) · **Target Model**: `DeepSeek-V4.1-Flash-1214` (`hidden_size=5120`, `hc_mult=4`) · **Target Hardware**: 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`).

---

## 1. Operator & Screening Verification Summary

| Component | File | Test Coverage | Hardware Result (`SM120`) | Promotion Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Packed Residual Gate** | `python/ominix_cuda/gate.py` | Shapes (`1, 16, 128, 2048 × 4 × 5120`), PyTorch ref (`reference/gate.py`), empty input, async stream, 64× CUDA Graph replay × 11 rounds (`benchmarks/gate.py`) | `warps=4`: no speedup over SGLang `fused_engram_gate`; `warps=2 / 8`: partial elementwise mismatch vs reference | **Not Promoted** (retained behind explicit `--packed-gate` opt-in; default OFF) |
| **8-GPU L6 Screening Suite** | `benchmarks/eight_gpu.py` | 8-rank NCCL AllReduce (`rows=1..8192 × 5120`), 256 MiB D2D copy bandwidth (`GB/s`), `4096³` BF16 GEMM (`TFLOP/s`), CUDA Graph profiler check | **Pending clean 8-GPU window** (requires `WORLD_SIZE == device_count == 8` & `SM120`; G1 currently exposes 7 GPUs `0..6`) | **Blocked on GPU 7 recovery** |

---

## 2. Companion Engine-Side Tier 0 SM120 Results (Extraction Candidates)

During the 7-GPU window (`2026-12-21`), card-count-agnostic SM120 operators were verified on G1 (`GPU 0..3` / `GPU 0↔4`) inside `OminiX-ds4f-Cuda` (`reports/phase1/tier0_sm120_20261221.md`) and are slated for extraction into `OminiX-Cuda` after 8-GPU Tier 2 acceptance:

| Candidate | Scope | G1 Tier 0 Parity | G1 Tier 0 Speedup | Extraction Blocker |
| :--- | :--- | :--- | :---: | :--- |
| `sm120_wo_a_mxfp8` | 1-GPU Triton Swap-AB MXFP8 + fused `wo_b` swizzle | `cos=0.99930`, 50× CG exact | `1.54×–1.56×` (`T<=64`), `1.14×–1.20×` (`T<=512`) | Audit `T>=768` prefill latency before extraction |
| `sm120_mhc_bf16x3` | 1-GPU BF16×3 packed mHC | `max_abs_err=0.0`, 50× CG exact | `1.04×–1.06×` (`M<=512`), `1.69×` (`M=2048`) | 8-GPU Tier 2 verification |
| `sm120_routed_mxfp8_gather` | 1-GPU fused pack/unpack+swizzle + `pad_id=384` | 100% bit-exact, 50× mutated CG | `2.09×–2.15×`, `-48.06%` wire | 8-GPU DP8 end-to-end verification |
| `PinnedShmPairWorkspace` | 2-GPU cross-NUMA (`GPU 0↔4`) SHM AG/RS | `0.0` bit-exact, 50× CG exact | AG `1.13×–1.84×`, RS `1.12×–1.76×` | 8-GPU hierarchical wiring |
| `IntraNumaSparseIpcWorkspace` | 4-GPU intra-NUMA (`GPU 0..3`) direct IPC | `0.0` bit-exact, 50× CG exact | `1.92×–2.72×` vs NCCL | 8-GPU hierarchical wiring |

---

## 3. Known Issues & Remaining Verifications

1. **`residual_gate` (`gate.py`) Not Competitive**: `warps=4` does not outperform upstream `fused_engram_gate`, and `warps=2/8` show floating-point rounding divergence on some inputs. Kept strictly as an opt-in diagnostic baseline (`--packed-gate`).
2. **`eight_gpu.py` Hard-Coded 8-GPU Guard + Missing `NCCL_P2P_LEVEL=NODE` Check**: `eight_gpu.py:51` enforces `WORLD_SIZE == torch.cuda.device_count() == 8` (cannot run while GPU 7 is absent on G1). When GPU 7 returns, run both `NCCL_P2P_READ_ENABLE` unset and `=1` under **`NCCL_P2P_LEVEL=NODE`**, `NCCL_IB_DISABLE=1`, `unset NCCL_IB_HCA` (never `SYS`).
3. **Standalone Packaging & CPU CI Tests**: Currently `tests/test_gate.py` requires a CUDA GPU; adding CPU contract/validation tests and extracting the verified Tier 0 SM120 kernels will bring this repo to full standalone parity.
