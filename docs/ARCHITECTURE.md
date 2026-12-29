# OminiX-Cuda Architecture (`ominix-cuda-ops`)

`OminiX-Cuda` (`ominix-cuda-ops`) is the decoupled, framework-agnostic CUDA/Triton operator and multi-GPU hardware screening repository supporting **`DeepSeek-V4.1-Flash-1214`** on **NVIDIA Blackwell (`SM120`, RTX PRO 6000 Blackwell Max-Q)**.

Model weight lifecycle, SGLang engine integration, parallel scheduling, Engram VMM, and the Rust OASP gateway live in the companion engine repository [OminiX-ds4f-Cuda](https://github.com/OminiX-ai/OminiX-ds4f-Cuda).

---

## 1. Repository Role & Promotion Pipeline

```mermaid
flowchart LR
    Ref["PyTorch Reference (reference/)"] --> Kernel["Standalone Triton/CUDA Kernel (python/ominix_cuda/)"]
    Kernel --> Test["Unit & 50x CG Parity Tests (tests/)"]
    Test --> Bench["Tier 0 CUDA Event Microbench (benchmarks/)"]
    Bench -->|"Pass >=15% & bit/cos exact"| Engine["Opt-In Wiring in OminiX-ds4f-Cuda"]
    Engine -->|"Pass 8-GPU Tier 2 Paired Gate"| Default["Promoted to Default Inference Path"]
```

### Separation of Responsibilities
- **`OminiX-Cuda` (this repo)**: Standalone GPU operators (`python/ominix_cuda/`), PyTorch golden references (`reference/`), unit/stream/CUDA-Graph parity tests (`tests/`), and hardware screening benchmarks (`benchmarks/eight_gpu.py`, `benchmarks/gate.py`).
- **`OminiX-ds4f-Cuda` (companion engine repo)**: Model-level wiring, `sglang-opt` patches, multi-GPU inference launcher, Rust OASP gateway, and end-to-end 4-GPU/8-GPU paired evaluations.

---

## 2. Target Hardware Constraints (`SM120` Dual-NUMA PCIe Gen5)

- **GPUs**: 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`, 96 GiB GDDR7/GPU).
- **Interconnect**: Dual-socket PCIe Gen5 without NVLink (`NUMA 0`: `GPU 0..3`, `NUMA 1`: `GPU 4..7`).
- **Mandatory Safety Constraint**: Never enable `NCCL_P2P_LEVEL=SYS` during multi-GPU screening or CUDA Graph capture (triggers physical host hard-reboot; `NODE` is not a valid NCCL value). Always run `eight_gpu.py` and NCCL tests with official `NCCL_P2P_LEVEL=PHB`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA`.

---

## 3. Planned Operator Extraction Roadmap

Several high-gain SM120 operators were first developed and Tier 0 hardware-verified inside `OminiX-ds4f-Cuda/sglang-opt` during the 7-GPU development window (`2026-12-21`). Once they clear 8-GPU Tier 2 paired gates, framework-agnostic versions will be extracted into `python/ominix_cuda/`:

1. `wo_a_mxfp8`: Triton Swap-AB `tl.dot_scaled` MXFP8 batched GEMM + fused 128×4 swizzled epilogue (`1.54×–1.56×` for `T<=64`, `-1.28 GiB/GPU`; large-T `T>=768` audit pending).
2. `p2_comm`: `PinnedShmPairWorkspace` (cross-NUMA 2-GPU `1.13×–1.84×`) and `IntraNumaSparseIpcWorkspace` (intra-NUMA 4-GPU `1.92×–2.72×`).
3. `mhc_bf16x3`: Packed BF16×3 Sinkhorn/projection kernel (`1.04×–1.69×`, `max_abs_err=0.0`).
