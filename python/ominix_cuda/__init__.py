"""OminiX-Cuda-ops: standalone NVIDIA Blackwell (SM120) CUDA/Triton operators."""

from __future__ import annotations

__all__ = [
    "mxfp8_swizzle_offset",
    "ue8m0_scale_cpu",
    "dual_numa_topology",
    "pack_weights",
    "residual_gate",
    "mxfp8_epilogue",
    "sm120_wo_a_mxfp8",
    "sm120_mxfp8_splitk",
    "sm120_p2_comm",
    "sm120_fp8_block_gemv",
]


def ue8m0_scale_cpu(amax: float) -> tuple[int, float]:
    """Pure-Python reference for FlashInfer positive-rounding UE8M0 scale conversion."""
    import struct

    normalized = float(amax) * (1.0 / 448.0)
    if normalized <= 0.0:
        return 0, 0.0
    bits = struct.unpack("<I", struct.pack("<f", normalized))[0]
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    bump = 1 if (mantissa != 0 and not (exponent == 0 and mantissa <= 0x400000)) else 0
    sf = min(exponent + bump, 254)
    inv_bits = (254 - sf) << 23
    inv = struct.unpack("<f", struct.pack("<I", inv_bits))[0]
    return sf, inv


def mxfp8_swizzle_offset(row: int, group: int, total_groups: int) -> int:
    """FlashInfer 128x4 MXFP8 scale-factor swizzled byte offset."""
    if row < 0 or group < 0 or total_groups <= 0 or group >= total_groups:
        raise ValueError(f"invalid swizzle coords: row={row}, group={group}, total_groups={total_groups}")
    tile = (row // 128) * (((total_groups + 3) // 4) * 512)
    return tile + (group // 4) * 512 + ((row % 32) * 4 + ((row // 32) % 4)) * 4 + (group % 4)


def dual_numa_topology(world_size: int = 8) -> dict:
    """Return safe Dual-NUMA 4+4 PCIe topology groupings for SM120 8-GPU servers."""
    if world_size != 8:
        raise ValueError(f"dual_numa_topology expects world_size=8, got {world_size}")
    return {
        "numa_groups": [(0, 1, 2, 3), (4, 5, 6, 7)],
        "cross_numa_pairs": [(0, 4), (1, 5), (2, 6), (3, 7)],
        "required_env": {
            "NCCL_P2P_LEVEL": "PHB",
            "NCCL_P2P_READ_ENABLE": "1",
            "NCCL_IB_DISABLE": "1",
            "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE": "1",
        },
        "forbidden_env": {"NCCL_P2P_LEVEL": "SYS"},
        "invalid_nccl_p2p_levels": ("NODE", "SYS"),
    }


def __getattr__(name: str):
    if name in ("pack_weights", "residual_gate"):
        from ominix_cuda import gate

        return getattr(gate, name)
    if name in ("mxfp8_epilogue", "sm120_wo_a_mxfp8", "sm120_p2_comm", "sm120_fp8_block_gemv"):
        import importlib

        return importlib.import_module(f"ominix_cuda.{name}")
    raise AttributeError(f"module 'ominix_cuda' has no attribute {name!r}")
