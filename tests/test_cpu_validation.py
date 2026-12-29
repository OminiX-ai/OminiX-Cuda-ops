"""0-GPU CPU validation & numerical reference tests for ominix_cuda."""

from __future__ import annotations

import ast
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import ominix_cuda


class TestCpuValidation(unittest.TestCase):
    def test_ue8m0_scale_cpu_exact_powers_and_rounding(self):
        sf0, inv0 = ominix_cuda.ue8m0_scale_cpu(0.0)
        self.assertEqual((sf0, inv0), (0, 0.0))

        # amax = 448.0 -> normalized = 1.0 (exp=127, mant=0) -> sf=127, inv=2^(127-127)=1.0
        sf1, inv1 = ominix_cuda.ue8m0_scale_cpu(448.0)
        self.assertEqual(sf1, 127)
        self.assertAlmostEqual(inv1, 1.0, places=6)

        # amax = 448.0 * 1.5 -> normalized = 1.5 -> bumps up to exp=128 (scale=2.0, inv=0.5)
        sf2, inv2 = ominix_cuda.ue8m0_scale_cpu(672.0)
        self.assertEqual(sf2, 128)
        self.assertAlmostEqual(inv2, 0.5, places=6)
        self.assertLessEqual(672.0 * inv2, 448.0)

        # Monotonic positive rounding across dynamic range
        for amax in (1e-4, 0.125, 3.14159, 42.7, 1024.0, 50000.0):
            sf, inv = ominix_cuda.ue8m0_scale_cpu(amax)
            self.assertGreaterEqual(sf, 1)
            self.assertLessEqual(sf, 254)
            self.assertLessEqual(amax * inv, 448.0 + 1e-3)
            self.assertGreater(amax * inv, 224.0 - 1e-3)

    def test_mxfp8_swizzle_offset_bijection(self):
        # 128 rows x 4 groups must map bijectively onto [0, 512)
        seen = set()
        for r in range(128):
            for g in range(4):
                off = ominix_cuda.mxfp8_swizzle_offset(r, g, 4)
                self.assertGreaterEqual(off, 0)
                self.assertLess(off, 512)
                seen.add(off)
        self.assertEqual(len(seen), 512)

        # Multi-tile bijection: 256 rows x 8 groups -> 2048 unique offsets
        seen2 = {
            ominix_cuda.mxfp8_swizzle_offset(r, g, 8)
            for r in range(256)
            for g in range(8)
        }
        self.assertEqual(len(seen2), 2048)

        with self.assertRaises(ValueError):
            ominix_cuda.mxfp8_swizzle_offset(-1, 0, 4)
        with self.assertRaises(ValueError):
            ominix_cuda.mxfp8_swizzle_offset(0, 4, 4)

    def test_dual_numa_topology_safety(self):
        topo = ominix_cuda.dual_numa_topology(8)
        self.assertEqual(topo["numa_groups"], [(0, 1, 2, 3), (4, 5, 6, 7)])
        self.assertEqual(topo["cross_numa_pairs"], [(0, 4), (1, 5), (2, 6), (3, 7)])
        self.assertEqual(topo["required_env"]["NCCL_P2P_LEVEL"], "PHB")
        self.assertEqual(topo["required_env"]["NCCL_P2P_READ_ENABLE"], "1")
        self.assertEqual(topo["required_env"]["SGLANG_ENABLE_PCIE_IPC_ALLREDUCE"], "1")
        self.assertEqual(topo["forbidden_env"]["NCCL_P2P_LEVEL"], "SYS")
        self.assertIn("NODE", topo["invalid_nccl_p2p_levels"])
        with self.assertRaises(ValueError):
            ominix_cuda.dual_numa_topology(4)

    def test_extracted_operator_modules_syntax_and_zero_sglang_deps(self):
        pkg = ROOT / "python/ominix_cuda"
        for fname in (
            "gate.py",
            "mxfp8_epilogue.py",
            "sm120_wo_a_mxfp8.py",
            "sm120_mxfp8_splitk.py",
            "sm120_p2_comm.py",
            "sm120_fp8_block_gemv.py",
        ):
            src = (pkg / fname).read_text()
            tree = ast.parse(src, filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("sglang"), f"{fname} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("sglang"), f"{fname} imports from {node.module}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
