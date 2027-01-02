"""CPU checks of the real ctypes adapter against the built host contract library."""
from __future__ import annotations

import argparse
import ctypes as C
from dataclasses import replace
import gc
from pathlib import Path
import sys
import unittest
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from preparation.fp8_gemv import DeviceView, GemvError, GemvLibrary, GemvSpec

LIBRARY = None


def spec():
    return GemvSpec(device_ordinal=0, m=3, n=64, k=128, groups=2,
                    input_row_stride=272, output_row_stride=144,
                    mt=1, rt=2, kw=8, grid_k=2, load_bytes=8)


class PreparationAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = GemvLibrary(LIBRARY)

    def views(self, plan):
        views = {}
        for name, size in plan.required_bytes.items():
            if size:
                allocation = C.create_string_buffer(size + 256)
                address = (C.addressof(allocation) + 255) & ~255
                views[name] = DeviceView(address, size, 0, allocation)
        return views

    def test_real_plan_extents(self):
        plan = self.lib.make_plan(spec())
        self.assertEqual(plan.required_bytes,
                         dict(x=1600, weight=16384, weight_scale=64,
                              out=832, partials=3072, counters=16, input_scale=0))
        self.assertEqual(plan.alignments["x"], 16)
        self.assertEqual(plan.alignments["input_scale"], 0)

    def test_bind_keeps_allocation_owners(self):
        plan = self.lib.make_plan(spec())
        views = self.views(plan)
        owner = weakref.ref(views["out"].owner)
        bound = self.lib.bind(plan, **views)
        del views
        gc.collect()
        self.assertIsNotNone(owner())
        del bound
        gc.collect()
        self.assertIsNone(owner())

    def test_missing_output_has_native_error(self):
        plan = self.lib.make_plan(spec())
        views = self.views(plan)
        del views["out"]
        with self.assertRaises(GemvError) as raised:
            self.lib.bind(plan, **views)
        self.assertEqual((raised.exception.status, raised.exception.buffer_index), (1, 3))

    def test_no_truncation_at_ctypes_boundary(self):
        for field, value in (("m", -1), ("k", 1 << 64), ("kw", 1 << 32),
                             ("device_ordinal", 1 << 31), ("pdl", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.lib.make_plan(replace(spec(), **{field: value}))
        plan = self.lib.make_plan(spec())
        views = self.views(plan)
        views["x"] = replace(views["x"], address=1 << 64)
        with self.assertRaises(ValueError):
            self.lib.bind(plan, **views)

    def test_alias_and_insufficient_extent_rejected_by_native(self):
        plan = self.lib.make_plan(spec())
        views = self.views(plan)
        views["out"] = replace(views["out"], address=views["x"].address)
        with self.assertRaises(GemvError) as raised:
            self.lib.bind(plan, **views)
        self.assertEqual(raised.exception.status, 9)
        views = self.views(plan)
        views["partials"] = replace(views["partials"], nbytes=3071)
        with self.assertRaises(GemvError) as raised:
            self.lib.bind(plan, **views)
        self.assertEqual((raised.exception.status, raised.exception.buffer_index), (7, 4))

    def test_invalid_variant_and_tampered_plan_rejected(self):
        with self.assertRaises(GemvError) as raised:
            self.lib.make_plan(replace(spec(), rt=1))
        self.assertEqual(raised.exception.status, 4)
        plan = self.lib.make_plan(spec())
        views = self.views(plan)
        plan._native.required_bytes[3] = 1
        with self.assertRaises(GemvError) as raised:
            self.lib.bind(plan, **views)
        self.assertEqual(raised.exception.status, 6)

    def test_host_library_does_not_fake_cuda_submission(self):
        plan = self.lib.make_plan(spec())
        bound = self.lib.bind(plan, **self.views(plan))
        for action in (bound.initialize_counters, bound.launch):
            with self.subTest(action=action.__name__), self.assertRaisesRegex(RuntimeError, "host-contract-only"):
                action(stream=0)

    def test_requires_explicit_file_and_owners(self):
        with self.assertRaises(FileNotFoundError):
            GemvLibrary(Path(LIBRARY).parent / "nonexistent-gemv-library")
        plan = self.lib.make_plan(spec())
        views = self.views(plan)
        views["out"] = replace(views["out"], owner=None)
        with self.assertRaisesRegex(ValueError, "allocation owner"):
            self.lib.bind(plan, **views)
        with self.assertRaisesRegex(ValueError, "unknown GEMV"):
            self.lib.bind(plan, typo=DeviceView(0, 0, 0, object()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    args, remaining = parser.parse_known_args()
    LIBRARY = args.library
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
