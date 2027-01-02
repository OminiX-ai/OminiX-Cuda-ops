"""Offline ctypes adapter for the AOT GEMV ABI; never compiles or allocates CUDA storage.

A plan is an operator contract, not a model or serving implementation. Native
engines link the C ABI directly; this adapter is optional offline tooling only.
Callers must retain BoundGemv through confirmed drain.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

ABI_VERSION = 1
BUFFER_NAMES = ("x", "weight", "weight_scale", "out", "partials", "counters", "input_scale")


class _Error(C.Structure):
    _fields_ = [("status", C.c_int32), ("cuda_status", C.c_int32),
                ("buffer_index", C.c_int32), ("reserved", C.c_uint32)]


class _Desc(C.Structure):
    _fields_ = [
        ("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
        ("device_ordinal", C.c_int32), ("input_type", C.c_uint32),
        ("activation", C.c_uint32), ("scale_mode", C.c_uint32),
        ("pdl", C.c_uint32), ("reserved0", C.c_uint32),
        ("m", C.c_uint64), ("n", C.c_uint64), ("k", C.c_uint64),
        ("groups", C.c_uint64), ("input_row_stride", C.c_uint64),
        ("output_row_stride", C.c_uint64),
        ("mt", C.c_uint32), ("rt", C.c_uint32), ("kw", C.c_uint32),
        ("grid_k", C.c_uint32), ("load_bytes", C.c_uint32),
        ("swiglu_limit", C.c_float), ("reserved", C.c_uint32 * 2),
    ]


class _Plan(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("desc", _Desc), ("output_columns_per_group", C.c_uint64),
                ("grid_n", C.c_uint64), ("shared_bytes", C.c_uint64),
                ("required_bytes", C.c_uint64 * 7), ("alignment", C.c_uint64 * 7)]


class _Buffer(C.Structure):
    _fields_ = [("data", C.c_void_p), ("bytes", C.c_uint64),
                ("device_ordinal", C.c_int32), ("reserved", C.c_uint32)]


class _Bindings(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("struct_size", C.c_uint32),
                ("buffers", _Buffer * 7)]


def _integer(value: int, bits: int, signed: bool = False) -> int:
    lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"expected {'int' if signed else 'uint'}{bits}, got {value!r}")
    return value


@dataclass(frozen=True)
class GemvSpec:
    device_ordinal: int
    m: int
    n: int
    k: int
    groups: int
    input_row_stride: int
    output_row_stride: int
    mt: int
    rt: int
    kw: int
    grid_k: int
    load_bytes: int
    input_type: int = 0  # 0 BF16; 1 prequantized E4M3 with explicit input_scale
    activation: int = 0  # 0 linear; 1 SwiGLU
    scale_mode: int = 0  # 0 FP32; 1 exact-power-of-two folded scale contract
    pdl: int = 0
    swiglu_limit: float = 0.0

    def _native(self) -> _Desc:
        d = _Desc(abi_version=ABI_VERSION, struct_size=C.sizeof(_Desc))
        for name, kind in _Desc._fields_:
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            if kind is C.c_uint64:
                value = _integer(value, 64)
            elif kind is C.c_uint32:
                value = _integer(value, 32)
            elif kind is C.c_int32:
                value = _integer(value, 32, signed=True)
            setattr(d, name, value)
        return d


@dataclass(frozen=True)
class DeviceView:
    """Borrowed CUDA allocation view; owner must retain its backing allocation.

    The caller supplies the actual accessible extent and correct encoded data.
    Native launch checks the CUDA device/type, but cannot prove the allocation
    length or numerical dtype from these addresses. Do not fabricate extents.
    """
    address: int
    nbytes: int
    device_ordinal: int
    owner: object


class GemvError(RuntimeError):
    def __init__(self, message: str, error: _Error):
        self.status = error.status
        self.cuda_status = error.cuda_status
        self.buffer_index = error.buffer_index
        super().__init__(f"{message} (status={self.status}, cuda={self.cuda_status}, buffer={self.buffer_index})")


@dataclass(frozen=True)
class Plan:
    _native: _Plan

    @property
    def required_bytes(self) -> dict[str, int]:
        return dict(zip(BUFFER_NAMES, self._native.required_bytes))

    @property
    def alignments(self) -> dict[str, int]:
        return dict(zip(BUFFER_NAMES, self._native.alignment))


@dataclass(frozen=True)
class BoundGemv:
    """Retains borrowed owners, not a fence. Keep this object until confirmed drain.

    There is deliberately no destructor, automatic stream sync or resource pool.
    Sharing weights between serialized bindings is allowed; concurrent bindings
    must use disjoint output/partials/counters and externally ordered inputs.
    """
    library: GemvLibrary
    plan: Plan
    _bindings: _Bindings
    _owners: tuple[object, ...]

    def initialize_counters(self, stream: int) -> None:
        """Enqueue zeroing outside capture; caller supplies stream/event ordering."""
        self.library._invoke_cuda("ominix_gemv_initialize_counters", self, stream)

    def launch(self, stream: int) -> None:
        """Enqueue the fixed specialization; success is not completion or drain."""
        self.library._invoke_cuda("ominix_gemv_launch", self, stream)


class GemvLibrary:
    def __init__(self, library: str | Path):
        # Explicit local artifact only: no search, download, build or fallback.
        path = Path(library).expanduser().resolve(strict=True)
        self._lib = C.CDLL(str(path))
        if (C.sizeof(_Desc), C.sizeof(_Plan), C.sizeof(_Bindings)) != (112, 256, 176):
            raise RuntimeError("GEMV ABI v1 requires its 64-bit native struct layouts")
        self._lib.ominix_gemv_make_plan.argtypes = [C.POINTER(_Desc), C.POINTER(_Plan), C.c_uint64, C.POINTER(_Error)]
        self._lib.ominix_gemv_make_plan.restype = C.c_int32
        self._lib.ominix_gemv_validate_bindings.argtypes = [C.POINTER(_Plan), C.POINTER(_Bindings), C.POINTER(_Error)]
        self._lib.ominix_gemv_validate_bindings.restype = C.c_int32
        self._lib.ominix_gemv_status_string.argtypes = [C.c_int32]
        self._lib.ominix_gemv_status_string.restype = C.c_char_p
        for name in ("ominix_gemv_launch", "ominix_gemv_initialize_counters"):
            function = getattr(self._lib, name, None)
            if function is not None:
                function.argtypes = [C.POINTER(_Plan), C.POINTER(_Bindings), C.c_void_p, C.POINTER(_Error)]
                function.restype = C.c_int32

    def _check(self, status: int, error: _Error) -> None:
        if status:
            message = self._lib.ominix_gemv_status_string(status).decode("utf-8")
            raise GemvError(message, error)

    def make_plan(self, spec: GemvSpec) -> Plan:
        d, p, error = spec._native(), _Plan(), _Error()
        self._check(self._lib.ominix_gemv_make_plan(C.byref(d), C.byref(p), C.sizeof(p), C.byref(error)), error)
        return Plan(p)

    def bind(self, plan: Plan, **views: DeviceView) -> BoundGemv:
        if set(views) - set(BUFFER_NAMES):
            raise ValueError(f"unknown GEMV buffers: {sorted(set(views) - set(BUFFER_NAMES))}")
        b = _Bindings(abi_version=ABI_VERSION, struct_size=C.sizeof(_Bindings))
        owners = []
        for i, name in enumerate(BUFFER_NAMES):
            view = views.get(name)
            if view is None:
                continue
            if view.owner is None:
                raise ValueError(f"{name} requires a retained allocation owner")
            b.buffers[i] = _Buffer(
                _integer(view.address, 64), _integer(view.nbytes, 64),
                _integer(view.device_ordinal, 32, signed=True), 0)
            owners.append(view.owner)
        error = _Error()
        self._check(self._lib.ominix_gemv_validate_bindings(C.byref(plan._native), C.byref(b), C.byref(error)), error)
        return BoundGemv(self, plan, b, tuple(owners))

    def _invoke_cuda(self, name: str, bound: BoundGemv, stream: int) -> None:
        function = getattr(self._lib, name, None)
        if function is None:
            raise RuntimeError("loaded artifact is host-contract-only; a built CUDA library is required")
        stream = _integer(stream, 64)
        error = _Error()
        self._check(function(C.byref(bound.plan._native), C.byref(bound._bindings), C.c_void_p(stream), C.byref(error)), error)
