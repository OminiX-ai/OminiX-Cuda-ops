"""CUDA primitives. The caller owns model weights, selection and policy."""
from .gate import residual_gate, pack_weights

__all__ = ["residual_gate", "pack_weights"]
