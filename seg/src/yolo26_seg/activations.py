"""Swap SiLU activations for an NPU-friendly alternative.

On Ethos-U55, SiLU lowers to two ops (LOGISTIC + MUL), while ReLU/ReLU6/Tanh fuse into the
preceding conv and HardSwish is a single NPU op.

Done as a module swap on an existing model so pretrained weights are kept.
"""

from __future__ import annotations

import torch.nn as nn

__all__ = ["swap_silu_to_relu6", "swap_silu_to", "count_activations"]

# Ethos-U55 cost of each replacement:
#   fused into the preceding conv: relu6, relu, tanh
#   one standalone NPU op:         hardswish, leakyrelu
_SWAPPABLE = {
    "relu6": nn.ReLU6,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "hardswish": nn.Hardswish,  # closest single-op approximation to SiLU
    "leakyrelu": nn.LeakyReLU,
}


def swap_silu_to(model: nn.Module, kind: str) -> int:
    """Replace every nn.SiLU with a fresh instance of `kind`. Returns the count."""
    if kind not in _SWAPPABLE:
        raise ValueError(f"kind must be one of {sorted(_SWAPPABLE)}, got {kind!r}")
    cls = _SWAPPABLE[kind]
    n = 0
    for m in model.modules():
        for name, child in list(m.named_children()):
            if isinstance(child, nn.SiLU):
                setattr(m, name, cls())
                n += 1
    return n


def swap_silu_to_relu6(model: nn.Module) -> int:
    """Replace every nn.SiLU instance with a fresh nn.ReLU6. Returns the count."""
    n = 0
    for m in model.modules():
        for name, child in list(m.named_children()):
            if isinstance(child, nn.SiLU):
                setattr(m, name, nn.ReLU6(inplace=getattr(child, "inplace", False)))
                n += 1
    return n


def count_activations(model: nn.Module) -> dict[str, int]:
    out = {"SiLU": sum(isinstance(m, nn.SiLU) for m in model.modules()),
           "Identity": sum(isinstance(m, nn.Identity) for m in model.modules())}
    for k, cls in _SWAPPABLE.items():
        c = sum(type(m) is cls for m in model.modules())
        if c:
            out[cls.__name__] = c
    return out
