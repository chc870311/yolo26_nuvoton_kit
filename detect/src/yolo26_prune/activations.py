"""Replace SiLU activations in a built model with ReLU6, HardSwish or similar.

On Ethos-U55, SiLU runs as two operators (LOGISTIC + MUL); the replacements run as one
operator or are fused into the preceding conv.
"""

from __future__ import annotations

import torch.nn as nn

__all__ = ["swap_silu_to_relu6", "swap_silu_to", "count_activations"]

_SWAPPABLE = {
    "relu6": nn.ReLU6,          # fused into the conv on Ethos-U55
    "relu": nn.ReLU,            # fused into the conv
    "tanh": nn.Tanh,            # fused into the conv
    "hardswish": nn.Hardswish,  # one NPU op; closest to SiLU
    "leakyrelu": nn.LeakyReLU,  # one NPU op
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
