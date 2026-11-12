"""SiLU -> ReLU6 swap.

Ethos-U55 folds ReLU6 into the preceding conv's output clamp -- it costs zero NPU
cycles.  SiLU becomes LOGISTIC + MUL, which falls back to the CPU or a lookup table.
DeGirum/Nuvoton train their edge YOLO models with ReLU6 for exactly this reason, plus
the INT8 calibration benefit: SiLU is unbounded in both directions so per-tensor
activation ranges get set by rare outliers, while ReLU6 is hard-clamped to [0, 6].

Done as a post-hoc module swap rather than the yaml ``activation:`` key, because the
yaml route mutates the global ``Conv.default_act`` class attribute and requires
rebuilding the model from yaml (throwing away pretrained weights).
"""

from __future__ import annotations

import torch.nn as nn

__all__ = ["swap_silu_to_relu6", "swap_silu_to", "count_activations"]

# What Ethos-U55 can actually do with an activation, from `vela --supported-ops-report`:
#
#   fused into the preceding conv (ZERO extra op, zero extra tensor traffic):
#       RELU, RELU6, RELU_N1_TO_1, LOGISTIC, TANH
#   standalone NPU op (one extra pass over the tensor, but still on the NPU):
#       HARD_SWISH, LEAKY_RELU, PRELU
#   not a single op at all:
#       SiLU -> LOGISTIC then MUL, i.e. two passes plus an extra full-size intermediate
#
# So the 1.92x we measured going SiLU -> ReLU6 on the dense model is NOT "sigmoid is
# expensive" -- LOGISTIC is in the free list.  It is "SiLU is two ops instead of one".
# That reframes the question: the cheapest activation is not the simplest function, it is
# any function expressible as ONE op.  HARD_SWISH is the interesting case -- it approximates
# swish/SiLU closely and is a single NPU op.
_SWAPPABLE = {
    "relu6": nn.ReLU6,          # fused, free, but far from SiLU in shape
    "relu": nn.ReLU,            # fused, free
    "tanh": nn.Tanh,            # fused, free -- saturating, bounded, quantizes well
    "hardswish": nn.Hardswish,  # standalone NPU op, closest cheap approximation to SiLU
    "leakyrelu": nn.LeakyReLU,  # standalone NPU op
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
    """Replace every nn.SiLU instance with a fresh nn.ReLU6. Returns the count.

    Note ``Conv.default_act`` is a *shared singleton* -- every ``Conv(act=True)`` holds a
    reference to the same nn.SiLU object.  We give each site its own nn.ReLU6, which is
    fine since both are stateless.
    """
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
