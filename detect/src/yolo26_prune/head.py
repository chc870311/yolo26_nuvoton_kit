"""Detect head with six separate raw outputs (3 box + 3 class, one per scale) for export.

Separate outputs let INT8 quantization give box and class tensors their own scales.
Decoding (sigmoid, box decode, stride multiply) is done on the device instead.
"""

from __future__ import annotations

import types

import torch.nn as nn
from ultralytics.nn.modules import Detect

__all__ = ["prepare_separate_outputs", "SEPARATE_OUTPUT_LAYOUT"]

SEPARATE_OUTPUT_LAYOUT = (
    "outputs[0..2] = box  P3,P4,P5   shape (1, H*W, 4*reg_max)\n"
    "outputs[3..5] = cls  P3,P4,P5   shape (1, H*W, nc)\n"
    "All raw conv outputs: no sigmoid, no DFL softmax, no dist2bbox, no stride multiply."
)


def _separate_outputs_forward(self, x):
    boxes = [self.cv2[i](x[i]) for i in range(self.nl)]   # (B, 4*reg_max, H, W)
    probs = [self.cv3[i](x[i]) for i in range(self.nl)]   # (B, nc,        H, W)
    # BCHW -> BHWC -> (B, H*W, C)
    return [t.permute(0, 2, 3, 1).reshape(t.shape[0], -1, t.shape[1]) for t in boxes + probs]


def prepare_separate_outputs(model: nn.Module, drop_one2one: bool = True) -> nn.Module:
    """Rewire the Detect head for a 6-output export. Mutates and returns ``model``.

    Removing the one2one branch sets ``end2end`` to False, so ``model.fuse()`` keeps the
    one2many convs (cv2/cv3) that the export uses.
    """
    det = model.model[-1] if hasattr(model, "model") else model
    assert isinstance(det, Detect), f"expected Detect, got {type(det).__name__}"
    assert det.cv2 is not None and det.cv3 is not None, (
        "one2many head already fused away -- cannot build a separate-outputs export"
    )

    if drop_one2one:
        for attr in ("one2one_cv2", "one2one_cv3"):
            if hasattr(det, attr):
                delattr(det, attr)
        assert det.end2end is False, "end2end still True; BaseModel.fuse() would kill cv2/cv3"

    det.forward = types.MethodType(_separate_outputs_forward, det)
    return model
