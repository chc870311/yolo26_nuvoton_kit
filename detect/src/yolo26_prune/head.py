"""DeGirum/Nuvoton-style 'separate outputs' export head, ported to ultralytics 8.4.x.

The deployed graph emits SIX raw tensors -- 3 box + 3 class, one per scale -- instead of
one concatenated, decoded tensor.

Why: per-tensor INT8 gives a tensor a single (scale, zero_point).  Stock YOLO ends with
``torch.cat((dbox, cls.sigmoid()), 1)``, which forces box coordinates (range ~0..320) and
class probabilities (range 0..1, and overwhelmingly near 0) to share one scale.  At
scale ~= 320/255 every class probability quantizes to 0.  Splitting the outputs gives
each its own scale, and cutting *before* the decode also removes sigmoid, dist2bbox and
the stride multiply -- the very ops that inflate dynamic range.

Everything downstream runs in C on the Cortex-M55.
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
    # BCHW -> BHWC -> (B, H*W, C), matching OpenNuvoton's on-device tensor layout
    return [t.permute(0, 2, 3, 1).reshape(t.shape[0], -1, t.shape[1]) for t in boxes + probs]


def prepare_separate_outputs(model: nn.Module, drop_one2one: bool = True) -> nn.Module:
    """Rewire the Detect head for a 6-output export. Mutates and returns ``model``.

    Deleting ``one2one_cv2``/``one2one_cv3`` is not just a size saving -- it is what stops
    the exporter destroying the branch we want.  ``Exporter.__call__`` unconditionally
    runs ``model.fuse(imgsz=...)``, and ``BaseModel.fuse()`` contains::

        if isinstance(m, Detect) and getattr(m, "end2end", False):
            m.fuse()          # -> self.cv2 = self.cv3 = None

    ``Detect.end2end`` is a property: ``getattr(self, "_end2end", True) and
    hasattr(self, "one2one")``.  Remove the one2one attributes and it evaluates False, so
    ``Detect.fuse()`` is skipped and cv2/cv3 survive.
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
