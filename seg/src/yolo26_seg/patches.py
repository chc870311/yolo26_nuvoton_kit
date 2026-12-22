"""Patches and guards used to prune, fine-tune and export YOLO26-seg."""

from __future__ import annotations

import types

import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.modules import Detect, Segment
from ultralytics.nn.modules.block import Proto26

__all__ = [
    "attach_distill_anneal",
    "no_half",
    "Fp32Trainer",
    "install_tracing_forward",
    "remove_tracing_forward",
    "assert_one2many_alive",
]


# FP32 checkpoints
_REAL_HALF = nn.Module.half


class no_half:
    """Inside this block, ``nn.Module.half()`` is a no-op.

    ultralytics saves checkpoints in fp16.  A pruned model can have tiny BatchNorm
    ``running_var`` values that round to 0 in fp16 and produce NaN.
    """

    def __enter__(self):
        nn.Module.half = lambda self: self
        return self

    def __exit__(self, *exc):
        nn.Module.half = _REAL_HALF
        return False


class Fp32Trainer(SegmentationTrainer):
    """SegmentationTrainer that never writes half-precision weights.

    In ``final_eval`` only ``strip_optimizer`` is patched, because the validation that
    follows needs a working ``.half()``.
    """

    def save_model(self):
        with no_half():
            return super().save_model()

    def final_eval(self):
        import ultralytics.engine.trainer as _t

        real_strip = _t.strip_optimizer

        def fp32_strip(*a, **kw):
            with no_half():
                return real_strip(*a, **kw)

        _t.strip_optimizer = fp32_strip
        try:
            return super().final_eval()
        finally:
            _t.strip_optimizer = real_strip


# Forward used while Torch-Pruning traces the model
def _forward_for_tracing(self, x):
    """Emit the raw head convolutions and the proto tensor, and nothing else.

    The stock forward reshapes and concatenates along the anchor axis, which confuses the
    pruner's channel tracking.  Every branch that should be pruned must appear in the
    output, including ``proto``.

    Returns a flat list: 3 box + 3 cls + 3 coef head convs, plus proto.
    """
    outs = []
    heads = (self.one2many, self.one2one) if self.end2end else (self.one2many,)
    for head in heads:
        box_head, cls_head = head["box_head"], head["cls_head"]
        mask_head = head.get("mask_head")
        for i in range(self.nl):
            outs.append(box_head[i](x[i]))
            outs.append(cls_head[i](x[i]))
            if mask_head is not None:
                outs.append(mask_head[i](x[i]))
    if isinstance(self, Segment):
        # Proto26 takes all three levels; the older Proto takes only x[0].
        outs.append(self.proto(x) if isinstance(self.proto, Proto26) else self.proto(x[0]))

        # semseg only runs in training mode, but tracing runs in eval mode.  Run it here
        # so its input channels are pruned together with the feature it reads.
        if getattr(self.proto, "semseg", None) is not None:
            feat = x[0]
            for i, f in enumerate(self.proto.feat_refine):
                feat = feat + F.interpolate(f(x[i + 1]), scale_factor=2 ** (i + 1), mode="nearest")
            outs.append(self.proto.semseg(feat))
    return outs


def install_tracing_forward(model: nn.Module) -> int:
    """Bind the tracing forward onto every Detect instance. Returns how many."""
    n = 0
    for m in model.modules():
        if isinstance(m, Detect):
            m.forward = types.MethodType(_forward_for_tracing, m)
            n += 1
    assert n > 0, "no Detect module found"
    return n


def remove_tracing_forward(model: nn.Module) -> int:
    """Unbind the tracing forward.  Must be called before training.

    The patch is an instance attribute, so a deepcopy (such as the training EMA) would
    otherwise keep it.
    """
    n = 0
    for m in model.modules():
        if isinstance(m, Detect) and "forward" in m.__dict__:
            del m.forward
            n += 1
    for m in model.modules():
        if isinstance(m, Detect):
            assert "forward" not in m.__dict__, "tracing forward survived removal"
    return n


# Guard against the head being fused away
def assert_one2many_alive(model: nn.Module, where: str = "", check_semseg: bool = True) -> None:
    """Raise if cv2/cv3/cv4 (or proto.semseg) have been fused away.

    ``model.fuse()``, which ``model.val()`` calls, sets these to None in place, and the
    model then returns empty output without raising.
    """
    det = model.model[-1] if hasattr(model, "model") else model
    assert isinstance(det, Detect), f"expected Detect as last layer, got {type(det).__name__}"
    missing = [n for n in ("cv2", "cv3", "cv4") if getattr(det, n, "absent") is None]
    # check_semseg=False on the export path, which drops semseg on purpose.
    if check_semseg and getattr(getattr(det, "proto", None), "semseg", "absent") is None:
        missing.append("proto.semseg")
    if missing:
        raise RuntimeError(
            f"one2many head ({'/'.join(missing)}) has been fused away{' at ' + where if where else ''}. "
            "Something called BaseModel.fuse() -- most likely a .val() on this very "
            "module. Validate a deepcopy or a saved .pt path instead."
        )


# Annealed knowledge distillation
def attach_distill_anneal(trainer, dis0: float = 6.0, dis_end: float = 0.0, power: float = 1.0):
    """Decay the distillation weight from ``dis0`` to ``dis_end`` over training.

    The weight is updated at the start of each epoch.  ``power=1`` is linear; higher
    values keep the teacher's influence longer.
    """
    from ultralytics.nn.distill_model import DistillationModel
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import unwrap_model

    state = {"checked": False}

    def _on_epoch_start(tr):
        m = unwrap_model(tr.model)
        if not isinstance(m, DistillationModel):
            if not state["checked"]:
                LOGGER.warning("distill anneal: model is not a DistillationModel, doing nothing")
                state["checked"] = True
            return
        frac = tr.epoch / max(tr.epochs - 1, 1)
        m.dis = dis_end + (dis0 - dis_end) * (1.0 - frac) ** power
        if not state["checked"]:
            LOGGER.info(f"distill anneal active: dis {dis0} -> {dis_end} (power={power})")
            state["checked"] = True
        if tr.epoch % 10 == 0 or tr.epoch == tr.epochs - 1:
            LOGGER.info(f"  epoch {tr.epoch}/{tr.epochs}: distill weight = {m.dis:.4f}")

    trainer.add_callback("on_train_epoch_start", _on_epoch_start)
    return trainer
