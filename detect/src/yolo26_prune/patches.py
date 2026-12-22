"""Patches and checks that let ultralytics prune, fine-tune and export a pruned YOLO26."""

from __future__ import annotations

import types

import torch.nn as nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import Detect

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

    Checkpoints are kept in FP32 because small BatchNorm variances in a pruned model
    underflow to 0 in fp16 and produce NaN.
    """

    def __enter__(self):
        nn.Module.half = lambda self: self
        return self

    def __exit__(self, *exc):
        nn.Module.half = _REAL_HALF
        return False


class Fp32Trainer(DetectionTrainer):
    """DetectionTrainer that saves FP32 checkpoints.

    In ``final_eval`` only ``strip_optimizer`` is patched, because the validation that
    follows needs the real ``.half()``.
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


# Forward used while building the pruning dependency graph
def _forward_for_tracing(self, x):
    """Return the raw head conv outputs only.

    The stock Detect forward reshapes, concatenates and decodes the outputs, which hides
    the channel dependencies Torch-Pruning needs to trace.
    """
    outs = []
    heads = (self.one2many, self.one2one) if self.end2end else (self.one2many,)
    for head in heads:
        box_head, cls_head = head["box_head"], head["cls_head"]
        for i in range(self.nl):
            outs.append(box_head[i](x[i]))
            outs.append(cls_head[i](x[i]))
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
    """Remove the tracing forward. Must be called before training or evaluation."""
    n = 0
    for m in model.modules():
        if isinstance(m, Detect) and "forward" in m.__dict__:
            del m.forward
            n += 1
    for m in model.modules():
        if isinstance(m, Detect):
            assert "forward" not in m.__dict__, "tracing forward survived removal"
    return n


# Check that the one2many head is still present
def assert_one2many_alive(model: nn.Module, where: str = "") -> None:
    """Raise if the one2many head convs (cv2/cv3) have been removed.

    ``model.fuse()`` on an end2end model sets them to None, for example when ``.val()``
    is called on the live module.
    """
    det = model.model[-1] if hasattr(model, "model") else model
    assert isinstance(det, Detect), f"expected Detect as last layer, got {type(det).__name__}"
    if det.cv2 is None or det.cv3 is None:
        raise RuntimeError(
            f"one2many head (cv2/cv3) has been fused away{' at ' + where if where else ''}. "
            "Something called BaseModel.fuse() -- most likely a .val() on this very "
            "module. Validate a deepcopy or a saved .pt path instead."
        )


# Distillation weight schedule
def attach_distill_anneal(trainer, dis0: float = 6.0, dis_end: float = 0.0, power: float = 1.0):
    """Decay the distillation weight from ``dis0`` to ``dis_end`` over training.

    The weight is updated at the start of each epoch. ``power=1`` is linear; higher
    values keep the weight high for longer.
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
