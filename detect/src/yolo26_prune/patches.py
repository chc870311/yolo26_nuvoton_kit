"""Monkey-patches and guards needed to prune / fine-tune / export YOLO26 safely.

Every item here corresponds to a way ultralytics silently breaks a pruned model.
"""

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


# --------------------------------------------------------------------------------------
# 1. FP32 checkpoints
# --------------------------------------------------------------------------------------
_REAL_HALF = nn.Module.half


class no_half:
    """Inside this block, ``nn.Module.half()`` is a no-op.

    ultralytics halves the model on the way to disk in two places:
      * ``BaseTrainer.save_model()``      -> ``deepcopy(ema).half()``
      * ``torch_utils.strip_optimizer()`` -> ``x["model"].half()``

    Harmless for a normal model, fatal for a pruned one: after pruning, some surviving
    BatchNorm ``running_var`` values are tiny.  fp16's smallest normal is ~6e-5, so they
    round to 0, and inference computes ``1 / sqrt(0 + eps)`` -> inf -> NaN loss on the
    first batch.  (This is the unfixed crash in xuexiren/yolo-prune issue #1.)

    Patching just ``.half()`` beats copying the 60-line ``save_model``, which also
    carries NaN resync, polars CSV writing, git metadata and GradScaler state.
    """

    def __enter__(self):
        nn.Module.half = lambda self: self
        return self

    def __exit__(self, *exc):
        nn.Module.half = _REAL_HALF
        return False


class Fp32Trainer(DetectionTrainer):
    """DetectionTrainer that never writes half-precision weights.

    ``save_model`` is a pure write, so the whole call can run under ``no_half``.

    ``final_eval`` is NOT -- it strips the optimizer from last.pt/best.pt (needs the
    patch) and then *validates* (must not have it).  Validation builds an
    ``AutoBackend`` with ``fp16=True``, which calls ``model.half()`` and then feeds a half
    input; with ``.half()`` neutered the weights stay fp32 and you get
    ``RuntimeError: Input type (c10::Half) and bias type (float) should be the same``.
    So scope the patch to ``strip_optimizer`` alone.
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


# --------------------------------------------------------------------------------------
# 2. A forward that DepGraph can trace correctly
# --------------------------------------------------------------------------------------
def _forward_for_tracing(self, x):
    """Emit the raw head convolutions and nothing else.

    Torch-Pruning builds its dependency graph by actually running a forward pass and
    recording which tensor flows where.  The stock ``Detect.forward`` (which runs in
    eval mode, because TP's tracer calls ``model.eval()``) is a bad thing to trace:

      * ``forward_head`` does ``.view(bs, C, -1)`` then ``torch.cat(..., dim=-1)``.
        That cat concatenates P3/P4/P5 along the *anchor* axis (1600+400+100), not the
        channel axis.  TP's _ConcatOp is built for channel-wise concats and can build a
        wrong channel correspondence from it; the ``view`` also loses channel identity.
      * ``_inference`` -> ``dist2bbox`` -> ``postprocess`` -> ``_grouped_topk`` adds
        topk / gather / floordiv / mod, none of which say anything about which channels
        must be pruned together.

    Returning a flat list of the 12 head conv outputs makes the dependency obvious:
    three neck tensors, each consumed by four head branches.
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
    """Unbind it again -- MANDATORY before training.

    The patch lives in ``m.__dict__["forward"]``.  ``ModelEMA.__init__`` does
    ``deepcopy(model)``, which copies instance ``__dict__`` too, so an EMA built while
    the patch is installed would forever return 12 feature maps instead of predictions.
    Loss would then be computed on the wrong thing -- with no error raised.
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


# --------------------------------------------------------------------------------------
# 3. Guard against Detect.fuse() nulling the branch we deploy
# --------------------------------------------------------------------------------------
def assert_one2many_alive(model: nn.Module, where: str = "") -> None:
    """Fail loudly if cv2/cv3 have been fused away.

    ``BaseModel.fuse()`` calls ``Detect.fuse()`` on any end2end model, and that method
    is literally ``self.cv2 = self.cv3 = None``.  It is reached from
    ``AutoBackend(fuse=True)``, which ``BaseValidator.__call__`` builds whenever you call
    ``model.val()`` outside of training -- and it mutates your live module in place,
    because ``BaseModel.fuse()`` returns ``self``.

    Afterwards ``forward_head`` hits ``if box_head is None: return {}`` and returns an
    empty dict instead of raising, so the damage is completely silent.
    """
    det = model.model[-1] if hasattr(model, "model") else model
    assert isinstance(det, Detect), f"expected Detect as last layer, got {type(det).__name__}"
    if det.cv2 is None or det.cv3 is None:
        raise RuntimeError(
            f"one2many head (cv2/cv3) has been fused away{' at ' + where if where else ''}. "
            "Something called BaseModel.fuse() -- most likely a .val() on this very "
            "module. Validate a deepcopy or a saved .pt path instead."
        )


# --------------------------------------------------------------------------------------
# 4. Annealed knowledge distillation
# --------------------------------------------------------------------------------------
def attach_distill_anneal(trainer, dis0: float = 6.0, dis_end: float = 0.0, power: float = 1.0):
    """Decay the distillation weight over training.

    ultralytics wraps the student in ``DistillationModel`` inside ``_setup_train`` and reads
    ``self.dis`` **at loss time** (``loss_distill += ... * self.dis``), so mutating it once
    per epoch takes effect immediately.  The stock implementation keeps it constant.

    Why decay: the built-in loss matches neck P3/P4/P5 features through an auto-sized
    projector, i.e. it requires the student's features to be linearly projectable onto the
    teacher's.  Early on, a freshly pruned student is wrecked and that dense per-location
    signal is exactly what it needs -- the detection loss alone is very sparse (a handful
    of positive anchors per image).  Late in training that same constraint works against
    it: a student with half the capacity has no reason to represent things the way the
    teacher does, and we want it to land on the detection optimum, not the
    feature-mimicry optimum.  So end at zero and let the last epochs be pure task loss.

    ``power=1`` is linear; higher values hold the teacher's influence longer up front.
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
