"""Monkey-patches and guards needed to prune / fine-tune / export YOLOv8-seg safely.

Copied from the detection project (yolo26_prune/src/yolo26_prune/patches.py) and changed
in three places for segmentation:

  * ``Fp32Trainer`` derives from ``SegmentationTrainer``, not ``DetectionTrainer``
  * ``_forward_for_tracing`` also emits the mask-coefficient branch (``cv4``) and the
    ``proto`` tensor -- a Detect-only tracing forward would leave both invisible to
    DepGraph, so torch-pruning would treat them as dead weight
  * ``assert_one2many_alive`` also checks ``cv4``, which ``Segment.fuse()`` nulls too

Every item here corresponds to a way ultralytics silently breaks a pruned model.
"""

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


class Fp32Trainer(SegmentationTrainer):
    """SegmentationTrainer that never writes half-precision weights.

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
    """Emit the raw head convolutions and the proto tensor, and nothing else.

    Torch-Pruning builds its dependency graph by actually running a forward pass and
    recording which tensor flows where.  The stock ``Segment.forward`` (which runs in
    eval mode, because TP's tracer calls ``model.eval()``) is a bad thing to trace:

      * ``forward_head`` does ``.view(bs, C, -1)`` then ``torch.cat(..., dim=-1)``.
        That cat concatenates P3/P4/P5 along the *anchor* axis, not the channel axis.
        TP's _ConcatOp is built for channel-wise concats and can build a wrong channel
        correspondence from it; the ``view`` also loses channel identity.
      * ``_inference`` -> ``dist2bbox`` adds decode arithmetic that says nothing about
        which channels must be pruned together, and ``Segment._inference`` then cats the
        mask coefficients onto the decoded boxes.

    SEGMENTATION-SPECIFIC: ``proto`` must be in the traced output.  It is a whole
    sub-network (Proto: conv, ConvTranspose2d, conv, conv) hanging off the P3 neck
    tensor, and any conv that no traced output depends on is invisible to DepGraph.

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
        # Proto26 consumes ALL THREE levels (it upsamples P4/P5 onto P3 and adds), while
        # the older Proto takes only x[0].  Passing the wrong one is not a type error --
        # Proto.forward would happily convolve the list's first element -- so branch on
        # the class, not on a try/except.
        outs.append(self.proto(x) if isinstance(self.proto, Proto26) else self.proto(x[0]))

        # Proto26.semseg is a training-only auxiliary head (Proto26.fuse() sets it to
        # None), and Proto26.forward returns it ONLY when self.training -- which it is
        # not, because torch-pruning traces in eval mode.  So DepGraph would never see
        # these convs, would never learn that their INPUT depends on the P3 feature, and
        # would leave their in_channels at the unpruned width.  The model then dies with
        # a shape error on the first fine-tuning batch, long after pruning "succeeded".
        # Recompute the fused feature and run semseg on it so the dependency is traced.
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
def assert_one2many_alive(model: nn.Module, where: str = "", check_semseg: bool = True) -> None:
    """Fail loudly if cv2/cv3/cv4 have been fused away.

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
    # Segment.fuse() is `self.cv2 = self.cv3 = self.cv4 = None` -- one more branch than
    # Detect.fuse(), and losing cv4 alone would cost every mask coefficient.
    missing = [n for n in ("cv2", "cv3", "cv4") if getattr(det, n, "absent") is None]
    # Segment26.fuse() also calls proto.fuse(), which is `self.semseg = None` -- the same
    # silent-destruction pattern one level down.  Losing it costs the auxiliary semantic
    # loss, so fine-tuning would proceed with a different objective than training did.
    # check_semseg=False for the export path, which drops semseg ON PURPOSE (it is a
    # training-only head).  Everywhere else a None here means something fused it away.
    if check_semseg and getattr(getattr(det, "proto", None), "semseg", "absent") is None:
        missing.append("proto.semseg")
    if missing:
        raise RuntimeError(
            f"one2many head ({'/'.join(missing)}) has been fused away{' at ' + where if where else ''}. "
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
