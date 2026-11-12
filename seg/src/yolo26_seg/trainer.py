"""Trainers that hand ultralytics a model it did not build itself.

Copied from the detection project (yolo26_prune/src/yolo26_prune/trainer.py); the base
class is now SegmentationTrainer via Fp32Trainer, and ActSwapTrainer is new.
"""

from __future__ import annotations

from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER

from .patches import Fp32Trainer, assert_one2many_alive

__all__ = ["PrunedSegmentationTrainer", "ActSwapTrainer"]


class PrunedSegmentationTrainer(Fp32Trainer):
    """Feeds a pruned checkpoint straight into training, bypassing yaml reconstruction.

    A pruned model has no matching yaml -- every layer width was changed -- so the normal
    "build from yaml, then load weights" path would silently rebuild the model at its
    ORIGINAL widths.  ``BaseTrainer.setup_model()`` early-returns on an ``nn.Module``, but
    in 8.4.x ``Model.train()`` overwrites ``trainer.model`` with ``get_model(...)`` first::

        self.trainer.model = self.trainer.get_model(weights=weights, cfg=self.model.yaml)

    so ``get_model`` is the one hook both code paths funnel through.

    Drive it directly (``PrunedDetectionTrainer(overrides=...).train()``) rather than
    through ``YOLO(...).train(trainer=...)``: the YOLO wrapper loads the checkpoint on
    construction and again after training, and merges the checkpoint's stored imgsz/data
    into your overrides by rules that are easy to get wrong.
    """

    def get_model(self, cfg=None, weights=None, verbose=True):
        model, _ = load_checkpoint(self.model)   # restores args / pt_path / task / stride / inplace
        assert_one2many_alive(model, where="PrunedSegmentationTrainer.get_model")
        model.train()
        for p in model.parameters():
            p.requires_grad_(True)
        model.args = self.args
        return model


class ActSwapTrainer(Fp32Trainer):
    """Fp32Trainer that swaps the activation AFTER ultralytics rebuilds the model.

    Swapping on the YOLO object before calling ``.train()`` does nothing.  The single-class
    dataset is nc=1 while the COCO checkpoint is nc=80, so ``Model.train()`` runs::

        self.trainer.model = self.trainer.get_model(weights=self.model, cfg=self.model.yaml)

    and ``SegmentationTrainer.get_model`` builds a fresh ``SegmentationModel`` from the
    YAML -- which specifies SiLU -- then loads the weights into it.  Every nn.Hardswish
    installed beforehand is discarded, silently, and training proceeds with SiLU while
    the log says otherwise.  So the swap has to happen here, on the rebuilt module.

    Set the activation with ``ActSwapTrainer.act = "hardswish"`` (or pass ``act`` in
    overrides) before constructing the trainer.
    """

    act: str | None = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        kind = self.act or getattr(self.args, "act", None)
        if kind:
            from .activations import count_activations, swap_silu_to

            n = swap_silu_to(model, kind)
            assert n > 0, f"no SiLU found to swap to {kind}"
            LOGGER.info(f"activation: {n} x SiLU -> {kind}; now {count_activations(model)}")
        return model
