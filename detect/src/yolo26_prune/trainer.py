"""Trainer that hands ultralytics a pre-built pruned nn.Module."""

from __future__ import annotations

from ultralytics.nn.tasks import load_checkpoint

from .patches import Fp32Trainer, assert_one2many_alive

__all__ = ["PrunedDetectionTrainer"]


class PrunedDetectionTrainer(Fp32Trainer):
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
        assert_one2many_alive(model, where="PrunedDetectionTrainer.get_model")
        model.train()
        for p in model.parameters():
            p.requires_grad_(True)
        model.args = self.args
        return model
