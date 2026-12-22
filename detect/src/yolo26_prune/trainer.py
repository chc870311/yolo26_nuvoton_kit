"""Trainer that hands ultralytics a pre-built pruned nn.Module."""

from __future__ import annotations

from ultralytics.nn.tasks import load_checkpoint

from .patches import Fp32Trainer, assert_one2many_alive

__all__ = ["PrunedDetectionTrainer"]


class PrunedDetectionTrainer(Fp32Trainer):
    """Trains a pruned checkpoint as-is instead of rebuilding the model from yaml
    (a pruned model's layer widths no longer match its yaml).

    Use it directly: ``PrunedDetectionTrainer(overrides=...).train()``.
    """

    def get_model(self, cfg=None, weights=None, verbose=True):
        model, _ = load_checkpoint(self.model)   # restores args / pt_path / task / stride / inplace
        assert_one2many_alive(model, where="PrunedDetectionTrainer.get_model")
        model.train()
        for p in model.parameters():
            p.requires_grad_(True)
        model.args = self.args
        return model
