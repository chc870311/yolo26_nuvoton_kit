"""Segmentation trainers for pruned checkpoints and swapped activations."""

from __future__ import annotations

from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER

from .patches import Fp32Trainer, assert_one2many_alive

__all__ = ["PrunedSegmentationTrainer", "ActSwapTrainer"]


class PrunedSegmentationTrainer(Fp32Trainer):
    """Trains a pruned checkpoint as-is, instead of rebuilding it from yaml.

    A pruned model's layer widths no longer match its yaml, so ``get_model`` loads the
    checkpoint module directly.  Use it as ``PrunedSegmentationTrainer(overrides=...).train()``.
    """

    def get_model(self, cfg=None, weights=None, verbose=True):
        model, _ = load_checkpoint(self.model)
        assert_one2many_alive(model, where="PrunedSegmentationTrainer.get_model")
        model.train()
        for p in model.parameters():
            p.requires_grad_(True)
        model.args = self.args
        return model


class ActSwapTrainer(Fp32Trainer):
    """Fp32Trainer that swaps the activation after ultralytics builds the model.

    ultralytics rebuilds the model from yaml at the start of training, so a swap made
    beforehand would be lost.  Set ``ActSwapTrainer.act = "hardswish"`` (or pass ``act``
    in overrides) before constructing the trainer.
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
