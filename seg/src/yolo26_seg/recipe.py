"""Training recipe shared by train.py and finetune.py.

Both use the same settings so a pruned model can be compared fairly with its baseline.
Change values here so both paths move together.
"""

from __future__ import annotations

__all__ = ["RECIPE", "EPOCHS", "BASELINE_LR0", "FINETUNE_LR0", "recipe_for"]

BASELINE_LR0 = 0.01
FINETUNE_LR0 = 0.01

EPOCHS = 100

RECIPE = {
    # Pinned: 'auto' picks a different optimizer depending on run length.
    "optimizer": "SGD",
    "lrf": 0.01,
    "cos_lr": False,

    "warmup_epochs": 0.0,

    # Mosaic shrinks objects, which hurts at low resolution.
    "mosaic": 0.0,
    "close_mosaic": 0,
    "scale": 0.2,             # low, so small objects are not shrunk below the label filter
    "mixup": 0.0,
    "copy_paste": 0.0,

    "deterministic": True,
    "seed": 0,
    "val": True,
}


def recipe_for(kind: str) -> dict:
    """Return the recipe for `kind` ('baseline' or 'finetune')."""
    lr0 = {"baseline": BASELINE_LR0, "finetune": FINETUNE_LR0}
    if kind not in lr0:
        raise ValueError(f"kind must be 'baseline' or 'finetune', got {kind!r}")
    return {**RECIPE, "lr0": lr0[kind]}
