"""ONE training recipe -- the baseline (train.py) and every fine-tune (finetune.py) use the
identical dict.

Why one dict and not two: a pruned model is compared against the baseline it was pruned from,
so any setting that differs between them shows up in that comparison as if it were an effect
of pruning.  No exception, lr0 included (0.01 on both paths).

Matched to detect/:

  lrf    = 0.01    the final lr is lr0 * lrf, so both paths end at 1e-4
  cos_lr = False   ultralytics' default linear decay

`scale=0.2` comes from detect/, where it stops RandomPerspective.box_candidates' absolute
2-pixel gate from deleting shrunken small labels.  If your objects are large that failure mode
cannot occur and you may want more scale augmentation; change it here so both paths move
together.
"""

from __future__ import annotations

__all__ = ["RECIPE", "EPOCHS", "BASELINE_LR0", "FINETUNE_LR0", "recipe_for"]

# One rate for both paths.  Kept as two names so recipe_for() still reads explicitly, and so
# a future divergence would have to be written down rather than happen by accident.
BASELINE_LR0 = 0.01
FINETUNE_LR0 = 0.01

# Both paths.
EPOCHS = 100

RECIPE = {
    # 'auto' switches to AdamW below ~10k total iterations, which would silently mean runs of
    # different length use DIFFERENT optimizers.  Pin it.
    "optimizer": "SGD",
    "lrf": 0.01,
    "cos_lr": False,

    # No warmup on either path.
    "warmup_epochs": 0.0,

    # mosaic off (as in detect/): four images packed into a 320 canvas shrink everything,
    # which hurts at low resolution, and the mosaic loader is CPU-bound.
    "mosaic": 0.0,
    "close_mosaic": 0,        # 0, not 10: leaving 10 implies mosaic ran at all
    "scale": 0.2,
    "mixup": 0.0,
    "copy_paste": 0.0,

    "deterministic": True,
    "seed": 0,
    "val": True,
}


def recipe_for(kind: str) -> dict:
    """Return the recipe.  `kind` is 'baseline' or 'finetune'; they are currently identical."""
    lr0 = {"baseline": BASELINE_LR0, "finetune": FINETUNE_LR0}
    if kind not in lr0:
        raise ValueError(f"kind must be 'baseline' or 'finetune', got {kind!r}")
    return {**RECIPE, "lr0": lr0[kind]}
