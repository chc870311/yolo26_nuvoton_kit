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

__all__ = ["RECIPE", "EPOCHS", "BASELINE_LR0", "FINETUNE_LR0", "recipe_for",
           "assert_uniform_recipe", "recipe_of"]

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


# ======================================================================================
# THE RULE, enforced rather than documented
# ======================================================================================
# Pruning must start from a baseline trained with THIS recipe, and every fine-tune uses it
# too.  Checked in code (prune.py calls assert_uniform_recipe) because a baseline trained
# under other settings looks exactly like a correct one on disk.
#
# Checked keys are RECIPE's plus `epochs`.  Only checkpoints carrying ultralytics-style
# train_args are checked; a pruned checkpoint written by prune.py carries its own small dict
# and is skipped, since it inherits conformance from whatever it was pruned from.

_CHECK_EXTRA = ("epochs",)


def recipe_of(ckpt_path) -> dict | None:
    """Read the ultralytics train_args out of a checkpoint, or None if it has none."""
    import torch

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    args = ck.get("train_args")
    if not isinstance(args, dict) or "lr0" not in args:
        return None                     # pruned checkpoint, or not a training output
    return args


def assert_uniform_recipe(ckpt_path, epochs: int = EPOCHS, where: str = "") -> None:
    """Refuse to proceed unless `ckpt_path` was trained with the uniform recipe.

    Raises SystemExit with the exact mismatches, so the message says what to fix rather
    than just that something is wrong.
    """
    args = recipe_of(ckpt_path)
    if args is None:
        return                          # not a root baseline; nothing to check here

    want = {**RECIPE, "lr0": BASELINE_LR0, **{k: v for k, v in (("epochs", epochs),)}}
    bad = {k: (args.get(k), v) for k, v in want.items() if args.get(k) != v}
    if bad:
        lines = "\n".join(f"    {k:<16} checkpoint={got!r}   recipe wants {exp!r}"
                          for k, (got, exp) in sorted(bad.items()))
        raise SystemExit(
            f"REFUSING TO PRUNE{' at ' + where if where else ''}: "
            f"{ckpt_path} was NOT trained with the uniform recipe.\n"
            f"{lines}\n"
            "  Every pruning experiment has to be rooted in a baseline trained with this\n"
            "  recipe -- a curve is a difference against its root, so a root trained under\n"
            "  other settings puts that difference into every point. Retrain the baseline\n"
            "  (scripts/train.py, step 1 of HANDOVER_ROUTE_B.md) or, if the recipe itself\n"
            "  changed on purpose, redo the runs that depended on the old one."
        )
