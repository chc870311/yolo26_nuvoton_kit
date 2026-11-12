"""ONE training recipe -- the baseline and every fine-tune use the identical dict.

Why one dict and not two: the baseline and the pruned points get subtracted from each
other, so any setting that differs between them shows up in the difference as if it were an
effect of pruning.  That already happened here once -- the baseline ran on ultralytics'
defaults (mosaic=1.0, scale=0.5) while every fine-tune ran with mosaic off, which put the
two on different input distributions and made "baseline minus pruned" partly a measure of
the augmentation change.

THERE IS NO EXCEPTION, lr0 included.  That is what Isomorphic Pruning's "recover under the
same protocol" argument actually asks for.

lr0 = 0.01 on both paths (the user's decision, 2026-09-13).  How it got here:

  * The first unified recipe used 0.001: the fine-tune was indifferent between 0.01 and
    0.001 on FP32 mAP (0.6947 vs 0.6963, phase 0 of run_prune_sweep.py), and the detection
    project's lr sweep had picked 0.001.  Both of those were judged on FP32.
  * Judged on what ships -- INT8 mask IoU after prune + fine-tune -- a root trained at 0.01
    beat one trained at 0.001 by +0.0081 (0.8670 vs 0.8589) with everything downstream
    identical, even though the 0.001 root had the HIGHER baseline FP32 mAP (0.7437 vs
    0.7414).  A second 0.01 root (150 ep, cosine) agreed at +0.0067.  RESULTS.md 5.8.1.
  * The user had predicted this from YOLOv8: a low lr can buy FP32 accuracy and cost INT8
    accuracy.  Choosing a learning rate on FP32 picks the wrong one.

Matched to the detection project where that does not conflict:

  lrf    = 0.01    what every one of their campaign runs actually used (their RECIPE
                   documented 0.1 while every script overrode it with --set lrf=0.01)
  cos_lr = False   ultralytics' default linear decay, which is what they ran

Note what `lrf` means: the final lr is lr0 * lrf, so both paths end at 1e-4.

WHAT IS NOT MEASURED ON THIS DATASET.  `scale=0.2` came from detection, where it stops
RandomPerspective.box_candidates' absolute 2-pixel gate from deleting shrunken small COCO
labels.  Hair covers ~32% of the frame, so that failure mode cannot occur here and 0.2 may
simply be leaving augmentation on the table.  It is identical on both paths, so it distorts
no comparison -- it is only possibly suboptimal for both.
"""

from __future__ import annotations

__all__ = ["RECIPE", "EPOCHS", "BASELINE_LR0", "FINETUNE_LR0", "recipe_for",
           "assert_uniform_recipe", "recipe_of"]

# One rate for both paths.  Kept as two names so recipe_for() still reads explicitly, and so
# a future divergence would have to be written down rather than happen by accident.
BASELINE_LR0 = 0.01
FINETUNE_LR0 = 0.01

# Both paths.  At lr0=0.01 the baseline peaked at epoch 71 of 150 and then declined, so 150
# was already past useful, and both viable fine-tune arms peaked at 48-55 of 100.  100 is
# detection's length and leaves headroom over both observed peaks.
EPOCHS = 100

RECIPE = {
    # 'auto' switches to AdamW below ~10k total iterations, which would silently mean runs of
    # different length use DIFFERENT optimizers.  Pin it.
    "optimizer": "SGD",
    "lrf": 0.01,
    "cos_lr": False,

    # No warmup on either path, and both have been checked at lr0=0.01: a baseline started
    # from COCO weights with no warmup showed no first-epoch spike (box_loss 0.816, then
    # 0.794 / 0.803), and a pruned fine-tune at 0.01 without warmup recovered as well as one
    # at 0.001 (phase 0, 0.6947 vs 0.6963).  Round 2026-09-13 re-measures warmup=3 at 0.01,
    # since high learning rates are exactly what warmup exists for.
    "warmup_epochs": 0.0,

    # mosaic off, from detection and on its own merits: four images packed into a 320 canvas
    # shrink everything, which hurts at low resolution, and the mosaic loader is CPU-bound.
    # Nothing about a single large-region class wants it either -- one class filling ~32% of the frame has no
    # small-object regime for mosaic to help with.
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
# Every pruning experiment must be rooted in a baseline trained with THIS recipe, and every
# fine-tune must use it too.  No exceptions, and no inherited checkpoints.
#
# This is checked in code because documentation did not hold.  Over this project's history
# the root baseline was silently retrained four times -- ultralytics' defaults (mosaic on),
# then mosaic off with warmup, then cosine decay, then lr0=0.01 -- and each time a sweep was
# already running against the previous one.  A pruning curve is a difference against its
# root, so a root trained under different settings makes every point on the curve partly a
# measurement of that difference.  A stale .pt on disk looks exactly like a fresh one.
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
            "  (scripts/run_baseline.sh) or, if the recipe itself changed on purpose, redo\n"
            "  the runs that depended on the old one."
        )
