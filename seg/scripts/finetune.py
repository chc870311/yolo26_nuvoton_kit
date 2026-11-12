#!/usr/bin/env python
"""Fine-tune a pruned (or plain) YOLO26-seg checkpoint.

Copied from the detection project (yolo26_prune/scripts/finetune.py).

Drives ``PrunedSegmentationTrainer`` directly rather than going through ``YOLO(...).train()``:
the wrapper loads the checkpoint on construction and again after training, and silently
merges the checkpoint's stored ``imgsz``/``data`` into your overrides.  With a pruned model
every extra unpickle is another chance to fail, and a silently-substituted imgsz would
invalidate the whole comparison.

Everything the trainer writes (``best.pt``, ``results.csv``, plots) lands in
``trainer.save_dir`` exactly as usual.  Checkpoints stay FP32 -- see
``yolo26_seg.patches.no_half``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Pin a GPU before torch initializes CUDA.  setdefault, not assignment: run_prune_sweep.py
# hands each parallel job its own card through the environment, and that must win.  Run
# standalone, this falls back to seg's first RTX 2080 Ti.  UUID, not index -- a fourth card sits on
# the PCI bus ahead of ours but is invisible to the driver, and any driver reload can
# renumber the rest (see CLAUDE.md).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "GPU-d3c7f820-a559-ae42-c49c-d25d794f2e2e")

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolo26_seg import PrunedSegmentationTrainer, recipe_for, require_free_disk
from yolo26_seg.recipe import EPOCHS
from yolo26_seg.patches import attach_distill_anneal

# Corrected recipe.  The stock defaults restart a converged checkpoint at lr0=0.01 with a
# 3-epoch warmup, which is a partial retrain, not a fine-tune -- that alone can land below
# the starting point.  `scale` is lowered because RandomPerspective.box_candidates uses an
# ABSOLUTE 2-pixel threshold: at imgsz=320 an object that was 8 px at 640 becomes 4 px, and
# scale=0.5 can shrink it to 2 px, at which point the label is DELETED and that location is
# trained as background.  Note close_mosaic does NOT turn scale off.
# The recipe now lives in yolo26_seg/recipe.py and is SHARED with the baseline, so the two
# cannot drift apart -- see that module for why, and for the one setting (lr0) that differs
# on purpose.  Previously this file carried its own copy, tuned on COCO, and the baseline ran
# on ultralytics' defaults; the resulting augmentation mismatch was folded into every
# "baseline minus pruned" difference.
RECIPE = {**recipe_for("finetune"), "plots": False,
          "save_json": False}      # scored separately, at a fixed imgsz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True,
                    help="dataset yaml with ABSOLUTE paths")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="", help="'' | ram | disk")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default="runs/train")  # resolved to absolute below
    ap.add_argument("--cfg", default=None, help="yaml of extra overrides")
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V", help="ad-hoc overrides")
    ap.add_argument("--distill", default=None,
                    help="teacher checkpoint; use the UNPRUNED yolo26n (same architecture, "
                         "near-identical neck widths so the projector is close to identity, "
                         "and it is the function the pruned student is trying to recover). "
                         "Teacher and student must share the activation.")
    ap.add_argument("--dis", type=float, default=6.0, help="initial distillation weight")
    ap.add_argument("--dis-end", type=float, default=0.0, help="final distillation weight")
    ap.add_argument("--dis-power", type=float, default=1.0,
                    help="1 = linear decay; higher holds the teacher's influence longer")
    ap.add_argument("--no-anneal", action="store_true", help="keep the distill weight constant")
    args = ap.parse_args()

    require_free_disk(args.project, need_gib=20)

    # Absolute, or ultralytics prepends SETTINGS['runs_dir'] and you get runs/detect/runs/train/...
    project = str(Path(args.project).resolve())

    over = dict(RECIPE)
    over.update(
        model=str(args.ckpt), data=args.data, imgsz=args.imgsz, epochs=args.epochs,
        batch=args.batch, workers=args.workers, device=args.device,
        cache=(args.cache or False), project=project, name=args.name, exist_ok=True,
        close_mosaic=0,          # mosaic is off from the start (see RECIPE)
    )
    if args.distill:
        over["distill_model"] = args.distill
        over["dis"] = args.dis

    if args.cfg:
        over.update(yaml.safe_load(Path(args.cfg).read_text()) or {})
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            v = yaml.safe_load(v)
        except Exception:
            pass
        over[k] = v

    # args.seed does not move a fine-tune on its own: ultralytics seeds the dataloader's shuffle
    # generator with a hardcoded constant (data/build.py: 6148914691236517205 + RANK), and a
    # fine-tune loads its weights instead of initializing them -- so seeds 0/1/2 used to give
    # results identical to four decimals (RESULTS.md 5.2).  RANK in that module feeds nothing
    # but that one seed (checked on ultralytics 8.4.121), so offsetting it by the seed makes the
    # data order -- and the worker augmentation streams derived from it -- depend on the seed,
    # while seed 0 leaves it untouched and reproduces every earlier run exactly.
    seed = int(over.get("seed", 0) or 0)
    if seed:
        import ultralytics.data.build as _ubuild
        _ubuild.RANK = _ubuild.RANK + seed
        print(f"dataloader generator reseeded: RANK offset +{seed}")

    print("overrides:")
    for k in sorted(over):
        print(f"  {k:16} {over[k]}")

    trainer = PrunedSegmentationTrainer(overrides=over)
    if args.distill and not args.no_anneal:
        attach_distill_anneal(trainer, dis0=args.dis, dis_end=args.dis_end, power=args.dis_power)
        print(f"distill: teacher={args.distill}  dis {args.dis} -> {args.dis_end} "
              f"(power={args.dis_power})")
    elif args.distill:
        print(f"distill: teacher={args.distill}  dis={args.dis} (constant)")
    trainer.train()
    print(f"\nbest: {trainer.best}")
    print(f"last: {trainer.last}")


if __name__ == "__main__":
    main()
