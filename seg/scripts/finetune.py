#!/usr/bin/env python
"""Fine-tune a pruned (or plain) YOLO26-seg checkpoint.  Checkpoints are saved in FP32.

    python scripts/finetune.py --ckpt pruned.pt --data <dataset.yaml> --name <run> \
        [--distill <unpruned teacher.pt>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolo26_seg import PrunedSegmentationTrainer, recipe_for, require_free_disk
from yolo26_seg.recipe import EPOCHS
from yolo26_seg.patches import attach_distill_anneal

# Same recipe as train.py; see yolo26_seg/recipe.py.
RECIPE = {**recipe_for("finetune"), "plots": False,
          "save_json": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True,
                    help="dataset yaml with absolute paths")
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
                    help="teacher checkpoint, normally the unpruned model the student was "
                         "pruned from; it must use the same activation")
    ap.add_argument("--dis", type=float, default=6.0, help="initial distillation weight")
    ap.add_argument("--dis-end", type=float, default=0.0, help="final distillation weight")
    ap.add_argument("--dis-power", type=float, default=1.0,
                    help="1 = linear decay; higher holds the teacher's influence longer")
    ap.add_argument("--no-anneal", action="store_true", help="keep the distill weight constant")
    args = ap.parse_args()

    require_free_disk(args.project, need_gib=20)

    # Absolute, because ultralytics resolves a relative project against its own runs_dir.
    project = str(Path(args.project).resolve())

    over = dict(RECIPE)
    over.update(
        model=str(args.ckpt), data=args.data, imgsz=args.imgsz, epochs=args.epochs,
        batch=args.batch, workers=args.workers, device=args.device,
        cache=(args.cache or False), project=project, name=args.name, exist_ok=True,
        close_mosaic=0,          # mosaic is off (see RECIPE)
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

    # ultralytics seeds the dataloader shuffle from a constant plus RANK, so `seed` alone
    # does not change the data order.  Offset RANK in that module to make it depend on seed.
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
