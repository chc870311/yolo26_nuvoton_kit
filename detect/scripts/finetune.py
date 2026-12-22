#!/usr/bin/env python
"""Fine-tune a pruned (or plain) YOLO26 checkpoint, optionally with distillation.

    python scripts/finetune.py --ckpt pruned.pt --data data.yaml --name ft1

Uses ``PrunedDetectionTrainer`` directly so the checkpoint's stored imgsz and data do not
override the command-line values. Outputs go to <project>/<name>/ as with ultralytics.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Import yolo26_prune from this repo's src/ rather than from any installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
from pathlib import Path

import yaml

from yolo26_prune import PrunedDetectionTrainer, attach_distill_anneal

# Fine-tuning defaults: low learning rate, no warmup, and mild augmentation so small
# objects are not shrunk below the minimum label size at 320.
RECIPE = {
    "optimizer": "SGD",
    "lr0": 0.001,
    "lrf": 0.01,              # final LR = lr0 * lrf
    "warmup_epochs": 0.0,
    "mosaic": 0.0,
    "scale": 0.2,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "deterministic": False,
    "seed": 0,
    "val": True,
    "plots": False,
    "save_json": False,       # use scripts/evaluate.py for COCO scoring
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="configs/coco.yaml")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="", help="'' | ram | disk")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default="runs/train")  # resolved to absolute below
    ap.add_argument("--cfg", default=None, help="yaml of extra overrides")
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V", help="ad-hoc overrides")
    ap.add_argument("--distill", default=None,
                    help="teacher checkpoint for distillation, normally the unpruned model; "
                         "teacher and student must use the same activation")
    ap.add_argument("--dis", type=float, default=6.0, help="initial distillation weight")
    ap.add_argument("--dis-end", type=float, default=0.0, help="final distillation weight")
    ap.add_argument("--dis-power", type=float, default=1.0,
                    help="1 = linear decay; higher holds the teacher's influence longer")
    ap.add_argument("--no-anneal", action="store_true", help="keep the distill weight constant")
    args = ap.parse_args()

    # Absolute, otherwise ultralytics prepends its own runs_dir.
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

    print("overrides:")
    for k in sorted(over):
        print(f"  {k:16} {over[k]}")

    # ultralytics seeds the DataLoader from a constant plus RANK, ignoring `seed`; offset
    # RANK by the seed so different seeds give different data order. seed=0 is a no-op.
    import ultralytics.data.build as _build
    _build.RANK = _build.RANK + int(over.get("seed", 0) or 0)

    trainer = PrunedDetectionTrainer(overrides=over)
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
