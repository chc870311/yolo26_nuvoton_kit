#!/usr/bin/env python
"""Train yolo26n-seg on your dataset, starting from COCO-pretrained yolo26n-seg.pt.

    python scripts/train.py --data <dataset.yaml> [--act hardswish]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml
from ultralytics import YOLO

from yolo26_seg import ActSwapTrainer, count_activations, recipe_for, require_free_disk
from yolo26_seg.recipe import EPOCHS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n-seg.pt",
                    help="COCO-pretrained start point")
    ap.add_argument("--data", required=True,
                    help="dataset yaml with absolute paths")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--act", default=None, choices=["hardswish", "relu6", "relu", "tanh", "leakyrelu"],
                    help="replace SiLU with this activation before training")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--name", default=None)
    # Absolute, because ultralytics resolves a relative project against its own runs_dir.
    ap.add_argument("--project", default=str(Path(__file__).resolve().parents[1] / "runs/train"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="0", help="GPU index, or cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra ultralytics args as key=value")
    args = ap.parse_args()

    require_free_disk(args.project, need_gib=20)

    name = args.name or f"seg{args.imgsz}_{args.act or 'silu'}_e{args.epochs}"
    model = YOLO(args.model)

    # The swap is applied inside the trainer, after ultralytics builds the model.
    ActSwapTrainer.act = args.act

    # Same recipe as finetune.py; see yolo26_seg/recipe.py.
    overrides = dict(
        **recipe_for("baseline"),
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=name,
        exist_ok=False,
        device=args.device,
        plots=True,
    )
    if args.seed != 0:
        overrides["seed"] = args.seed

    # Parse values with yaml so `cos_lr=True` becomes a boolean, not a string.
    for kv in args.extra:
        k, _, v = kv.partition("=")
        try:
            overrides[k] = yaml.safe_load(v)
        except Exception:
            overrides[k] = v

    print(f"run: {args.project}/{name}")
    for k, v in overrides.items():
        print(f"  {k}={v}")

    # ActSwapTrainer also keeps checkpoints in FP32.
    results = model.train(trainer=ActSwapTrainer, **overrides)

    # Box (B) and mask (M) mAP.
    rd = getattr(results, "results_dict", {})
    print("\n== final ==")
    for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/mAP50(M)", "metrics/mAP50-95(M)"):
        if k in rd:
            print(f"  {k:<22} {rd[k]:.4f}")
    print(f"  weights: {Path(args.project) / name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
