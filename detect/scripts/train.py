#!/usr/bin/env python
"""Train yolo26n on your own detection dataset.

    python scripts/train.py --data data.yaml --name mymodel

The result (runs/train/<name>/weights/best.pt) is the model to prune with prune.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse

import yaml
from ultralytics import YOLO

from yolo26_prune import Fp32Trainer

RECIPE = {
    "optimizer": "SGD",
    "lr0": 0.01,
    "lrf": 0.01,
    "warmup_epochs": 0.0,
    "mosaic": 0.0,
    "close_mosaic": 0,
    "scale": 0.2,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "seed": 0,
    "val": True,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.pt", help="COCO-pretrained start point")
    ap.add_argument("--data", required=True, help="dataset yaml (use absolute paths)")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0", help="GPU index, or cpu")
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default="runs/train")
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V",
                    help="extra ultralytics overrides, e.g. lr0=0.005")
    args = ap.parse_args()

    over = dict(RECIPE)
    over.update(data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
                workers=args.workers, device=args.device, name=args.name,
                project=str(Path(args.project).resolve()), exist_ok=True)
    for kv in args.set:
        k, _, v = kv.partition("=")
        over[k] = yaml.safe_load(v)

    YOLO(args.model).train(trainer=Fp32Trainer, **over)
    print(f"\nweights: {Path(over['project']) / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
