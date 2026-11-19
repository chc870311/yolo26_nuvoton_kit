#!/usr/bin/env python
"""Train yolo26n-seg on your dataset.

Runs in the training env (yolo26_prune).  Starts from COCO-pretrained yolo26n-seg.pt.

⚠️ GPU selection: if CUDA_VISIBLE_DEVICES is not set, this script falls back to a hard-coded
device UUID from the development machine (GPU_UUID below), which will not exist on yours.
Set CUDA_VISIBLE_DEVICES yourself before running, e.g. ``CUDA_VISIBLE_DEVICES=0 python
scripts/train.py ...``.  Exactly one GPU must be visible.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# CUDA_VISIBLE_DEVICES must be set before torch initializes CUDA.  A value you set wins;
# otherwise this falls back to the development machine's GPU UUID, which will not match
# yours -- set CUDA_VISIBLE_DEVICES (e.g. =0) before running.
GPU_UUID = "GPU-d3c7f820-a559-ae42-c49c-d25d794f2e2e"        # development machine's GPU
os.environ.setdefault("CUDA_VISIBLE_DEVICES", GPU_UUID)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import yaml
from ultralytics import YOLO

from yolo26_seg import ActSwapTrainer, count_activations, recipe_for, require_free_disk
from yolo26_seg.recipe import EPOCHS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n-seg.pt",
                    help="COCO-pretrained start point")
    ap.add_argument("--data", required=True,
                    help="dataset yaml with ABSOLUTE paths (ultralytics resolves "
                         "relative ones against its own cwd, which silently finds "
                         "nothing)")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--act", default=None, choices=["hardswish", "relu6", "relu", "tanh", "leakyrelu"],
                    help="swap SiLU before training, so the weights are actually LEARNED "
                         "with the deployed activation")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--name", default=None)
    # Absolute: ultralytics resolves a relative `project` against its own settings
    # runs_dir, which lands the run in runs/segment/runs/train/<name> instead of where
    # you asked for it.
    ap.add_argument("--project", default=str(Path(__file__).resolve().parents[1] / "runs/train"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra ultralytics args as key=value")
    args = ap.parse_args()

    require_free_disk(args.project, need_gib=20)

    assert torch.cuda.is_available(), "no CUDA device visible -- check the GPU UUID"
    assert torch.cuda.device_count() == 1, (
        f"expected exactly 1 visible GPU, got {torch.cuda.device_count()}; "
        "this project must not touch the detection project's cards"
    )
    print(f"GPU: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)")

    name = args.name or f"seg{args.imgsz}_{args.act or 'silu'}_e{args.epochs}"
    model = YOLO(args.model)

    # The activation swap has to happen inside get_model -- see ActSwapTrainer's docstring.
    # Doing it here would be silently discarded when ultralytics rebuilds the model.
    ActSwapTrainer.act = args.act

    # ONE recipe, shared with finetune.py.  See yolo26_seg/recipe.py.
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
        device=0,                 # index 0 *within* the CUDA_VISIBLE_DEVICES mask above
        plots=True,
    )
    if args.seed != 0:
        overrides["seed"] = args.seed

    # yaml.safe_load, so `cos_lr=True` becomes the boolean True rather than the truthy
    # STRING "True" (which ultralytics would not treat as the same value).  Same parser
    # finetune.py uses for --set, so the two behave alike.
    for kv in args.extra:
        k, _, v = kv.partition("=")
        try:
            overrides[k] = yaml.safe_load(v)
        except Exception:
            overrides[k] = v

    print(f"run: {args.project}/{name}")
    for k, v in overrides.items():
        print(f"  {k}={v}")

    # trainer=ActSwapTrainer also brings Fp32Trainer, which is what keeps every
    # checkpoint on disk in FP32 (ultralytics halves in save_model AND strip_optimizer).
    results = model.train(trainer=ActSwapTrainer, **overrides)

    # Box and mask mAP.  For segmentation watch the mask numbers: on large objects box mAP
    # looks easy and flat, while boundary quality only shows up in the mask.
    rd = getattr(results, "results_dict", {})
    print("\n== final ==")
    for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/mAP50(M)", "metrics/mAP50-95(M)"):
        if k in rd:
            print(f"  {k:<22} {rd[k]:.4f}")
    print(f"  weights: {Path(args.project) / name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
