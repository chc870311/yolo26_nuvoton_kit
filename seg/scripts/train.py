#!/usr/bin/env python
"""Train yolo26n-seg on the the dataset.

Runs in the training env (yolo26_prune), on THIS PROJECT'S GPUs ONLY -- the two RTX 2080 Ti
(user's allocation, 2026-09-12), addressed by UUID (see CLAUDE.md).  Run standalone it pins
the first of them itself; a caller that sets CUDA_VISIBLE_DEVICES wins, which is how the
queue scripts put one job on each card.  Both RTX 3090 Ti belong to the detection project.

Starts from COCO-pretrained yolo26n-seg.pt.  Note this is a DIFFERENT architecture from
the checkpoint the customer supplied (theirs is yolov8n-seg): YOLO26 brings reg_max=1,
C3k2/C2PSA blocks and an end2end NMS-free head, which is what makes the detection
project's whole pruning and export toolchain reusable here.  So `seg192` is not a
like-for-like replication of the customer's run -- it is "our architecture at their
resolution", and the comparison against their checkpoint has two variables in it.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Pin the GPU before torch initializes CUDA.  Index would be wrong: a fourth card sits on
# the PCI bus ahead of ours but is invisible to the driver, and any driver reload can
# renumber the rest.  The UUID cannot move.
GPU_UUID = "GPU-d3c7f820-a559-ae42-c49c-d25d794f2e2e"        # RTX 2080 Ti, PCI 21:00.0 (seg's first card)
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
    # Doing it here would be silently discarded when ultralytics rebuilds the head for nc=1.
    ActSwapTrainer.act = args.act

    # ONE recipe, shared with finetune.py; lr0 is the only intentional difference.
    # See yolo26_seg/recipe.py for why, and for what in it is inherited rather than measured.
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

    # yaml.safe_load, not eval() on a digit test: the old version left `cos_lr=True` as the
    # STRING "True", which is truthy but is not the boolean ultralytics writes to args.yaml,
    # so an override could silently not be the thing you asked for.  Same parser finetune.py
    # uses for --set, so the two behave alike.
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

    # Report the two numbers this project actually cares about.  Mask mAP is the one that
    # matters: the single-class set we measured on is a large region (32% of frame), so box mAP will look easy and flat
    # while the boundary quality -- which is what the customer sees -- lives in the mask.
    rd = getattr(results, "results_dict", {})
    print("\n== final ==")
    for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/mAP50(M)", "metrics/mAP50-95(M)"):
        if k in rd:
            print(f"  {k:<22} {rd[k]:.4f}")
    print(f"  weights: {Path(args.project) / name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
