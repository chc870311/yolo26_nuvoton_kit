#!/usr/bin/env python
"""Validate a checkpoint at the given imgsz and report COCO AP, including small / medium / large.

    python scripts/evaluate.py --weights best.pt --anno instances_val2017.json --imgsz 320

Validation uses square inputs (rect=False) to match the device. The predictions are scored
with faster-coco-eval, so ``--score-only`` can also score a predictions file from
eval_tflite.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Import yolo26_prune from this repo's src/ rather than from any installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import os
from pathlib import Path

import yolo26_prune  # noqa: F401  -- registers C3k2_v2 etc. for unpickling

ANNO = Path(os.environ.get("COCO_ANNO", "")) if os.environ.get("COCO_ANNO") else None
# Absolute, otherwise ultralytics prepends its own runs_dir.
RUNS = Path(os.environ.get("YOLO26_RUNS", "runs/val")).resolve()
STAT_KEYS = ("AP_all", "AP_50", "AP_75", "AP_small", "AP_medium", "AP_large")


def score_predictions(pred_json: Path, anno_json: Path | None = ANNO) -> dict[str, float]:
    """Run faster-coco-eval on a COCO-format predictions file."""
    assert anno_json is not None, (
        "no annotation file: pass --anno (COCO-format json) or set COCO_ANNO")
    assert Path(anno_json).is_file(), f"annotation file not found: {anno_json}"

    from faster_coco_eval import COCO, COCOeval_faster

    anno = COCO(str(anno_json))
    pred = anno.loadRes(str(pred_json))
    ev = COCOeval_faster(anno, pred, iouType="bbox", print_function=lambda *a, **k: None)

    have = {int(d["image_id"]) for d in json.loads(pred_json.read_text())}
    # Only images with predictions are scored, so refuse a predictions file that covers
    # noticeably fewer images than the annotations (an unfinished run).
    n_anno = len(anno.imgs)
    assert len(have) >= 0.99 * n_anno, (
        f"{pred_json} covers only {len(have)}/{n_anno} images ({len(have)/n_anno:.1%}). "
        "The run did not finish -- check its log for CUDA OOM. Refusing to report AP over a "
        "subset, which would silently look like a valid but much lower score."
    )
    ev.params.imgIds = sorted(have)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {k: float(ev.stats_as_dict[k]) for k in STAT_KEYS}


def run_name(weights: str, imgsz: int) -> str:
    """Output directory name for a checkpoint, including its run directory name
    (every run's checkpoint is called best.pt, so the file name alone is not unique).
    """
    p = Path(weights)
    run = p.parent.parent.name if p.parent.name == "weights" else p.parent.name
    return f"{run}_{p.stem}_{imgsz}" if run else f"{p.stem}_{imgsz}"


def run_val(weights: str, data: str, imgsz: int, batch: int, device: str,
            name: str | None = None) -> Path:
    from ultralytics import YOLO

    name = name or run_name(weights, imgsz)
    YOLO(weights).val(
        data=data, imgsz=imgsz, rect=False, save_json=True, batch=batch, device=device,
        plots=False, verbose=False, project=str(RUNS), name=name, exist_ok=True,
    )
    pred = RUNS / name / "predictions.json"
    assert pred.is_file(), f"predictions.json not written to {pred}"
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="checkpoint to validate (not needed with --score-only)")
    ap.add_argument("--data", default="configs/coco.yaml")
    ap.add_argument("--anno", default=os.environ.get("COCO_ANNO"),
                    help="COCO-format annotation json (e.g. instances_val2017.json); "
                         "required, or set COCO_ANNO")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[320])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=None, help="append one JSON line per run")
    ap.add_argument("--name", default=None, help="explicit output directory name")
    ap.add_argument("--score-only", default=None,
                    help="skip inference and score an existing predictions.json")
    args = ap.parse_args()
    if not args.score_only and not args.weights:
        ap.error("--weights is required unless --score-only is given")

    rows = {}
    if args.score_only:
        rows["(given)"] = score_predictions(Path(args.score_only), args.anno)
    else:
        for sz in args.imgsz:
            rows[sz] = score_predictions(run_val(
                args.weights, args.data, sz, args.batch, args.device,
                name=f"{args.name}_{sz}" if args.name else None), args.anno)

    hdr = f"{'imgsz':>7} " + " ".join(f"{k:>10}" for k in STAT_KEYS)
    print(f"\n===== {args.weights or args.score_only} =====")
    print(hdr)
    print("-" * len(hdr))
    for sz, r in rows.items():
        print(f"{sz!s:>7} " + " ".join(f"{r[k]:>10.4f}" for k in STAT_KEYS))

    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps({"weights": args.weights, "name": args.name,
                                "results": rows}) + "\n")


if __name__ == "__main__":
    main()
