#!/usr/bin/env python
"""Validate a checkpoint at an EXPLICIT imgsz and report AP small / medium / large.

Two ultralytics behaviours make a naive ``model.val()`` misleading here:

  * ``Model._reset_ckpt_args`` keeps ``imgsz`` from the checkpoint, so ``val()`` silently
    re-uses the resolution the model was trained at.  We always pass imgsz explicitly.
  * ``val`` forces ``rect=True`` (letterboxed, variable aspect).  The device feeds a fixed
    square tensor, so we pass ``rect=False`` to match deployment.

And one gotcha worth knowing: ``YOLO.val()`` returns ``validator.metrics``, whose
``results_dict`` is hardcoded to precision / recall / mAP50 / mAP50-95 only.  The
per-size APs that ``DetectionValidator.coco_evaluate`` computes are put in a different
dict that never reaches the caller.  So we run faster-coco-eval on the emitted
``predictions.json`` ourselves -- which also means the exact same scoring path can later
score INT8 TFLite predictions.
"""

from __future__ import annotations

import sys
from pathlib import Path

# 🔴 讓這支腳本「自己」定錨到同一個 repo 的 src/,不要依賴環境裡的 editable install。
# 沒有這一行的話,`import yolo26_prune` 會走 conda 環境的 .pth 檔,載到「另一個 repo」
# 的套件 —— 而那是靜默的:程式照跑、改動不生效,看起來像「我的修改只有部分效果」。
# 加了之後,忘記啟用對應環境也不再是無聲失敗。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import os
from pathlib import Path

import yolo26_prune  # noqa: F401  -- registers C3k2_v2 etc. for unpickling

ANNO = Path(os.environ.get("COCO_ANNO", "")) if os.environ.get("COCO_ANNO") else None
# ⚠️ 必須由 --anno 或環境變數 COCO_ANNO 指定。以前這裡是一個寫死的絕對路徑,
# 換一台機器就會安靜地找不到檔案,而評估會變成「對有預測的影像計分」。
RUNS = Path(os.environ.get("YOLO26_RUNS", "runs/val")).resolve()  # absolute: else
                                                               # runs_dir gets prepended
STAT_KEYS = ("AP_all", "AP_50", "AP_75", "AP_small", "AP_medium", "AP_large")


def score_predictions(pred_json: Path, anno_json: Path | None = ANNO) -> dict[str, float]:
    # ⚠️ 大聲失敗,不要把 None 丟進 COCO() —— 那會變成一個看不懂的錯誤。
    # 而且分數錯掉是這支腳本最危險的失敗方式:評估只對「有預測的影像」計分,
    # 所以指錯標註檔會安靜地報出一個子集的 AP,看起來合理但其實是錯的。
    assert anno_json is not None, (
        "沒有標註檔:請用 --anno 指定 COCO 格式的 json,或設環境變數 COCO_ANNO")
    assert Path(anno_json).is_file(), f"標註檔不存在:{anno_json}"

    """Run faster-coco-eval on a COCO-format predictions file."""
    from faster_coco_eval import COCO, COCOeval_faster

    anno = COCO(str(anno_json))
    pred = anno.loadRes(str(pred_json))
    ev = COCOeval_faster(anno, pred, iouType="bbox", print_function=lambda *a, **k: None)

    have = {int(d["image_id"]) for d in json.loads(pred_json.read_text())}
    # Scoring only the images that produced predictions is what makes a half-finished run
    # look like a finished one: if an eval dies partway (e.g. CUDA OOM swallowed upstream),
    # a truncated predictions.json still scores -- over a subset, much lower, with no error.
    # At conf=0.001 every val image yields detections, so full coverage is the norm; anything
    # less means the run did not finish.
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
    """Unique output directory name for a checkpoint.

    Every training run writes ``weights/best.pt``, so ``Path(weights).stem`` is "best" for
    all of them.  Using that would make concurrent evaluations of different runs write to
    the same runs/val/best_<sz>/predictions.json and silently overwrite each other.
    Fold the run directory in instead.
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
                    help="COCO 格式的標註 json(例如 instances_val2017.json)。"
                         "必填,或設環境變數 COCO_ANNO。分數是用這個檔算的,"
                         "所以指錯檔案會得到一個看起來合理的錯分數")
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
