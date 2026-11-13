#!/usr/bin/env python
"""Fine-tune a pruned (or plain) YOLO26 checkpoint.

Drives ``PrunedDetectionTrainer`` directly rather than going through ``YOLO(...).train()``:
the wrapper loads the checkpoint on construction and again after training, and silently
merges the checkpoint's stored ``imgsz``/``data`` into your overrides.  With a pruned model
every extra unpickle is another chance to fail, and a silently-substituted imgsz would
invalidate the whole comparison.

Everything the trainer writes (``best.pt``, ``results.csv``, plots) lands in
``trainer.save_dir`` exactly as usual.  Checkpoints stay FP32 -- see
``yolo26_prune.patches.no_half``.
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
from pathlib import Path

import yaml

from yolo26_prune import PrunedDetectionTrainer, attach_distill_anneal

# Corrected recipe.  The stock defaults restart a converged checkpoint at lr0=0.01 with a
# 3-epoch warmup, which is a partial retrain, not a fine-tune -- that alone can land below
# the starting point.  `scale` is lowered because RandomPerspective.box_candidates uses an
# ABSOLUTE 2-pixel threshold: at imgsz=320 an object that was 8 px at 640 becomes 4 px, and
# scale=0.5 can shrink it to 2 px, at which point the label is DELETED and that location is
# trained as background.  Note close_mosaic does NOT turn scale off.
# Chosen by the resolution pilot (5 runs x 10 epochs, all scored at imgsz=320):
#   F_320_nomosaic  AP 0.2987 / AP_small 0.0888   <- best on every metric
#   D_320_corrected AP 0.2976 / AP_small 0.0838
#   B_640_corrected AP 0.2907 / AP_small 0.0751   (trained at 640)
#   C_320_stock     AP 0.2718 / AP_small 0.0796   (stock recipe, -2.6 pts)
#   A_640_stock     AP 0.2619 / AP_small 0.0683
# Training AT the deployment resolution wins once the recipe is corrected, and mosaic is
# net harmful at 320 -- four images packed into a 320 canvas shrink objects too far.
RECIPE = {
    "optimizer": "SGD",       # pin it; 'auto' picks differently at different lr0
    "lr0": 0.001,             # lr sweep at the real 100-epoch length: led at all 20 sampled
                              # epochs vs 0.005/0.01/0.02, no crossings, so not seed noise
    "lrf": 0.01,              # WAS 0.1 here while every campaign script passed --set lrf=0.01,
                              # so the documented recipe and the one that ran disagreed by 10x
                              # on the final LR.  0.01 is the value every A/B/TA/TB run and the
                              # lr sweep actually used; it is now the single source of truth and
                              # the scripts no longer override it.
                              # NOTE: the resolution pilot (RESULTS.md sec 3) predates this and
                              # ran at lrf=0.1.  Its comparisons are internally valid -- lrf was
                              # constant across its five runs -- but its conclusions were never
                              # re-verified under the recipe that shipped.
    "warmup_epochs": 0.0,
    "mosaic": 0.0,            # pilot: F beat D on every metric at 320
    "scale": 0.2,             # 0.5 lets box_candidates' absolute 2-px gate delete small labels
    "mixup": 0.0,
    "copy_paste": 0.0,
    "deterministic": False,
    "seed": 0,
    "val": True,
    "plots": False,
    "save_json": False,       # scored separately by scripts/evaluate.py at a fixed imgsz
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

    print("overrides:")
    for k in sorted(over):
        print(f"  {k:16} {over[k]}")

    # args.seed does not reach the data order in ultralytics 8.4.121 (CLAUDE.md pitfall 15):
    # data/build.py seeds its DataLoader generator with a hard-coded constant plus the module
    # global RANK, and fine-tuning loads weights instead of initialising them, so seeds 0/1/2
    # train bit-identically.  RANK is used only on that one line in that module (multi-GPU
    # decisions use build_dataloader's own `rank` argument), so offsetting it by the seed
    # changes the shuffle order and the worker augmentation streams.  seed 0 is a no-op, so
    # every earlier run is reproduced exactly.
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
