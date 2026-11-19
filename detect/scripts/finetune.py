#!/usr/bin/env python
"""Fine-tune a pruned (or plain) YOLO26 checkpoint.

Drives ``PrunedDetectionTrainer`` directly rather than going through ``YOLO(...).train()``:
the wrapper loads the checkpoint on construction and again after training, and silently
merges the checkpoint's stored ``imgsz``/``data`` into your overrides.  With a pruned model
every extra unpickle is another chance to fail, and a silently-substituted imgsz would
train at a resolution you did not ask for.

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

# Fine-tuning recipe.  The stock defaults restart a converged checkpoint at lr0=0.01 with a
# 3-epoch warmup, which is a partial retrain, not a fine-tune -- that alone can land below
# the starting point.  `scale` is lowered because RandomPerspective.box_candidates uses an
# ABSOLUTE 2-pixel threshold: at imgsz=320 an object that was 8 px at 640 becomes 4 px, and
# scale=0.5 can shrink it to 2 px, at which point the label is DELETED and that location is
# trained as background.  Note close_mosaic does NOT turn scale off.
# Train at the deployment resolution (320) with mosaic off: mosaic packs four images into
# one 320 canvas, which shrinks objects further.
RECIPE = {
    "optimizer": "SGD",       # pin it; 'auto' picks differently at different lr0
    "lr0": 0.001,             # fine-tune LR (the stock 0.01 amounts to a retrain)
    "lrf": 0.01,              # final LR = lr0 * lrf; this is the single source of truth
    "warmup_epochs": 0.0,
    "mosaic": 0.0,            # see the note above RECIPE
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

    # In ultralytics 8.4.121 `seed` does not reach the data order: data/build.py seeds its
    # DataLoader generator with a hard-coded constant plus the module global RANK, and a
    # fine-tune loads weights instead of initialising them, so different seeds would train
    # bit-identically.  RANK is used only on that one line in that module (multi-GPU
    # decisions use build_dataloader's own `rank` argument), so offsetting it by the seed
    # changes the shuffle order and the worker augmentation streams.  seed=0 is a no-op.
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
