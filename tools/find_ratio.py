#!/usr/bin/env python
"""Find the smallest pruning ratio whose model fits the NuMaker-M55M1.

For each ratio (ascending): prune -> ONNX -> INT8 TFLite -> Vela, then check the result
against the same Flash / SRAM limits board/gen_project.py enforces.  Stops at the first
ratio that fits and prints the pruned checkpoint to fine-tune.

No training is involved: model size and SRAM depend only on the pruned architecture, so
each ratio takes a few minutes on CPU.  Run it in the training env (yolo26_prune) with
YOLO26_EXPORT_BIN and YOLO26_VELA_BIN set, as for export_tflite.sh.

    python tools/find_ratio.py --task detect --weights detect/yolo26n.pt
    python tools/find_ratio.py --task seg --weights seg/runs/train/myroot/weights/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "board"))
from gen_project import (CODE_ESTIMATE_KIB, FLASH_KIB, SRAM01_KIB,  # noqa: E402
                         SRAM01_RESERVED_KIB)

# TFLM needs this much arena on top of Vela's SRAM figure (board/README.md, "記憶體上限").
TFLM_OVERHEAD_KIB = 14

TASKS = {
    "detect": {
        "dir": ROOT / "detect",
        "export_onnx": "export_onnx.py",
        "prune_args": "--importance lamp --round-to 1 --head-mode frozen --act hardswish",
    },
    "seg": {
        "dir": ROOT / "seg",
        "export_onnx": "export_seg_onnx.py",
        "prune_args": "--importance magnitude --round-to 8 --head-mode dw_free_proto "
                      "--act hardswish",
    },
}


def run(cmd: list[str], log: Path) -> None:
    with open(log, "a") as f:
        f.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"command failed (exit {r.returncode}), see {log}:\n  {' '.join(cmd)}")


def vela_numbers(export_dir: Path) -> tuple[float, float]:
    """(model file KiB, Vela SRAM KiB) for the compiled model in export_dir/vela/."""
    vela = list((export_dir / "vela").glob("*_vela.tflite"))
    summary = list((export_dir / "vela").glob("*_summary_*.csv"))
    if len(vela) != 1 or len(summary) != 1:
        sys.exit(f"expected one *_vela.tflite and one summary csv in {export_dir / 'vela'}")
    with open(summary[0], newline="") as f:
        row = next(csv.DictReader(f))
    return vela[0].stat().st_size / 1024, float(row["sram_memory_used"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--weights", required=True, help="the checkpoint you are going to prune")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--ratios", default="0.0:0.7:0.05", help="start:stop:step, or a,b,c")
    ap.add_argument("--prune-args", default=None,
                    help="extra prune.py arguments (default: the shipped models' settings)")
    ap.add_argument("--data", default=None,
                    help="dataset yaml; seg's prune.py records it in the checkpoint")
    ap.add_argument("--calib", default=None,
                    help="calibration .npy; default random data (sizes do not depend on it)")
    ap.add_argument("--out", default="runs/find_ratio")
    ap.add_argument("--all", action="store_true", help="try every ratio instead of stopping")
    args = ap.parse_args()

    for var in ("YOLO26_EXPORT_BIN", "YOLO26_VELA_BIN"):
        if not os.environ.get(var):
            sys.exit(f"set {var} (see export_tflite.sh)")

    if ":" in args.ratios:
        a, b, s = (float(x) for x in args.ratios.split(":"))
        ratios = [round(a + i * s, 4) for i in range(int(round((b - a) / s)) + 1)]
    else:
        ratios = [float(x) for x in args.ratios.split(",")]

    task = TASKS[args.task]
    scripts = task["dir"] / "scripts"
    prune_args = shlex.split(args.prune_args if args.prune_args is not None else task["prune_args"])
    if args.task == "seg" and "--calib-data" not in prune_args:
        prune_args += ["--calib-data", args.data or "unused"]
    weights = str(Path(args.weights).resolve())
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = out / "log.txt"

    calib = args.calib
    if calib is None:
        calib = str(out / f"calib_random_{args.imgsz}.npy")
        rng = np.random.default_rng(0)
        np.save(calib, rng.random((8, args.imgsz, args.imgsz, 3), dtype=np.float32))

    flash_limit = FLASH_KIB - CODE_ESTIMATE_KIB
    sram_limit = SRAM01_KIB - SRAM01_RESERVED_KIB - TFLM_OVERHEAD_KIB
    print(f"limits: model file <= {flash_limit} KiB, Vela SRAM <= {sram_limit} KiB")
    print(f"{'ratio':>6} {'model KiB':>10} {'SRAM KiB':>9}  fits")

    results, chosen = [], None
    for r in ratios:
        d = out / f"r{round(r * 100):02d}"
        d.mkdir(exist_ok=True)
        ckpt, onnx = d / "pruned.pt", d / "model.onnx"
        run([sys.executable, str(scripts / "prune.py"), "--weights", weights, "--out", str(ckpt),
             "--ratio", str(r), "--imgsz", str(args.imgsz), *prune_args], log)
        run([sys.executable, str(scripts / task["export_onnx"]), "--weights", str(ckpt),
             "--imgsz", str(args.imgsz), "--out", str(onnx)], log)
        run(["bash", str(scripts / "export_tflite.sh"), str(onnx), calib, str(d / "export")], log)

        model_kib, sram_kib = vela_numbers(d / "export")
        fits = model_kib <= flash_limit and sram_kib <= sram_limit
        results.append({"ratio": r, "model_kib": round(model_kib, 1),
                        "vela_sram_kib": round(sram_kib, 1), "fits": fits, "checkpoint": str(ckpt)})
        print(f"{r:>6.2f} {model_kib:>10.1f} {sram_kib:>9.1f}  {'yes' if fits else 'no'}", flush=True)
        if fits and chosen is None:
            chosen = results[-1]
            if not args.all:
                break

    (out / "results.json").write_text(json.dumps(
        {"task": args.task, "weights": weights, "imgsz": args.imgsz, "prune_args": prune_args,
         "flash_limit_kib": flash_limit, "sram_limit_kib": sram_limit,
         "chosen": chosen, "results": results}, indent=2) + "\n")

    if chosen is None:
        sys.exit(f"no ratio in {ratios} fits; try larger ratios (--ratios)")
    print(f"\nsmallest ratio that fits: {chosen['ratio']}")
    print(f"pruned checkpoint to fine-tune: {chosen['checkpoint']}")


if __name__ == "__main__":
    main()
