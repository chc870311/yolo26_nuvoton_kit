#!/usr/bin/env python
"""Turn an export_tflite.sh output directory into a model folder for board/gen_project.py.

    python tools/make_manifest.py --export-dir detect/runs/export/r30 --name my_detect \
        --names names.txt

Writes models/<name>/ with model_int8.tflite, model_int8_vela.tflite, vela_summary.csv and
manifest.json.  The output table is read from the Vela-compiled model itself, in model
order, and the folder is checked with the same loader gen_project.py uses.
Standard library only, except --data (needs PyYAML).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "board"))
from deploytool.manifest import load            # noqa: E402
from deploytool.tflite_reader import read_tflite  # noqa: E402

ROLES = {
    6: ["box"] * 3 + ["cls"] * 3,
    10: ["box"] * 3 + ["cls"] * 3 + ["coef"] * 3 + ["proto"],
}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def one(paths: list[Path], what: str) -> Path:
    if len(paths) != 1:
        sys.exit(f"expected one {what}, found {len(paths)}: {[p.name for p in paths]}")
    return paths[0]


def class_names(a, nc: int) -> list[str] | None:
    if a.names:
        names = [l.strip() for l in Path(a.names).read_text(encoding="utf-8").splitlines() if l.strip()]
    elif a.data:
        import yaml
        n = yaml.safe_load(Path(a.data).read_text(encoding="utf-8"))["names"]
        names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
    else:
        return None
    if len(names) != nc:
        sys.exit(f"{len(names)} class names given, the model has {nc} classes")
    return [str(x) for x in names]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export-dir", required=True, help="the outdir given to export_tflite.sh")
    ap.add_argument("--name", required=True, help="model folder name")
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--names", help="class names, one per line")
    ap.add_argument("--data", help="dataset yaml to take class names from")
    ap.add_argument("--dataset", default="", help="free-text dataset label stored in the manifest")
    a = ap.parse_args()

    exp = Path(a.export_dir)
    int8 = one([p for p in exp.glob("*_full_integer_quant.tflite")], "*_full_integer_quant.tflite")
    vela = one(list((exp / "vela").glob("*_vela.tflite")), "vela/*_vela.tflite")
    summary = one(list((exp / "vela").glob("*_summary_*.csv")), "vela/*_summary_*.csv")

    out = Path(a.models_dir) / a.name
    if out.exists():
        sys.exit(f"{out} already exists; pick another --name or remove it")

    info = read_tflite(vela)
    outs = info.outputs
    if len(outs) not in ROLES:
        sys.exit(f"{len(outs)} outputs; expected 6 (detect) or 10 (segment) separate outputs")
    roles = ROLES[len(outs)]
    task = "detection" if len(outs) == 6 else "segment"

    box, cls = outs[0:3], outs[3:6]
    for b, c in zip(box, cls):
        if b.shape[-1] != 4 or b.shape[1] != c.shape[1]:
            sys.exit(f"outputs are not in box P3-P5, cls P3-P5 order: {[o.shape for o in outs]}")
    nc = cls[0].shape[-1]
    if task == "segment":
        coef, proto = outs[6:9], outs[9]
        if len(proto.shape) != 4 or any(k.shape[-1] != proto.shape[-1] for k in coef):
            sys.exit(f"outputs are not in box, cls, coef, proto order: {[o.shape for o in outs]}")

    with open(summary, newline="") as f:
        row = next(csv.DictReader(f))
    ti = info.inputs[0]
    names = class_names(a, nc)

    out.mkdir(parents=True)
    files = {"model_int8.tflite": int8, "model_int8_vela.tflite": vela, "vela_summary.csv": summary}
    for dst, src in files.items():
        shutil.copyfile(src, out / dst)

    manifest = {
        "model": a.name,
        "task": task,
        "classes": nc,
        **({"names": names} if names else {}),
        **({"dataset": a.dataset} if a.dataset else {}),
        "input": {"shape": ti.shape, "dtype": ti.dtype,
                  "scale": ti.scale[0], "zero_point": ti.zero_point[0]},
        "outputs": [{"order": i, "name": o.name, "shape": o.shape, "role": r,
                     "scale": o.scale[0], "zero_point": o.zero_point[0]}
                    for i, (o, r) in enumerate(zip(outs, roles))],
        "vela": {"sram_kib": float(row["sram_memory_used"]),
                 "flash_kib": float(row["off_chip_flash_memory_used"])},
        "md5": {dst: md5(out / dst) for dst in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    try:
        dep = load(out)
    except Exception as e:
        shutil.rmtree(out)
        sys.exit(f"generated folder failed the board loader's checks: {e}")
    print(f"wrote {out}: {dep.task}, {dep.num_classes} classes, {len(dep.outputs)} outputs, "
          f"Vela SRAM {dep.vela_sram_kib} KiB")


if __name__ == "__main__":
    main()
