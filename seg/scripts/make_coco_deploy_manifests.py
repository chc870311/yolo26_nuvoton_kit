#!/usr/bin/env python
"""Regenerate the ``outputs`` table of each ``cocoseg*`` manifest from its pre-Vela TFLite.

Only folders named ``cocoseg*`` under ``--models-dir`` are rewritten; each must hold
``manifest.json`` and one ``*_full_integer_quant.tflite``.  Model files are not modified.

    python scripts/make_coco_deploy_manifests.py --models-dir <dir>
"""
import argparse
import hashlib
import json
import pathlib
import sys


def expected_shape_tail(meaning: str, nc: int, nm: int):
    """What the last dimension must be if `meaning` is the right label for a tensor."""
    if meaning.startswith("box"):
        return 4
    if meaning.startswith("cls"):
        return nc
    if meaning.startswith("coef"):
        return nm
    return None          # proto is identified by rank, not by its last dimension


def build(tflite: pathlib.Path, nc: int, nm: int, four_out: bool):
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(tflite))
    it.allocate_tensors()
    outs = list(it.get_output_details())      # signature order; do not sort

    meanings = (["box_all", "cls_all", "coef_all", "proto"] if four_out else
                ["box_P3", "box_P4", "box_P5", "cls_P3", "cls_P4", "cls_P5",
                 "coef_P3", "coef_P4", "coef_P5", "proto"])
    if len(outs) != len(meanings):
        sys.exit(f"{tflite.name}: {len(outs)} outputs but {len(meanings)} labels")

    table = []
    for pos, (o, meaning) in enumerate(zip(outs, meanings)):
        shape = [int(x) for x in o["shape"]]
        tail = expected_shape_tail(meaning, nc, nm)
        if meaning == "proto":
            if len(shape) != 4:
                sys.exit(f"{tflite.name}: position {pos} labelled proto but shape is {shape}")
        elif shape[-1] != tail:
            sys.exit(f"{tflite.name}: position {pos} labelled {meaning} needs last dim {tail}, "
                     f"got {shape} -- the output order is not what this script assumes, and "
                     f"guessing would put a wrong table on a board")
        scale, zp = o["quantization"]
        table.append({"idx": pos, "name": o["name"], "shape": shape,
                      "scale": float(scale), "zero_point": int(zp), "meaning": meaning})
    return table


def md5(p: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True, help="directory holding cocoseg*/ folders (manifest.json + one "
                         "*_full_integer_quant.tflite each)")
    ap.add_argument("--nc", type=int, default=80)
    ap.add_argument("--nm", type=int, default=32)
    a = ap.parse_args()

    root = pathlib.Path(a.models_dir)
    matched = [d for d in sorted(root.iterdir()) if d.name.startswith("cocoseg")]
    if not matched:
        sys.exit(f"{root}: no folder whose name starts with 'cocoseg', so there is nothing to "
                 "rewrite.  This script only handles cocoseg*/ folders holding manifest.json "
                 "and one *_full_integer_quant.tflite; the shipped models/ folders are not in "
                 "that layout and must not be rewritten.")
    for d in matched:
        man_path = d / "manifest.json"
        man = json.loads(man_path.read_text())
        pre = [f for f in d.glob("*_full_integer_quant.tflite") if "_vela" not in f.name]
        if len(pre) != 1:
            sys.exit(f"{d.name}: expected one pre-Vela tflite, found {len(pre)}")
        four = "4out" in d.name
        man["outputs"] = build(pre[0], a.nc, a.nm, four)
        man["outputs_note"] = (
            "idx is the tensor's POSITION in the tflite output signature, taken from "
            "get_output_details() without reordering, and every entry is verified against the "
            "shape its meaning implies before being written.  Sorting by the in-graph tensor id "
            "would silently pair idx and meaning with the wrong tensors.  Scales differ per "
            "model, so never copy this table from another one."
        )
        # model files are untouched, so their recorded md5 must still match
        for name, recorded in man.get("md5", {}).items():
            f = d / name
            if f.exists() and md5(f) != recorded:
                sys.exit(f"{d.name}: {name} md5 changed; this script must not alter model bytes")
        man_path.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
        print(f"{d.name}: rewrote {len(man['outputs'])} outputs, md5 map verified unchanged")
        for e in man["outputs"]:
            print(f"    idx {e['idx']}  {e['name']:12s} {str(e['shape']):28s} {e['meaning']}")


if __name__ == "__main__":
    main()
