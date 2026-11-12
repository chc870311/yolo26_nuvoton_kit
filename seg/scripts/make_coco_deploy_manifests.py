#!/usr/bin/env python
"""Regenerate the COCO-seg deploy manifests' output tables, correctly this time.

THE BUG THIS FIXES (ground team caught it, 2026-10-15, before anything reached a board).  The
inline script that first wrote these manifests did:

    outs = sorted(it.get_output_details(), key=lambda o: o["index"])

o["index"] is the tensor's id INSIDE THE GRAPH, not its position in the output signature.  On
this model the ids happen to group by anchor count, so the list came out ordered 1600,1600,1600
/ 400,400,400 / 100,100,100 while idx and meaning were assigned by LIST POSITION.  Every entry's
name, shape, scale and zero_point was individually right; the pairing of idx+meaning to tensor
was wrong.  A board hardcoding that table would dequantise box_P4 with cls_P3's scale and produce
wrong boxes with no error -- exactly the failure HANDOFF.md warns about.

THE FIX IS NOT "SORT THE LIST CORRECTLY".  It is that idx must never be derived from a list
position: get_output_details() already returns the outputs in signature order, so enumerate it
and do not reorder.  Sorting by anything is what reintroduces this, and the next sort key someone
picks will fail just as silently.

AND IT SELF-CHECKS, because the fix above is still just code being right once.  Every entry is
verified against the shape its meaning implies -- box ends in 4, cls ends in nc, coef ends in nm,
proto is 4-D -- so a future reordering fails loudly here instead of on the board.

make_deploy_pack.py, which generates the HAIR manifests, never had this bug: it takes
list(get_output_details()) unsorted and says so in a comment.  The single-class manifests are correct and
are not touched.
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
    outs = list(it.get_output_details())      # signature order; DO NOT sort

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
    ap.add_argument("--models-dir", required=True, help="the deploy branch's models/ directory")
    ap.add_argument("--nc", type=int, default=80)
    ap.add_argument("--nm", type=int, default=32)
    a = ap.parse_args()

    root = pathlib.Path(a.models_dir)
    for d in sorted(root.iterdir()):
        if not d.name.startswith("cocoseg"):
            continue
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
            "shape its meaning implies before being written.  A previous version of this table "
            "sorted by the in-graph tensor id, which silently paired idx and meaning with the "
            "wrong tensors; the ground team's generator caught it by comparing shapes and nothing "
            "reached a board.  Scales differ per model, so never copy this table from another one."
        )
        # the model bytes did not change, so the md5 map must not change either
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
