#!/usr/bin/env python
"""Score a 6-output INT8 TFLite YOLO26 model (COCO val2017, or your own YOLO-format labels).

Runs in the EXPORT env (needs the TFLite interpreter).

Deliberately pure numpy + cv2, no torch and no ultralytics: this file IS the reference
implementation of the Cortex-M55 post-processor.  Whatever the C code does, it must
reproduce these five steps exactly.

  1. letterbox to imgsz, RGB, /255, then quantize with the input tensor's (scale, zp)
  2. dequantize each of the 6 outputs with its OWN (scale, zp)      <- the whole point
  3. box branch is 4 raw ltrb distances IN STRIDE UNITS -- YOLO26 has reg_max=1, so
     there is NO 16-bin DFL softmax to undo (the YOLOv8 reference postprocessor's
     softmax-and-expectation block must be deleted, not copied)
  4. dist2bbox with xywh=True:
         x1y1 = anchor - lt ; x2y2 = anchor + rb
         cxcy = (x1y1 + x2y2)/2 ; wh = x2y2 - x1y1
     then multiply by the level's stride.  Anchors are cell centres: (col+0.5, row+0.5).
     xywh (not xyxy) because we cut from the one2many branch, where ultralytics'
     `decode_bboxes` evaluates `xywh and not end2end and not xyxy` -> True.
  5. sigmoid the class logits, threshold, per-class NMS, undo the letterbox
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COCO91 = [1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,
          34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,
          61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90]
STRIDES = (8, 16, 32)


def letterbox(im, new=320, color=114):
    """Resize keeping aspect, pad to square centred. Returns (image, ratio, (dw, dh))."""
    h, w = im.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dh, dw = (new - nh) / 2, (new - nw) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color,) * 3)
    return im, r, (left, top)


def anchors_for(imgsz):
    """Cell-centre anchors per level, in that level's grid units."""
    out = []
    for s in STRIDES:
        g = imgsz // s
        xs, ys = np.meshgrid(np.arange(g) + 0.5, np.arange(g) + 0.5)   # indexing='xy' -> row-major
        out.append(np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32))
    return out


def nms(boxes, scores, iou_thr):
    """Plain greedy NMS on xyxy boxes. Returns kept indices."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return np.asarray(keep, dtype=int)


def yolo_labels(path: Path, img_id: int, w: int, h: int, start_id: int) -> list[dict]:
    """COCO annotations from one YOLO label file (box rows or polygon rows)."""
    annos = []
    if not path.exists():
        return annos
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, xy = int(v[0]), np.array(v[1:], dtype=np.float64)
        if len(xy) == 4:
            cx, cy, bw, bh = xy
            x1, y1 = cx - bw / 2, cy - bh / 2
        else:
            pts = xy.reshape(-1, 2)
            x1, y1 = pts.min(0)
            bw, bh = pts.max(0) - pts.min(0)
        box = [x1 * w, y1 * h, bw * w, bh * h]
        annos.append({"id": start_id + len(annos) + 1, "image_id": img_id, "category_id": c + 1,
                      "bbox": [round(float(x), 3) for x in box],
                      "area": float(box[2] * box[3]), "iscrowd": 0})
    return annos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--img-dir", required=True, help="驗證影像的目錄(必填)")
    ap.add_argument("--val-list", default=None,
                    help="image list, one path per line (default: every image in --img-dir)")
    ap.add_argument("--label-dir", default=None,
                    help="YOLO-format labels of your own dataset.  Also writes <out>_gt.json, "
                         "the COCO-format ground truth to score against")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--nc", type=int, default=80,
                    help="number of classes, used to IDENTIFY the class tensors by their "
                         "channel count.  Passing the wrong value fails loudly at the assert "
                         "below -- which is the point: the previous selector was "
                         "'not 4 channels', which silently absorbed anything.")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="0 = all images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--perturb", choices=["none", "cls", "box", "cls_winner"], default="none",
                    help="⛔ NOT a deployment measurement.  Inject +-N LSB into the raw int8 "
                         "codes of the cls (or box) tensors BEFORE dequantisation, so the "
                         "perturbation flows through sigmoid, argmax, the confidence threshold "
                         "and NMS.  Perturbing the FINAL prediction list instead cannot see the "
                         "two paths that have a DISCRETE decision behind them: argmax changing "
                         "the predicted class, and NMS's IoU suppression keeping the other box.")
    ap.add_argument("--perturb-frac", type=float, default=66 / 1600,
                    help="fraction of values perturbed (default 66/1600 = 4.1%%)")
    ap.add_argument("--perturb-hist", default="1x55,2x10,3x1",
                    help="|delta| histogram as DELTAxCOUNT pairs; the default means "
                         "55 values off by 1, 10 off by 2, 1 off by 3")
    ap.add_argument("--perturb-seed", type=int, default=0)
    ap.add_argument("--float-ref", action="store_true",
                    help="⛔ NOT a deployment measurement.  Accepts a plain float32 tflite so "
                         "the FP32 reference can be scored through THIS SAME decode and NMS.  "
                         "Why that is needed: (ultralytics .val on the .pt) minus (this script "
                         "on the int8 tflite) mixes the quantisation loss with any difference "
                         "between the two post-processing implementations; this flag measures "
                         "that offset.  Never report the number it produces as an FP32 result.")
    args = ap.parse_args()

    import tensorflow as tf

    it = tf.lite.Interpreter(model_path=args.tflite, num_threads=8)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    outs = it.get_output_details()
    assert len(outs) == 6, f"expected 6 outputs, got {len(outs)}"
    # Refuse to report accuracy for anything that is not FULL integer quantization --
    # int8 I/O wrapped around a float core would score differently from what the NPU runs.
    import numpy as _np
    _floats = [d["name"] for d in it.get_tensor_details()
               if _np.dtype(d["dtype"]).name.startswith("float")]
    if args.float_ref:
        if _np.dtype(inp["dtype"]).name != "float32":
            raise SystemExit("--float-ref expects a float32 input; this graph has "
                             f"{_np.dtype(inp['dtype']).name}")
        print("⛔ --float-ref: scoring a FLOAT graph through the int8 decode path. "
              "This is a pipeline-offset probe, NOT a deployment number.")
    elif _floats:
        raise SystemExit(f"{args.tflite} is NOT fully quantized: {len(_floats)} float "
                         f"tensors remain, e.g. {_floats[:5]}")
    else:
        assert _np.dtype(inp["dtype"]).name == "int8", "input must be int8 (full_integer_quant)"
        print(f"full integer quant verified: 0 float tensors")

    in_scale, in_zp = inp["quantization"]
    if args.float_ref:
        in_scale, in_zp = 1.0, 0
    print(f"input  {tuple(inp['shape'])} {np.dtype(inp['dtype']).name} scale={in_scale:g} zp={in_zp}")
    # Outputs come back in the interpreter's own order; identify them by the channel count
    # their MEANING implies, then order the three levels by anchor count.
    #
    # ⚠️ Select class tensors with `== nc`, not `!= 4` ("box is 4 channels, everything else is
    # class"): `== nc` fails LOUDLY when --nc is wrong, while `!= 4` SILENTLY absorbs any
    # tensor that is not 4 channels (on a segmentation graph it would take the 32-channel
    # mask-coefficient tensors as class tensors).  Do not relax the assert below either.
    #
    # ⚠️⚠️ And DO NOT order these by `o["index"]`.  That field is the tensor's id inside the
    # graph, not its position in the output signature, and the two disagree: ordering by it
    # silently pairs a tensor with another tensor's scale and zero point (e.g. box_P4 carrying
    # cls_P3's).  Tensor identity must come from the output signature's own order or from the
    # shape a meaning implies -- never from a graph id and never from a position in a sorted
    # list.
    nc = args.nc
    box_o = sorted([o for o in outs if o["shape"][-1] == 4], key=lambda o: -o["shape"][1])
    cls_o = sorted([o for o in outs if o["shape"][-1] == nc], key=lambda o: -o["shape"][1])
    assert len(box_o) == 3 and len(cls_o) == 3, (
        f"expected 3 box (4ch) and 3 cls ({nc}ch) tensors, got {len(box_o)} and {len(cls_o)}; "
        f"output channel counts are {[o['shape'][-1] for o in outs]} -- check --nc"
    )
    for tag, ds in (("box", box_o), ("cls", cls_o)):
        for d in ds:
            print(f"  {tag} {tuple(d['shape'])} scale={d['quantization'][0]:.6g} zp={d['quantization'][1]}")

    if args.val_list:
        files = [l.strip() for l in Path(args.val_list).read_text().splitlines() if l.strip()]
        files = [str(Path(args.img_dir) / Path(f).name) for f in files]
    else:
        files = sorted(str(f) for f in Path(args.img_dir).iterdir()
                       if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    if args.limit:
        files = files[: args.limit]
    anchors = anchors_for(args.imgsz)

    results, gt_images, gt_annos = [], [], []
    pert_rng = np.random.default_rng(args.perturb_seed)
    pert_pool = np.repeat(
        [int(t.split("x")[0]) for t in args.perturb_hist.split(",")],
        [int(t.split("x")[1]) for t in args.perturb_hist.split(",")])
    if args.perturb != "none":
        print(f"⛔ --perturb {args.perturb}: {args.perturb_frac:.4f} of raw int8 codes get "
              f"+-|delta| drawn from {args.perturb_hist}.  Pipeline probe, NOT a deployment "
              f"number.")

    def _perturb(q):
        """Perturb raw int8 codes in place-safe fashion, then clip to the int8 range."""
        m = pert_rng.random(q.shape) < args.perturb_frac
        if not m.any():
            return q
        d = pert_rng.choice(pert_pool, size=int(m.sum())) * pert_rng.choice((-1, 1), size=int(m.sum()))
        out = q.astype(np.int16)
        out[m] += d
        return np.clip(out, -128, 127).astype(q.dtype)

    for n, f in enumerate(files):
        im0 = cv2.imread(f)
        if im0 is None:
            continue
        h0, w0 = im0.shape[:2]
        im, r, (padx, pady) = letterbox(im0, args.imgsz)
        x = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if args.float_ref:
            xq = x[None].astype(np.float32)
        else:
            xq = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)[None]

        it.set_tensor(inp["index"], xq)
        it.invoke()

        boxes_all, scores_all, cls_all = [], [], []
        for lvl, (bd, cd, anc, stride) in enumerate(zip(box_o, cls_o, anchors, STRIDES)):
            bs, bz = bd["quantization"]
            cs, cz = cd["quantization"]
            if args.float_ref:
                # A float tensor reports (0.0, 0); multiplying by 0 would zero the graph.
                bs, bz, cs, cz = 1.0, 0, 1.0, 0
            bq, cq = it.get_tensor(bd["index"])[0], it.get_tensor(cd["index"])[0]
            if args.perturb == "box":
                bq = _perturb(bq)
            elif args.perturb == "cls":
                cq = _perturb(cq)
            elif args.perturb == "cls_winner":
                # Perturb ONLY the winning class channel of each anchor (functionally nc=1),
                # so no perturbation is hidden by the argmax reduction.
                best0 = ((cq.astype(np.float32) - cz) * cs).argmax(1)
                rows = np.arange(cq.shape[0])
                win = cq[rows, best0].copy()
                cq = cq.copy()
                cq[rows, best0] = _perturb(win)
            b = (bq.astype(np.float32) - bz) * bs   # (A,4) ltrb, stride units
            c = (cq.astype(np.float32) - cz) * cs   # (A,nc) logits
            p = 1.0 / (1.0 + np.exp(-c))

            lt, rb = b[:, :2], b[:, 2:]
            x1y1 = anc - lt
            x2y2 = anc + rb
            cxcy = (x1y1 + x2y2) / 2.0
            wh = x2y2 - x1y1
            xyxy = np.concatenate([cxcy - wh / 2, cxcy + wh / 2], 1) * stride

            best = p.argmax(1)
            conf = p[np.arange(p.shape[0]), best]
            m = conf > args.conf
            if m.any():
                boxes_all.append(xyxy[m]); scores_all.append(conf[m]); cls_all.append(best[m])

        if not boxes_all:
            continue
        boxes = np.concatenate(boxes_all); scores = np.concatenate(scores_all); clss = np.concatenate(cls_all)
        # class-aware NMS via a large per-class coordinate offset
        keep = nms(boxes + clss[:, None] * 8192.0, scores, args.iou)[: args.max_det]
        boxes, scores, clss = boxes[keep], scores[keep], clss[keep]

        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - padx) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pady) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0)

        img_id = n if args.label_dir else int(Path(f).stem)
        if args.label_dir:
            gt_images.append({"id": n, "file_name": Path(f).name, "width": w0, "height": h0})
            gt_annos.extend(yolo_labels(Path(args.label_dir) / f"{Path(f).stem}.txt",
                                        n, w0, h0, len(gt_annos)))
        for (x1, y1, x2, y2), sc, cl in zip(boxes, scores, clss):
            cat = int(cl) + 1 if args.label_dir else COCO91[int(cl)]
            results.append({"image_id": img_id, "category_id": cat,
                            "bbox": [round(float(x1), 3), round(float(y1), 3),
                                     round(float(x2 - x1), 3), round(float(y2 - y1), 3)],
                            "score": round(float(sc), 5)})
        if (n + 1) % 500 == 0:
            print(f"  {n+1}/{len(files)}  dets so far {len(results)}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results))
    if args.label_dir:
        gt = Path(args.out).with_name(Path(args.out).stem + "_gt.json")
        gt.write_text(json.dumps({
            "images": gt_images, "annotations": gt_annos,
            "categories": [{"id": c + 1, "name": str(c)} for c in range(nc)]}))
        print(f"wrote {gt}  (ground truth from {args.label_dir})")
    print(f"wrote {args.out}  ({len(results)} detections over {len(files)} images)")


if __name__ == "__main__":
    main()
