#!/usr/bin/env python
"""Score a segmentation model (INT8 TFLite or FP32 ONNX) with the on-device post-processing.

Uses only numpy and cv2, and serves as a reference for the Cortex-M55 post-processor:

  1. letterbox to imgsz, RGB, /255, quantize with the input tensor's (scale, zp)
  2. dequantize each output with its own (scale, zp)
  3. per level: DFL expectation (identity at reg_max=1), anchor centres, * stride
  4. sigmoid on cls logits, threshold, class-aware NMS
  5. for surviving boxes only: mask = sigmoid(coef @ proto), upsample, crop to box,
     threshold 0.5

Scoring the FP32 ONNX and the INT8 TFLite with this script shows the cost of quantization.

Metric: mean per-class semantic mask IoU, averaged over the classes present in each image,
then over images.  It does not measure instance separation (it is not mask mAP).

    python scripts/eval_seg_int8.py --model m_full_integer_quant.tflite \
        --img-dir <your>/images/val --label-dir <your>/labels/val --nc <your classes>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# Load seg_outputs.py by path: importing the yolo26_seg package would require torch.
def _load_seg_outputs():
    import importlib.util
    p = Path(__file__).resolve().parent.parent / "src" / "yolo26_seg" / "seg_outputs.py"
    spec = importlib.util.spec_from_file_location("seg_outputs", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["seg_outputs"] = mod
    spec.loader.exec_module(mod)
    return mod


_so = _load_seg_outputs()
OutputContractError, describe_outputs = _so.OutputContractError, _so.describe_outputs

STRIDES = (8, 16, 32)


def letterbox(im, new=320, color=114):
    """Resize keeping aspect, pad to square centred. Returns (image, ratio, (padx, pady))."""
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


def rgb565_roundtrip(im: np.ndarray) -> np.ndarray:
    """Quantize a BGR uint8 image to RGB565 and expand it back, to mimic the camera path.

    Expands back by bit replication (31 -> 255).  Apply it to the source image, before
    letterbox and resizing.
    """
    a = im.astype(np.int32)
    b5, g6, r5 = a[..., 0] >> 3, a[..., 1] >> 2, a[..., 2] >> 3   # cv2 order is BGR
    b = (b5 << 3) | (b5 >> 2)
    g = (g6 << 2) | (g6 >> 4)
    r = (r5 << 3) | (r5 >> 2)
    return np.stack([b, g, r], -1).astype(np.uint8)


def dfl_expect(b: np.ndarray, reg_max: int) -> np.ndarray:
    """Turn 4*reg_max DFL logits into 4 ltrb distances.  Identity when reg_max == 1."""
    if reg_max == 1:
        return b
    a = b.reshape(b.shape[0], 4, reg_max)
    a = a - a.max(-1, keepdims=True)                 # stabilize before exp
    e = np.exp(a)
    p = e / e.sum(-1, keepdims=True)
    return (p * np.arange(reg_max, dtype=np.float32)).sum(-1)


def anchors_for(imgsz):
    """Cell-centre anchors per level, in that level's grid units."""
    out = []
    for s in STRIDES:
        g = imgsz // s
        xs, ys = np.meshgrid(np.arange(g) + 0.5, np.arange(g) + 0.5)
        out.append(np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32))
    return out


def nms(boxes, scores, iou_thr):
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


def gt_masks_per_class(label_file: Path, size: int, nc: int) -> dict[int, np.ndarray]:
    """Rasterize a YOLO-seg label file into one mask per class that actually appears.

    Returns {class_index: mask}.  Classes not in the image are left out of the dict.
    """
    out: dict[int, np.ndarray] = {}
    if not label_file.exists():
        return out
    for line in label_file.read_text().strip().splitlines():
        v = line.split()
        if len(v) < 7:            # a 5-field row is a box, not a polygon: no area to rasterize
            continue
        c = int(float(v[0]))
        if not 0 <= c < nc:
            raise SystemExit(
                f"{label_file}: class index {c} but --nc {nc}.  Scoring with the wrong class "
                f"count silently mislabels every mask, so this stops instead of guessing.")
        pts = np.asarray(v[1:], dtype=np.float32).reshape(-1, 2) * size
        m = out.setdefault(c, np.zeros((size, size), dtype=np.uint8))
        cv2.fillPoly(m, [pts.astype(np.int32)], 1)
    return out


def _groups(n_outputs: int):
    """Output positions per branch, from the exporter's fixed order (see seg_outputs.py)."""
    if n_outputs == 10:
        return [0, 1, 2], [3, 4, 5], [6, 7, 8], 9
    if n_outputs == 4:
        return [0], [1], [2], 3
    raise OutputContractError(
        f"expected 10 outputs (per-level) or 4 (--concat-levels), got {n_outputs}: not a "
        f"model from export_seg_onnx.py")


class Runner:
    """Uniform interface over an INT8 TFLite or an FP32 ONNX, returning dequantized floats."""

    def __init__(self, path: str, nc: int, nm: int = 32, reg_max: int = 1, threads: int = 8):
        self.nc, self.nm, self.reg_max = nc, nm, None
        self.want_reg_max = reg_max
        self.is_tflite = str(path).endswith(".tflite")
        if self.is_tflite:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
            self.it = Interpreter(model_path=str(path), num_threads=threads)
            self.it.allocate_tensors()
            self.inp = self.it.get_input_details()[0]
            self.outs = self.it.get_output_details()
            floats = [d["name"] for d in self.it.get_tensor_details()
                      if np.dtype(d["dtype"]).name.startswith("float")]
            if floats:
                raise SystemExit(
                    f"{path} is NOT fully quantized: {len(floats)} float tensors remain, e.g. "
                    f"{floats[:5]}.  Accuracy from a partly-float graph is not what the NPU "
                    f"would produce.")
            assert np.dtype(self.inp["dtype"]).name == "int8", "input must be int8"
            self.in_scale, self.in_zp = self.inp["quantization"]
            # Raises if the output shapes contradict the expected layout.
            table = describe_outputs(self.it, nc, nm, self.want_reg_max)
            unchecked = [e["meaning"] for e in table if not e["checked"]]
            print(f"full integer quant verified: 0 float tensors; {len(table)} outputs mapped "
                  f"by position" + (f", {len(unchecked)} unverifiable by shape at nc={nc}"
                                    if unchecked else ", all shape-checked"))
        else:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.in_name = self.sess.get_inputs()[0].name
            self.in_scale, self.in_zp = 1.0, 0.0     # float input, no quantization

    def prep(self, img_rgb01: np.ndarray) -> np.ndarray:
        if self.is_tflite:
            q = np.round(img_rgb01 / self.in_scale + self.in_zp)
            return np.clip(q, -128, 127).astype(np.int8)[None]
        return img_rgb01.astype(np.float32)[None]

    def run(self, x) -> dict:
        """Return {'box':[3], 'cls':[3], 'coef':[3], 'proto':arr}, dequantized."""
        if self.is_tflite:
            self.it.set_tensor(self.inp["index"], x)
            self.it.invoke()
            raw = [((self.it.get_tensor(d["index"]).astype(np.float32) - z) * s)
                   for d in self.outs for s, z in [d["quantization"]]]
        else:
            # ONNX outputs use the same order.
            raw = [t.astype(np.float32)
                   for t in self.sess.run(None, {self.in_name: np.transpose(x, (0, 3, 1, 2))})]

        bi, ci, ki, pi = _groups(len(raw))
        box, cls, coef, proto = [raw[i] for i in bi], [raw[i] for i in ci], \
                                [raw[i] for i in ki], raw[pi][0]

        # Split a 4-output export back into levels.  P3 holds s anchors, where
        # s + s/4 + s/16 = n.
        if len(box) == 1:
            n = box[0].shape[1]
            s = n * 16 // 21
            if s + s // 4 + s // 16 != n:
                raise OutputContractError(f"{n} anchors is not a 3-level pyramid")
            cut = [s, s + s // 4]
            box, cls, coef = (np.split(g[0], cut, axis=1) for g in (box, cls, coef))

        if self.reg_max is None:
            self.reg_max = box[0].shape[-1] // 4
            note = ("DFL is Identity, nothing for the M55 to undo" if self.reg_max == 1 else
                    f"{self.reg_max}-bin DFL: the M55 must run softmax + expectation")
            print(f"reg_max={self.reg_max}  nm={proto.shape[-1]}  nc={self.nc}   ({note})")
        return {"box": box, "cls": cls, "coef": coef, "proto": proto}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".tflite (INT8) or .onnx (FP32)")
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--label-dir", required=True, help="YOLO-seg polygon labels")
    ap.add_argument("--nc", type=int, required=True, help="number of classes in your dataset")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--rgb565", action="store_true",
                    help="quantize the input to RGB565 and expand back before scoring, to "
                         "mimic an RGB565 camera")
    ap.add_argument("--nm", type=int, default=32, help="mask coefficient count")
    ap.add_argument("--reg-max", type=int, default=1,
                    help="1 for YOLO26 (DFL is Identity); 16 for a YOLOv8-style head")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N images")
    ap.add_argument("--out", default=None, help="write the summary to this json")
    a = ap.parse_args()

    files = sorted(p for p in Path(a.img_dir).iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    if not files:
        raise SystemExit(f"no images in {a.img_dir}")
    if a.limit:
        files = files[: a.limit]

    r = Runner(a.model, nc=a.nc, nm=a.nm, reg_max=a.reg_max)
    anchors = anchors_for(a.imgsz)
    per_image, per_class_hits, per_image_by_stem = [], {}, {}
    empty_gt = empty_pred = 0

    for n, f in enumerate(files):
        im0 = cv2.imread(str(f))
        if im0 is None:
            continue
        if a.rgb565:
            # Before resizing, which would smooth out the quantization steps.
            im0 = rgb565_roundtrip(im0)
        im, _, _ = letterbox(im0, a.imgsz)
        x01 = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        o = r.run(r.prep(x01))

        gts = gt_masks_per_class(Path(a.label_dir) / (f.stem + ".txt"), a.imgsz, a.nc)
        if not gts:
            empty_gt += 1
            continue

        boxes_all, scores_all, cls_all, coef_all = [], [], [], []
        for bd, cd, cf, anc, stride in zip(o["box"], o["cls"], o["coef"], anchors, STRIDES):
            b, c, k = dfl_expect(bd[0], r.reg_max), cd[0], cf[0]
            p = 1.0 / (1.0 + np.exp(-c))
            lt, rb = b[:, :2], b[:, 2:]
            x1y1, x2y2 = anc - lt, anc + rb
            cxcy, wh = (x1y1 + x2y2) / 2.0, x2y2 - x1y1
            xyxy = np.concatenate([cxcy - wh / 2, cxcy + wh / 2], 1) * stride
            conf, which = p.max(1), p.argmax(1)
            m = conf > a.conf
            if m.any():
                boxes_all.append(xyxy[m]); scores_all.append(conf[m])
                cls_all.append(which[m]); coef_all.append(k[m])

        pred: dict[int, np.ndarray] = {}
        if boxes_all:
            boxes = np.concatenate(boxes_all); scores = np.concatenate(scores_all)
            clss = np.concatenate(cls_all); coefs = np.concatenate(coef_all)
            # Class-aware NMS: boxes only suppress boxes of the same class.
            keep = np.concatenate([c_idx[nms(boxes[c_idx], scores[c_idx], a.iou)]
                                   for c in np.unique(clss)
                                   for c_idx in [np.flatnonzero(clss == c)]])[: a.max_det]
            boxes, clss, coefs = boxes[keep], clss[keep], coefs[keep]

            proto = o["proto"]
            ph, pw, _ = proto.shape
            logits = proto.reshape(-1, proto.shape[-1]) @ coefs.T        # (ph*pw, k)
            masks = (1.0 / (1.0 + np.exp(-logits))).reshape(ph, pw, -1)
            masks = cv2.resize(masks, (a.imgsz, a.imgsz), interpolation=cv2.INTER_LINEAR)
            if masks.ndim == 2:
                masks = masks[:, :, None]
            for i, (bx1, by1, bx2, by2) in enumerate(boxes):
                mk = masks[:, :, i] > 0.5
                # crop the mask to its own box
                cx1, cy1 = max(int(bx1), 0), max(int(by1), 0)
                cx2, cy2 = min(int(np.ceil(bx2)), a.imgsz), min(int(np.ceil(by2)), a.imgsz)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                acc = pred.setdefault(int(clss[i]), np.zeros((a.imgsz, a.imgsz), dtype=bool))
                acc[cy1:cy2, cx1:cx2] |= mk[cy1:cy2, cx1:cx2]
        else:
            empty_pred += 1

        # Score every class present in GT or prediction, so false-positive classes score 0.
        ious = []
        for c in sorted(set(gts) | set(pred)):
            g = gts.get(c, np.zeros((a.imgsz, a.imgsz), dtype=np.uint8)).astype(bool)
            q = pred.get(c, np.zeros((a.imgsz, a.imgsz), dtype=bool))
            uni = int((g | q).sum())
            iou = (int((g & q).sum()) / uni) if uni else 1.0
            ious.append(iou)
            per_class_hits.setdefault(c, []).append(iou)
        per_image.append(float(np.mean(ious)))
        per_image_by_stem[f.stem] = float(np.mean(ious))

        if (n + 1) % 100 == 0:
            print(f"  {n+1}/{len(files)}  mean per-class IoU so far {np.mean(per_image):.4f}")

    if not per_image:
        raise SystemExit("nothing scored: every label file was empty or missing")

    kind = "INT8 TFLite" if r.is_tflite else "FP32 ONNX"
    print(f"\n{kind}  {Path(a.model).name}   imgsz={a.imgsz} nc={a.nc} conf={a.conf}")
    print(f"  images scored          {len(per_image)}"
          f"   (skipped {empty_gt} with no GT polygons)")
    print(f"  images with no detection {empty_pred}")
    print(f"  mean per-class mask IoU  {np.mean(per_image):.4f}")
    print(f"  median                   {np.median(per_image):.4f}")
    if a.nc > 1:
        print("  per class (index: mean IoU over images where it appears):")
        for c in sorted(per_class_hits):
            v = per_class_hits[c]
            print(f"    {c:3d}: {np.mean(v):.4f}  (n={len(v)})")
    else:
        print("  nc=1, so this is the same quantity as a single-class union IoU")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({
            "model": a.model, "kind": kind, "imgsz": a.imgsz, "nc": a.nc,
            "conf": a.conf, "iou": a.iou,
            "images": len(per_image), "skipped_no_gt": empty_gt, "no_detection": empty_pred,
            "mean_per_class_mask_iou": float(np.mean(per_image)),
            "per_image": per_image_by_stem,
            "median": float(np.median(per_image)),
            "per_class": {str(c): float(np.mean(v)) for c, v in per_class_hits.items()},
        }, indent=2))
        print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
