#!/usr/bin/env python
"""Score a segmentation model in INT8, the way the board will run it.

WHY THIS FILE EXISTS.  Every other number in this pipeline comes from FP32 PyTorch, which
cannot answer the question the INT8 deployment poses.  The developers measured a batch of
iteratively-pruned models whose FP32 scores ALL cleared the deployment threshold and whose
INT8 scores ALL failed it -- so "it scored well in training" is not evidence that the model
you are about to flash works.  Run this before you believe any accuracy number.

Pure numpy + cv2.  No torch, no ultralytics.  That is deliberate: **this file is the
reference implementation of the Cortex-M55 POST-PROCESSOR.**  Whatever your C code does, it
has to reproduce these steps:

⚠️ **Post-processor, not the whole input pipeline** -- the scope is deliberately narrow and
worth stating, because the file is easy to over-trust.  What happens BEFORE the model is only
approximated here: your board's camera hands over a colour depth and a framing that a folder
of val images does not have.  Two known gaps, one measured and one not:
  - **colour depth**: the sensor path is RGB565, not 8 bits per channel.  Measured across
    seven of the developers' single-class checkpoints: the typical image loses **-0.0008
    mask IoU** (5%-trimmed, pooled +-0.0001 -- one constant fits all seven), and the whole
    set including the tail loses **-0.0016**, because a handful of individual frames fall
    apart entirely.  **Judge it with a trimmed mean, not the raw mean**: per checkpoint the
    raw mean swings +0.0002 to -0.0033 and reads as zero twice, and that swing is its own
    sampling noise rather than a cost that varies.  `--rgb565` reproduces it; see
    `rgb565_roundtrip` for which error bar settles it and why the mean misleads here.
  - **framing**: the developers' board scales by 1.0 (a 320x240 frame is padded, never
    resized) while these val images are resized to `--imgsz`.  So the letterbox path here
    and the board's are not the same operation, and the padding's effect has NOT been
    measured on either line.  If your camera's aspect ratio differs from your training
    images', that gap is yours to measure.

  1. letterbox to imgsz, RGB, /255, quantize with the input tensor's own (scale, zp)
  2. dequantize each output with ITS OWN (scale, zp)   <- why the export keeps them separate
  3. per level: DFL expectation (Identity at reg_max=1), anchor centres, * stride
  4. sigmoid on cls logits, threshold, class-aware NMS
  5. FOR SURVIVORS ONLY: mask = sigmoid(coef @ proto), upsample, crop to box, threshold 0.5
     -- only-survivors is why `proto @ coef` is kept out of the NPU graph: on the board it
     runs for a handful of boxes, not for all 2100 anchors.

THE SAME POST-PROCESSOR SCORES BOTH SIDES.  Point it at the FP32 ONNX and at the INT8
TFLite; the difference is then the cost of quantization and nothing else.  ⚠️ The corollary
is that this gap can never validate the post-processor itself -- both sides share it.  Only
a second, independent implementation (your C code on the board) tests that.

METRIC.  Mean per-class semantic mask IoU: for each class, the union of predicted pixels of
that class against the union of ground-truth pixels of that class, averaged over the classes
present in that image, then averaged over images.

⚠️ WHY PER-CLASS AND NOT ONE UNION OVER EVERYTHING.  The developers' own single-class version
unioned every prediction regardless of class, which is correct when there is exactly one
class and silently wrong above that: a model that segments every object perfectly but labels
them all wrongly scores a PERFECT union IoU.  Nothing asserts, because the shapes are all
valid -- you just get a plausible number that cannot see class confusion, which is the main
thing INT8 quantization damages (it is the cls head that loses resolution first).  At nc=1
the per-class form reduces to exactly the same number, so results stay comparable.

⚠️ THIS IS A SEMANTIC METRIC, NOT mask mAP.  It measures boundary quality and class identity,
not instance separation: two adjacent objects of one class merged into one blob score 1.0.
If instance separation matters to you, you need mask mAP, which needs COCO-format ground
truth and pycocotools and is NOT in this kit -- ask us.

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

# Load seg_outputs.py BY PATH, not as yolo26_seg.seg_outputs.  Importing it through the
# package runs the package's __init__, which imports torch -- and this script is meant to run
# in the export environment, which deliberately has no torch.  Going through the package
# would make a torch-free evaluator un-runnable for the exact reason it was written.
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
    """Quantize to RGB565 and expand back, the way a camera path on this board does.

    WHY IT MATTERS.  A val folder is 8 bits per channel; the sensor path is RGB565, and the
    firmware expands it back by bit replication.  That 5/6-bit quantization has zero coverage
    in any val set.  In a controlled synthetic test the developers put the same featureless
    dark texture through the single-class model twice: **with** the RGB565 round-trip it drew
    a 0.825-confidence full-frame detection, **without** it, 0.011.
    ⚠️ That pair is a measurement on synthetic input and nothing more.  A similar full-frame
    detection was once seen on a board, but that was never traced -- the camera was lying
    face-down on a desk at the time, which is a degenerate scene in its own right -- and the
    investigation was closed as out of scope.  **Do not read the synthetic result as a
    diagnosis of any particular field failure**; read it as "this colour path can make
    featureless frames behave unlike anything in your val set".

    🔴 IT IS TWO THINGS AT ONCE, AND THEY NEED TWO DIFFERENT NUMBERS.  Across seven of the
    developers' checkpoints on the full 972-image val set:

        typical image (5%-trimmed mean, pooled):  -0.0008  +- 0.0001
        whole set including the tail (raw mean):  -0.0016   (per checkpoint: +0.0002..-0.0033)

    **Both are real and they answer different questions.** The first is what a normal frame
    loses; the second is what your averaged score loses, and the gap between them *is* the
    tail -- a handful of frames collapsing is lost accuracy, not an artefact to trim away.
    Quote -0.0008 as "the cost" and you understate the aggregate drop by half.

    ⚠️ But the per-checkpoint SPREAD of the raw mean is not real.  It looks like the cost
    varies by model -- it swings +0.0002 to -0.0033 and reads as *zero* on two checkpoints --
    and the developers believed that for two revisions.  A heterogeneity test says otherwise:
    the scatter across the seven is what pure sampling noise would produce (Q = 6.1, df 6,
    critical 12.59), and one constant fits all seven.  The two "zeros" are a large positive
    tail cancelling the negative one, not an absence of cost.

    What one pair looks like per image (ratio 0.35, computed independently by both
    developers and agreeing to the digit): raw mean -0.00252 (SE 0.00102, t -2.5), trimmed
    -0.00089 (bootstrap SE 0.00027, **t -3.3**), median -0.00025.  517 images worse against
    **453 better**; the 10 worst carry **85%** of the net difference; only 6 of 972 move by
    more than 0.10, and 2 of those improve.

    **So the typical image loses a little, and a handful of frames fall apart.** It is the
    second half that should worry you, and it is the half an averaged score cannot show.

    ⚠️ HOW TO READ IT.  Run with `--out` twice (once with `--rgb565`) and difference the
    `per_image` maps.  Then, in this order and BEFORE you look at the mean:

        median and 5%-trimmed mean   -- the centre, immune to the tail
        sign test (how many images got worse vs better)
        only then the mean, knowing a handful of frames may own it

    On the developers' seven checkpoints the **5%-trimmed mean won on every axis**: 7/7 in
    the same direction, 6/7 significant on a single checkpoint, pooled |t| 7.4 -- against
    5/7, 3/7 and 3.9 for the raw mean.  (Sign test came second; the median is consistent but
    weak.)  The reason is the tail: on one checkpoint the trimmed mean's bootstrap SE is
    0.00027 against the raw mean's 0.00102, **3.8x tighter on the same 972 images**.
    ⭐ So one checkpoint is enough IF you use the right statistic -- what is scarce here is
    not data, it is the estimator.  Print all three up front rather than reaching for them
    once you suspect a tail: whether there is a tail is precisely what you do not know yet.

    ⚠️ THEN GO LOOK AT THE WORST FRAMES -- two shortcuts that do not work:
      - **You cannot screen by brightness.**  Damaged frames do skew darker (consistent
        across all seven checkpoints), but the global correlation is ~0: the association
        exists only in the tail.  Brightness finds some and misses most.
      - **You cannot reuse a high-risk frame list after retraining.**  Which frames are
        fragile is model-specific: across seven checkpoints the ten worst frames overlapped
        by 0.8 on average (chance would be 0.1 -- above chance, but still mostly disjoint).
        Audit again after every retrain.
    And test the empty, dark, featureless scenes your camera will actually see: they carry
    no ground truth, appear in no accuracy metric, and are exactly where this bites.
    **Why it is a flag and not the default**: a shift this small, reported through a mean
    this unstable, would move every published number for a reason the number cannot express.

    ⚠️ JUDGE SIGNIFICANCE WITH THE PAIRED ERROR (~0.001), NOT THE +-0.002 RETRAINING BAND.
    That band is the spread of scores when a model is RETRAINED with a different data order.
    Here nothing is retrained -- same weights, same images, only the input colour depth
    differs -- so that variance is absent by construction, and using it is roughly 2x too
    lenient.  Both developers judged this effect against the wrong band first; the two
    denominators disagree about whether the effect exists.

    ⚠️ MEASURE IT ON THE WHOLE VAL SET.  The same model on the first 120 images gives
    -0.0049, about twice the full-set figure, and its clean score is 0.009 off the full-set
    one.  With a handful of images carrying the result, a convenient subset is not a safe
    one: what you are measuring is smaller than the variation between subsets.

    BIT REPLICATION, NOT `<<3`, AND THAT IS MEASURED.  Both expansions were described to the
    developers second-hand; the board's own int8 tensors decided between them.  Each
    expansion can only produce a fixed set of values -- 32 levels for R/B, 64 for G -- so the
    data is decisive: bit replication (31 -> 255) accounted for 100.0000% of content pixels
    on all three channels of three frames, while a plain left shift (31 -> 248) accounted for
    24-26% of R and B.
    ⚠️ Note what idempotency would NOT have shown, since it is the obvious thing to reach
    for: it proves the transform is stable, not that it is the firmware's -- `<<3` is
    idempotent too.  **A self-consistent formula and the right formula look identical; what
    separates them is the set of values each one can reach.**

    THE SAME CHECK PINS THE ORDER, which is easy to get backwards.  The letterbox padding is
    114, and 114 is not reachable by either expansion -- so the firmware converts at capture
    and pads afterwards.  Hence this runs on the SOURCE image, before letterbox.  Applying it
    after a resize measures something softer than the board sees, because interpolation
    smooths away the very quantization steps that cause the problem.
    """
    a = im.astype(np.int32)
    b5, g6, r5 = a[..., 0] >> 3, a[..., 1] >> 2, a[..., 2] >> 3   # cv2 order is BGR
    b = (b5 << 3) | (b5 >> 2)
    g = (g6 << 2) | (g6 >> 4)
    r = (r5 << 3) | (r5 >> 2)
    return np.stack([b, g, r], -1).astype(np.uint8)


def dfl_expect(b: np.ndarray, reg_max: int) -> np.ndarray:
    """Turn 4*reg_max DFL logits into 4 ltrb distances.  Identity when reg_max == 1.

    YOLO26 ships reg_max=1, so this is a no-op and the M55 has no softmax to run.  A YOLOv8
    model has reg_max=16 and does need it -- one concrete cost of that architecture here.
    """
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

    Returns {class_index: bool mask}.  Absent classes are absent from the dict rather than
    present-and-empty, because "this image has no instances of class c" and "the model found
    none either" must not be scored as a perfect match for every class in the dataset.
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
    """Output POSITIONS per branch, from the exporter's fixed signature order.

    Position, never shape.  With reg_max=1 a box tensor ends in 4, so shape-based grouping
    works at nc=80 and breaks by construction at nc=4 (box vs cls) and nc=32 (cls vs coef) --
    both of which arise the moment you train on your own dataset.  See src/yolo26_seg/
    seg_outputs.py for the full argument; shapes are used below only to CHECK this mapping.
    """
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
            # Raises on a definite contradiction, warns when nc makes shapes unable to
            # discriminate.  Printing the table is the only way to notice a wrong --nc that
            # happens to stay self-consistent.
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
            # ONNX outputs also arrive in signature order, so the same positions apply.
            raw = [t.astype(np.float32)
                   for t in self.sess.run(None, {self.in_name: np.transpose(x, (0, 3, 1, 2))})]

        bi, ci, ki, pi = _groups(len(raw))
        box, cls, coef, proto = [raw[i] for i in bi], [raw[i] for i in ci], \
                                [raw[i] for i in ki], raw[pi][0]

        # The 4-output export concatenates the three levels per branch.  Split it back at the
        # level boundaries so every line below runs identically for both shapes.  With n
        # anchors, P3 holds s = n*16/21 of them (s + s/4 + s/16 = n): 1600/400/100 at 320.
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
    # No defaults for these three: a wrong dataset or class count produces a complete,
    # plausible, wrong table rather than an error, so they are stated explicitly every run.
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--label-dir", required=True, help="YOLO-seg polygon labels")
    ap.add_argument("--nc", type=int, required=True, help="class count of YOUR dataset")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--rgb565", action="store_true",
                    help="quantize to RGB565 and expand back before scoring, as a sensor "
                         "path does. OFF by default so your numbers stay comparable with the "
                         "developers' published ones; the measured cost is under the noise "
                         "band (see rgb565_roundtrip). Turn it on when you care about false "
                         "positives on empty or dark frames.")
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
            # At capture, BEFORE any resize: the 114 letterbox padding is unreachable by the
            # sensor's expansion, which is how we know the firmware converts first and pads
            # second.  After a resize, interpolation would smooth the quantization steps away.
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
            conf, which = p.max(1), p.argmax(1)      # KEEP the winning class, unlike a
            m = conf > a.conf                        # class-agnostic union metric
            if m.any():
                boxes_all.append(xyxy[m]); scores_all.append(conf[m])
                cls_all.append(which[m]); coef_all.append(k[m])

        pred: dict[int, np.ndarray] = {}
        if boxes_all:
            boxes = np.concatenate(boxes_all); scores = np.concatenate(scores_all)
            clss = np.concatenate(cls_all); coefs = np.concatenate(coef_all)
            # Class-AWARE NMS: suppressing across classes would delete a correct detection
            # that merely overlaps a different object, and that loss would land in the metric
            # as a segmentation error.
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
                # crop to the box: the prototypes are global, so a mask must be confined to
                # its own detection (this is what ultralytics' process_mask does)
                cx1, cy1 = max(int(bx1), 0), max(int(by1), 0)
                cx2, cy2 = min(int(np.ceil(bx2)), a.imgsz), min(int(np.ceil(by2)), a.imgsz)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                acc = pred.setdefault(int(clss[i]), np.zeros((a.imgsz, a.imgsz), dtype=bool))
                acc[cy1:cy2, cx1:cx2] |= mk[cy1:cy2, cx1:cx2]
        else:
            empty_pred += 1

        # Score every class present in GT or predicted.  A class the model invented where the
        # GT has none scores 0 and must count, or hallucination would be free.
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
