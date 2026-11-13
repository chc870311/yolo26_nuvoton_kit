#!/usr/bin/env python
"""Compare the firmware's C++ pre/post-processing with the server's PC references.

    python tests/host/compare_reference.py --project <generated project dir> [--seeds 20]

Needs numpy + opencv (only this test does; gen_project.py is stdlib-only) and g++/gcc on
PATH (e.g. w64devkit).  No board, no TensorFlow: the model outputs are synthetic int8
tensors with the real shapes and quantisation of the generated model, which is what the
post-processor consumes.

The reference side imports the server's own helpers (anchors_for, nms, dfl_expect,
letterbox) from the deploy checkout's tools/ and transcribes their main loops line by
line (eval_tflite.py L145-170 / postprocess_reference.py L256-309).  The one deliberate
change: candidates are ordered with a STABLE sort, as the firmware does.  numpy's default
argsort breaks score ties arbitrarily, and int8 logits tie often, so without this the two
sides could keep different -- equally valid -- boxes among exact ties.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TOOL = HERE.parent.parent


def load_module(path: Path):
    # the reference lives in the deploy checkout's tools/, which the server owns:
    # do not leave a __pycache__ behind in it
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def build_runner(project: Path, work: Path) -> Path:
    gpp, gcc = shutil.which("g++"), shutil.which("gcc")
    if not gpp or not gcc:
        sys.exit("g++/gcc not found on PATH")
    app = project / "app"
    font_o = work / "font.o"
    subprocess.run([gcc, "-c", "-O2", str(project / "vendor/nuvoton/Device/Display/Font8_16.c"),
                    "-o", str(font_o)], check=True)
    exe = work / ("host_runner.exe" if sys.platform == "win32" else "host_runner")
    subprocess.run([gpp, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I", str(app), "-I", str(project / "generated"),
                    str(HERE / "host_runner.cpp"), str(app / "yolo26_postprocess.cpp"),
                    str(app / "yolo26_preprocess.cpp"), str(app / "yolo26_draw.cpp"),
                    str(font_o), "-o", str(exe)], check=True)
    return exe


def read_spec(project: Path) -> dict:
    """The output table as the firmware sees it, from generated/model_config.hpp."""
    info = json.loads((project / "BUILD_INFO.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(TOOL))
    from deploytool.manifest import load
    dep = load(info["model_dir"])
    return {"dep": dep, "info": info}


# ---------------------------------------------------------------------- synthetic outputs
def synth_outputs(dep, rng: np.random.Generator, n_obj: int):
    """int8 tensors with the model's shapes/quantisation: a low background plus a few
    planted objects, each a 3x3 cluster of overlapping boxes so NMS has work to do."""
    outs = [None] * len(dep.outputs)

    def q(x, o):
        return np.clip(np.round(x / o.scale + o.zero_point), -128, 127).astype(np.int8)

    if dep.decoded is not None:
        return [synth_decoded(dep, rng, n_obj, q)]

    nc = dep.num_classes

    def put(o, off, x):
        # a level's rows of an output (the whole tensor unless the levels are concatenated)
        if outs[o.index] is None:
            outs[o.index] = np.zeros(o.shape, np.int8)
        outs[o.index][0, off:off + x.shape[1]] = x[0]

    for L in dep.levels:
        A = L.grid_w * L.grid_h
        ltrb = rng.uniform(0.3, 3.0, size=(1, A, 4)).astype(np.float32)
        logit = rng.normal(-6.0, 1.5, size=(1, A, nc)).astype(np.float32)
        for _ in range(n_obj):
            cx, cy = rng.integers(1, L.grid_w - 1), rng.integers(1, L.grid_h - 1)
            k = rng.integers(0, nc)
            base = rng.uniform(1.0, 4.0, size=4)
            peak = rng.uniform(-1.5, 2.5)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    a = (cy + dy) * L.grid_w + (cx + dx)
                    ltrb[0, a] = base + np.array([dx, dy, -dx, -dy]) + rng.normal(0, 0.2, 4)
                    logit[0, a, k] = peak - 0.5 * (abs(dx) + abs(dy)) + rng.normal(0, 0.3)
        put(L.box, L.anchor_offset, q(ltrb, L.box))
        put(L.cls, L.anchor_offset, q(logit, L.cls))
        if L.coef is not None:
            put(L.coef, L.anchor_offset,
                rng.integers(-128, 128, size=(1, A, L.coef.shape[-1]), dtype=np.int16).astype(np.int8))
    if dep.proto is not None:
        # smooth-ish prototypes so masks have regions, not salt-and-pepper
        ph, pw, nm = dep.proto.shape[1:]
        base = rng.normal(0, 1, size=(ph // 8, pw // 8, nm)).astype(np.float32)
        smooth = cv2.resize(base, (pw, ph), interpolation=cv2.INTER_CUBIC)
        outs[dep.proto.index] = q(smooth[None] * 2.0, dep.proto)
    return outs


def synth_decoded(dep, rng: np.random.Generator, n_obj: int, q):
    """The stock single-output head [1, 4+nc, A]: normalised cx cy w h + probabilities, with
    a few planted objects, each a run of neighbouring anchors with overlapping boxes."""
    o = dep.decoded
    nc, A = o.shape[1] - 4, o.shape[2]
    t = np.zeros((4 + nc, A), np.float32)
    t[0:2] = rng.uniform(0.0, 1.0, size=(2, A))
    t[2:4] = rng.uniform(0.01, 0.3, size=(2, A))
    t[4:] = rng.uniform(0.0, 0.03, size=(nc, A))
    for _ in range(3 * n_obj):
        a, k = int(rng.integers(0, A - 9)), int(rng.integers(0, nc))
        base = np.concatenate([rng.uniform(0.2, 0.8, 2), rng.uniform(0.05, 0.4, 2)])
        peak = rng.uniform(0.1, 0.95)
        for j in range(9):
            t[0:4, a + j] = base + rng.normal(0, 0.01, 4)
            t[4 + k, a + j] = max(0.0, peak - 0.03 * j + rng.normal(0, 0.02))
    return q(t[None], o)


def ref_detect_decoded(ev, dep, outs, conf, iou, max_det, cap, agnostic=False):
    """ultralytics non_max_suppression(multi_label=False) on the stock single-output head:
    best class per anchor (first maximum), score > conf, cx cy w h times the input size, then
    the same class-offset NMS as ref_detect."""
    o = dep.decoded
    t = dequant(outs[o.index], o)[0]                   # (4+nc, A)
    p = t[4:].T
    best = p.argmax(1)
    cf = p[np.arange(p.shape[0]), best]
    m = cf > conf
    if not m.any():
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    size = np.array([dep.input_w, dep.input_h], np.float32)
    cxcy, wh = t[0:2].T[m] * size, t[2:4].T[m] * size
    boxes = np.concatenate([cxcy - wh / 2.0, cxcy + wh / 2.0], 1)
    scores, clss = cf[m], best[m]
    nb = boxes if agnostic else boxes + clss[:, None] * 8192.0
    keep = stable_nms(ev, nb, scores, iou, cap)[:max_det]
    return boxes[keep], scores[keep], clss[keep]


def dequant(t, o):
    return (t.astype(np.float32) - o.zero_point) * o.scale


def level_rows(outs, o, L):
    """Level L's rows of output o, dequantised, shape (1, anchors, channels)."""
    return dequant(outs[o.index][:, L.anchor_offset:L.anchor_offset + L.grid_w * L.grid_h], o)


# ---------------------------------------------------------------------- references
def ref_detect(ev, dep, outs, conf, iou, max_det, cap, agnostic=False):
    """eval_tflite.py L145-170 (class-aware NMS via the 8192 offset)."""
    if dep.decoded is not None:
        return ref_detect_decoded(ev, dep, outs, conf, iou, max_det, cap, agnostic)
    anchors = ev.anchors_for(dep.input_w)
    boxes_all, scores_all, cls_all = [], [], []
    for L, anc, stride in zip(dep.levels, anchors, ev.STRIDES):
        b = level_rows(outs, L.box, L)[0]
        c = level_rows(outs, L.cls, L)[0]
        p = 1.0 / (1.0 + np.exp(-c))
        lt, rb = b[:, :2], b[:, 2:]
        x1y1 = anc - lt
        x2y2 = anc + rb
        cxcy = (x1y1 + x2y2) / 2.0
        wh = x2y2 - x1y1
        xyxy = np.concatenate([cxcy - wh / 2, cxcy + wh / 2], 1) * stride
        best = p.argmax(1)
        cf = p[np.arange(p.shape[0]), best]
        m = cf > conf
        if m.any():
            boxes_all.append(xyxy[m]); scores_all.append(cf[m]); cls_all.append(best[m])
    if not boxes_all:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    boxes = np.concatenate(boxes_all); scores = np.concatenate(scores_all); clss = np.concatenate(cls_all)
    nb = boxes if agnostic else boxes + clss[:, None] * 8192.0
    keep = stable_nms(ev, nb, scores, iou, cap)[:max_det]
    return boxes[keep], scores[keep], clss[keep]


def ref_segment(pr, dep, outs, conf, iou, max_det, cap, with_cls=False, agnostic=True):
    """postprocess_reference.py L256-309, returning the kept boxes and the union mask (and,
    with_cls, each box's best class: the hair reference has one class and never needed it;
    multi-class COCO-seg boards report it).  agnostic=False: per-class NMS, as
    eval_seg_coco_int8.py (COCO-seg accuracy_pc) does it."""
    imgsz = dep.input_w
    anchors = pr.anchors_for(imgsz)
    reg_max = 1
    boxes_all, scores_all, coef_all, cls_all = [], [], [], []
    for L, anc, stride in zip(dep.levels, anchors, pr.STRIDES):
        bd = level_rows(outs, L.box, L)
        cd = level_rows(outs, L.cls, L)
        cf = level_rows(outs, L.coef, L)
        b, c, k = pr.dfl_expect(bd[0], reg_max), cd[0], cf[0]
        p = 1.0 / (1.0 + np.exp(-c))
        lt, rb = b[:, :2], b[:, 2:]
        x1y1, x2y2 = anc - lt, anc + rb
        cxcy, wh = (x1y1 + x2y2) / 2.0, x2y2 - x1y1
        xyxy = np.concatenate([cxcy - wh / 2, cxcy + wh / 2], 1) * stride
        cmax = p.max(1)
        m = cmax > conf
        if m.any():
            boxes_all.append(xyxy[m]); scores_all.append(cmax[m]); coef_all.append(k[m])
            cls_all.append(p.argmax(1)[m])
    union = np.zeros((imgsz, imgsz), dtype=bool)
    if not boxes_all:
        return (np.zeros((0, 4)), np.zeros(0), union) + ((np.zeros(0, int),) if with_cls else ())
    boxes = np.concatenate(boxes_all)
    scores = np.concatenate(scores_all)
    coefs = np.concatenate(coef_all)
    clss = np.concatenate(cls_all)
    keep = stable_nms(pr, boxes if agnostic else boxes + clss[:, None] * 8192.0, scores, iou, cap)[:max_det]
    boxes, coefs, scores, clss = boxes[keep], coefs[keep], scores[keep], clss[keep]

    proto = dequant(outs[dep.proto.index], dep.proto)[0]
    ph, pw, _ = proto.shape
    logits = proto.reshape(-1, proto.shape[-1]) @ coefs.T
    masks = 1.0 / (1.0 + np.exp(-logits))
    masks = masks.reshape(ph, pw, -1)
    masks = cv2.resize(masks, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    if masks.ndim == 2:
        masks = masks[:, :, None]
    for i, (bx1, by1, bx2, by2) in enumerate(boxes):
        mk = masks[:, :, i] > 0.5
        crop = np.zeros_like(mk)
        cx1, cy1 = max(int(bx1), 0), max(int(by1), 0)
        cx2, cy2 = min(int(np.ceil(bx2)), imgsz), min(int(np.ceil(by2)), imgsz)
        if cx2 > cx1 and cy2 > cy1:
            crop[cy1:cy2, cx1:cx2] = mk[cy1:cy2, cx1:cx2]
        union |= crop
    return (boxes, scores, union) + ((clss,) if with_cls else ())


def stable_nms(mod, boxes, scores, iou_thr, cap):
    """mod.nms with its argsort made stable (see module docstring), and limited to the
    `cap` best candidates exactly like the firmware's fixed-size candidate buffer.  When
    more anchors pass the threshold than the buffer holds, the firmware keeps the best
    `cap` (score, then decode order) -- identical to truncating the stable order here."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind="stable")[:cap]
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


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="a project written by gen_project.py")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--objects", type=int, default=6, help="planted objects per level")
    a = ap.parse_args()

    project = Path(a.project).resolve()
    s = read_spec(project)
    dep = s["dep"]
    tools = Path(dep.model_dir).parent.parent / "tools"
    if dep.task == "segment":
        refmod = load_module(tools / "postprocess_reference.py")
    else:
        refmod = load_module(tools / "eval_tflite.py")
    print(f"model {dep.name} ({dep.task}); reference {refmod.__file__}")

    cfg_text = (project / "generated" / "model_config.hpp").read_text(encoding="utf-8")
    cap = int(re.search(r"#define Y26_MAX_CANDIDATES\s+(\d+)", cfg_text).group(1))
    agnostic = s["info"]["thresholds"]["nms"] == "agnostic"
    work = Path(tempfile.mkdtemp(prefix="y26host_"))
    exe = build_runner(project, work)
    failures = 0

    # ---- post-processing, several thresholds x seeds
    for conf in (0.25, 0.05):
        for seed in range(a.seeds):
            rng = np.random.default_rng(seed)
            outs = synth_outputs(dep, rng, a.objects)
            raw = work / "outputs.bin"
            raw.write_bytes(b"".join(o.tobytes() for o in outs))
            iou, max_det = 0.7, (32 if dep.task == "segment" else 100)
            r = subprocess.run([str(exe), "post", str(raw), str(work / "dets.txt"),
                                str(work / "union.bin"), str(conf), str(iou), str(max_det)],
                               capture_output=True, text=True)
            if r.returncode:
                print(r.stderr); sys.exit("host_runner failed")
            cpp = np.loadtxt(work / "dets.txt", ndmin=2).reshape(-1, 6)

            if dep.task == "segment":
                rb, rs, runion, rc = ref_segment(refmod, dep, outs, conf, iou, max_det, cap, with_cls=True,
                                                 agnostic=agnostic)
            else:
                rb, rs, rc = ref_detect(refmod, dep, outs, conf, iou, max_det, cap, agnostic=agnostic)

            ok = len(cpp) == len(rs)
            msg = f"n={len(cpp)} vs {len(rs)}"
            if ok and len(rs):
                db = np.abs(cpp[:, :4] - rb).max()
                ds = np.abs(cpp[:, 4] - rs).max()
                same_cls = bool((cpp[:, 5].astype(int) == rc).all())
                ok = db < 1e-3 and ds < 1e-5 and same_cls
                msg += f"  max|dbox|={db:.2e} max|dscore|={ds:.2e} cls_equal={same_cls}"
            if dep.task == "segment":
                cu = np.fromfile(work / "union.bin", dtype=np.uint8).reshape(runion.shape).astype(bool)
                diff = int((cu ^ runion).sum())
                inter, uni = int((cu & runion).sum()), int((cu | runion).sum())
                miou = inter / uni if uni else 1.0
                ok = ok and miou > 0.999
                msg += f"  mask px={int(runion.sum())} diff_px={diff} IoU(cpp,ref)={miou:.5f}"
            print(f"  post conf={conf:<4} seed={seed:<2} {'OK  ' if ok else 'FAIL'} {msg}  [{r.stderr.strip()}]")
            failures += not ok

    # ---- pre-processing: 320x240 (ratio 1, the deployed case) and 640x480 (resampling)
    letterbox = getattr(refmod, "letterbox")
    for fw, fh in ((320, 240), (640, 480), (300, 200)):
        rng = np.random.default_rng(100 + fw)
        frame = rng.integers(0, 65536, size=(fh, fw), dtype=np.uint16)
        (work / "frame.bin").write_bytes(frame.astype("<u2").tobytes())
        r = subprocess.run([str(exe), "pre", str(work / "frame.bin"), str(fw), str(fh),
                            str(work / "input.bin")], capture_output=True, text=True)
        if r.returncode:
            print(r.stderr); sys.exit("host_runner failed")
        got = np.fromfile(work / "input.bin", dtype=np.int8).reshape(dep.input_h, dep.input_w, 3)
        r5 = (frame >> 11) & 0x1F; g6 = (frame >> 5) & 0x3F; b5 = frame & 0x1F
        rgb = np.stack([(r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2)], -1).astype(np.uint8)
        bgr = rgb[:, :, ::-1].copy()
        im, _, _ = letterbox(bgr, dep.input_w)                 # reference: BGR in, as cv2.imread
        x = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        want = np.clip(np.round(x / dep.input_scale + dep.input_zero_point), -128, 127).astype(np.int8)
        d = np.abs(got.astype(int) - want.astype(int))
        exact = fw * dep.input_h == fh * dep.input_w or (fw, fh) == (320, 240)
        ok = (d.max() == 0) if exact else (d.max() <= 2 and d.mean() < 0.5)
        print(f"  pre  {fw}x{fh}: {'OK  ' if ok else 'FAIL'} max|diff|={d.max()} mean={d.mean():.4f} "
              f"({'must be exact' if exact else 'resampled; cv2 uses fixed-point weights'})  [{r.stderr.strip()}]")
        failures += not ok

    shutil.rmtree(work, ignore_errors=True)
    print(f"\n{'ALL OK' if not failures else f'{failures} FAILURE(S)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
