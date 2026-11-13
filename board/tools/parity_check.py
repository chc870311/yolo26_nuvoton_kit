#!/usr/bin/env python
"""Board-vs-PC parity: does the board compute exactly what the PC int8 model computes?

    python tools/parity_check.py --project builds\\seg_hair_320 ^
                                 --images <folder of test images> [--frame 320x320]

The accuracy in manifest.json (accuracy_pc) was measured on the PC with the int8 .tflite.
It carries over to the board only if the board produces the same numbers for the same
input.  This checks that, end to end, for any number of images:

  1. generates a parity-server build of the project (gen_project.py --parity-rx, 921600 baud)
     and flashes it once
  2. for every image: crops it to the frame size (--frame, default the project's camera
     size; cover + centre crop, the way a camera would frame it), quantises it to RGB565,
     sends it to the board over the UART; the board reports CRC-32s of the input tensor and
     every output tensor, a hex dump of the outputs, the detections and (segment) the union
     mask
  3. runs the PC int8 .tflite (ai_edge_litert, the interpreter the server's references use)
     on the same frame, through the same letterbox, twice:
       - TFLite reference kernels : the board must match these BIT FOR BIT
       - default kernels (XNNPACK): what accuracy_pc was measured with; reported as a delta
     and compares input tensor, output tensors, detections (server's reference
     post-processing) and the union mask
  4. if <image>_mask.png sits next to the image (testdata/hair), also reports the mask IoU
     against that ground truth for the board and for XNNPACK.  That is NOT a deployment error
     -- it shows how much the kernel difference moves the accuracy on this image.
  5. writes <run>/<image>/parity.json + parity.png (board | PC reference | PC XNNPACK) and
     <run>/summary.json

--frame 320x240 is what the camera produces (40 grey rows above and below in the model
input); --frame 320x320 reproduces the server's evaluation framing for square images (no
padding).  Needs numpy, opencv, ai-edge-litert, pyserial (conda env y26deploy), Keil, board.
--reference: the PC reference post-processing (letterbox, anchors, NMS) to compare against;
by default tools/postprocess_reference.py or tools/eval_tflite.py of the model's repo, or in
the kit seg/scripts/eval_seg_int8.py or detect/scripts/eval_tflite.py.
Exit code 0 = the board matched the PC reference kernels on every image.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import serial

HERE = Path(__file__).resolve().parent
TOOL = HERE.parent
sys.path.insert(0, str(TOOL))
sys.path.insert(0, str(HERE))
import board_run  # noqa: E402
from deploytool import codegen  # noqa: E402
from deploytool.manifest import load  # noqa: E402

PAR = re.compile(r"\[parity\] (.*)")
DUMP = re.compile(r"^\[pdump\] (\d+) (\d+) ([0-9a-f]+)$")
KV = re.compile(r"(\w+)=([^\s]+)")
BAUD = 921600                   # verified on the Nu-Link2 VCOM (2000000 is not)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def load_module(path: Path):
    """Import a file without leaving __pycache__ behind (the deploy tools/ are the server's)."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def find_reference(dep, given):
    """The PC reference post-processing the board is compared with.  models/<name>/ sits in a
    repo whose tools/ (model repos) or detect|seg/scripts/ (partner kit) holds it."""
    if given:
        p = Path(given).resolve()
        if not p.is_file():
            sys.exit(f"--reference {given}: no such file")
        return p
    root = Path(dep.model_dir).resolve().parent.parent
    if dep.task == "segment":
        cands = [root / "tools" / "postprocess_reference.py", root / "seg" / "scripts" / "eval_seg_int8.py"]
    else:
        cands = [root / "tools" / "eval_tflite.py", root / "detect" / "scripts" / "eval_tflite.py"]
    for p in cands:
        if p.is_file():
            return p
    looked = "".join(f"\n  {p}" for p in cands)
    sys.exit(f"no PC reference post-processing found for {dep.model_dir}; looked for:{looked}\n"
             "pass --reference <file>")


# ------------------------------------------------------------------------------- frames
def cover_crop(img: np.ndarray, w: int, h: int, interp) -> np.ndarray:
    """Scale to cover w x h, centre-crop (how a camera with that aspect would frame it)."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    rw, rh = max(w, round(iw * s)), max(h, round(ih * s))
    img = cv2.resize(img, (rw, rh), interpolation=interp)
    x0, y0 = (rw - w) // 2, (rh - h) // 2
    return img[y0:y0 + h, x0:x0 + w]


def make_frame(image: Path, w: int, h: int) -> np.ndarray:
    """RGB565 frame (uint16, row-major) from any photo."""
    bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if bgr is None:
        sys.exit(f"cannot read {image}")
    rgb = cover_crop(bgr, w, h, cv2.INTER_LINEAR)[..., ::-1].astype(np.uint16)
    return ((rgb[..., 0] >> 3) << 11) | ((rgb[..., 1] >> 2) << 5) | (rgb[..., 2] >> 3)


def rgb565_to_bgr(frame: np.ndarray) -> np.ndarray:
    """The firmware's expansion (yolo26_preprocess.cpp Unpack565), as BGR for cv2."""
    r5, g6, b5 = (frame >> 11) & 0x1F, (frame >> 5) & 0x3F, frame & 0x1F
    rgb = np.stack([(r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2)], -1)
    return rgb.astype(np.uint8)[..., ::-1].copy()


def gt_in_model_space(gt_path: Path, w: int, h: int, imgsz: int, ratio: float, pad) -> np.ndarray:
    """The dataset mask through the same crop + letterbox as the image (nearest)."""
    g = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    g = cover_crop(g, w, h, cv2.INTER_NEAREST) > 127
    nw, nh = int(round(w * ratio)), int(round(h * ratio))
    g = cv2.resize(g.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
    out = np.zeros((imgsz, imgsz), bool)
    px, py = int(round(pad[0])), int(round(pad[1]))
    out[py:py + nh, px:px + nw] = g
    return out


# ------------------------------------------------------------------------------- board side
def parse_report(lines: list[str]) -> dict:
    b: dict = {"outputs": {}, "dets": [], "masks": [], "dump": {}}
    for l in lines:
        if (m := DUMP.match(l)):
            b["dump"].setdefault(int(m.group(1)), []).append((int(m.group(2)), bytes.fromhex(m.group(3))))
            continue
        m = PAR.search(l)
        if not m:
            continue
        body = m.group(1)
        kv = dict(KV.findall(body))
        if body.startswith("frame "):
            b["frame"] = {"w": int(kv["w"]), "h": int(kv["h"]), "crc32": int(kv["crc32"], 16)}
        elif body.startswith("input "):
            b["input"] = {"bytes": int(kv["bytes"]), "crc32": int(kv["crc32"], 16)}
        elif body.startswith("inference_ms"):
            b["timing"] = {k: float(v) for k, v in kv.items()}
        elif body.startswith("output "):
            b["outputs"][int(body.split()[1])] = {"bytes": int(kv["bytes"]), "crc32": int(kv["crc32"], 16)}
        elif body.startswith("det "):
            box = [float(v) for v in body.split("box=")[1].split()]
            b["dets"].append(box + [float(kv["score"]), int(kv["cls"])])
        elif body.startswith("mask "):
            b["masks"].append({k: float(v) for k, v in kv.items()})
        elif body.startswith("union "):
            b["union"] = {"area": int(kv["area"]), "crc32": int(kv["crc32"], 16)}
        elif body.startswith("end"):
            b["complete"] = True
    return b


def board_tensors(b: dict, dep) -> list[np.ndarray | None]:
    """Reassemble the dumped outputs; a CRC mismatch here means the UART lost bytes."""
    outs: list[np.ndarray | None] = []
    for o in sorted(dep.outputs, key=lambda o: o.index):
        data = b"".join(r for _, r in sorted(b["dump"].get(o.index, [])))
        want = b["outputs"].get(o.index)
        if not want or len(data) != want["bytes"] or zlib.crc32(data) != want["crc32"]:
            outs.append(None)
            continue
        outs.append(np.frombuffer(data, dtype=np.int8).reshape(o.shape))
    return outs


class ParityLink:
    """The parity server on the board: send a frame, collect its report."""

    def __init__(self, port: str, log_path: Path):
        self.ser = serial.Serial(port, BAUD, timeout=0.2)
        self.log = open(log_path, "a", encoding="utf-8", newline="\n")
        self.buf = b""

    def lines(self, until: str, timeout: float) -> list[str]:
        out, end = [], time.time() + timeout
        while time.time() < end:
            data = self.ser.read(65536)
            if data:
                self.buf += data
            while b"\n" in self.buf:
                raw, self.buf = self.buf.split(b"\n", 1)
                line = raw.decode("ascii", "replace").rstrip("\r")
                self.log.write(line + "\n")
                out.append(line)
                if until in line:
                    return out
        raise TimeoutError(f"no '{until}' from the board within {timeout:.0f} s")

    def run(self, frame: np.ndarray) -> list[str]:
        h, w = frame.shape
        self.ser.write(f"Y26F {w} {h}\n".encode() + frame.astype("<u2").tobytes())
        return self.lines("[parity] end", 120)

    def close(self):
        self.ser.close()
        self.log.close()


def flash_parity_server(info: dict, out: Path, thr: dict, ref_kernels: bool = False) -> None:
    nms = {"agnostic": "agnostic", "per-class": "class"}[thr["nms"]]
    cmd = [sys.executable, str(TOOL / "gen_project.py"), "--model-dir", info["model_dir"],
           "--bsp", info["bsp"], "--out", str(out), "--force", "--parity-rx", "--uart-baud", str(BAUD),
           "--conf", str(thr["conf"]), "--iou", str(thr["iou"]), "--max-det", str(thr["max_det"]),
           "--nms", nms, "--arena-kib", str(info["arena_bytes"] // 1024)] + (["--ref-kernels"] if ref_kernels else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"gen_project failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    pinfo = json.loads((out / "BUILD_INFO.json").read_text(encoding="utf-8"))
    uv4, uvprojx = board_run.find_uv4(None), Path(pinfo["keil_project"])
    logs = out / "board_runs"
    logs.mkdir(exist_ok=True)
    print("== build + flash the parity server ...", flush=True)
    if board_run.run_uv4(uv4, "b", uvprojx, logs / "build.log", 900) >= 2:
        sys.exit(f"build failed, see {logs / 'build.log'}")
    board_run.run_uv4(uv4, "f", uvprojx, logs / "flash.log", 300)
    if "Programming Done" not in (logs / "flash.log").read_text(errors="replace"):
        sys.exit(f"flash failed, see {logs / 'flash.log'}")


# ------------------------------------------------------------------------------- PC side
def pc_reference(dep, refmod, frame: np.ndarray, tflite: Path, kernels: str):
    """kernels: "ref" = TFLite's reference kernels (what TFLM + Ethos-U reproduce bit for bit);
    "default" = the interpreter's default (XNNPACK), which is what accuracy_pc was measured with."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    im, ratio, pad = refmod.letterbox(rgb565_to_bgr(frame), dep.input_w)   # the server's letterbox
    x = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    xq = np.clip(np.round(x / dep.input_scale + dep.input_zero_point), -128, 127).astype(np.int8)[None]
    kind = OpResolverType.BUILTIN_REF if kernels == "ref" else OpResolverType.AUTO
    it = Interpreter(model_path=str(tflite), num_threads=4, experimental_op_resolver_type=kind)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], xq)
    it.invoke()
    details = it.get_output_details()
    by_name = {d["name"]: d for d in details}
    outs = []
    for o in sorted(dep.outputs, key=lambda o: o.index):
        d = by_name.get(o.name) or details[o.index]
        t = it.get_tensor(d["index"])
        s, zp = d["quantization"]
        if list(t.shape) != list(o.shape) or abs(s - o.scale) > 1e-9 * max(1.0, abs(o.scale)) or zp != o.zero_point:
            sys.exit(f"PC output {o.name} does not match the manifest table")
        outs.append(t.copy())
    return xq, outs, ratio, pad


def compare_dets(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: (n, 6) x1 y1 x2 y2 score cls, both in model coordinates and in output order."""
    r = {"count": [len(a), len(b)], "same_count": len(a) == len(b)}
    if len(a) and len(a) == len(b):
        r["max_box_diff_px"] = float(np.abs(a[:, :4] - b[:, :4]).max())
        r["max_score_diff"] = float(np.abs(a[:, 4] - b[:, 4]).max())
        r["same_classes"] = bool((a[:, 5].astype(int) == b[:, 5].astype(int)).all())
    return r


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int((a | b).sum())
    return int((a & b).sum()) / u if u else 1.0


def draw(frame_bgr, dets, union, ratio, pad, labels, title, gt=None):
    """Result in model space (the letterboxed 320x320 the model saw), 2x."""
    im = np.full((round(frame_bgr.shape[0] * ratio) + 2 * round(pad[1]),
                  round(frame_bgr.shape[1] * ratio) + 2 * round(pad[0]), 3), 114, np.uint8)
    nh, nw = round(frame_bgr.shape[0] * ratio), round(frame_bgr.shape[1] * ratio)
    im[round(pad[1]):round(pad[1]) + nh, round(pad[0]):round(pad[0]) + nw] = cv2.resize(frame_bgr, (nw, nh))
    if union is not None:
        im[union] = (0.5 * im[union] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    if gt is not None:
        edge = gt ^ cv2.erode(gt.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        im[edge] = (0, 255, 255)
    for x1, y1, x2, y2, s, c in dets:
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
        cv2.putText(im, f"{labels[int(c)] if int(c) < len(labels) else int(c)} {s:.2f}",
                    (int(x1), max(10, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    big = cv2.resize(im, (im.shape[1] * 2, im.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    cv2.putText(big, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return big


def analyse(dep, refmod, cmp, thr, cap, tflite, image: Path, frame, b, out_dir: Path) -> dict:
    labels = codegen.resolve_labels(dep, None)
    conf, iou_thr, max_det = thr["conf"], thr["iou"], thr["max_det"]
    agnostic = thr["nms"] == "agnostic"
    bd_outs = board_tensors(b, dep)
    bdets = np.array(b["dets"], dtype=np.float64).reshape(-1, 6)
    res: dict = {"model": dep.name, "image": str(image), "frame": list(frame.shape[::-1]),
                 "frame_received_intact": b.get("frame", {}).get("crc32") == zlib.crc32(frame.astype("<u2").tobytes()),
                 "board_timing": b.get("timing"), "board_masks": b["masks"], "board_dets": bdets.tolist()}

    def post(outs):
        if dep.task == "segment":
            rb, rs, ru, rc = cmp.ref_segment(refmod, dep, outs, conf, iou_thr, max_det, cap, with_cls=True,
                                             agnostic=agnostic)
            return (np.column_stack([rb, rs, rc]) if len(rs) else np.zeros((0, 6))), ru
        rb, rs, rc = cmp.ref_detect(refmod, dep, outs, conf, iou_thr, max_det, cap, agnostic=agnostic)
        return (np.column_stack([rb, rs, rc]) if len(rs) else np.zeros((0, 6))), None

    board_union = post(bd_outs)[1] if all(t is not None for t in bd_outs) else None
    gt_path = image.with_name(image.stem + "_mask.png")
    gt = None
    panels, unions = [], {}
    for kernels in ("ref", "default"):
        xq, pc_outs, ratio, pad = pc_reference(dep, refmod, frame, tflite, kernels)
        if gt is None and gt_path.is_file() and dep.task == "segment":
            gt = gt_in_model_space(gt_path, frame.shape[1], frame.shape[0], dep.input_w, ratio, pad)
        r: dict = {"input_bit_exact": zlib.crc32(xq.tobytes()) == b["input"]["crc32"]}
        tens = []
        for o, pc, bd in zip(sorted(dep.outputs, key=lambda o: o.index), pc_outs, bd_outs):
            row = {"name": o.name, "role": o.role, "bytes": int(pc.size),
                   "crc_equal": zlib.crc32(pc.tobytes()) == b["outputs"][o.index]["crc32"]}
            if bd is not None:
                d = np.abs(pc.astype(np.int16) - bd.astype(np.int16))
                row.update(differing=int((d > 0).sum()), max_abs_diff_lsb=int(d.max()))
            tens.append(row)
        r["outputs"] = tens
        r["outputs_bit_exact"] = all(t["crc_equal"] for t in tens)
        pc_dets, ru = post(pc_outs)
        r["dets"] = compare_dets(bdets, pc_dets)
        r["dets_equal"] = r["dets"]["same_count"] and (
            not len(bdets) or (r["dets"]["max_box_diff_px"] < 1e-3 and r["dets"]["max_score_diff"] < 1e-5
                               and r["dets"]["same_classes"]))
        r["mask_equal"] = True
        if dep.task == "segment":
            r["mask_crc_equal"] = zlib.crc32(ru.astype(np.uint8).tobytes()) == b["union"]["crc32"]
            r["mask_area_board_pc"] = [b["union"]["area"], int(ru.sum())]
            if board_union is not None:
                r["mask_iou_board_pc"] = iou(board_union, ru)
            r["mask_equal"] = r["mask_crc_equal"]
            unions[kernels] = ru
        res["vs_pc_" + kernels] = r
        name = "PC reference kernels" if kernels == "ref" else "PC default (XNNPACK)"
        panels.append(draw(rgb565_to_bgr(frame), pc_dets, ru, ratio, pad, labels, name, gt))

    ref = res["vs_pc_ref"]
    res["matches_pc_output"] = bool(res["frame_received_intact"] and ref["input_bit_exact"]
                                    and ref["outputs_bit_exact"] and ref["dets_equal"] and ref["mask_equal"])
    if gt is not None:
        # NOT a deployment error: dataset ground truth, in the same framing as this run
        res["iou_vs_dataset_gt"] = {"board": iou(board_union, gt) if board_union is not None else None,
                                    "pc_default_xnnpack": iou(unions["default"], gt)}
    out_dir.mkdir(parents=True, exist_ok=True)
    board_panel = draw(rgb565_to_bgr(frame), bdets, board_union, ratio, pad, labels, "board", gt)
    cv2.imwrite(str(out_dir / "parity.png"), np.hstack([board_panel] + panels))
    (out_dir / "parity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="a camera project written by gen_project.py")
    ap.add_argument("--images", nargs="+", required=True, help="image files and/or directories")
    ap.add_argument("--frame", help="WxH sent to the board (default: the project's camera size)")
    ap.add_argument("--no-flash", action="store_true", help="the parity server is already running")
    ap.add_argument("--port", help="serial port (default: the Nu-Link VCOM)")
    ap.add_argument("--ref-kernels", action="store_true",
                    help="parity server with the BSP's TFLM reference BATCH_MATMUL / TRANSPOSE")
    ap.add_argument("--reference", help="PC reference post-processing .py (default: found next to the model "
                                        "folder, e.g. ../seg/scripts/eval_seg_int8.py in the kit)")
    a = ap.parse_args()

    project = Path(a.project).resolve()
    info = json.loads((project / "BUILD_INFO.json").read_text(encoding="utf-8"))
    dep = load(info["model_dir"])
    fw, fh = ([int(v) for v in a.frame.lower().split("x")] if a.frame else (info.get("camera") or [320, 240]))
    thr = info["thresholds"]
    ref_path = find_reference(dep, a.reference)
    print(f"== PC reference post-processing: {ref_path}")
    refmod = load_module(ref_path)
    cmp = load_module(TOOL / "tests" / "host" / "compare_reference.py")
    cap = int(re.search(r"#define Y26_MAX_CANDIDATES\s+(\d+)",
                        (project / "generated" / "model_config.hpp").read_text(encoding="utf-8")).group(1))
    tflite = [p for p in dep.model_dir.glob("*.tflite") if not p.stem.endswith("_vela")]
    if len(tflite) != 1:
        sys.exit(f"expected one non-vela int8 .tflite in {dep.model_dir}, found {tflite}")
    images = []
    for p in map(Path, a.images):
        images += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT
                         and not q.stem.endswith("_mask")) if p.is_dir() else [p]

    port = board_run.find_port(a.port)      # before build + flash: no board stops here, not after a flash timeout
    server = project.parent / f"{dep.name}_parity"
    if not a.no_flash:
        flash_parity_server(info, server, thr, a.ref_kernels)
    run_dir = server / "board_runs" / (_dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{fw}x{fh}")
    run_dir.mkdir(parents=True)
    link = ParityLink(port, run_dir / "uart.log")
    try:
        try:
            link.lines("[parity] ready", 15)
        except TimeoutError:
            pass                                    # booted before the port opened: it is waiting
        summary = []
        for image in images:
            frame = make_frame(image, fw, fh)
            lines = link.run(frame)
            b = parse_report(lines)
            if not b.get("complete") or "input" not in b:
                sys.exit(f"incomplete report for {image.name}")
            r = analyse(dep, refmod, cmp, thr, cap, tflite[0], image, frame, b, run_dir / image.stem[:40])
            summary.append(r)
            ref, xnn = r["vs_pc_ref"], r["vs_pc_default"]
            gt = r.get("iou_vs_dataset_gt")
            print(f"  {image.name[:28]:<28} {'MATCH' if r['matches_pc_output'] else 'MISMATCH':<8} "
                  f"dets {len(r['board_dets'])}"
                  + (f"  mask IoU vs XNNPACK {xnn.get('mask_iou_board_pc', float('nan')):.3f}" if dep.task == "segment" else "")
                  + (f"  vs GT: board {gt['board']:.3f} / XNNPACK {gt['pc_default_xnnpack']:.3f}" if gt and gt['board'] is not None else "")
                  + f"  inference {r['board_timing']['inference_ms']:.1f} ms", flush=True)
            link.lines("[parity] ready", 15)
    finally:
        link.close()
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ok = all(r["matches_pc_output"] for r in summary)
    print(f"== {dep.name} {fw}x{fh}: {sum(r['matches_pc_output'] for r in summary)}/{len(summary)} images "
          f"match the PC reference kernels bit for bit -> {run_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
