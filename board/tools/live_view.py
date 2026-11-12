#!/usr/bin/env python
"""Live view on the PC: what the board's camera sees, with the board's own results on top.

    python gen_project.py ... --stream --uart-baud 921600            (a stream build)
    python tools/live_view.py --project ..\\builds\\hairseg_p35_live [--flash]

The firmware (gen_project.py --stream N) sends every Nth camera frame over the UART,
subsampled (--stream-step, default 160x120) and BEFORE anything is painted on it, followed
by that frame's detections and (segment) its mask exactly as the board computed them.
Nothing is recomputed here: the boxes and the mask are the board's.

The window shows the frame with the mask / boxes (toggle them), the board's per-frame
inference and end-to-end time, the [perf] / [cam] reports and the rest of the UART log.
's' saves the picture with the board's results drawn on it (boxes, class + score, mask), like
the example images; 'g' saves the whole window (picture + timing panel + log); 'q' quits.

Needs numpy + pyserial (conda env y26deploy); Tkinter comes with Python.
"""

from __future__ import annotations

import argparse
import base64
import json
import queue
import re
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import numpy as np

try:
    import serial
except ImportError:
    sys.exit("pyserial is required:  python -m pip install pyserial")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import board_run  # noqa: E402  (port detection, UV4 helpers)

KV = re.compile(r"(\w+)=([^\s]+)")
CLASS_COLORS = [(255, 64, 255), (64, 255, 64), (255, 160, 0), (0, 200, 255), (255, 64, 64), (255, 255, 0)]


def rgb565_rows_to_rgb(rows: list[bytes], w: int, h: int, byteswap: bool) -> np.ndarray:
    px = np.frombuffer(b"".join(rows), dtype="<u2").reshape(h, w)
    if byteswap:
        px = px.byteswap()
    r5, g6, b5 = (px >> 11) & 0x1F, (px >> 5) & 0x3F, px & 0x1F
    return np.stack([(r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2)], -1).astype(np.uint8)


class StreamParser:
    """Turns UART lines into complete frames (image + the board's results) and log lines."""

    def __init__(self, out: queue.Queue):
        self.out = out
        self.cur: dict | None = None

    def feed(self, line: str):
        if line.startswith("[sf] begin"):
            kv = dict(KV.findall(line))
            self.cur = {"seq": int(kv["seq"]), "w": int(kv["w"]), "h": int(kv["h"]), "step": int(kv["step"]),
                        "byteswap": kv.get("byteswap") == "1", "rows": [], "dets": [], "mask": None}
        elif line.startswith("[sf] end"):
            if self.cur and len(self.cur["rows"]) == self.cur["h"]:
                try:
                    self.cur["image"] = rgb565_rows_to_rgb(self.cur["rows"], self.cur["w"], self.cur["h"],
                                                           self.cur["byteswap"])
                except ValueError:
                    self.cur = None                              # a garbled row: drop the frame
        elif line.startswith("[sf] "):
            if self.cur is not None:
                try:
                    self.cur["rows"].append(base64.b64decode(line[5:].strip()))
                except ValueError:
                    self.cur = None
        elif line.startswith("[sd] "):
            if self.cur is not None and "image" in self.cur:
                kv = dict(KV.findall(line))
                box = [float(v) for v in line.split("box=")[1].split()]
                self.cur["dets"].append({"cls": int(kv["cls"]), "score": float(kv["score"]), "box": box})
        elif line.startswith("[sm] "):
            if self.cur is not None and "image" in self.cur:
                kv = dict(KV.findall(line))
                w, h = int(kv["w"]), int(kv["h"])
                try:
                    bits = np.frombuffer(base64.b64decode(line.split()[-1]), dtype=np.uint8)
                    self.cur["mask"] = np.unpackbits(bits, bitorder="little")[:w * h].reshape(h, w).astype(bool)
                except ValueError:
                    pass
        elif line.startswith("[se] "):
            if self.cur is not None and "image" in self.cur:
                self.cur["timing"] = {k: float(v) for k, v in KV.findall(line) if k != "seq"}
                self.cur["t_pc"] = time.time()
                self.out.put(("frame", self.cur))
            self.cur = None
        else:
            self.out.put(("log", line))


def reader_thread(ser: serial.Serial, out: queue.Queue, stop: threading.Event, record=None):
    parser = StreamParser(out)
    buf = b""
    while not stop.is_set():
        try:
            data = ser.read(65536)
        except serial.SerialException as e:
            out.put(("log", f"[live_view] serial error: {e}"))
            return
        if not data:
            continue
        if record is not None:      # the raw UART, for timing what was on screen (board_run's uart.log format)
            record.write(data)
        buf += data
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            parser.feed(raw.decode("ascii", "replace").rstrip("\r"))


class App:
    def __init__(self, root: tk.Tk, info: dict, labels: list[str], q: queue.Queue, scale: float, save_dir: Path,
                 log_lines: int = 12):
        self.root, self.info, self.labels, self.q, self.scale, self.save_dir = root, info, labels, q, scale, save_dir
        self.frame: dict | None = None
        self.photo = None
        self.composed: np.ndarray | None = None
        self.frames_seen = 0
        self.selftest = 0
        self.recv_times: list[float] = []
        root.title(f"YOLO26 live view - {info.get('model')} ({info.get('task')})")
        root.configure(bg="#202020")

        left = tk.Frame(root, bg="#202020")
        left.grid(row=0, column=0, sticky="nw", padx=8, pady=8)
        self.canvas = tk.Canvas(left, width=int(320 * scale), height=int(240 * scale), bg="black",
                                highlightthickness=0)
        self.canvas.pack()

        side = tk.Frame(root, bg="#202020")
        side.grid(row=0, column=1, sticky="nw", padx=8, pady=8)
        self.show_mask = tk.BooleanVar(value=True)
        self.show_boxes = tk.BooleanVar(value=True)
        for text, var in (("mask", self.show_mask), ("boxes", self.show_boxes)):
            tk.Checkbutton(side, text=text, variable=var, command=self.redraw, bg="#202020", fg="white",
                           selectcolor="#404040", activebackground="#202020").pack(anchor="w")
        tk.Button(side, text="save picture (s)", command=self.save).pack(anchor="w", pady=(4, 2))
        tk.Button(side, text="save window (g)", command=self.save_window).pack(anchor="w", pady=(2, 10))
        self.stats = tk.Label(side, justify="left", anchor="nw", font=("Consolas", 10), bg="#202020",
                              fg="#e0e0e0", width=46)
        self.stats.pack(anchor="nw")
        self.perf = {}
        self.cam = {}

        self.log = tk.Text(root, height=log_lines, bg="#101010", fg="#b0b0b0", font=("Consolas", 9), wrap="none")
        self.log.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=8, pady=(0, 8))
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(1, weight=1)

        root.bind("<KeyPress-s>", lambda e: self.save())
        root.bind("<KeyPress-g>", lambda e: self.save_window())
        root.bind("<KeyPress-q>", lambda e: root.destroy())
        self.update_stats()
        root.after(30, self.poll)

    # ---------------------------------------------------------------- incoming data
    def poll(self):
        latest = None
        try:
            while True:
                kind, item = self.q.get_nowait()
                if kind == "frame":
                    latest = item
                    self.recv_times = [t for t in self.recv_times if item["t_pc"] - t < 5.0] + [item["t_pc"]]
                else:
                    self.add_log(item)
        except queue.Empty:
            pass
        if latest is not None:
            self.frame = latest
            self.frames_seen += 1
            self.redraw()
            self.update_stats()
            if self.selftest and self.frames_seen >= self.selftest:
                print(f"selftest: {self.frames_seen} frames, saved {self.save()}", flush=True)
                self.root.destroy()
                return
        self.root.after(30, self.poll)

    def add_log(self, line: str):
        if "[perf]" in line:
            self.perf = {k: v for k, v in KV.findall(line)}
            self.update_stats()
        elif "[cam]" in line:
            self.cam = {k: v for k, v in KV.findall(line)}
            self.update_stats()
        elif line.startswith("[snap]") and not line.startswith(("[snap] begin", "[snap] end")):
            return
        self.log.insert("end", line + "\n")
        if int(self.log.index("end-1c").split(".")[0]) > 500:
            self.log.delete("1.0", "100.0")
        self.log.see("end")

    # ---------------------------------------------------------------- drawing
    def redraw(self):
        f = self.frame
        if f is None:
            return
        img = f["image"].copy()
        step = f["step"]
        if self.show_mask.get() and f["mask"] is not None:
            m = f["mask"][::step, ::step][:img.shape[0], :img.shape[1]]
            img[m] = (img[m].astype(np.uint16) + np.array(CLASS_COLORS[0], np.uint16)) // 2
        k = int(320 * self.scale) / f["w"]                 # nearest-neighbour resize to 320*scale wide
        ys = np.minimum((np.arange(int(round(img.shape[0] * k))) / k).astype(int), img.shape[0] - 1)
        xs = np.minimum((np.arange(int(round(img.shape[1] * k))) / k).astype(int), img.shape[1] - 1)
        big = np.ascontiguousarray(img[ys][:, xs])
        h, w = big.shape[:2]
        s = k / step                                           # frame coords -> canvas pixels
        if self.show_boxes.get():                              # boxes go into the image (saved too)
            for d in f["dets"]:
                x1, y1, x2, y2 = (int(round(v * s)) for v in d["box"])
                x1, x2 = max(0, min(x1, w - 2)), max(0, min(x2, w - 2))
                y1, y2 = max(0, min(y1, h - 2)), max(0, min(y2, h - 2))
                col = CLASS_COLORS[d["cls"] % len(CLASS_COLORS)]
                big[y1:y1 + 2, x1:x2 + 2] = col
                big[y2:y2 + 2, x1:x2 + 2] = col
                big[y1:y2 + 2, x1:x1 + 2] = col
                big[y1:y2 + 2, x2:x2 + 2] = col
        self.composed = big
        ppm = f"P6 {w} {h} 255 ".encode() + big.tobytes()
        self.photo = tk.PhotoImage(data=ppm, format="PPM")
        self.canvas.config(width=w, height=h)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        if self.show_boxes.get():
            for d in f["dets"]:
                x1, y1 = d["box"][0] * s, d["box"][1] * s
                col = "#%02x%02x%02x" % CLASS_COLORS[d["cls"] % len(CLASS_COLORS)]
                name = self.labels[d["cls"]] if d["cls"] < len(self.labels) else str(d["cls"])
                self.canvas.create_text(x1 + 3, max(y1 - 2, 12), text=f"{name} {d['score']:.2f}",
                                        anchor="sw" if y1 > 14 else "nw", fill=col, font=("Consolas", 11, "bold"))

    def update_stats(self):
        f = self.frame
        lines = [f"model     {self.info.get('model')}  ({self.info.get('task')})",
                 f"uart      {self.info.get('_port')} @ {self.info.get('_baud')}", ""]
        if f:
            t = f.get("timing", {})
            view_fps = (len(self.recv_times) - 1) / (self.recv_times[-1] - self.recv_times[0]) \
                if len(self.recv_times) > 1 and self.recv_times[-1] > self.recv_times[0] else 0.0
            lines += [f"frame #{f['seq']}  {f['w']}x{f['h']} (step {f['step']})",
                      f"  inference      {t.get('inference_ms', 0):7.1f} ms",
                      f"  end to end     {t.get('end_to_end_ms', 0):7.1f} ms",
                      f"  detections     {len(f['dets'])}",
                      f"  view refresh   {view_fps:7.2f} fps (UART-bound)", ""]
            for d in f["dets"][:8]:
                name = self.labels[d["cls"]] if d["cls"] < len(self.labels) else str(d["cls"])
                lines.append(f"  {name:<12} {d['score']:.3f}  [{', '.join(f'{v:.0f}' for v in d['box'])}]")
            lines.append("")
        else:
            lines.append("waiting for frames ... (is this a --stream build?)")
            lines.append("")
        if self.perf:
            p = self.perf
            lines += ["[perf] board average (30 frames, streaming excluded)",
                      f"  end to end {p.get('end_to_end_ms')} ms   inference {p.get('inference_ms')} ms",
                      f"  pre {p.get('preprocess_ms')}  post {p.get('postprocess_ms')}  mask {p.get('mask_ms')} ms", ""]
        if self.cam:
            c = self.cam
            lines += ["[cam]", f"  luma {c.get('luma_mean')} +- {c.get('luma_std')}   timeouts {c.get('timeouts')}",
                      f"  changed {c.get('changed_pct')} %"]
        self.stats.config(text="\n".join(lines))

    def save(self, width: int = 960):
        """The current frame with the board's results drawn on it, `width` px wide: boxes,
        'class score' labels and (segment) the mask -- what the example images show."""
        if self.frame is None:
            return
        import cv2
        f = self.frame
        img = f["image"].copy()
        step = f["step"]
        if self.show_mask.get() and f["mask"] is not None:
            m = f["mask"][::step, ::step][:img.shape[0], :img.shape[1]]
            img[m] = (img[m].astype(np.uint16) + np.array(CLASS_COLORS[0], np.uint16)) // 2
        h = round(img.shape[0] * width / img.shape[1])
        big = cv2.resize(img, (width, h), interpolation=cv2.INTER_CUBIC)
        s = width / (f["w"] * step)                            # camera-frame coords -> picture px
        t = max(2, width // 320)
        fs = 0.45 * width / 640
        if self.show_boxes.get():
            for d in f["dets"]:
                x1, y1, x2, y2 = (int(round(v * s)) for v in d["box"])
                col = CLASS_COLORS[d["cls"] % len(CLASS_COLORS)]
                cv2.rectangle(big, (x1, y1), (x2, y2), col, t)
                name = self.labels[d["cls"]] if d["cls"] < len(self.labels) else str(d["cls"])
                text = f"{name} {d['score']:.2f}"
                (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t // 2))
                ty = y1 - 4 if y1 - th - base - 4 >= 0 else y1 + th + base + 4
                cv2.rectangle(big, (x1, ty - th - base), (x1 + tw + 6, ty + base // 2), col, -1)
                cv2.putText(big, text, (x1 + 3, ty - base // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0),
                            max(1, t // 2), cv2.LINE_AA)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        p = self.save_dir / f"picture_{time.strftime('%Y%m%d-%H%M%S')}_{f['seq']}.png"
        cv2.imwrite(str(p), cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
        self.add_log(f"[live_view] saved {p}")
        return p

    def save_window(self):
        """The whole window (picture, timing panel, log) as it is on screen, without the title
        bar (Windows only: PrintWindow, so other windows on top do not matter)."""
        import ctypes
        from ctypes import wintypes
        import cv2
        user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
        hwnd = int(self.root.wm_frame(), 16)
        r = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(r))
        w, h = r.right - r.left, r.bottom - r.top
        hdc = user32.GetDC(hwnd)
        mdc = gdi32.CreateCompatibleDC(hdc)
        bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
        old = gdi32.SelectObject(mdc, bmp)
        user32.PrintWindow(hwnd, mdc, 3)                       # PW_CLIENTONLY | PW_RENDERFULLCONTENT

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
                        ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
                        ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]
        bi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        buf = ctypes.create_string_buffer(w * h * 4)
        gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bi), 0)
        gdi32.SelectObject(mdc, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mdc)
        user32.ReleaseDC(hwnd, hdc)
        img = np.frombuffer(buf, np.uint8).reshape(h, w, 4)[..., :3]
        self.save_dir.mkdir(parents=True, exist_ok=True)
        seq = self.frame["seq"] if self.frame else 0
        p = self.save_dir / f"window_{time.strftime('%Y%m%d-%H%M%S')}_{seq}.png"
        cv2.imwrite(str(p), img)
        self.add_log(f"[live_view] saved {p}")
        return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="a project generated with --stream")
    ap.add_argument("--port", help="serial port (default: the Nu-Link VCOM)")
    ap.add_argument("--baud", type=int, help="default: uart_baud in BUILD_INFO.json")
    ap.add_argument("--build", action="store_true", help="UV4 -b before flashing")
    ap.add_argument("--flash", action="store_true", help="flash the project (UV4 -f) before viewing")
    ap.add_argument("--scale", type=float, default=2, help="display scale relative to 320x240 (default 2)")
    ap.add_argument("--dock", choices=["left", "right"],
                    help="put the window on that half of the screen (other half for the test images)")
    ap.add_argument("--log-lines", type=int, default=12, help="height of the UART log pane")
    ap.add_argument("--selftest", type=int, default=0, metavar="N",
                    help="save the view after N frames and exit (checks the whole path)")
    ap.add_argument("--record", metavar="FILE",
                    help="also write the raw UART to FILE (per-frame boxes and timing of what is on screen)")
    a = ap.parse_args()

    project = Path(a.project).resolve()
    info = json.loads((project / "BUILD_INFO.json").read_text(encoding="utf-8"))
    if not info.get("stream"):
        print("note: this project was not generated with --stream; only the UART log will show")
    from deploytool import codegen
    from deploytool.manifest import load
    labels = codegen.resolve_labels(load(info["model_dir"]), None)

    port = board_run.find_port(a.port)
    baud = a.baud or info.get("uart_baud", 115200)
    info["_port"], info["_baud"] = port, baud
    ser = serial.Serial(port, baud, timeout=0.05)
    if a.build or a.flash:
        uv4 = board_run.find_uv4(None)
        uvprojx = Path(info["keil_project"])
        log_dir = project / "board_runs" / ("live_" + time.strftime("%Y%m%d-%H%M%S"))
        log_dir.mkdir(parents=True)
        if a.build:
            print("== build ...", flush=True)
            if board_run.run_uv4(uv4, "b", uvprojx, log_dir / "build.log", 900) >= 2:
                sys.exit("build failed, see " + str(log_dir / "build.log"))
        if a.flash:
            print("== flash ...", flush=True)
            board_run.run_uv4(uv4, "f", uvprojx, log_dir / "flash.log", 300)
            if "Programming Done" not in (log_dir / "flash.log").read_text(errors="replace"):
                sys.exit("flash failed, see " + str(log_dir / "flash.log"))

    q: queue.Queue = queue.Queue()
    stop = threading.Event()
    record = open(a.record, "ab") if a.record else None
    t = threading.Thread(target=reader_thread, args=(ser, q, stop, record), daemon=True)
    t.start()
    root = tk.Tk()
    app = App(root, info, labels, q, a.scale, project / "board_runs" / "live_view", a.log_lines)
    if a.dock:
        root.update_idletasks()
        root.geometry(f"+{root.winfo_screenwidth() // 2 if a.dock == 'right' else 0}+0")
    app.selftest = a.selftest
    try:
        root.mainloop()
    finally:
        stop.set()
        t.join(timeout=1)
        ser.close()
        if record is not None:
            record.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
