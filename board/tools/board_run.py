#!/usr/bin/env python
"""Flash a generated project onto the NuMaker-M55M1, capture its UART and check it.

    python tools/board_run.py --project ..\\builds\\hairseg_p35 [--build]

Replaces "download in the Keil GUI, then watch Tera Term":
  1. (--build) UV4 -b      build the project headlessly
  2. open the Nu-Link VCOM (auto-detected: USB VID 0x0416) BEFORE flashing, so the boot
     log is not missed
  3. UV4 -f                download through the Nu-Link set in the project; the project's
                           Nu_Link_Driver.ini has ResetAndRun=1, so the board starts by itself
  4. read the UART until enough [perf] lines arrived (or a timeout / an ERROR line)
  5. check the boot log and print a verdict, the averaged timings, and a draft of
     measurements/<model>/board.json
  6. camera: the firmware reports a frame-statistics line ([cam]) per window and sends one
     half-size frame once ([snap]); it is saved as snapshot.png so you can see what the
     sensor delivers (plus the other RGB565 byte order, to settle --rgb565-byteswap)

Everything lands in <project>/board_runs/<timestamp>/ (uart.log, result.json,
board.json.draft, snapshot*.png, build/flash logs); gen_project.py --force keeps board_runs/.
Nothing is written to the deploy repos: copying the draft into measurements/ stays a
deliberate step.

Needs pyserial (python -m pip install pyserial).  Exit code 0 = PASS, 1 = FAIL.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    sys.exit("pyserial is required:  python -m pip install pyserial")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_map  # noqa: E402  (same directory)

NUVOTON_VID = 0x0416
BOOT_BANNER = re.compile(r"==== YOLO26 deploy: (\S+) \((\w+), (\d+) classes\) ====")
PERF_RE = re.compile(r"\[perf\] (.*)")
KV_RE = re.compile(r"(\w+)=([-+0-9.]+)")
ARENA_RE = re.compile(r"Activation buffer \(a\.k\.a tensor arena\) size used: (\d+)")
MODEL_RE = re.compile(r"model: (\d+) bytes in Flash, arena (\d+) bytes reserved")
DET_RE = re.compile(r"det (\d+): (.+?) ([0-9.]+) \[([-0-9.]+) ([-0-9.]+) ([-0-9.]+) ([-0-9.]+)\]")
PMU_RE = re.compile(r"INFO - ((?:NPU|CPU) [A-Z0-9_ ]+?): ([0-9.]+) (\w+)")
NPU_VER_RE = re.compile(r"(Arch|Driver|MACs/cc|Cmd stream):\s+(\S+)")
CAM_RE = re.compile(r"\[cam\] (.*)")
SNAP_BEGIN_RE = re.compile(r"\[snap\] begin w=(\d+) h=(\d+) step=(\d+) byteswap=(\d)")
CAM_FLAT_STD = 2.0          # luma std below this on 0..255 = no picture (blank / covered lens)
DISPLAY_STUCK_S = 10        # the LCD init takes < 1 s when a panel answers


def find_uv4(explicit: str | None) -> Path:
    cands = [explicit] if explicit else []
    cands += [os.path.expandvars(r"%LOCALAPPDATA%\Keil_v5\UV4\UV4.exe"), r"C:\Keil_v5\UV4\UV4.exe",
              shutil.which("UV4.exe") or ""]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    sys.exit("UV4.exe not found; pass --uv4 <path to Keil_v5\\UV4\\UV4.exe>")


def find_port(explicit: str | None) -> str:
    if explicit:
        return explicit
    scanned = list(serial.tools.list_ports.comports())
    ports = [p for p in scanned if p.vid == NUVOTON_VID]
    if not ports:
        seen = ", ".join(f"{p.device} ({p.description})" for p in scanned) or "none"
        sys.exit(f"no Nu-Link VCOM: scanned {len(scanned)} serial port(s) [{seen}]; none has the Nu-Link "
                 f"USB VID 0x{NUVOTON_VID:04X}.\n"
                 "Check Device Manager: 'Ports (COM & LPT)' should list 'Nu-Link2 Virtual Com Port' and "
                 "USB devices 'Nuvoton Nu-Link2 CMSIS-DAP'. If they are missing, replug the board's USB "
                 "(or pass --port COMx).")
    if len(ports) > 1:
        sys.exit(f"several Nu-Link VCOMs: {[p.device for p in ports]} -- pick one with --port")
    return ports[0].device


def find_msc_drive() -> Path | None:
    """The Nu-Link2 'NuMicro MCU' USB drive (mbed-style drag-and-drop programming)."""
    for letter in "DEFGHIJKLMNOPQRSTUVWXYZ":
        root = Path(f"{letter}:\\")
        try:
            if (root / "MBED.HTM").is_file() and (root / "NU_CFG.TXT").is_file():
                return root
        except OSError:
            continue
    return None


def flash_msc(drive: Path, binary: Path, timeout: int = 180) -> tuple[bool, str]:
    """Copy the .bin onto the Nu-Link2 drive; the probe programs APROM and resets the
    target, then re-mounts the drive.  A FAIL.TXT on the re-mounted drive means it failed."""
    for stale in ("FAIL.TXT", "fail.txt"):
        try:
            (drive / stale).unlink()
        except OSError:
            pass
    with open(binary, "rb") as src, open(drive / binary.name, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 16)
        dst.flush()
        os.fsync(dst.fileno())
    # wait for the drive to drop and come back
    t0 = time.time()
    gone = False
    while time.time() - t0 < timeout:
        present = (drive / "MBED.HTM").is_file()
        if not present:
            gone = True
        elif gone:
            break
        time.sleep(0.5)
    else:
        return False, f"drive did not re-mount within {timeout} s"
    time.sleep(1.0)
    fail = next((drive / n for n in ("FAIL.TXT", "fail.txt") if (drive / n).is_file()), None)
    if fail:
        return False, fail.read_text(errors="replace").strip()
    return True, f"programmed in {time.time() - t0:.0f} s"


def run_uv4(uv4: Path, mode: str, uvprojx: Path, log: Path, timeout: int) -> int:
    """mode 'b' = build, 'f' = flash download. UV4 exit: 0 ok, 1 warnings, >=2 errors."""
    if log.exists():
        log.unlink()
    try:
        proc = subprocess.run([str(uv4), f"-{mode}", str(uvprojx), "-j0", "-o", str(log)],
                              cwd=str(uvprojx.parent), timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            tail = [l for l in log.read_text(errors="replace").splitlines() if l.strip()]
            last = tail[-1].strip() if tail else "(empty)"
        except OSError:
            last = "(no log written)"
        hint = ("\nA flash that stops at 'Load ...' usually means the probe is gone: check Device Manager for "
                "'Nu-Link2 Virtual Com Port' and 'Nuvoton Nu-Link2 CMSIS-DAP' and replug the USB. If they are "
                "there, open the project in Keil and press F8 once (a hidden Nu-Link dialog)." if mode == "f" else "")
        sys.exit(f"UV4 -{mode} did not finish in {timeout} s and was stopped; {log} ends with: {last}{hint}")
    return proc.returncode


class UartReader(threading.Thread):
    def __init__(self, port: str, baud: int, sink: Path):
        super().__init__(daemon=True)
        self.ser = serial.Serial(port, baud, timeout=0.2)
        self.sink = open(sink, "w", encoding="utf-8", newline="\n")
        self.lines: list[tuple[float, str]] = []
        self.lock = threading.Lock()
        self.stop_flag = False
        self._buf = b""

    def run(self):
        while not self.stop_flag:
            data = self.ser.read(4096)
            if not data:
                continue
            self._buf += data
            while b"\n" in self._buf:
                raw, self._buf = self._buf.split(b"\n", 1)
                line = raw.decode("utf-8", "replace").rstrip("\r")
                with self.lock:
                    self.lines.append((time.time(), line))
                self.sink.write(line + "\n")
                self.sink.flush()

    def snapshot(self) -> list[str]:
        with self.lock:
            return [l for _, l in self.lines]

    def close(self):
        self.stop_flag = True
        self.join(timeout=2)
        self.ser.close()
        self.sink.close()


def analyse(lines: list[str], info: dict) -> dict:
    """Look only at the LAST boot (the port is opened before flashing, so the old
    firmware's output may precede it)."""
    boots = [i for i, l in enumerate(lines) if BOOT_BANNER.search(l)]
    res: dict = {"boot_seen": bool(boots), "errors": [], "checks": {}, "perf": [], "dets": [],
                 "pmu": {}, "npu": {}}
    if not boots:
        res["verdict"] = "FAIL"
        res["reason"] = "no YOLO26 boot banner on the UART"
        return res
    seg = lines[boots[-1]:]
    m = BOOT_BANNER.search(seg[0])
    res["model_on_board"] = m.group(1)
    res["checks"]["model_name_matches"] = m.group(1) == info.get("model")

    for l in seg:
        if l.startswith("ERROR - "):
            res["errors"].append(l)
        if (a := ARENA_RE.search(l)):
            res["arena_used_bytes"] = int(a.group(1))
        if (a := MODEL_RE.search(l)):
            res["model_bytes"], res["arena_reserved_bytes"] = int(a.group(1)), int(a.group(2))
        if (a := PERF_RE.search(l)):
            res["perf"].append({k: float(v) for k, v in KV_RE.findall(a.group(1))})
        if (a := DET_RE.search(l)):
            res["dets"].append(l.split("INFO - ")[-1].strip())
        if (a := PMU_RE.search(l)):
            res["pmu"][a.group(1).strip()] = float(a.group(2))
        if (a := NPU_VER_RE.search(l)) and "INFO" in l:
            res["npu"][a.group(1)] = a.group(2)
    res["checks"]["output_table_verified"] = any("output table verified" in l for l in seg)
    res["checks"]["arena_reported"] = "arena_used_bytes" in res
    res["checks"]["perf_lines"] = len(res["perf"])

    # display / camera: None = not built in (no --display / --no-camera)
    display_started = any("display: initialising" in l for l in seg)
    res["checks"]["display_ready"] = any("display: ready" in l for l in seg) if display_started else None
    first = next((l for l in seg if "camera: first frame" in l or "camera: TIMEOUT" in l), None)
    res["checks"]["camera_first_frame"] = ("camera: first frame" in first) if first else None
    cams = [{k: float(v) for k, v in KV_RE.findall(c.group(1))} for l in seg if (c := CAM_RE.search(l))]
    if cams:
        res["camera"] = cams[-1]
        res["checks"]["camera_timeouts"] = int(cams[-1].get("timeouts", 0))
        res["checks"]["camera_has_picture"] = cams[-1].get("luma_std", 0.0) >= CAM_FLAT_STD

    if res["errors"]:
        res["verdict"], res["reason"] = "FAIL", res["errors"][0]
    elif not res["checks"]["model_name_matches"]:
        res["verdict"], res["reason"] = "FAIL", f"board runs {m.group(1)}, expected {info.get('model')}"
    elif not res["checks"]["output_table_verified"]:
        res["verdict"], res["reason"] = "FAIL", "boot did not reach 'output table verified'"
    elif res["checks"]["display_ready"] is False:
        res["verdict"], res["reason"] = "FAIL", ("stuck initialising the LCD: no panel answered (attached?). "
                                                 "Regenerate without --display to run without it")
    elif res["checks"]["camera_first_frame"] is False:
        res["verdict"], res["reason"] = "FAIL", "the camera delivered no frame (CCAP timeout)"
    elif not res["perf"]:
        res["verdict"], res["reason"] = "FAIL", "booted but no [perf] line (stuck in the camera / inference loop?)"
    elif res["checks"].get("camera_timeouts"):
        res["verdict"], res["reason"] = "FAIL", f"{res['checks']['camera_timeouts']} camera capture timeouts"
    elif res["checks"].get("camera_has_picture") is False:
        res["verdict"], res["reason"] = "FAIL", (f"camera frames are flat (luma_std {res['camera']['luma_std']}): "
                                                 "no picture -- lens covered, or sensor not streaming")
    else:
        res["verdict"], res["reason"] = "PASS", ""

    if res["perf"]:
        keys = res["perf"][0].keys()
        # the first report window includes start-up effects; average the rest when we can
        use = res["perf"][1:] if len(res["perf"]) > 1 else res["perf"]
        res["perf_avg"] = {k: round(sum(p[k] for p in use) / len(use), 3) for k in keys}
        res["perf_windows_used"] = len(use)
    return res


def _png(path: Path, w: int, h: int, rgb: bytes) -> None:
    raw = b"".join(b"\x00" + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def save_snapshot(lines: list[str], run_dir: Path) -> list[Path]:
    """Decode the firmware's '[snap]' block (raw RGB565 words in hex) of the last boot into
    snapshot.png (byte order as the model sees it) and snapshot_other_byteorder.png."""
    boots = [i for i, l in enumerate(lines) if BOOT_BANNER.search(l)]
    seg = lines[boots[-1]:] if boots else lines
    start = next((i for i, l in enumerate(seg) if SNAP_BEGIN_RE.search(l)), None)
    if start is None:
        return []
    w, h, _, swapped = (int(v) for v in SNAP_BEGIN_RE.search(seg[start]).groups())
    rows = []
    for l in seg[start + 1:]:
        if l.startswith("[snap] end"):
            break
        rows.append(l[len("[snap] "):].strip())
    try:
        if len(rows) != h or any(len(r) != 4 * w for r in rows):
            raise ValueError
        words = [int(r[i:i + 4], 16) for r in rows for i in range(0, 4 * w, 4)]
    except ValueError:
        print(f"   snapshot incomplete or garbled ({len(rows)}/{h} rows) -- not saved")
        return []
    out = []
    for name, swap in (("snapshot.png", swapped), ("snapshot_other_byteorder.png", not swapped)):
        rgb = bytearray()
        for v in words:
            if swap:
                v = ((v >> 8) | (v << 8)) & 0xFFFF
            r5, g6, b5 = v >> 11, (v >> 5) & 0x3F, v & 0x1F
            rgb += bytes(((r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2)))
        _png(run_dir / name, w, h, bytes(rgb))
        out.append(run_dir / name)
    return out


def board_json_draft(res: dict, info: dict, flash_bytes: int | None) -> dict:
    p = res.get("perf_avg", {})
    clock = 220
    pmu = res.get("pmu", {})
    npu_ms = round(pmu["NPU ACTIVE"] / (clock * 1e3), 3) if "NPU ACTIVE" in pmu else None
    return {
        "model": info.get("model"),
        "board": "Nuvoton NuMaker-M55M1",
        "clock_mhz": clock,
        "deploy_commit": info.get("deploy_repo_commit"),
        "deploy_tool_commit": info.get("deploy_tool_commit"),
        "date": _dt.date.today().isoformat(),
        "toolchain": "Keil MDK / Arm Compiler 6 (see the build log), BSP M55M1BSP V3.01.004",
        "end_to_end_ms": p.get("end_to_end_ms"),
        "fps": round(1000.0 / p["end_to_end_ms"], 2) if p.get("end_to_end_ms") else None,
        "preprocess_ms": p.get("preprocess_ms"),
        "inference_ms": p.get("inference_ms"),
        "npu_ms": npu_ms,
        "cpu_ops_ms": round(p["inference_ms"] - npu_ms, 3) if npu_ms and p.get("inference_ms") else None,
        "postprocess_ms": p.get("postprocess_ms"),
        "mask_ms": p.get("mask_ms"),
        "arena_bytes_actually_used": res.get("arena_used_bytes"),
        "flash_bytes_actually_used": flash_bytes,
        "matches_pc_output": None,
        "notes": "timings averaged over the [perf] windows after the first; npu_ms from the "
                 "Ethos-U PMU 'NPU ACTIVE' count of one profiled inference at 220 MHz. "
                 "Live camera input, so detections are not comparable to the PC reference.",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="project dir written by gen_project.py")
    ap.add_argument("--build", action="store_true", help="build with UV4 -b before flashing")
    ap.add_argument("--flash", choices=["keil", "msc", "none"], default="keil",
                    help="keil = UV4 -f (verified); msc = copy the .bin onto the Nu-Link2 'NuMicro MCU' "
                         "drive (failed with 'Erase Timeout' on ICE firmware 7829); none = just listen")
    ap.add_argument("--port", help="serial port (default: auto-detect the Nu-Link VCOM)")
    ap.add_argument("--baud", type=int, help="default: uart_baud in BUILD_INFO.json (115200)")
    ap.add_argument("--uv4", help="path to UV4.exe")
    ap.add_argument("--perf-lines", type=int, default=3, help="stop after this many [perf] lines")
    ap.add_argument("--timeout", type=int, default=90, help="seconds to wait for output after flashing")
    a = ap.parse_args()

    project = Path(a.project).resolve()
    info = json.loads((project / "BUILD_INFO.json").read_text(encoding="utf-8"))
    uvprojx = Path(info["keil_project"])
    uv4 = find_uv4(a.uv4)
    port = find_port(a.port)
    run_dir = project / "board_runs" / _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    baud = a.baud or info.get("uart_baud", 115200)
    print(f"model {info['model']}  port {port}@{baud}  logs {run_dir}")

    if a.build:
        print("== build (UV4 -b) ...", flush=True)
        rc = run_uv4(uv4, "b", uvprojx, run_dir / "build.log", 900)
        tail = (run_dir / "build.log").read_text(errors="replace").strip().splitlines()[-1:]
        print(f"   exit {rc}: {tail[0] if tail else ''}")
        if rc >= 2:
            print("FAIL: build errors, see build.log")
            return 1

    method = a.flash
    drive = find_msc_drive() if method == "msc" else None
    if method == "msc" and drive is None:
        sys.exit("no Nu-Link2 'NuMicro MCU' drive found (MBED.HTM + NU_CFG.TXT)")

    reader = UartReader(port, baud, run_dir / "uart.log")
    reader.start()
    try:
        if method == "msc":
            binary = uvprojx.parent / "release" / f"{uvprojx.stem}.bin"
            if not binary.is_file():
                sys.exit(f"{binary} not found -- build first (--build)")
            print(f"== flash: copy {binary.name} ({binary.stat().st_size} bytes) to {drive} ...", flush=True)
            ok, msg = flash_msc(drive, binary)
            print(f"   {msg}")
            if not ok:
                print("FAIL: drag-and-drop programming failed")
                return 1
        elif method == "keil":
            print("== flash (UV4 -f, Nu-Link, reset and run) ...", flush=True)
            t0 = time.time()
            try:
                rc = run_uv4(uv4, "f", uvprojx, run_dir / "flash.log", 300)
            except subprocess.TimeoutExpired:
                print("FAIL: UV4 -f did not finish in 300 s -- usually a Nu-Link dialog hidden by -j0 "
                      "(firmware update / chip settings). Flash once from the Keil GUI, or use --flash msc.")
                return 1
            flog = (run_dir / "flash.log").read_text(errors="replace") if (run_dir / "flash.log").exists() else ""
            print(f"   exit {rc} after {time.time() - t0:.0f} s")
            for l in flog.strip().splitlines()[-4:]:
                print(f"   | {l}")
            if rc >= 2 or re.search(r"error|fail", flog, re.I) or "Programming Done" not in flog:
                print("FAIL: download did not complete, see flash.log")
                return 1

        print(f"== UART: waiting for {a.perf_lines} [perf] lines (timeout {a.timeout} s) ...", flush=True)
        deadline = time.time() + a.timeout
        shown = 0
        display_t0 = None
        while time.time() < deadline:
            lines = reader.snapshot()
            for l in lines[shown:]:
                if l.startswith("[pdump] ") or (l.startswith("[snap] ")
                                                and not l.startswith(("[snap] begin", "[snap] end"))):
                    continue                  # hex rows: camera snapshot / parity tensor dump
                print(f"   > {l}")
                if "display: initialising" in l:
                    display_t0 = time.time()
                elif "display: ready" in l or BOOT_BANNER.search(l):
                    display_t0 = None
            shown = len(lines)
            res = analyse(lines, info)
            if res["errors"] or len(res["perf"]) >= a.perf_lines:
                break
            if display_t0 and time.time() - display_t0 > DISPLAY_STUCK_S:
                break
            time.sleep(0.5)
    finally:
        reader.close()

    lines = (run_dir / "uart.log").read_text(encoding="utf-8").splitlines()
    res = analyse(lines, info)
    res["snapshots"] = [str(p) for p in save_snapshot(lines, run_dir)]

    flash_bytes = None
    map_file = uvprojx.parent / "Listings" / f"{uvprojx.stem}.map"
    if map_file.is_file():
        m = check_map.TOTAL_RE["rom"].search(map_file.read_text(errors="replace"))
        flash_bytes = int(m.group(1)) if m else None
    draft = board_json_draft(res, info, flash_bytes)
    (run_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (run_dir / "board.json.draft").write_text(json.dumps(draft, indent=2), encoding="utf-8")

    print(f"\n== {res['verdict']}" + (f": {res['reason']}" if res.get("reason") else ""))
    for k, v in res["checks"].items():
        print(f"   {k}: {v}")
    if "arena_used_bytes" in res:
        print(f"   arena used {res['arena_used_bytes']} of {res.get('arena_reserved_bytes')} bytes reserved")
    if res.get("npu"):
        print(f"   Ethos-U: {res['npu']}")
    if res.get("perf_avg"):
        print(f"   timing (avg of {res['perf_windows_used']} window(s)): {res['perf_avg']}")
    if res.get("pmu"):
        print(f"   PMU (one inference): {res['pmu']}")
    if res.get("camera"):
        print(f"   camera (last window): {res['camera']}")
    for p in res["snapshots"]:
        print(f"   camera snapshot -> {p}")
    print(f"   board.json draft -> {run_dir / 'board.json.draft'}")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
