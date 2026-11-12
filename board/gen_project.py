#!/usr/bin/env python
"""Generate a Keil uVision project for one YOLO26 model folder
(models/<name>/: manifest.json + one Vela-compiled *_vela.tflite).

    python gen_project.py --model-dir ..\\models\\detect_320 ^
                          --bsp C:\\Nuvoton\\M55M1BSP-3.01.004

Stdlib only (no numpy / TensorFlow): runs on any Python >= 3.8 next to Keil.

What it does, in order -- and it stops at the first problem instead of writing a project
that would build but behave wrongly:
  1. verifies every md5 listed in models/<name>/manifest.json (a file that differs never goes on the board)
  2. reads the *_vela.tflite flatbuffer and checks the manifest's input/output table
     (order, shape, scale, zero_point) against it
  3. finds the operators that run on the CPU and generates the TFLM op resolver list
  4. checks the memory budget: model + code in 2 MiB Flash, arena in SRAM0/1
  5. writes <out>/ : app + vendor sources, generated/, KEIL/<name>.uvprojx, BUILD_INFO.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from deploytool import codegen, keil
from deploytool.manifest import DeployError, load

TOOL_ROOT = Path(__file__).resolve().parent
FW = TOOL_ROOT / "firmware"
# generated projects + their board_runs/: next to the three repos, not inside the BSP
BUILDS = TOOL_ROOT.parent / "builds"

FLASH_KIB = 2048                 # internal Flash, no external module
SRAM01_KIB = 1024                # SRAM0/1: arena + candidates + mask buffer (NPU-reachable)
SRAM2_KIB = 320                  # camera frame buffers
SRAM01_RESERVED_KIB = 64         # NMS candidates + mask probabilities + non-cacheable
CODE_ESTIMATE_KIB = 128          # firmware without the model: measured 102-103 KiB with
                                 # tools/check_map.py (Keil 5.43a / AC6 6.24, BSP 3.01.004,
                                 # all six models, 2026-10-14; ~110 KiB with --display) + margin


def _tool_commit() -> str:
    try:
        r = subprocess.run(["git", "-C", str(TOOL_ROOT), "rev-parse", "--short=12", "HEAD"],
                           capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            return "uncommitted"
        dirty = subprocess.run(["git", "-C", str(TOOL_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return r.stdout.strip() + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def _parse_camera(s: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in s.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("use WxH, e.g. 320x240") from None
    return w, h


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="model folder: manifest.json + one *_vela.tflite (e.g. ..\\models\\detect_320)")
    ap.add_argument("--bsp", required=True, help="M55M1BSP root (contains Library/ and ThirdParty/)")
    ap.add_argument("--out", help="output project dir (default: <workspace>/builds/<model>, the folder "
                                  "that holds yolo26_deploy_tool)")
    ap.add_argument("--name", help="Keil target / project name (default: Y26_<model>)")
    ap.add_argument("--force", action="store_true", help="replace an existing generated project")
    ap.add_argument("--labels", help="text file, one class name per line")
    ap.add_argument("--conf", type=float, default=0.25, help="score threshold (default 0.25)")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (default 0.7, as the PC references)")
    ap.add_argument("--max-det", type=int, help="detections kept (default: detect 100, segment 32)")
    ap.add_argument("--max-candidates", type=int, default=512, help="pre-NMS candidate buffer")
    ap.add_argument("--nms", choices=["auto", "class", "agnostic"], default="auto",
                    help="auto = what the task's PC reference does (detect: per class, segment: agnostic)")
    ap.add_argument("--arena-kib", type=int, help="tensor arena size (default: vela SRAM + 25%%)")
    ap.add_argument("--camera", type=_parse_camera, default=(320, 240), help="camera frame WxH (default 320x240)")
    ap.add_argument("--no-camera", action="store_true", help="grey test frame instead of the sensor (timing only)")
    ap.add_argument("--display", action="store_true",
                    help="drive the LCD panel (off by default: results go to the UART; without a "
                         "panel attached the Nuvoton LCD driver waits forever at boot)")
    ap.add_argument("--no-npu-profile", action="store_true", help="skip the Ethos-U PMU report")
    ap.add_argument("--report-every", type=int, default=30, help="print the [perf] line every N frames")
    ap.add_argument("--rgb565-byteswap", action="store_true", help="camera delivers byte-swapped RGB565")
    ap.add_argument("--no-snapshot", action="store_true",
                    help="do not send one half-size camera frame over the UART after boot (~7 s)")
    ap.add_argument("--keil-dir", help="Keil_v5 folder holding TOOLS.INI (default: auto-detect)")
    ap.add_argument("--uart-baud", type=int, default=115200,
                    help="debug UART / Nu-Link VCOM baud rate (tools read it from BUILD_INFO.json)")
    ap.add_argument("--stream", type=int, nargs="?", const=1, default=0, metavar="N",
                    help="live view (tools/live_view.py): send the camera frame + results over the UART "
                         "every N frames (default 1 when given); use a fast --uart-baud")
    ap.add_argument("--stream-step", type=int, choices=[1, 2, 4], default=2,
                    help="live view frame subsampling: 1 = 320x240, 2 = 160x120 (default), 4 = 80x60")
    ap.add_argument("--ref-kernels", action="store_true",
                    help="use the TFLM reference BATCH_MATMUL / TRANSPOSE instead of firmware/app/y26_kernels.cpp")
    ap.add_argument("--op-profile", action="store_true",
                    help="time every operator (CPU kernels and ethos-u) and print it with each [perf] line")
    ap.add_argument("--parity-rx", action="store_true",
                    help="parity server: no camera; tools/parity_check.py sends frames over the UART "
                         "(one flash per model, any number of images)")
    ap.add_argument("--test-frame", help="parity build: raw RGB565 little-endian frame (camera WxH) used "
                                         "instead of the sensor; written by tools/parity_check.py")
    ap.add_argument("--flash-budget-kib", type=int, default=FLASH_KIB)
    ap.add_argument("--code-estimate-kib", type=int, default=CODE_ESTIMATE_KIB,
                    help="Flash taken by everything except the model (for the pre-build check)")
    a = ap.parse_args(argv)

    try:
        return _run(a)
    except DeployError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 2


def _run(a) -> int:
    bsp = Path(a.bsp).resolve()
    warnings = keil.check_bsp(bsp)

    print(f"== loading {a.model_dir}")
    dep = load(a.model_dir)
    for f, h in dep.md5_checked.items():
        print(f"   md5 ok  {h}  {f}")
    print(f"   task {dep.task}, {dep.num_classes} classes, input {dep.input_w}x{dep.input_h}, "
          f"{len(dep.outputs)} outputs, CPU ops: {', '.join(dep.cpu_ops) or 'none'}")
    if dep.produced_from != "unknown":
        print(f"   produced from {dep.produced_repo} @ {dep.produced_from}")
    if dep.deploy_repo_dirty:
        warnings.append(f"{dep.model_dir} has uncommitted changes (git status)")

    name = a.name or f"Y26_{dep.name}"
    out = Path(a.out).resolve() if a.out else BUILDS / dep.name

    # ---- budgets ------------------------------------------------------------------------
    model_kib = dep.vela.size / 1024
    print(f"== budget (Flash {a.flash_budget_kib} KiB, SRAM0/1 {SRAM01_KIB} KiB, SRAM2 {SRAM2_KIB} KiB)")
    flash_est = model_kib + a.code_estimate_kib
    print(f"   Flash : model {model_kib:.1f} KiB + code ~{a.code_estimate_kib} KiB (estimate) "
          f"= ~{flash_est:.0f} KiB  -> {a.flash_budget_kib - flash_est:+.0f} KiB headroom")
    if model_kib >= a.flash_budget_kib:
        raise DeployError(f"the model alone ({model_kib:.0f} KiB) does not fit in {a.flash_budget_kib} KiB Flash")
    if flash_est > a.flash_budget_kib:
        warnings.append(f"model + estimated code ({flash_est:.0f} KiB) exceeds Flash; the link will "
                        f"probably fail -- the linker is the authority, try it")

    arena_max_kib = SRAM01_KIB - SRAM01_RESERVED_KIB
    if a.arena_kib:
        arena_kib = a.arena_kib
    elif dep.vela_sram_kib:
        arena_kib = int(math.ceil(dep.vela_sram_kib * 1.25 / 16.0) * 16)
        arena_kib = min(arena_kib, arena_max_kib)
    else:
        arena_kib = arena_max_kib
    if dep.vela_sram_kib and arena_kib < dep.vela_sram_kib:
        raise DeployError(f"arena {arena_kib} KiB < Vela's SRAM usage {dep.vela_sram_kib:.0f} KiB")
    if arena_kib > arena_max_kib:
        raise DeployError(f"arena {arena_kib} KiB > {arena_max_kib} KiB available in SRAM0/1")
    print(f"   SRAM0/1: arena {arena_kib} KiB (vela reports {dep.vela_sram_kib} KiB used) "
          f"+ {SRAM01_RESERVED_KIB} KiB buffers")

    cam_w, cam_h = a.camera
    fb_kib = cam_w * cam_h * 2 / 1024
    nfb = 2 if 2 * fb_kib <= SRAM2_KIB else 1
    if fb_kib > SRAM2_KIB:
        raise DeployError(f"one {cam_w}x{cam_h} RGB565 frame ({fb_kib:.0f} KiB) does not fit SRAM2")
    print(f"   SRAM2 : {nfb} x {cam_w}x{cam_h} RGB565 frame buffers = {nfb * fb_kib:.0f} KiB")

    test_frame = Path(a.test_frame).read_bytes() if a.test_frame else None
    if test_frame is not None and len(test_frame) != cam_w * cam_h * 2:
        raise DeployError(f"--test-frame is {len(test_frame)} bytes, expected {cam_w}x{cam_h} RGB565 "
                          f"= {cam_w * cam_h * 2}")

    seg = dep.task == "segment"
    # auto: per-class, as the servers' accuracy_pc scripts do (eval_tflite.py, and for COCO-seg
    # eval_seg_coco_int8.py); class-agnostic only for one-class segment models, where it is the
    # same thing and postprocess_reference.py / eval_seg_int8.py (hair) spell it that way
    agnostic = (seg and dep.num_classes == 1) if a.nms == "auto" else (a.nms == "agnostic")
    cfg = codegen.FirmwareConfig(
        project_name=name, conf=a.conf, iou=a.iou,
        max_det=a.max_det or (32 if seg else 100), class_agnostic=agnostic,
        max_candidates=a.max_candidates, arena_bytes=arena_kib * 1024,
        camera_w=cam_w, camera_h=cam_h, num_framebuf=nfb,
        use_camera=not a.no_camera and test_frame is None and not a.parity_rx, use_display=a.display,
        profile_npu=not a.no_npu_profile, report_every_n=a.report_every,
        rgb565_byteswap=a.rgb565_byteswap, tool_commit=_tool_commit(),
        generated_at=_dt.datetime.now().isoformat(timespec="seconds"),
        labels=codegen.resolve_labels(dep, a.labels),
        uart_snapshot=not a.no_snapshot,
        test_frame=test_frame,
        uart_baud=a.uart_baud,
        stream_every=a.stream,
        stream_step=a.stream_step,
        parity_rx=a.parity_rx,
        fast_kernels=not a.ref_kernels,
        op_profile=a.op_profile,
    )

    tools_ini = keil.keil_tools_ini(a.keil_dir)
    nulink = keil.find_nulink(tools_ini)
    if nulink:
        print(f"== debugger: Nu-Link = TDRV{nulink[0]} {nulink[1]} ({tools_ini})")
    else:
        warnings.append("no Nu-Link driver in Keil's TOOLS.INI" + (f" ({tools_ini})" if tools_ini else "")
                        + "; kept the template's debugger setting -- install the Nu-Link Keil driver "
                          "and regenerate, or pick Nu-Link under Options > Debug / Utilities")

    # ---- write --------------------------------------------------------------------------
    if out.exists():
        if not a.force:
            raise DeployError(f"{out} exists; pass --force to regenerate it")
        if not (out / "BUILD_INFO.json").is_file() and any(c.name != "board_runs" for c in out.iterdir()):
            raise DeployError(f"{out} exists but was not generated by this tool; refusing to delete it")
        probe = out.with_name(out.name + ".regen-check")
        try:                                  # fails while e.g. Keil has the project open
            out.rename(probe)
            probe.rename(out)
        except OSError:
            raise DeployError(f"{out} is in use (project open in Keil?); close it and run again") from None
        for child in out.iterdir():           # keep the board_run.py history
            if child.name == "board_runs":
                continue
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    print(f"== writing {out}")
    shutil.copytree(FW / "app", out / "app")
    shutil.copytree(FW / "vendor", out / "vendor")
    gen = out / "generated"
    gen.mkdir(parents=True)
    (gen / "model_config.hpp").write_text(codegen.model_config_hpp(dep, cfg), encoding="utf-8")
    (gen / "model_data.cpp").write_text(codegen.model_data_cpp(dep), encoding="utf-8")
    (gen / "labels.cpp").write_text(codegen.labels_cpp(cfg.labels), encoding="utf-8")
    if test_frame is not None:
        (gen / "test_frame.cpp").write_text(
            codegen.test_frame_cpp(test_frame, cam_w, cam_h, Path(a.test_frame).name), encoding="utf-8")
    uvprojx = keil.write_keil(out, bsp, FW / "keil", name, cfg.arena_bytes, nulink, cfg.use_display,
                              test_frame=test_frame is not None)

    info = {
        "generated_at": cfg.generated_at,
        "deploy_tool_commit": cfg.tool_commit,
        "model": dep.name,
        "task": dep.task,
        "model_dir": str(dep.model_dir),
        "deploy_repo_commit": dep.deploy_repo_commit,
        "deploy_repo_dirty": dep.deploy_repo_dirty,
        "produced_from": {"repo": dep.produced_repo, "commit": dep.produced_from},
        "vela_file": dep.vela_path.name,
        "md5": dep.md5_checked,
        "model_bytes": dep.vela.size,
        "cpu_ops": dep.vela.op_usage,
        "arena_bytes": cfg.arena_bytes,
        "thresholds": {"conf": cfg.conf, "iou": cfg.iou, "max_det": cfg.max_det,
                       "nms": "agnostic" if agnostic else "per-class"},
        "camera": [cam_w, cam_h] if cfg.use_camera else None,
        "display": cfg.use_display,
        "uart_baud": cfg.uart_baud,
        "stream": {"every": cfg.stream_every, "step": cfg.stream_step} if cfg.stream_every else None,
        "parity_rx": cfg.parity_rx,
        "kernels": "y26" if cfg.fast_kernels else "reference",
        "op_profile": cfg.op_profile,
        "test_frame": ({"file": str(Path(a.test_frame).resolve()),
                        "md5": hashlib.md5(test_frame).hexdigest()} if test_frame is not None else None),
        "framebuffers": nfb,
        "bsp": str(bsp),
        "keil_project": str(uvprojx),
        "debugger": {"tdrv": nulink[0], "dll": nulink[1]} if nulink else "template",
    }
    (out / "BUILD_INFO.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"   {uvprojx}")
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"\nNext: python tools/board_run.py --project \"{out}\" --build\n"
          "      (build, flash, read the UART and check it), or open the .uvprojx in Keil, Build (F7),\n"
          "      Download (F8) and watch the UART for the '[perf]' lines.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
