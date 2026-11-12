"""Load a models/<name>/ directory (manifest.json + model files) and turn it into one checked spec.

The detect and segment manifests follow one protocol but still differ in
detail -- detect writes `order`/`role`/`stride`, segment writes `idx`/`meaning`; detect
says task "detection", hair-segment has no `task` at all, COCO-segment says "instance
segmentation".  Everything is normalised here, and every number the firmware will hardcode
is cross-checked against the .tflite flatbuffer, so the generated table cannot drift from
the file that is actually flashed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .tflite_reader import ModelInfo, read_tflite


class DeployError(Exception):
    """A problem that must stop generation (wrong md5, table mismatch, ...)."""


@dataclass
class OutSpec:
    index: int
    role: str               # box / cls / coef / proto / decoded
    shape: list[int]
    scale: float
    zero_point: int
    name: str


@dataclass
class Level:
    stride: int
    grid_w: int
    grid_h: int
    box: OutSpec
    cls: OutSpec
    coef: OutSpec | None
    anchor_offset: int = 0  # first row of this level in box/cls/coef (levels concatenated)


@dataclass
class Deployment:
    name: str
    model_dir: Path
    task: str                       # "detect" | "segment"
    num_classes: int
    input_w: int
    input_h: int
    input_scale: float
    input_zero_point: int
    outputs: list[OutSpec]
    levels: list[Level]
    proto: OutSpec | None
    vela_path: Path
    vela: ModelInfo
    cpu_ops: list[str]              # builtin op names that run on the CPU
    manifest: dict
    md5_checked: dict[str, str] = field(default_factory=dict)
    vela_sram_kib: float | None = None
    vela_flash_kib: float | None = None
    produced_from: str = "unknown"
    produced_repo: str = "unknown"
    deploy_repo_commit: str = "unknown"
    deploy_repo_dirty: bool = False
    decoded: OutSpec | None = None  # stock single-output head (see _decoded_head)

    @property
    def num_masks(self) -> int:
        return self.proto.shape[3] if self.proto else 0


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(model_dir: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(model_dir), *args], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _role_of(o: dict, shape: list[int]) -> str:
    text = str(o.get("meaning") or o.get("role") or "").strip().lower()
    for role in ("proto", "coef", "box", "cls"):
        if text.startswith(role):
            return role
    if text.startswith("class"):                        # 'class logits (no sigmoid)'
        return "cls"
    # no usable text: fall back to the shape (only unambiguous cases)
    if len(shape) == 4:
        return "proto"
    if shape[-1] == 4:
        return "box"
    raise DeployError(f"output {o}: cannot tell its role from the manifest text {text!r}")


def _close(a: float, b: float, rel: float = 1e-6) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


def _split_head(outs: list[OutSpec], mo: list[dict], m: dict, in_w: int, in_h: int):
    """The project's own head: per-branch tensors (3 levels each, or the 3 levels concatenated).
    Returns (task, num_classes, levels, proto)."""
    by_role: dict[str, list[OutSpec]] = {}
    for o in outs:
        by_role.setdefault(o.role, []).append(o)
    boxes, clss = by_role.get("box", []), by_role.get("cls", [])
    coefs, protos = by_role.get("coef", []), by_role.get("proto", [])
    unknown = set(by_role) - {"box", "cls", "coef", "proto"}
    if unknown:
        raise DeployError(f"unexpected output roles {unknown}")
    # 3 + 3 (one tensor per level), or 1 + 1 with the three levels concatenated (P3 first)
    concat = len(boxes) == 1 and len(clss) == 1
    if not concat and (len(boxes) != 3 or len(clss) != 3):
        raise DeployError(f"expected 3 box + 3 cls outputs (or 1 + 1 with the levels "
                          f"concatenated), got {len(boxes)} + {len(clss)}")

    for b in boxes:
        if b.shape[-1] != 4:
            raise DeployError(
                f"box output {b.index} has {b.shape[-1]} channels.  4 means YOLO26 reg_max=1; "
                f"{b.shape[-1]} would need a DFL softmax this firmware does not implement.")

    # ---- task ---------------------------------------------------------------------------
    task_text = str(m.get("task", "")).lower()
    says_seg = "seg" in task_text           # "segment", "segmentation", "instance segmentation"
    is_seg = bool(protos) or says_seg
    task = "segment" if is_seg else "detect"
    if task_text and says_seg != bool(protos):
        raise DeployError(f"manifest task {task_text!r} but proto outputs: {len(protos)}")
    proto = None
    if is_seg:
        if len(protos) != 1 or len(coefs) != len(boxes):
            raise DeployError(f"segment model needs 1 proto + {len(boxes)} coef outputs, "
                              f"got {len(protos)} + {len(coefs)}")
        proto = protos[0]
        if len(proto.shape) != 4:
            raise DeployError(f"proto must be [1,H,W,nm], got {proto.shape}")
        if proto.shape[3] > 64:
            raise DeployError(f"nm={proto.shape[3]} > 64 is not supported by the firmware")
    elif coefs:
        raise DeployError("coef outputs without a proto output")

    # ---- pyramid levels: group by anchor count, finest first ----------------------------
    def anchors(o: OutSpec) -> int:
        return o.shape[1]

    levels: list[Level] = []
    nc = clss[0].shape[-1]
    if concat:
        # one tensor per branch: split it at the level boundaries (P3, P4, P5 in that order,
        # as ultralytics concatenates them and postprocess_reference.py splits them)
        b, c = boxes[0], clss[0]
        k = coefs[0] if is_seg else None
        n = anchors(b)
        if anchors(c) != n or (k is not None and anchors(k) != n):
            raise DeployError(f"concatenated outputs disagree on the anchor count: "
                              f"box {n}, cls {anchors(c)}, coef {anchors(k) if k else '-'}")
        if is_seg and k.shape[-1] != proto.shape[3]:
            raise DeployError(f"coef has {k.shape[-1]} channels but proto has {proto.shape[3]}")
        off = 0
        for s in (8, 16, 32):
            levels.append(Level(s, in_w // s, in_h // s, b, c, k, off))
            off += (in_w // s) * (in_h // s)
        if off != n:
            raise DeployError(f"{n} concatenated anchors is not the 8/16/32 pyramid of a "
                              f"{in_w}x{in_h} input ({off})")
    for b in ([] if concat else sorted(boxes, key=lambda o: -anchors(o))):
        a = anchors(b)
        c = [o for o in clss if anchors(o) == a]
        k = [o for o in coefs if anchors(o) == a]
        if len(c) != 1 or (is_seg and len(k) != 1):
            raise DeployError(f"cannot pair outputs for the level with {a} anchors")
        if c[0].shape[-1] != nc:
            raise DeployError("cls outputs disagree on the class count")
        if is_seg and k[0].shape[-1] != proto.shape[3]:
            raise DeployError(f"coef has {k[0].shape[-1]} channels but proto has {proto.shape[3]}")
        # square input -> square grids; stride from the anchor count
        stride = None
        for s in (8, 16, 32, 64):
            if (in_w // s) * (in_h // s) == a:
                stride = s
        if stride is None:
            raise DeployError(f"{a} anchors does not match any stride for a {in_w}x{in_h} input")
        mentioned = next((o.get("stride") for o in mo if o.get("idx", o.get("order")) == b.index), None)
        if mentioned is not None and int(mentioned) != stride:
            raise DeployError(f"output {b.index}: manifest stride {mentioned}, anchors imply {stride}")
        levels.append(Level(stride, in_w // stride, in_h // stride, b, c[0], k[0] if is_seg else None))
    if [lv.stride for lv in levels] != [8, 16, 32]:
        raise DeployError(f"expected strides 8/16/32, got {[lv.stride for lv in levels]}")

    return task, nc, levels, proto


def _decoded_head(o: OutSpec, m: dict, in_w: int, in_h: int):
    """Stock ultralytics single-output detect head: [1, 4+nc, anchors], channel-major; rows 0-3
    are the DECODED box (cx, cy, w, h) normalised to the input size, rows 4.. the class scores
    after sigmoid, all sharing one (scale, zp).  Not the project's head -- accepted so its
    speed can be measured on the board.  Returns (task, num_classes, levels, proto)."""
    if len(o.shape) != 3 or o.shape[0] != 1 or o.shape[1] < 5:
        raise DeployError(f"single output {o.shape}: expected [1, 4+nc, anchors]")
    nc = o.shape[1] - 4
    mc = m.get("classes")
    if isinstance(mc, (list, dict)):
        mc = len(mc)
    if mc is not None and int(mc) != nc:
        raise DeployError(f"single output has {nc} class rows, manifest says {mc} classes")
    if "seg" in str(m.get("task", "")).lower():
        raise DeployError("a single-output segment head is not supported")
    pyramid = sum((in_w // s) * (in_h // s) for s in (8, 16, 32))
    if o.shape[2] != pyramid:
        raise DeployError(f"single output has {o.shape[2]} anchors, a {in_w}x{in_h} input has {pyramid}")
    return "detect", nc, [], None


def load(model_dir: str | Path) -> Deployment:
    model_dir = Path(model_dir).resolve()
    mf = model_dir / "manifest.json"
    if not mf.is_file():
        raise DeployError(f"{mf} not found -- point --model-dir at a model folder (models/<name>/ holding manifest.json)")
    m = json.loads(mf.read_text(encoding="utf-8"))
    name = m.get("model") or model_dir.name
    if name != model_dir.name:
        raise DeployError(f"manifest model {name!r} != directory name {model_dir.name!r}")

    # ---- md5: the file names come from here (never hardcode them: naming differs between models) ----------------
    hashes = m.get("md5") or m.get("checksums")
    if not hashes:
        raise DeployError("manifest has neither `md5` nor `checksums`")
    checked = {}
    for fname, want in hashes.items():
        p = model_dir / fname
        if not p.is_file():
            raise DeployError(f"{fname} is listed in the manifest but missing from {model_dir}")
        got = _md5(p)
        if got != want and not fname.endswith(".tflite"):
            # git with core.autocrlf=true (the Windows default) checks text files out with
            # CRLF; the manifest hashed them with LF.  Accept that one difference for text
            # files only -- a .tflite is binary, git never converts it, so it must match.
            lf = hashlib.md5(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if lf == want:
                checked[fname] = f"{want} (after CRLF->LF; git autocrlf)"
                continue
        if got != want:
            raise DeployError(
                f"md5 mismatch for {fname}: manifest {want}, file {got}.\n"
                f"If git converted its line endings (core.autocrlf): keep 'models/** -text' and '*.tflite binary'\n"
                f"in .gitattributes, delete the model folder and check it out again ('git checkout -- <folder>').\n"
                f"Otherwise this is not the file the manifest describes -- do not put it on the board.")
        checked[fname] = got
    vela_files = [f for f in hashes if f.endswith("_vela.tflite")]
    if len(vela_files) != 1:
        raise DeployError(f"expected exactly one *_vela.tflite in the manifest, found {vela_files}")
    vela_path = model_dir / vela_files[0]
    info = read_tflite(vela_path)

    # ---- input --------------------------------------------------------------------------
    if len(info.inputs) != 1:
        raise DeployError(f"expected 1 input, the model has {len(info.inputs)}")
    ti = info.inputs[0]
    if ti.dtype != "int8" or len(ti.shape) != 4 or ti.shape[3] != 3:
        raise DeployError(f"input must be int8 [1,H,W,3], got {ti.dtype} {ti.shape}")
    mi = m.get("input", {})
    if mi:
        if list(mi.get("shape", ti.shape)) != ti.shape:
            raise DeployError(f"input shape: manifest {mi.get('shape')} vs tflite {ti.shape}")
        if "scale" in mi and not _close(float(mi["scale"]), ti.scale[0]):
            raise DeployError(f"input scale: manifest {mi['scale']} vs tflite {ti.scale[0]}")
        if "zero_point" in mi and int(mi["zero_point"]) != ti.zero_point[0]:
            raise DeployError(f"input zero_point: manifest {mi['zero_point']} vs tflite {ti.zero_point[0]}")
    in_h, in_w = ti.shape[1], ti.shape[2]

    # ---- outputs: manifest table vs flatbuffer, entry by entry ---------------------------
    mo = m.get("outputs")
    if not mo:
        raise DeployError("manifest has no `outputs` table")
    if len(mo) != len(info.outputs):
        raise DeployError(f"manifest lists {len(mo)} outputs, the tflite has {len(info.outputs)}")
    outs: list[OutSpec] = []
    for pos, (o, t) in enumerate(zip(mo, info.outputs)):
        idx = o.get("idx", o.get("order", pos))
        if idx != pos:
            raise DeployError(f"manifest output #{pos} says index {idx}; the table must be in model order")
        if list(o["shape"]) != t.shape:
            raise DeployError(f"output {pos}: manifest shape {o['shape']} vs tflite {t.shape}")
        if t.dtype != "int8" or len(t.scale) != 1 or len(t.zero_point) != 1:
            raise DeployError(f"output {pos}: expected per-tensor int8, got {t.dtype} "
                              f"with {len(t.scale)} scales")
        if not _close(float(o["scale"]), t.scale[0]):
            raise DeployError(f"output {pos}: manifest scale {o['scale']} vs tflite {t.scale[0]}")
        if int(o["zero_point"]) != t.zero_point[0]:
            raise DeployError(f"output {pos}: manifest zero_point {o['zero_point']} vs tflite {t.zero_point[0]}")
        role = "decoded" if len(mo) == 1 else _role_of(o, t.shape)
        outs.append(OutSpec(pos, role, t.shape, t.scale[0], t.zero_point[0], t.name))

    decoded = None
    if len(outs) == 1 and outs[0].role == "decoded":
        decoded = outs[0]
        task, nc, levels, proto = _decoded_head(decoded, m, in_w, in_h)
    else:
        task, nc, levels, proto = _split_head(outs, mo, m, in_w, in_h)

    # ---- operators: everything that is not the ethos-u custom op runs on the M55 --------
    cpu_ops = []
    for op in info.op_usage:
        if op == "CUSTOM:ethos-u":
            continue
        if op.startswith("CUSTOM:") or op.startswith("BUILTIN_"):
            raise DeployError(f"model uses operator {op}, which this tool cannot map to TFLM")
        cpu_ops.append(op)
    if "CUSTOM:ethos-u" not in info.op_usage:
        raise DeployError(f"{vela_path.name} contains no ethos-u operator -- is it really Vela-compiled?")

    vela = m.get("vela", {})
    sram = vela.get("sram_kib", vela.get("sram_used_kib"))
    flash = vela.get("flash_kib")
    pf = m.get("produced_from") or m.get("provenance") or {}
    if isinstance(pf, str):             # e.g. just the checkpoint path
        pf = {"commit": pf}
    commit = pf.get("main_commit") or pf.get("commit") or pf.get("main_commit_when_handed_over") or "unknown"
    repo = pf.get("repo", "unknown")

    dep = Deployment(
        name=name, model_dir=model_dir, task=task, num_classes=nc,
        input_w=in_w, input_h=in_h, input_scale=ti.scale[0], input_zero_point=ti.zero_point[0],
        outputs=outs, levels=levels, proto=proto, decoded=decoded, vela_path=vela_path, vela=info,
        cpu_ops=sorted(cpu_ops), manifest=m, md5_checked=checked,
        vela_sram_kib=float(sram) if sram is not None else None,
        vela_flash_kib=float(flash) if flash is not None else None,
        produced_from=commit, produced_repo=repo,
    )
    head = _git(model_dir, "rev-parse", "HEAD")
    if head:
        dep.deploy_repo_commit = head
        dep.deploy_repo_dirty = bool(_git(model_dir, "status", "--porcelain", "--", "."))
    return dep
