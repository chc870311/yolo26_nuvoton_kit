"""Minimal, stdlib-only reader for the parts of a .tflite flatbuffer this tool needs.

Why not the TFLite interpreter: a Vela-compiled model cannot be allocated on a PC
("unresolved custom op: ethos-u"), and this tool must run on a plain Windows Python with
no TensorFlow.  The flatbuffer itself is still perfectly readable, and Vela keeps the
model's input/output tensors (shape + quantisation) intact, so we read them straight
from the file that will actually be flashed.

Only these schema fields are touched (tensorflow/lite/schema/schema.fbs):
  Model:        1 operator_codes, 2 subgraphs
  OperatorCode: 0 deprecated_builtin_code (int8), 1 custom_code, 3 builtin_code (int32)
  SubGraph:     0 tensors, 1 inputs, 2 outputs, 3 operators
  Tensor:       0 shape, 1 type, 3 name, 4 quantization
  Quantization: 2 scale, 3 zero_point
  Operator:     0 opcode_index
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

# TensorType enum values (schema.fbs)
TENSOR_TYPES = {0: "float32", 1: "float16", 2: "int32", 3: "uint8", 4: "int64",
                7: "int16", 9: "int8"}

# BuiltinOperator enum -> name.  Only operators that could plausibly end up on the CPU
# after Vela are listed; anything else makes the generator stop and ask, rather than
# silently producing a firmware that fails at model load.
BUILTIN_OPS = {
    0: "ADD", 1: "AVERAGE_POOL_2D", 2: "CONCATENATION", 3: "CONV_2D",
    4: "DEPTHWISE_CONV_2D", 6: "DEQUANTIZE", 9: "FULLY_CONNECTED", 14: "LOGISTIC",
    17: "MAX_POOL_2D", 18: "MUL", 19: "RELU", 21: "RELU6", 22: "RESHAPE",
    23: "RESIZE_BILINEAR", 25: "SOFTMAX", 28: "TANH", 32: "CUSTOM", 34: "PAD",
    36: "GATHER", 39: "TRANSPOSE", 40: "MEAN", 41: "SUB", 45: "STRIDED_SLICE",
    47: "EXP", 49: "SPLIT", 55: "MAXIMUM", 57: "MINIMUM", 65: "SLICE",
    83: "PACK", 88: "UNPACK", 97: "RESIZE_NEAREST_NEIGHBOR", 98: "LEAKY_RELU",
    102: "SPLIT_V", 114: "QUANTIZE", 117: "HARD_SWISH", 126: "BATCH_MATMUL",
}


class _Buf:
    def __init__(self, data: bytes):
        self.d = data

    def u8(self, o): return self.d[o]
    def i8(self, o): return struct.unpack_from("<b", self.d, o)[0]
    def u16(self, o): return struct.unpack_from("<H", self.d, o)[0]
    def i32(self, o): return struct.unpack_from("<i", self.d, o)[0]
    def u32(self, o): return struct.unpack_from("<I", self.d, o)[0]

    def table(self, pos):
        """Return a field accessor for the table at absolute offset pos."""
        vt = pos - self.i32(pos)
        vt_len = self.u16(vt)

        def field_off(i):
            slot = 4 + 2 * i
            if slot >= vt_len:
                return None
            off = self.u16(vt + slot)
            return pos + off if off else None
        return field_off

    def deref(self, o):
        return o + self.u32(o)

    def vector(self, o):
        """(start, length) of the vector referenced at offset o."""
        v = self.deref(o)
        return v + 4, self.u32(v)

    def string(self, o):
        start, n = self.vector(o)
        return self.d[start:start + n].decode("utf-8", "replace")


@dataclass
class TensorInfo:
    index: int
    name: str
    shape: list[int]
    dtype: str
    scale: list[float] = field(default_factory=list)
    zero_point: list[int] = field(default_factory=list)


@dataclass
class ModelInfo:
    path: Path
    size: int
    inputs: list[TensorInfo]
    outputs: list[TensorInfo]
    op_names: list[str]                 # one per operator code, in model order
    op_usage: dict[str, int]            # op name -> number of operator instances


def read_tflite(path: str | Path) -> ModelInfo:
    path = Path(path)
    data = path.read_bytes()
    if data[4:8] != b"TFL3":
        raise ValueError(f"{path} is not a TFLite flatbuffer (missing TFL3 identifier)")
    b = _Buf(data)
    model = b.table(b.deref(0))

    # operator codes
    op_names = []
    f = model(1)
    if f is not None:
        start, n = b.vector(f)
        for i in range(n):
            oc = b.table(b.deref(start + 4 * i))
            dep = b.i8(oc(0)) if oc(0) is not None else 0
            full = b.i32(oc(3)) if oc(3) is not None else 0
            code = max(dep, full)        # schema rule: the larger of the two is authoritative
            if code == 32:               # CUSTOM
                name = "CUSTOM:" + (b.string(oc(1)) if oc(1) is not None else "?")
            else:
                name = BUILTIN_OPS.get(code, f"BUILTIN_{code}")
            op_names.append(name)

    start, n = b.vector(model(2))
    if n != 1:
        raise ValueError(f"{path}: expected 1 subgraph, found {n}")
    sg = b.table(b.deref(start))

    def int_vec(o):
        if o is None:
            return []
        s, k = b.vector(o)
        return [b.i32(s + 4 * j) for j in range(k)]

    ts, tn = b.vector(sg(0))

    def tensor(idx):
        t = b.table(b.deref(ts + 4 * idx))
        shape = int_vec(t(0))
        dtype = TENSOR_TYPES.get(b.i8(t(1)) if t(1) is not None else 0, "unknown")
        name = b.string(t(3)) if t(3) is not None else ""
        scale, zp = [], []
        if t(4) is not None:
            q = b.table(b.deref(t(4)))
            if q(2) is not None:
                s, k = b.vector(q(2))
                scale = [struct.unpack_from("<f", data, s + 4 * j)[0] for j in range(k)]
            if q(3) is not None:
                s, k = b.vector(q(3))
                zp = [struct.unpack_from("<q", data, s + 8 * j)[0] for j in range(k)]
        return TensorInfo(idx, name, shape, dtype, scale, zp)

    inputs = [tensor(i) for i in int_vec(sg(1))]
    outputs = [tensor(i) for i in int_vec(sg(2))]

    usage: dict[str, int] = {}
    if sg(3) is not None:
        os_, on = b.vector(sg(3))
        for j in range(on):
            op = b.table(b.deref(os_ + 4 * j))
            oi = b.u32(op(0)) if op(0) is not None else 0
            nm = op_names[oi]
            usage[nm] = usage.get(nm, 0) + 1

    return ModelInfo(path, len(data), inputs, outputs, op_names, usage)


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        m = read_tflite(p)
        print(f"== {m.path.name}  ({m.size / 1024:.1f} KiB)")
        print("  ops:", ", ".join(f"{k}x{v}" for k, v in sorted(m.op_usage.items())))
        for kind, ts in (("in ", m.inputs), ("out", m.outputs)):
            for t in ts:
                print(f"  {kind} {t.name:<16} {t.shape} {t.dtype} "
                      f"scale={t.scale[:1]} zp={t.zero_point[:1]}")
