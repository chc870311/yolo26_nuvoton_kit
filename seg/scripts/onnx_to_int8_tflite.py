#!/usr/bin/env python
"""Convert ONNX to a fully INT8-quantized TFLite model.

onnx2tf builds the Keras model, then TFLiteConverter quantizes it with the calibration
data.  (``onnx2tf -oiqt`` fails on models with depthwise convs, so it is not used.)

    python scripts/onnx_to_int8_tflite.py --onnx model.onnx --calib calib.npy \
        --out model_full_integer_quant.tflite
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--calib", required=True, help=".npy of shape (N,H,W,3) float32 in [0,1]")
    ap.add_argument("--out", required=True,
                    help="output .tflite path, conventionally *_full_integer_quant.tflite")
    ap.add_argument("--per-tensor", action="store_true",
                    help="use per-tensor instead of per-channel weight quantization")
    ap.add_argument("--io-dtype", choices=["int8", "uint8", "float32"], default="int8")
    args = ap.parse_args()

    import onnx2tf
    import tensorflow as tf

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / (out.stem + "_tf")

    print("== onnx2tf (float graph only) ==")
    keras_model = onnx2tf.convert(
        input_onnx_file_path=args.onnx,
        output_folder_path=str(work),
        output_integer_quantized_tflite=False,   # quantized below
        not_use_onnxsim=True,
        copy_onnx_input_output_names_to_tflite=True,
        verbosity="error",
    )
    assert keras_model is not None, "onnx2tf.convert returned None"

    calib = np.load(args.calib, mmap_mode="r")
    print(f"calibration: {calib.shape} {calib.dtype} [{float(calib.min()):.3f}, {float(calib.max()):.3f}]")

    def representative_dataset():
        for i in range(calib.shape[0]):
            yield [np.asarray(calib[i : i + 1], dtype=np.float32)]

    print("== TFLiteConverter (full int8) ==")
    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_dataset
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    dt = {"int8": tf.int8, "uint8": tf.uint8, "float32": tf.float32}[args.io_dtype]
    conv.inference_input_type = dt
    conv.inference_output_type = dt
    if args.per_tensor:
        conv._experimental_disable_per_channel = True

    blob = conv.convert()
    out.write_bytes(blob)
    print(f"wrote {out}  ({len(blob)/1e6:.2f} MB)")

    # ---- report the converted graph ----------------------------------------------
    interp = tf.lite.Interpreter(model_path=str(out))
    interp.allocate_tensors()
    print("\ninputs:")
    for d in interp.get_input_details():
        print(f"  {d['name']:<28} {tuple(d['shape'])} {np.dtype(d['dtype']).name} "
              f"scale={d['quantization'][0]:.6g} zp={d['quantization'][1]}")
    print("outputs:")
    for d in interp.get_output_details():
        print(f"  {d['name']:<28} {tuple(d['shape'])} {np.dtype(d['dtype']).name} "
              f"scale={d['quantization'][0]:.6g} zp={d['quantization'][1]}")

    import collections
    ops = collections.Counter(op["op_name"] for op in interp._get_ops_details())
    print(f"\ntflite ops ({sum(ops.values())} nodes): {dict(sorted(ops.items(), key=lambda kv: -kv[1]))}")

    # Check that no float tensors remain inside the graph.
    dts = collections.Counter(np.dtype(d["dtype"]).name for d in interp.get_tensor_details())
    print(f"tensor dtypes: {dict(dts)}")
    floats = [d["name"] for d in interp.get_tensor_details()
              if np.dtype(d["dtype"]).name.startswith("float")]
    if floats:
        raise SystemExit(f"NOT fully quantized -- {len(floats)} float tensors remain, "
                         f"e.g. {floats[:5]}")
    print("fully quantized: 0 float tensors  (int32 entries are biases / quant params)")


if __name__ == "__main__":
    main()
