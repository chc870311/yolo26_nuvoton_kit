#!/usr/bin/env python
"""ONNX -> full-INT8 TFLite, driving the quantizer ourselves.

Runs in the EXPORT env (yolo26_export).

Why not just ``onnx2tf -oiqt``:
onnx2tf's INT8 path reloads its own SavedModel, but it refuses to write a SavedModel for
any graph containing GroupConvolution -- and YOLO26 has depthwise convs in ``Detect.cv3``
(``DWConv(x, x, 3)``) and in ``Attention.pe``.  So the CLI emits float32 / float16 /
dynamic-range TFLite and then dies with
``OSError: SavedModel file does not exist``.

YOLOv8 never hit this (its head has no depthwise; DWConv in cv3 arrived with YOLO11),
which is why the OpenNuvoton/ML_YOLO recipe works there and not here.

``onnx2tf.convert()`` returns the Keras model, so we take that and run
``TFLiteConverter.from_keras_model`` with our own representative dataset.  Same result,
no SavedModel round-trip, and we control the quantization spec explicitly.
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
                    help="use the *_full_integer_quant.tflite convention: this produces the "
                         "same thing onnx2tf -oiqt would call by that name -- int8 weights, "
                         "int8 activations, int8 input AND output, zero float tensors")
    ap.add_argument("--per-tensor", action="store_true",
                    help="force per-tensor weight quantization (Vela fallback; per-channel "
                         "is allowed for CONV_2D/DEPTHWISE_CONV_2D/FULLY_CONNECTED/TRANSPOSE_CONV)")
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
        output_integer_quantized_tflite=False,   # we quantize ourselves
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

    # ---- report what actually landed in the graph -------------------------------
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

    # Prove it really is FULL integer quantization, not merely int8 I/O around a float core.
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
