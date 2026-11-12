#!/bin/bash
# ONNX -> full-INT8 TFLite -> Vela .tflite for Ethos-U55-256 on Nuvoton M55M1.
#
# Three envs, cannot be merged (see CLAUDE.md):
#   yolo26_prune  torch / ultralytics / torch-pruning     numpy 2.x
#   yolo26_export tensorflow 2.17 + tf_keras + onnx2tf    numpy <2, flatbuffers >=24
#   yolo26_vela   ethos-u-vela 3.10.0                     pins flatbuffers ==23.5.26
#
# usage: export_tflite.sh <model.onnx> <calib.npy> [outdir] [--per-tensor]
set -euo pipefail

ONNX="${1:?usage: export_tflite.sh <model.onnx> <calib.npy> [outdir] [--per-tensor]}"
CALIB="${2:?missing calibration .npy}"
OUT="${3:-runs/export/$(basename "${ONNX%.onnx}")}"
EXTRA="${4:-}"

# Two separate environments are mandatory, not a preference: vela 3.10 pins
# flatbuffers==23.5.26 while TF 2.17 needs >=24.3.25, and vela raises OverflowError under
# numpy 2.  Point these at your own envs.
: "${SEG_EXPORT_BIN:?set SEG_EXPORT_BIN to the bin/ of the onnx2tf env (TF 2.17, numpy<2)}"
: "${SEG_VELA_BIN:?set SEG_VELA_BIN to the bin/ of the vela env (vela 3.10, numpy<2)}"
E="$SEG_EXPORT_BIN"
V="$SEG_VELA_BIN"
HERE="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT"
TFL="$OUT/$(basename "${ONNX%.onnx}")_full_integer_quant.tflite"

echo "== onnx -> int8 tflite =="
"$E/python" "$HERE/onnx_to_int8_tflite.py" \
  --onnx "$ONNX" --calib "$CALIB" --out "$TFL" $EXTRA

echo
echo "== vela =="
# Vela only reads configs that live under its own config_files/ tree, so install ours.
# NOTE: this ini carries the SEGMENTATION arena budget (1.5 MiB), not detection's 1 MiB.
VCFG="$(dirname "$V")/lib/python3.10/site-packages/ethosu/config_files/NuvotonSeg"
mkdir -p "$VCFG" && cp "$HERE/../configs/vela_m55m1.ini" "$VCFG/vela.ini"

"$V/vela" "$TFL" \
  --accelerator-config=ethos-u55-256 \
  --optimise Size \
  --config NuvotonSeg/vela.ini \
  --memory-mode=Shared_Sram \
  --system-config=Ethos_U55_High_End_Embedded \
  --output-dir="$OUT/vela" 2>&1 | tee "$OUT/vela.log"

echo
echo "== summary =="
ls -la "$OUT/vela"/*.tflite 2>/dev/null || true
grep -iE "Total SRAM|Total Off-chip Flash|NPU cycles|Total cycles|Batch Inference|placed on|fallback|CPU" \
     "$OUT/vela.log" 2>/dev/null | head -20 || true
