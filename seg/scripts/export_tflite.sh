#!/bin/bash
# ONNX -> full-INT8 TFLite -> Vela .tflite for Ethos-U55-256 on Nuvoton M55M1.
#
# Three envs, cannot be merged:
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

E="${YOLO26_EXPORT_BIN:?set YOLO26_EXPORT_BIN to the bin/ of the yolo26_export env}"
V="${YOLO26_VELA_BIN:?set YOLO26_VELA_BIN to the bin/ of the yolo26_vela env}"
HERE="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT"
TFL="$OUT/$(basename "${ONNX%.onnx}")_full_integer_quant.tflite"

echo "== onnx -> int8 tflite =="
"$E/python" "$HERE/onnx_to_int8_tflite.py" \
  --onnx "$ONNX" --calib "$CALIB" --out "$TFL" $EXTRA

echo
echo "== vela =="
# Vela reads --config as a plain file only when the path is absolute.
CFG="$(cd "$HERE/../configs" && pwd)/vela_m55m1.ini"
[ -f "$CFG" ] || { echo "missing vela config: $CFG" >&2; exit 1; }

"$V/vela" "$TFL" \
  --accelerator-config=ethos-u55-256 \
  --optimise Size \
  --config "$CFG" \
  --memory-mode=Shared_Sram \
  --system-config=Ethos_U55_High_End_Embedded \
  --output-dir="$OUT/vela" 2>&1 | tee "$OUT/vela.log"

echo
echo "== summary =="
ls -la "$OUT/vela"/*.tflite 2>/dev/null || true
grep -iE "Total SRAM|Total Off-chip Flash|NPU cycles|Total cycles|Batch Inference|placed on|fallback|CPU" \
     "$OUT/vela.log" 2>/dev/null | head -20 || true
