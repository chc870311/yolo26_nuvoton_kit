#!/bin/bash
# ONNX -> full-INT8 TFLite -> Vela .tflite for Ethos-U55-256 on Nuvoton M55M1.
#
# Three envs are involved and they cannot be merged:
#   yolo26_prune  torch / ultralytics / torch-pruning        numpy 2.x
#   yolo26_export tensorflow 2.17 + tf_keras + onnx2tf       numpy <2, flatbuffers >=24
#   yolo26_vela   ethos-u-vela 3.10.0                        pins flatbuffers ==23.5.26
#
# usage: export_tflite.sh <model.onnx> <calib.npy> [outdir] [--per-tensor]
set -euo pipefail

ONNX="${1:?usage: export_tflite.sh <model.onnx> <calib.npy> [outdir] [--per-tensor]}"
CALIB="${2:?missing calibration .npy}"
OUT="${3:-runs/export/$(basename "${ONNX%.onnx}")}"
EXTRA="${4:-}"

E="${YOLO26_EXPORT_BIN:?請設 YOLO26_EXPORT_BIN,指到 yolo26_export 環境的 bin 目錄 —— 它需要 TF 2.17 + numpy<2,跟訓練環境的 numpy 2.x 互斥,所以不能合併}"
V="${YOLO26_VELA_BIN:?請設 YOLO26_VELA_BIN,指到 yolo26_vela 環境的 bin 目錄 —— vela 3.10 鎖 flatbuffers 23.5.26 而 TF 2.17 要 >=24.3.25,所以也不能跟上面合併}"
HERE="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT"
TFL="$OUT/$(basename "${ONNX%.onnx}")_full_integer_quant.tflite"

echo "== onnx -> int8 tflite =="
# NOT `onnx2tf -oiqt`: its INT8 path reloads a SavedModel it refuses to write for graphs
# containing GroupConvolution, and YOLO26 has depthwise convs in Detect.cv3 and
# Attention.pe.  We take the Keras model onnx2tf returns and quantize it ourselves.
"$E/python" "$HERE/onnx_to_int8_tflite.py" \
  --onnx "$ONNX" --calib "$CALIB" --out "$TFL" $EXTRA

echo
echo "== vela =="
# Vela resolves a RELATIVE --config under its own config_files/ tree (a ./ prefix does not
# escape it); only an absolute path is read as a plain file.  So pass ours by absolute path
# and copy nothing into the vela env.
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
grep -iE "Total SRAM used|Total Off-chip Flash|NPU cycles|Total cycles|Batch Inference|placed on|fallback|CPU" \
     "$OUT/vela.log" 2>/dev/null | head -20 || true
