# 偵測

在 `detect/` 底下執行，環境 `yolo26_prune`（安裝見根目錄 README）。

官方權重 `yolo26n.pt` 不存在時會自動下載。訓練與微調預設用第 0 張 GPU（`--device` 可改）。

## 路線 A：COCO，從官方權重開始

先把 `configs/coco.yaml` 的 `path:` 改成你的 COCO 目錄。

```bash
# 2. 找放得進板子的最小剪枝比例（印出要微調的 checkpoint，例如 runs/find_ratio/r25/pruned.pt）
python ../tools/find_ratio.py --task detect --weights yolo26n.pt

# 3. 微調
python scripts/finetune.py --ckpt runs/find_ratio/r25/pruned.pt --data configs/coco.yaml \
    --name r25 --project runs/ft --epochs 100 --batch 64

# 4. 匯出 ONNX → INT8 → Vela
python scripts/export_onnx.py --weights runs/ft/r25/weights/best.pt --imgsz 320 --out runs/onnx/r25.onnx
python scripts/generate_calib_data.py --img-dir <coco>/images/train2017 --imgsz 320 -o calib_320.npy
bash scripts/export_tflite.sh runs/onnx/r25.onnx calib_320.npy runs/export/r25

# 5. INT8 準度
$YOLO26_EXPORT_BIN/python scripts/eval_tflite.py --tflite runs/export/r25/r25_full_integer_quant.tflite \
    --img-dir <coco>/images/val2017 --out runs/eval/r25.json
python scripts/evaluate.py --score-only runs/eval/r25.json --anno <coco>/annotations/instances_val2017.json

# 6. 模型資料夾（寫到 ../models/my_detect）
python ../tools/make_manifest.py --export-dir runs/export/r25 --name my_detect
```

7. 產生 Keil 專案、燒錄：見 [`../board/README.md`](../board/README.md)。

## 路線 B：自己的資料集

資料集用 YOLO 格式（`images/`、`labels/`），yaml 裡的路徑寫絕對路徑。

```bash
# 1. 從官方權重開始，在你的資料上訓練
python scripts/train.py --data /path/to/my.yaml --name myroot --epochs 100

# 2. 找剪枝比例
python ../tools/find_ratio.py --task detect --weights runs/train/myroot/weights/best.pt

# 3. 微調
python scripts/finetune.py --ckpt runs/find_ratio/r25/pruned.pt --data /path/to/my.yaml \
    --name my_r25 --project runs/ft --epochs 100 --batch 64

# 4. 匯出
python scripts/export_onnx.py --weights runs/ft/my_r25/weights/best.pt --imgsz 320 --out runs/onnx/my_r25.onnx
python scripts/generate_calib_data.py --img-dir /path/to/my/images/train --imgsz 320 -o calib_my.npy
bash scripts/export_tflite.sh runs/onnx/my_r25.onnx calib_my.npy runs/export/my_r25

# 5. INT8 準度（--label-dir 會另外寫出 runs/eval/my_r25_gt.json）
$YOLO26_EXPORT_BIN/python scripts/eval_tflite.py --tflite runs/export/my_r25/my_r25_full_integer_quant.tflite \
    --img-dir /path/to/my/images/val --label-dir /path/to/my/labels/val --nc <類別數> --out runs/eval/my_r25.json
python scripts/evaluate.py --score-only runs/eval/my_r25.json --anno runs/eval/my_r25_gt.json

# 6. 模型資料夾（類別名稱取自 yaml）
python ../tools/make_manifest.py --export-dir runs/export/my_r25 --name my_detect --data /path/to/my.yaml
```

## 參數

| 指令 | 參數 | 說明 |
|---|---|---|
| `find_ratio.py` | `--ratios 0.0:0.7:0.05` | 要試的比例，由小到大，遇到第一個放得進的就停（`--all` 全部試完） |
| | `--prune-args "..."` | 傳給 `prune.py` 的剪枝設定。預設 `--importance lamp --round-to 1 --head-mode frozen --act hardswish`（與 `models/detect_320` 相同） |
| `train.py` / `finetune.py` | `--device` | GPU 編號，或 `cpu` |
| | `--imgsz` | 預設 320。各步驟要一致 |
| `eval_tflite.py` | `--nc` | 類別數，預設 80 |

`find_ratio.py` 用的上限與 `board/gen_project.py` 相同：模型檔 ≤ 1920 KiB，Vela SRAM ≤ 946 KiB。
