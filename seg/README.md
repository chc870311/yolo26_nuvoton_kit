# 實例分割

在 `seg/` 底下執行，環境 `yolo26_prune`（安裝見根目錄 README）。

官方權重 `yolo26n-seg.pt` 不存在時會自動下載。訓練與微調預設用第 0 張 GPU（`--device` 可改）。

## 路線 A：COCO，從官方權重開始

先把 `configs/coco.yaml` 的 `path:` 改成你的 COCO 目錄（labels 要是多邊形格式）。

```bash
# 2. 找放得進板子的最小剪枝比例（印出要微調的 checkpoint，例如 runs/find_ratio/r25/pruned.pt）
python ../tools/find_ratio.py --task seg --weights yolo26n-seg.pt --data configs/coco.yaml

# 3. 微調
python scripts/finetune.py --ckpt runs/find_ratio/r25/pruned.pt --data configs/coco.yaml \
    --name r25 --project runs/ft --epochs 100 --batch 64

# 4. 匯出 ONNX → INT8 → Vela
python scripts/export_seg_onnx.py --weights runs/ft/r25/weights/best.pt --imgsz 320 --out runs/onnx/r25.onnx
python scripts/generate_calib_data.py --img-dir <coco>/images/train2017 --imgsz 320 -o calib_320.npy
bash scripts/export_tflite.sh runs/onnx/r25.onnx calib_320.npy runs/export/r25

# 5. INT8 準度（每類遮罩 IoU 的平均）
python scripts/eval_seg_int8.py --model runs/export/r25/r25_full_integer_quant.tflite \
    --img-dir <coco>/images/val2017 --label-dir <coco>/labels/val2017 --nc 80

# 6. 模型資料夾（寫到 ../models/my_seg）
python ../tools/make_manifest.py --export-dir runs/export/r25 --name my_seg --dataset coco
```

7. 產生 Keil 專案、燒錄：見 [`../board/README.md`](../board/README.md)。

## 路線 B：自己的資料集

資料集用 YOLO-seg 格式（多邊形 labels），yaml 裡的路徑寫絕對路徑。

```bash
# 1. 從官方權重開始，在你的資料上訓練
python scripts/train.py --data /path/to/my.yaml --name myroot --epochs 100

# 2. 找剪枝比例
python ../tools/find_ratio.py --task seg --weights runs/train/myroot/weights/best.pt --data /path/to/my.yaml

# 3. 微調
python scripts/finetune.py --ckpt runs/find_ratio/r25/pruned.pt --data /path/to/my.yaml \
    --name my_r25 --project runs/ft --epochs 100 --batch 64

# 4. 匯出
python scripts/export_seg_onnx.py --weights runs/ft/my_r25/weights/best.pt --imgsz 320 --out runs/onnx/my_r25.onnx
python scripts/generate_calib_data.py --img-dir /path/to/my/images/train --imgsz 320 -o calib_my.npy
bash scripts/export_tflite.sh runs/onnx/my_r25.onnx calib_my.npy runs/export/my_r25

# 5. INT8 準度
python scripts/eval_seg_int8.py --model runs/export/my_r25/my_r25_full_integer_quant.tflite \
    --img-dir /path/to/my/images/val --label-dir /path/to/my/labels/val --nc <類別數>

# 6. 模型資料夾（類別名稱取自 yaml）
python ../tools/make_manifest.py --export-dir runs/export/my_r25 --name my_seg --data /path/to/my.yaml
```

## 參數

| 指令 | 參數 | 說明 |
|---|---|---|
| `find_ratio.py` | `--ratios 0.0:0.7:0.05` | 要試的比例，由小到大，遇到第一個放得進的就停（`--all` 全部試完） |
| | `--prune-args "..."` | 傳給 `prune.py` 的剪枝設定。預設 `--importance magnitude --round-to 8 --head-mode dw_free_proto --act hardswish`（與交付的分割模型相同） |
| `train.py` / `finetune.py` | `--device` | GPU 編號，或 `cpu` |
| | `--imgsz` | 預設 320。各步驟要一致；`generate_calib_data.py` 一定要寫 `--imgsz 320` |
| `export_seg_onnx.py` | `--v2` | 匯出沒剪過的模型時要加 |
| `eval_seg_int8.py` | `--model` | 也可以給 `.onnx`，量 FP32 做對照 |

`find_ratio.py` 用的上限與 `board/gen_project.py` 相同：模型檔 ≤ 1920 KiB，Vela SRAM ≤ 946 KiB。
