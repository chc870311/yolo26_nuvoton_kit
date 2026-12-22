# YOLO26 → NuMaker-M55M1

把 YOLO26n（偵測或實例分割）剪枝、量化成 full-INT8、用 Vela 編譯給 Ethos-U55，產生 Keil 專案並燒進 NuMaker-M55M1。

## 硬體與軟體

- NuMaker-M55M1（Cortex-M55 + Ethos-U55-256）、HM1055 攝影機模組、Nu-Link
- 訓練／匯出：Linux、NVIDIA GPU、conda
- 板端：Windows、Keil MDK 5.43a + AC6 6.24、M55M1BSP V3.01.004（見 [`board/README.md`](board/README.md)）

## 目錄

| | |
|---|---|
| `models/` | 已編譯、上板驗證過的三個模型 |
| `detect/` | 偵測：訓練、剪枝、微調、匯出、評估 |
| `seg/` | 實例分割：同上 |
| `tools/` | `find_ratio.py`（找放得進板子的剪枝比例）、`make_manifest.py`（產生模型資料夾） |
| `board/` | 模型資料夾 → Keil 專案 → 燒錄 → UART 結果 |
| `envs/` | 三個 conda 環境的套件版本 |

## 安裝

需要三個環境（套件版本互斥，不能合併）：

```bash
conda create -n yolo26_prune  python=3.10 -y && conda run -n yolo26_prune  pip install -r envs/train.txt
conda create -n yolo26_export python=3.10 -y && conda run -n yolo26_export pip install -r envs/export.txt
conda create -n yolo26_vela   python=3.10 -y && conda run -n yolo26_vela   pip install -r envs/vela.txt

export YOLO26_EXPORT_BIN=$(conda info --base)/envs/yolo26_export/bin
export YOLO26_VELA_BIN=$(conda info --base)/envs/yolo26_vela/bin
conda activate yolo26_prune
```

環境不在 `$(conda info --base)/envs/` 底下時，把兩個路徑改成實際位置。以下指令都在 `yolo26_prune` 環境執行。

訓練與微調需要 NVIDIA GPU；剪枝、找剪枝比例、匯出、評估可以只用 CPU。

## 流程

| 步驟 | 路線 A：COCO，從官方權重開始 | 路線 B：自己的資料集 |
|---|---|---|
| 1 | — | 在自己的資料上訓練（`train.py`） |
| 2 | 找剪枝比例（`tools/find_ratio.py`） | 同左 |
| 3 | 微調（`finetune.py`） | 同左 |
| 4 | 匯出 INT8 + Vela（`export_tflite.sh`） | 同左 |
| 5 | 評估 INT8 準度 | 同左 |
| 6 | 產生模型資料夾（`tools/make_manifest.py`） | 同左 |
| 7 | 產生 Keil 專案、燒錄（`board/`） | 同左 |

完整指令：偵測見 [`detect/README.md`](detect/README.md)，分割見 [`seg/README.md`](seg/README.md)，板端見 [`board/README.md`](board/README.md)。

## 已交付的模型

| 任務 | 資料夾 | 準度（INT8） | 板上端到端 | 模型檔 | Vela SRAM |
|---|---|---|---|---|---|
| 物件偵測（COCO 80 類） | `models/detect_320` | 25.4 mAP50-95 | 63.4 ms | 1.67 MB | 0.75 MB |
| 實例分割（COCO 80 類） | `models/seg_coco_320` | 16.4 mask mAP | 63.9 + 9.2·N + 0.0009·A ms | 1.70 MB | 0.65 MB |
| 頭髮分割 | `models/seg_hair_320` | 87.3 mask IoU | 64.2 + 9.2·N + 0.0009·A ms | 1.50 MB | 0.62 MB |

輸入 320×320。N = 偵測到的物體數，A = 這些框在 320×240 畫面上的總面積（像素）。

## 注意

- `models/` 底下的檔案不可修改（`gen_project.py` 會比對 md5）。根目錄的 `.gitattributes` 不要刪。
- `board/tools/parity_check.py` 依相對位置找 `detect/scripts/eval_tflite.py` 和 `seg/scripts/eval_seg_int8.py`，搬動目錄後要用 `--reference` 指定。

## 授權

- 本 repo 以 [AGPL-3.0](LICENSE) 授權（與所使用的 Ultralytics 相同）。
- `board/firmware/vendor/nuvoton/` 為 Nuvoton 範例程式，依其 [Apache-2.0](board/firmware/vendor/nuvoton/LICENSE.txt) 授權。
- `models/detect_320`、`models/seg_coco_320` 以 COCO 2017 訓練；COCO 標註為 CC BY 4.0。
- `models/seg_hair_320` 以 Roboflow Universe 的 [hair](https://universe.roboflow.com/hair-model/hair-2pjwo) 資料集（v1，2023-05-06，Roboflow 使用者提供）訓練，資料集授權為 CC BY 4.0。
