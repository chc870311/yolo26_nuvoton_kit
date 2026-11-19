# 路線 A：用 COCO，直接開始剪（偵測）

你要的就是 COCO 的 80 類時走這條。**不需要先訓練任何東西** —— 官方的 `yolo26n.pt`
就是起點，剪完微調就好。

（如果你有自己的資料集，走 `../seg/HANDOVER_ROUTE_B.md`。那條路線**必須先在原尺寸訓練完一個
root**，而且它不是這條路線加一步 —— 剪出來的架構會不一樣。）

---

## 0. 三個 conda 環境，不能合併

這不是潔癖，是版本互斥，而且每一條都踩過：

| 環境 | 用途 | 為什麼不能併 |
|---|---|---|
| 訓練 / 剪枝 | `prune.py`、`finetune.py`、`evaluate.py` | numpy 2.x |
| 匯出 | `onnx_to_int8_tflite.py` | TF 2.17 + `tf_keras==2.17.0` + **numpy < 2** |
| Vela | `export_tflite.sh` 的編譯那一步 | vela 3.10 鎖 `flatbuffers==23.5.26`，而 TF 2.17 要 `>= 24.3.25` |

⚠️ **`pip install tf_keras` 不加版本，會把 TF 拉到 2.21、numpy 拉到 2.2，前面所有 pin 靜默失效。**
必須寫 `tf_keras==2.17.0`。
⚠️ **vela 3.10 在 numpy 2 下會丟 `OverflowError: Python integer 4294967296 out of bounds for
int32`**（`scheduler.py` 的 `1 << 32`），pip 不會擋。

`export_tflite.sh` 用兩個環境變數找後兩個環境，**沒設會直接報錯並說要設哪個**：

```bash
export YOLO26_EXPORT_BIN=/path/to/envs/yolo26_export/bin
export YOLO26_VELA_BIN=/path/to/envs/yolo26_vela/bin
```

## 1. 指到你的 COCO

編 `configs/coco.yaml` 的 `path:`（現在是 `/CHANGE/ME/coco`）。

## 2. 剪

```bash
python scripts/prune.py \
    --weights yolo26n.pt --out pruned_r30.pt \
    --ratio 0.30 --imgsz 320
```

**預設值就是交付的 `detect_320` 用的設定**：`--importance lamp`、`--round-to 1`、`--head-mode frozen`、
`--act hardswish`（見 `models/detect_320/manifest.json` 的 `pruning`）。

⚠️ **「剪 30%」指的是通道數，不是參數量。** 進出維度都會剪，所以實際參數削減接近
`1 - (1-p)²`——剪 30% 的通道大約是剪掉 51% 的參數。

🔴 **剪完一定要看逐層寬度，不要只看總參數量。** `prune.py` 會印出來。要找的是
「某一層完全沒被剪」：

> 某個群組如果算出來想保留的通道數**少於 `--round-to`**，Torch-Pruning 會要求把它剪光，
> 然後被過度剪枝檢查擋下，**整個群組被靜默丟棄 → 那一層退回原始寬度**。
> **它不留任何 log**，而且**總參數量還是會單調下降**（缺口被補到別的層），所以總量看不出來。

用 `--round-to 1` 時這件事結構上不會發生（沒有量子可以掉下去）。改成 8 或 16 就要查。

## 3. 微調

```bash
python scripts/finetune.py \
    --ckpt pruned_r30.pt --name r30 --project runs/ft \
    --imgsz 320 --epochs 100 --batch 64
```

⚠️ **checkpoint 必須存 FP32。** 這支腳本已經處理好了（它把 `.half()` 暫時變成 no-op）。
原因：剪枝後存活的 BatchNorm `running_var` 有些非常小，fp16 可能把它捨進成 **0**，
推論時 `1/sqrt(0)` 就是 NaN。**第一個 epoch 的 loss 是 NaN 的話，先回來查這件事。**

⚠️ **要換資料順序重跑，用 `--set seed=1`（或 2、3……）。** 微調是從權重開始而不是重新初始化，
所以 ultralytics 自己的 `seed` 改不到資料順序，同設定重跑會得到**逐位元相同**的結果；
`finetune.py` 已經把 `seed` 接到資料順序上。`seed=0` 跟沒設一樣。

## 4. 匯出 → INT8 → Vela

```bash
mkdir -p runs/onnx
python scripts/export_onnx.py --weights runs/ft/r30/weights/best.pt --imgsz 320 --out runs/onnx/r30.onnx
python scripts/generate_calib_data.py --img-dir <你的訓練影像目錄> --imgsz 320 --n-img 300 -o calib_320.npy
bash scripts/export_tflite.sh runs/onnx/r30.onnx calib_320.npy runs/export/r30
```

產出在 `runs/export/r30/`：INT8 模型 `r30_full_integer_quant.tflite`、Vela 編好的
`vela/r30_full_integer_quant_vela.tflite`、以及 `vela.log`。

**接到板子上：** 匯出**不會產生 `manifest.json`**。`board/` 吃的是 `models/<名>/` 資料夾
（`manifest.json` + `*_vela.tflite`），`manifest.json` 的欄位和寫法見 `../board/HANDOFF_BOARD.md` 第 2 節，
範例是 `../models/detect_320/manifest.json`。
⚠️ **輸出表（順序、scale、zero_point）要從你自己的 tflite 讀，不能抄別的模型的**，
而且要照模型輸出的簽章順序排，**不要依 `index` 排序**（`index` 是圖裡的張量編號，不是輸出順序）。

🔴 **匯出會切成 6 個獨立輸出（3 個 box + 3 個 cls），不要改成單一輸出。**
per-tensor INT8 下一個張量只有一組 scale，而框的座標是 0~320、類別分數是 0~1。
綁在一起 `scale ≈ 320/255`，**所有類別機率會被量化成 0**。

⚠️ **HardSwish 的 ONNX 匯出必須 `opset 14`**（腳本已經設了）。opset 13 下 torch 會**靜默地**
把它拆成 Add/Clip/Mul/Div —— 照樣匯出、照樣能跑，但一個 NPU 算子變成四個節點。

## 5. 量 INT8 的分數

```bash
python scripts/eval_tflite.py --tflite runs/export/r30/r30_full_integer_quant.tflite \
    --img-dir <驗證影像> --val-list <清單> --anno <instances_val2017.json>
```

🔴 **一定要量 INT8，不要只看 FP32。** 燒進板子的是 INT8 模型，而 FP32 分數好不代表 INT8 也好 ——
兩個模型的 FP32 排名和 INT8 排名可能相反。

⚠️ `evaluate.py` 需要 `--anno` 或環境變數 `COCO_ANNO`。**指錯檔案會得到一個看起來合理的
錯分數** —— 評估只對「有預測的影像」計分，所以標註檔不對就是在對一個子集算 AP。
腳本有一道覆蓋率斷言（低於 99% 就中止）。

## 6. 最容易踩、而且不會報錯的三件

| | |
|---|---|
| **不要對「等一下還要用的模型」呼叫 `.val()`** | 非訓練模式的驗證會建 `AutoBackend(fuse=True)`，而那條路會**原地**把 `Detect.cv2 = cv3 = None`。之後它回傳空字典、不丟例外。要驗證就驗存檔的 `.pt` |
| **`_v2` 轉換是剪枝的前提** | `C3k2`/`C2PSA` 用一個 conv 的輸出切兩半，DepGraph 只能強迫兩半剪一樣的通道。`prune.py` 自動轉換，已驗證位元級等價 |
| **`Attention` 不轉換就上不了板** | 原版的 qkv split 會變成 `FlexSplitV`（size_splits 是 int64），而 **TFLite-Micro 完全不能跑 Flex op**。`export_onnx.py` 自動改寫成 `Attention_v2` |
