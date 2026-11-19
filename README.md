# YOLO26 剪枝 → INT8 → Ethos-U55 → NuMaker-M55M1

一整條可以跑的流程:在你自己的資料上剪枝 YOLO26、轉成 full-integer INT8 TFLite、
用 Vela 編譯、產生 Keil 專案、燒進 NuMaker-M55M1,然後從 UART 看結果。
支援**偵測**和**實例分割**。

⚠️ **這個工具包綁定特定硬體,不是通用的 MCU 方案。** 它需要
NuMaker-M55M1(Cortex-M55 + Ethos-U55-256)、Keil MDK 5 + AC6、Nuvoton 的 BSP 和
Nu-Link 燒錄器、以及 HM1055 攝影機模組。板端那一段沒有任何部分可以轉移到別的 MCU。

## 這次交付的三個模型

| 任務 | 模型資料夾 |
|---|---|
| 物件偵測(COCO 80 類) | `models/detect_320` |
| 實例分割(COCO 80 類) | `models/seg_coco_320` |
| 頭髮分割 | `models/seg_hair_320` |

三個都已經用 Vela 編好、上板驗過,可以直接燒。
**準度、板上端到端時間、Flash 和 SRAM 的總表在 `board/HANDOFF_BOARD.md` 第 7 節。**

## 兩條路線

| | 什麼時候用 | 從哪開始 |
|---|---|---|
| **路線 A:COCO,直接剪** | 你要的就是 COCO 的 80 類 | 官方 `yolo26n.pt` → 剪 → 微調 → 見 `detect/HANDOVER_ROUTE_A.md` |
| **路線 B:自訂資料集** | 你有自己的資料 | 🔴 **要先在原尺寸訓練完一個 root,才能開始剪** → 見 `seg/HANDOVER_ROUTE_B.md` |

**路線 B 不是路線 A 加一步。** 剪枝是對你的 root 做減法,所以 root 換了,
剪出來的架構就不一樣。那不是 bug,細節寫在路線 B 的文件裡。

## 目錄

| | |
|---|---|
| `models/` | 三個已經編好、上板驗過的模型 |
| `board/` | 模型資料夾 → Keil 專案 → 燒錄 → 從 UART 看結果。入口是 `board/HANDOFF_BOARD.md` |
| `detect/` | 偵測的剪枝與匯出(路線 A) |
| `seg/` | 分割的訓練、剪枝與匯出(路線 B) |

## 搬動或重組檔案之前

有兩件事一旦弄壞**不會報錯**,要等到用的時候才發現:

1. **`models/`、`seg/scripts/eval_seg_int8.py`、`detect/scripts/eval_tflite.py` 的相對位置要維持。**
   `board/tools/parity_check.py` 會從模型資料夾往上兩層,自動找這兩支腳本當作 PC 端的參考實作。
   搬動之後要用 `--reference <檔案>` 自己指定。
   同理,`board/tests/host/compare_reference.py` 是 `parity_check.py` 會載入的,不要刪。
2. **`models/` 底下的檔案要逐位元組保持原樣。** `gen_project.py` 會逐檔比對 `manifest.json` 裡的 md5,
   所以根目錄的 `.gitattributes`(`models/** -text`、`*.tflite binary`)不要刪,
   也不要對 `models/` 做換行轉換。細節見 `board/HANDOFF_BOARD.md` 第 9 節第 2 條。
