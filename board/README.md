# 板端：模型資料夾 → NuMaker-M55M1

從模型資料夾（`models/<名>/`）產生 Keil 專案、編譯、燒錄，板上執行「攝影機 → 前處理 → Ethos-U55 推論 → 後處理」，結果從 UART 傳回 PC。偵測和分割用同一套工具，任務由模型自動判斷。

在 Windows 上、`board\` 資料夾裡執行。產生的專案放在 `board\builds\`。

## 需求

| 項目 | 版本 |
|---|---|
| Keil MDK 5 + Arm Compiler 6 | MDK 5.43a + AC6 6.24 |
| Device pack | `Nuvoton.NuMicroM55_DFP` 1.0.1（`Keil_v5\ARM\cmsis-toolbox\bin\cpackget add Nuvoton::NuMicroM55_DFP@1.0.1`） |
| BSP | [M55M1BSP](https://github.com/OpenNuvoton/M55M1BSP) V3.01.004，放在路徑短、且跟 `board\` 同一顆磁碟的位置 |
| Nu-Link Keil Driver | 3.22 |
| Python | 3.8 以上（python.org 版或 conda） |
| 板子 | NuMaker-M55M1 + HM1055 攝影機模組 |

```bat
python -m pip install pyserial numpy opencv-python ai-edge-litert
```

## 1. 模型資料夾

`models\` 裡的三個模型可直接使用。自己的模型用 `tools/make_manifest.py` 產生（見 `detect/README.md`、`seg/README.md`），再把整個 `models\<名>\` 資料夾複製到 Windows 上這個 repo 的 `models\` 底下。內容：

```
models\<名>\
├── manifest.json
├── model_int8.tflite
├── model_int8_vela.tflite
└── vela_summary.csv
```

## 2. 產生 Keil 專案

```bat
python gen_project.py --model-dir ..\models\detect_320 --bsp C:\Nuvoton\M55M1BSP-3.01.004 --out builds\detect_320
```

其他模型把 `detect_320` 換成資料夾名稱（`seg_coco_320`、`seg_hair_320` 或你自己的）。

會檢查 md5、輸出表、Flash 與 SRAM 預算，任何一項不符就停止。專案綁定產生它的電腦（BSP 相對路徑、Nu-Link 編號），換電腦請重新產生。

| 參數 | 預設 | 說明 |
|---|---|---|
| `--conf` / `--iou` | 0.25 / 0.7 | 分數門檻、NMS 門檻 |
| `--max-det` | 偵測 100、分割 32 | 最多保留幾個框 |
| `--labels` | | 類別名稱檔，一行一個 |
| `--arena-kib` | Vela SRAM × 1.25 | tensor arena 大小 |
| `--stream` / `--uart-baud` | 關 / 115200 | 把畫面和結果串流到 PC（第 5 節） |
| `--display` | 關 | 驅動 LT7381 LCD 面板，沒接面板不要開 |
| `--no-camera` | | 不用攝影機，只量時間 |
| `--force` | | 覆蓋已存在的專案 |

## 3. 編譯、燒錄、確認

```bat
python tools\board_run.py --project builds\detect_320 --build
```

編譯 → 找 Nu-Link COM port → 開 UART → 燒錄 → 收 3 行 `[perf]` 後回報 PASS / FAIL（exit code 0 / 1）。結果在 `builds\<名>\board_runs\<時間>\`（`uart.log`、`result.json`、`snapshot.png`）。

也可以用 Keil 開 `KEIL\Y26_<名>.uvprojx`，F7 編譯、F8 燒錄，UART 115200。

UART 每 30 張輸出：

```
[perf] frames=30 end_to_end_ms=... preprocess_ms=... inference_ms=... postprocess_ms=... mask_ms=...
```

## 4. 板上與 PC 結果比對

```bat
python tools\parity_check.py --project builds\detect_320 --images <圖片資料夾> --frame 320x240
```

燒錄一個從 UART 收圖的版本（`builds\<名>_parity\`），每張圖在板上和 PC 上各跑一次，比對輸入、輸出張量、偵測框和遮罩。全部逐位元相同時 exit code 0。

## 5. 在 PC 上看畫面

```bat
python gen_project.py --model-dir ..\models\seg_hair_320 --bsp <BSP> --out builds\seg_hair_320_live --stream --uart-baud 921600
python tools\live_view.py --project builds\seg_hair_320_live --build --flash
```

約每秒 1 張（UART 頻寬限制）。量速度請用不加 `--stream` 的版本。按鍵：`s` 存圖、`g` 存視窗、`q` 離開。

## 6. 接到自己的應用

主迴圈在 `firmware/app/main.cpp`：

攝影機 → `yolo26_preprocess.cpp` → 推論 → `y26::PostProcess::Run()` → `Detection` 陣列

- `y26::ToFrame()`：模型座標 → 攝影機畫面座標
- 分割遮罩：`MaskProbabilities()`、`UpsampledAt()`、`InsideCrop()`（`firmware/app/yolo26_postprocess.hpp`）
- 串流版 UART 格式：`[sd] seq=… cls=… score=… box=x1 y1 x2 y2`、`[sm] …`（base64 遮罩）、`[se] seq=… inference_ms=… end_to_end_ms=… dets=…`

## 記憶體上限

| | 容量 | 用途 |
|---|---|---|
| Flash | 2048 KiB | 程式約 110–120 KiB + 模型檔 |
| SRAM0/1 | 1024 KiB | tensor arena（上限 960 KiB）+ NMS 與遮罩緩衝 |
| SRAM2 | 320 KiB | 兩張 320×240 畫面緩衝 |

TFLM 實際需要的 arena = Vela SRAM + 約 14 KiB。`tools/find_ratio.py` 用同一組上限。

## 疑難排解

| 狀況 | 處理 |
|---|---|
| `gen_project` 報 md5 不符 | 模型資料夾的檔案被改過或被 git 轉換換行；保留根目錄的 `.gitattributes`，重新取得檔案 |
| 燒錄停在 `Load "...axf"`，或 `UV4 -f ... did not finish` | 確認裝置管理員裡有 `Nu-Link2 Virtual Com Port` 和 `Nuvoton Nu-Link2 CMSIS-DAP`，沒有就重插 USB |
| `UV4 -f` 很久沒結束、板子仍在 | 用 Keil 開專案按一次 F8，處理跳出的對話框（通常是 ICE 韌體更新） |
| 提示 ICE 韌體版本太高 | 更新 Nu-Link Keil Driver |
| 開機停在 `display: initialising the LCD panel` | 沒接面板卻開了 `--display`，拿掉重新產生 |
| UART 亂碼 | 鮑率不要超過 921600 |
| `gen_project --force` 停止 | 先關閉 Keil |
| Windows 執行 `python` 沒反應 | 那是 Microsoft Store 捷徑，改裝 python.org 版或 conda |
| BSP 路徑錯誤 | BSP 放在短路徑（Windows 260 字元上限），且與 `board\` 同一顆磁碟 |
