# 板端：從模型資料夾到 NuMaker-M55M1

這一段從一個**已經用 Vela 編好的模型資料夾**開始：產生 Keil 專案、燒進 NuMaker-M55M1，
在板上跑「攝影機 → 前處理 → Ethos-U55 推論 → 後處理」，結果從 UART 傳回 PC。
偵測和分割用同一套工具，任務從模型本身判斷，不用另外指定。

> **板子沒有接 LCD。** 要看畫面，用 PC 端的 `tools/live_view.py`（透過 UART 傳，**約 1 fps，這是 UART 的上限，不是板子的速度**）。
> 板子本身的速度看 UART 印的 `[perf]`，例如偵測是 63.4 ms/張，約 16 fps。

kit 裡的位置：板端工具在 `board\`，三個模型在 kit 根目錄的 `models\`。**下面的指令都在 `board\` 資料夾裡執行**，產生的專案放在 `board\builds\`。

## 1. 需要什麼

| 項目 | 版本／說明 |
|---|---|
| Keil MDK 5 + Arm Compiler 6 | 已驗證 MDK 5.43a + AC6 6.24 |
| Device pack | `Nuvoton.NuMicroM55_DFP` 1.0.1。沒裝的話用 Keil 附的 cpackget：`Keil_v5\ARM\cmsis-toolbox\bin\cpackget add Nuvoton::NuMicroM55_DFP@1.0.1` |
| BSP | [M55M1BSP](https://github.com/OpenNuvoton/M55M1BSP) **V3.01.004**，要**放在路徑短的地方**（見第 9 節第 3 條） |
| Nu-Link Keil Driver | **3.22**（附 ICE 韌體 7946）。安裝時路徑要選 Keil 實際所在的資料夾 |
| Python | 3.8 以上。`gen_project.py` 只用標準函式庫；`board_run.py` 要 `pyserial`；`live_view.py` 要 `numpy` + `pyserial`（Tkinter 隨 Python 附）；`parity_check.py` 要 `numpy`、`opencv-python`、`ai-edge-litert`、`pyserial` |
| 板子 | NuMaker-M55M1 + HM1055 攝影機模組。不需要 SD 卡、外接 RAM 或 LCD |

## 2. 輸入：模型資料夾

```
models\detect_320\
├── manifest.json
├── model_int8_vela.tflite   ← 燒進板子的就是這個檔（資料夾裡只能有一個 *_vela.tflite）
└── 其他（model_int8.tflite、vela_report.txt……）
```

Vela 編譯時，`--config` **要寫絕對路徑**（見第 9 節第 1 條）。

`manifest.json` 需要的欄位如下。完整範例見 `models/detect_320/manifest.json`。

| 欄位 | 說明 |
|---|---|
| `md5`（或 `checksums`） | 檔名 → md5。列出的每個檔都會驗證，對不上就停 |
| `outputs` | **照模型輸出的順序**排。每項要有 `shape`、`scale`、`zero_point`、`role`。`role` 的開頭必須是 `box`、`cls`（或 `class`）、`coef`、`proto` 其中之一 |
| `task` | 分割模型要寫 `segment` |
| `vela.sram_kib`（或 `vela.sram_used_kib`） | Vela 報的 SRAM 用量，工具用它決定 arena 大小 |
| 選填 | `input`（有寫就會核對）、`names`（類別名稱；也可以改用 `--labels` 檔。80 類的 COCO 模型有預設名稱） |

支援兩種輸出頭：
- 拆開的：偵測 3 個 box + 3 個 cls；分割再加 3 個 coef + 1 個 proto。
- 單一輸出 `[1, 4+類別數, anchors]`：只支援偵測。

## 3. 產生 Keil 專案

```bat
python gen_project.py --model-dir ..\models\detect_320 --bsp C:\Nuvoton\M55M1BSP-3.01.004 --out builds\detect_320
```

其他兩個模型就把 `detect_320` 換成 `seg_coco_320` 或 `seg_hair_320`。專案名稱 `<名>` 就是模型資料夾的名字。

工具會依序做下面這些事，**任何一步不對就停下來**，不會產生「編得過、但框是錯的」專案：

1. 驗證 md5。
2. 直接讀 vela tflite，把 manifest 的輸入／輸出表逐項核對：順序、形狀、scale、zero_point。
3. 找出模型裡跑在 CPU 上的算子，**自動產生 TFLM op resolver**。YOLO26 需要的 `BATCH_MATMUL` 也會自動加，不用手改。
4. 檢查 Flash 和 SRAM 預算（見第 8 節）。
5. 寫出專案：`KEIL\Y26_<名>.uvprojx`、`app\`、`vendor\`、`generated\`（模型陣列、輸出表、類別名稱、op resolver）、`BUILD_INFO.json`。

韌體開機時**還會再核對一次**：輸出表跟 TFLM 實際建出來的張量不符，就停在那裡。

⚠️ **產生好的專案只能在產生它的那台電腦用。** 專案用相對路徑指到 BSP，燒錄器的 Nu-Link 編號也是從那台電腦的 Keil `TOOLS.INI` 讀來的。換電腦請重新產生，不要複製 `builds\`。

常用參數：

| 參數 | 預設 | 說明 |
|---|---|---|
| `--conf` / `--iou` | 0.25 / 0.7 | 分數門檻和 NMS 門檻 |
| `--max-det` | 偵測 100、分割 32 | 最多保留幾個框 |
| `--nms` | `auto` | 依類別做 NMS；只有單一類別的模型則不分類別 |
| `--labels` | | 類別名稱檔，一行一個 |
| `--arena-kib` | Vela SRAM × 1.25 | 見第 8 節 |
| `--stream` / `--uart-baud` | 關 / 115200 | 給 PC 看畫面用，見第 5 節 |
| `--display` | 關 | 驅動 LT7381 LCD 面板。**沒接面板不要開**（見第 9 節第 5 條） |
| `--no-camera` | | 沒有攝影機時用灰畫面跑，只能量時間 |
| `--force` | | 覆蓋已經產生過的專案（會保留裡面的 `board_runs\`） |

## 4. 編譯、燒錄、檢查

```bat
python -m pip install pyserial
python tools\board_run.py --project builds\detect_320 --build
```

這個指令依序：
1. 編譯（`UV4 -b`）。
2. 自動找 Nu-Link 的虛擬 COM port。
3. **先打開 UART 再燒錄**（`UV4 -f`），這樣開機訊息不會漏掉。
4. 收到 3 行 `[perf]` 就判定 PASS 或 FAIL（exit code 0 / 1），並印出平均時間。

結果放在 `builds\<名>\board_runs\<時間>\`，裡面有 `uart.log`、`result.json` 和 `snapshot.png`。`snapshot.png` 是開機後傳回來的一張攝影機畫面，可以用來確認方向和顏色。

也可以用 Keil 操作：開 `KEIL\Y26_<名>.uvprojx` → Build（F7）→ Download（F8），再用終端機看 UART（115200）。

UART 每 30 張印一次：

```
[perf] frames=30 end_to_end_ms=... preprocess_ms=... inference_ms=... postprocess_ms=... mask_ms=...
[cam]  timeouts=0 luma_mean=... luma_std=... changed_pct=...
```

開機時還會印 TFLM 實際用掉的 `arena_used_bytes`。

### 確認板子跟 PC 的結果逐位元相同

```bat
python -m pip install numpy opencv-python ai-edge-litert pyserial
python tools\parity_check.py --project builds\seg_hair_320 --images <一個放圖片的資料夾> --frame 320x240
```

- 會另外產生並燒錄一個「parity server」版本（`builds\<名>_parity\`）。它不用攝影機，改從 UART 收 PC 送來的畫面。
- 每張圖會先轉成 RGB565，再送給板子。同一張圖也會在 PC 上用 int8 `.tflite` 跑一次，然後比對三樣東西：
  - 輸入張量和每個輸出的 CRC-32；
  - 偵測結果；
  - 分割的 mask。
- PC 端跑兩次：
  - 用 TFLite 參考 kernel 跑：板子必須跟它**逐位元相同**，exit code 0 表示全部相同。
  - 用預設的 XNNPACK 跑：準度是用它量的，這次只列出差多少。
- PC 端的後處理參考實作會自動從模型資料夾旁邊找：
  - 分割：`..\seg\scripts\eval_seg_int8.py`
  - 偵測：`..\detect\scripts\eval_tflite.py`
  - 放在別的地方就用 `--reference <檔案>` 指定。
- 結果放在 `builds\<名>_parity\board_runs\<時間>\`，裡面有每張圖的 `parity.json`、`parity.png`，以及 `summary.json`。
- 改了前處理、後處理或 op resolver 之後，請用這個工具確認。

## 5. 看畫面（PC 端）

```bat
python gen_project.py --model-dir ..\models\seg_hair_320 --bsp <BSP> --out builds\seg_hair_320_live --stream --uart-baud 921600
python tools\live_view.py --project builds\seg_hair_320_live --build --flash
```

- 板子每 N 張送一張 **160×120 的原始畫面**，加上**板子自己算出來的**框和 mask。PC 只負責畫，不會重算。
- 畫面約每秒 1 張（受 UART 限制）。視窗裡會顯示板子每張的推論時間和總時間。
- 串流期間板子的迴圈也會變慢，所以**量速度請用一般版**（不加 `--stream`）。
- 按鍵：`s` 存圖、`g` 存整個視窗、`q` 離開。

## 6. 接到自己的應用

主迴圈在 `firmware/app/main.cpp`，流程是：

攝影機 → `yolo26_preprocess.cpp`（RGB565 → letterbox → int8）→ 推論 → `y26::PostProcess::Run()` → `Detection` 陣列

- `Detection` 是模型輸入的座標，用 `y26::ToFrame()` 轉成攝影機畫面的像素座標。
- 分割的 mask 用 `MaskProbabilities()`、`UpsampledAt()`、`InsideCrop()` 算，API 在 `firmware/app/yolo26_postprocess.hpp`。
- 串流版的 UART 結果格式：
  - `[sd] seq=… cls=… score=… box=x1 y1 x2 y2`：攝影機 320×240 的像素座標
  - `[sm] …`：base64 的 mask
  - `[se] seq=… inference_ms=… end_to_end_ms=… dets=…`

YOLO26 跟 Nuvoton 的 YOLOv8 範例有幾個差異，**都已經處理好了**。自己改後處理時要注意：
- box 是 4 個 ltrb 距離（以 stride 為單位），沒有 DFL。
- anchor 是格子中心（加 0.5）。
- 類別分數是原始 logits，沒有經過 sigmoid。
- **一定要做 NMS**。
- 每個輸出各有自己的 scale 和 zero_point。

板上的後處理已經跟 PC 端的參考實作逐位元比對過，結果完全一致。

## 7. 這次交付的三個模型（板上實測）

| 任務 | 模型資料夾 | 準度（INT8，PC 上評估） | 端到端時間（板上） | Flash（模型檔） | SRAM（arena） |
|---|---|---|---|---|---|
| 物件偵測（COCO 80 類） | `detect_320` | 25.4 mAP50-95 | 63.4 ms（15.8 fps） | 1.67 MB | 0.75 MB |
| 實例分割（COCO 80 類） | `seg_coco_320` | 16.4 mask mAP | 63.9 + 9.2·N + 0.0009·A ms | 1.70 MB | 0.65 MB |
| 頭髮分割 | `seg_hair_320` | 87.3 mask IoU | 64.2 + 9.2·N + 0.0009·A ms | 1.50 MB | 0.62 MB |

- 分割的時間跟畫面內容有關：N 是偵測到的物體數；A 是這些框在 320×240 畫面上的總面積（像素），整個畫面是 76,800。
- **分割模型對著沒有特徵的平面（素色的牆面、桌面）時，可能輸出一個涵蓋整個畫面的框，畫面會卡一下。**
  - 卡頓是因為後處理要算一個整幅的遮罩（套上面的公式，一個整幅框約多 77 ms），不是板子故障。
  - 這個框是模型本身的誤報：同一個畫面在板子和 PC 上的結果逐位元相同，所以不是部署造成的。
  - 實測過兩個例子：`seg_hair_320` 在暗面上出現（信心約 0.7–0.8）；`seg_coco_320` 在中灰面上出現（被判成 tie，信心 0.27）。
  - 偵測模型沒有遮罩，不會因為這樣變慢；在同樣兩個畫面上，偵測模型也沒有輸出任何框。
- 1 MB = 1024 KiB。
- **參數量有兩種算法，引用時要寫清楚是哪一種。** 偵測模型融合 Conv+BN 之後（也就是匯出、上板的那份）是 1.46 M，沒融合的 `.pt` 是 1.62 M。

## 8. 記憶體上限（現行韌體）

**Flash 2 MiB = 程式 + 模型。** 模型檔的上限就是 2048 KiB 減掉「其他程式」（2026-11-13 用這份韌體和第 7 節三個模型量的，Keil 5.43a / AC6 6.24、BSP 3.01.004）：

| 建置 | 其他程式 | 模型檔上限 |
|---|---|---|
| 偵測 | 107.88 KiB | 1940.12 KiB |
| 偵測 + LCD | 118.76 KiB | 1929.24 KiB |
| COCO 分割 | 109.71 KiB | 1938.29 KiB |
| 頭髮分割 | 108.80 KiB | 1939.20 KiB |

模型名稱和類別名稱會一起編進韌體，所以換模型時「其他程式」會差幾十個 byte。

- 建議模型檔控制在 **約 1930 KiB 以內**，留一點餘量。
- 放不下時 armlink 會直接報錯，不會產生被截斷的 image。

**SRAM0/1 共 1 MiB**，要放三樣東西：tensor arena、NMS 候選（16 KiB）、分割的 mask buffer（25 KiB）。

- TFLM 實際需要的 arena = **Vela 報的 SRAM + 13.2 KiB（偵測）／+ 13.5 KiB（分割）**。
- `gen_project` 會逐模型自動預留 `ceil16(Vela SRAM × 1.25)`，上限 960 KiB，寫進專案的 `ACTIVATION_BUF_SZ`。**不用手算，也不要照抄 Nuvoton 範例那個固定 1 MiB**，因為 SRAM0/1 總共就只有 1 MiB。
- 要收緊或放寬，用 `--arena-kib`，參考開機時印的 `arena_used_bytes`。

**SRAM2**（320 KiB）放兩張 320×240 的畫面 buffer，共 300 KiB。

## 9. 常見陷阱（很多會卡住，但不一定報錯）

1. **Vela `--config` 一定要寫絕對路徑。**
   - 相對路徑一律被當成 Vela 安裝目錄底下 `ethosu/config_files/` 的路徑。`./configs/vela_m55m1.ini` 的 `./` 也會被拿掉，所以找不到檔。
   - 絕對路徑才會當一般檔案讀。
2. **模型資料夾的檔案要逐位元組保持原樣，不能讓 git 轉換換行。** `gen_project` 會驗證 manifest 列的每個 md5：
   - 文字檔從 LF 被轉成 CRLF（Windows 的 `core.autocrlf=true`）：工具會自動容忍。
   - 反過來，原本是 CRLF 的檔案被轉成 LF：md5 不符，工具會停下來。例如 `seg_coco_320/vela_summary.csv` 經過一次沒有 `.gitattributes` 的 commit 被存成 LF，之後在 Linux／macOS 上 clone。
   - kit 根目錄的 `.gitattributes`（`models/** -text`、`*.tflite binary`）就是為了避免這個，不要刪。實測有它時，`autocrlf=true` 和 `false` 的 clone 都通過。
   - 把模型放進別的 repo，或用其他方式搬檔案時，也要保持原始位元組。
3. **BSP 要放在路徑短的地方，而且 BSP 和 `builds\` 要在同一顆磁碟。**
   - Windows 路徑上限是 260 字元，BSP 裡最長的相對路徑就有 162 字元。
   - 專案用相對路徑找 BSP，所以不能跨磁碟。
4. **燒錄卡住或被擋。**
   - 燒錄停在 `Load "...axf"` 不動，或工具報 `UV4 -f ... did not finish`：**先開裝置管理員，確認板子還在。** 要看到兩樣：「連接埠 (COM 和 LPT)」下有 `Nu-Link2 Virtual Com Port`，以及 USB 下有 `Nuvoton Nu-Link2 CMSIS-DAP`。不見了就重插 USB。我們遇過一次 USB 中途掉線，沒有任何錯誤訊息，只看得到燒錄卡住。
   - `board_run.py`、`parity_check.py`、`live_view.py` 開始前都會先找 Nu-Link 的 COM port，找不到會立刻停下，並列出它掃描到的所有連接埠。
   - `UV4 -f` 跑很久沒結束、板子也還在：通常是 Nu-Link 驅動跳了一個在命令列看不到的對話框（多半是要更新 ICE 韌體）。用 Keil 開專案按一次 F8 處理掉，之後命令列就正常了。
   - 對話框說 ICE 韌體版本太高：**更新電腦上的 Nu-Link Keil Driver，不要降級韌體**。
5. **沒接 LCD 面板卻加了 `--display`，開機會卡在 `display: initialising the LCD panel`**，因為 Nuvoton 的驅動沒有逾時。拿掉 `--display` 重新產生就好。
6. **攝影機鏡像。**
   - BSP 原本的 HM1055 設定在這塊板子上會左右相反。本韌體已經把暫存器 0x0006 改成 0x13。
   - 如果換回 BSP 原本的 sensor 檔，畫面會變成鏡像。可以用 `snapshot.png` 確認。
7. **UART 速度**：921600 可以用，2000000 會收到亂碼（Nu-Link 虛擬 COM port 的限制）。
8. **每個模型的 manifest 都要帶它自己的輸出 scale 和 zero_point。** 抄別的模型的 manifest，`gen_project` 會因為 scale 對不上而拒絕。請從該模型的 tflite 重新產生。
9. **Windows 的 `python` 指令可能是 Microsoft Store 的捷徑**，執行了什麼都不會做。請裝 python.org 版或 conda。
10. **專案還開在 Keil 時，`gen_project --force` 會停下來。** 先把 Keil 關掉。
