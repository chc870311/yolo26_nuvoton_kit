# 路線 B:用自己的資料集剪枝(先訓 root,再剪)

> 路線 A(直接剪官方 `yolo26n.pt`)見 `../detect/HANDOVER_ROUTE_A.md`。
> 環境的裝法(三個 conda 環境不能合併)也寫在路線 A 的第 0 節,這裡共用。

## 這條路線是什麼,什麼時候要用

**官方的 checkpoint 是在 COCO 上訓練的。如果你的資料集不是 COCO,剪它之前要先在你的資料上
把模型訓練到收斂 —— 那個收斂後的模型叫「root」,剪枝是對它做減法。**

直接剪官方權重再用你的資料微調也會動,但剪枝器是**依照權重的重要性排名**決定砍哪些通道的,
而官方權重的排名反映的是 COCO,不是你的資料。**所以要先有 root。**

---

## 步驟

🔴 **先設 `CUDA_VISIBLE_DEVICES`。** `train.py` 和 `finetune.py` 在這個變數沒設時,
會套用開發機上的一個 GPU 編號,在你的機器上會找不到 GPU。`train.py` 也要求剛好看得到一張卡。

```bash
export CUDA_VISIBLE_DEVICES=0

# ① 訓 root —— 路線 A 沒有這一步
python scripts/train.py --data <你的資料集.yaml> --imgsz 320 --epochs 100 --batch 64 \
       --name myroot --extra "lr0=0.01"

# ② 剪(一刀切,不要迭代)
python scripts/prune.py --weights runs/train/myroot/weights/best.pt \
       --out runs/prune/r30.pt --ratio 0.30 --imgsz 320 \
       --head-mode dw_free_proto --act hardswish --importance magnitude \
       --calib-data <你的資料集.yaml>

# ③ 微調 —— 配方必須跟 ① 完全相同
python scripts/finetune.py --ckpt runs/prune/r30.pt --name ft_r30 \
       --project $PWD/runs/prune_ft --data <你的資料集.yaml> \
       --imgsz 320 --epochs 100 --batch 64

# ④ 匯出:ONNX → INT8 TFLite → Vela
python scripts/export_seg_onnx.py --weights runs/prune_ft/ft_r30/weights/best.pt \
       --imgsz 320 --out runs/onnx/ft_r30.onnx
python scripts/generate_calib_data.py --img-dir <你的>/images/train --imgsz 320 -o calib_320.npy
export SEG_EXPORT_BIN=/path/to/envs/yolo26_export/bin
export SEG_VELA_BIN=/path/to/envs/yolo26_vela/bin
bash scripts/export_tflite.sh runs/onnx/ft_r30.onnx calib_320.npy runs/export/ft_r30

# ⑤ 🔴 量 INT8 的準度 —— 匯出之後、相信任何數字之前
#    同一支腳本也吃 FP32 的 .onnx,所以兩邊用的是同一套後處理,差值就是量化的代價
python scripts/eval_seg_int8.py --model runs/export/ft_r30/*_full_integer_quant.tflite \
       --img-dir <你的>/images/val --label-dir <你的>/labels/val --nc <你的類別數>
python scripts/eval_seg_int8.py --model runs/onnx/ft_r30.onnx \
       --img-dir <你的>/images/val --label-dir <你的>/labels/val --nc <你的類別數>
```

**④ 要注意的三件:**
- `generate_calib_data.py` 的 `--imgsz` 預設不是 320,**一定要寫 `--imgsz 320`**,校正資料要跟部署的解析度一樣。
  `--img-dir` 要給**資料夾**,不是清單檔(給清單檔會找到 0 張圖)。
- 剪過的模型已經做過 `_v2` 轉換。**如果你要匯出沒剪過的模型(例如 root 本身),要加 `--v2`**,
  否則 `C3k2` 的切分會留在圖裡,變成板子跑不了的 Flex 算子 —— Vela 照樣編譯成功,要到板上才失敗。
- `--opset` 不要改成 13 以下:HardSwish 會被靜默拆成四個節點,不再是一個 NPU 算子。

**④ 之後要接到板子上:** 匯出只產生 `.tflite` 和 Vela 報告,**不會產生 `manifest.json`**。
`board/` 吃的是 `models/<名>/` 資料夾(`manifest.json` + `*_vela.tflite`),
`manifest.json` 的欄位和寫法見 `../board/HANDOFF_BOARD.md` 第 2 節,
範例是 `../models/seg_hair_320/manifest.json`。
⚠️ **輸出表(順序、scale、zero_point)要從你自己的 tflite 讀,不能抄別的模型的。**
而且要照模型輸出的簽章順序排,**不要依 `index` 排序** —— `index` 是圖裡的張量編號,不是輸出順序;
排錯的話每一筆數值都對,但配對是錯的,板子會畫出看起來合理的錯框。
`src/yolo26_seg/seg_outputs.py` 的 `describe_outputs()` 是正確的讀法。

🔴 **第 ⑤ 步不是選配。** 燒進板子的是 INT8 模型,而**訓練時分數好不代表量化之後也好** ——
兩個模型的 FP32 排名和 INT8 排名可能相反。

⚠️ **`eval_seg_int8.py` 量的是「每個類別各自的語意遮罩 IoU,再對類別平均」** ——
純 numpy + cv2、不需要 torch,而且**它就是 M55 後處理的參考實作**,你的 C code 要重現它那幾步。
**它不是 mask mAP**:它看得見邊界品質和類別對不對,但看不見同類相鄰物件有沒有被分開
(兩個黏在一起的同類物件合成一塊照樣得 1.0)。要 instance 層級的 mAP 得用 COCO 格式的標註,
**那支不在這個套件裡 —— 需要就跟我們說。**

### 旗標怎麼選

| 旗標 | 上面用的 | 說明 |
|---|---|---|
| `--head-mode` | `dw_free_proto` | 分割不要用 `frozen` —— 它會把 proto 分支和那個轉置卷積一起凍住,剪不到記憶體用量最大的那幾層 |
| `--importance` | `magnitude` | 交付的兩個分割模型用的就是這個。**`prune.py` 的預設是 `lamp`,所以要明寫** |
| `--round-to` | 沒寫(預設 1) | 見下 |
| `--data` / `--calib-data` | 明寫 | **請一律明寫**,「這個 run 是跑在哪個資料集上」是事後最常搞不清楚的事之一 |

**`--round-to`(把每層的通道數湊成幾的倍數):**
- **1(預設)**:任何寬度都合法,不會發生下面第 4 點的「整組被丟棄」。探索剪枝比例時用這個。
- **8**:模型檔會小一點、稍微快一點,**但準度要自己量**。交付的兩個分割模型是用 8 剪的。
  通常的做法是先用 1 找到要出貨的剪枝比例,再用 8 重跑那一個比例。
- **16**:Ethos-U 在 SRAM 裡把特徵圖補齊到 16 的倍數,所以只有 16 才可能省到 SRAM。
  **但在這個架構上,原生 16 通道的層只剩「16 或 0」兩個選擇,所以永遠剪不動**,
  其中包括全模型解析度最高的第一層,壓力會全部轉到別的層。要用就自己量。

---

## 跟剪官方 checkpoint 有什麼不一樣

| | 路線 A(官方權重) | **路線 B(自己的 root)** |
|---|---|---|
| **配方閘門** | 🔴 **會擋,要加 `--allow-nonuniform-root`** —— 見下面的更正 | 🔴 **會真的檢查**,不符就中止並列出哪幾項不符 |
| **root 的學習率** | 不存在這個選擇 | 🔴 **要自己選**,見下 |
| **剪的是什麼** | 一個在 COCO 上收斂的模型 | 一個在**你的資料**上收斂的模型 → 排名不同 → **剪出來的架構不同** |
| **微調配方** | 自由 | **必須跟 root 的配方相同**,否則閘門會擋 |

## 🔴 選 root 的訓練設定,要看「剪完、量化之後」的分數

**不要用 root 自己的分數選。** root 分數最高的那個設定,剪完、量化之後不一定最好,排名可能相反 ——
差別主要來自「剪掉通道之後,微調能恢復多少」,而這一點從 root 自己的分數看不出來。

📌 **務實的做法:至少用兩個學習率各訓一個 root,各自剪完、量化後再比。**
那是一次性的成本,而選錯會跟著你後面每一個剪枝比例。

---

## 四件要先知道的事(不知道會默默出錯)

### 1. 換自己的 root 之後,剪出來的架構會不一樣 —— 那不是 bug

同一個剪枝比例、同一組設定,只差起點是官方權重還是自己的 root,骨幹有不少層的寬度會不同,
而且有些層在自己的 root 上反而更寬。剪枝器忠實反映了不同的權重排名,所以這是預期行為。
🔴 **後果是:跨起點比較同一個剪枝比例沒有意義。** 「官方剪 30%」和「我的 root 剪 30%」
是兩個不同的架構。

### 2. 剪枝曲線是對 root 做減法 —— 換了 root,曲線上每一點都作廢

**而硬碟上一個過期的 `.pt` 看起來跟新的一模一樣。**
✅ **所以 `prune.py` 在動任何 GPU 之前會先讀 checkpoint 自己記的 `train_args` 跟配方比對,不符就中止。**

🛑 **更正(2026-11-20):本文件原本寫「官方 checkpoint 裡沒有 `train_args`,所以路線 A 直接放行」——
那是錯的,而且方向最糟:它會讓走路線 A 的人撞到一個文件說不會發生的中止。**
實測官方的 `yolo26n-seg.pt` **有** `train_args`(`task='segment'`、`lr0=0.0054`、`epochs=245`),
而閘門只有在 `train_args` 缺少 `lr0` 時才放行 —— 所以它會比對、會發現 `lr0` 和 `epochs` 都不符、
**然後中止並印出 `REFUSING TO PRUNE`。**

📌 **走路線 A 要自己加 `--allow-nonuniform-root`**,那個旗標就是為這件事存在的,
而它會印一行警告說「這個 root 可能不符合統一配方」。**那是正確的行為:官方權重本來就不是
用你的配方訓練的,所以那個警告是事實,不是雜音。** 要關掉它的唯一正當理由是你自己訓了 root
—— 那就是路線 B。
📌 **建議保留那個閘門** —— 它擋的不是打錯字,是「你以為你在剪 A,其實在剪 B」。
⭐ **判斷「這個模型是怎麼訓練的」,一律讀 checkpoint 內嵌的那份,不要讀旁邊的設定檔** ——
設定檔會跟產物不同步,而兩者看起來一樣可信。

### 3. 類別變少不會自動讓 head 變小

分類塔的中間層寬度是 `max(ch[0], min(nc, 100))` —— **有 `ch[0]` 當下限**。
所以 `nc` 從 80 降到 1,中間層仍然是 `ch[0]`(這份工具的預設是 64),**只有最後一個 conv 的輸出變成 1**。
值不值得為它調 `head_mode`,先量你自己的:把 `cv3`(分類塔)三個尺度的卷積參數加總,除以模型總參數。
**只算會部署的那一份** —— `one2one_*` 分支匯出時會被剝掉,算進去會高估。

### 4. `--round-to` 大於 1 時,某些層會「整組被丟棄」,而那在曲線上看不出來

剪枝器會把寬度湊成 `--round-to` 的倍數。**當某一層想保留的通道數不足一個倍數時,
整個群組會被丟棄,那一層留在原始寬度**,壓力轉到別的層,而且**不留任何 log**。

⚠️ **這種層在曲線上是一條平線,看起來像「這層本來就不可剪」。**
只比較相鄰的剪枝比例抓不到它 —— 要跟**未剪枝的 root** 比,或用更淺的剪枝比例判定它到底剪不剪得動。
**`--round-to 1` 不會有這個問題。**

⚠️ **數這種層時:**
- **先扣掉假陽性。** 「寬度等於原寬」的層裡,大部分是被 `head_mode` 凍結的、或匯出時會被剝掉的分支。
  另外,`dw_free*` 模式下 **P3 那一層本來就剪不動**:proto 分支把 P3 加到被凍結的 `feat_refine` 輸出上,
  等於從另一側把它鎖在原寬。那不是剪枝器失敗。
- **要在 `_v2` 轉換之後數。** 磁碟上的 checkpoint 裡 `model.2.cv1` 是一個 32 通道的 conv,
  `_v2` 會把它拆成兩個 16 通道的 conv,而**剪枝器看到的永遠是轉換後的圖**。

---

## 其他

- **一刀切,不要迭代剪枝。** 迭代比較差,而且多花好幾倍訓練時間。
- **剪枝前一定要 `requires_grad_(True)`。** 不開的話相依圖會塌成一個節點,
  **剪枝器什麼都不剪而且不報錯**。工具裡已經處理了,但如果你改程式要知道。
- **checkpoint 存 FP32。** 剪枝後存活的 BatchNorm 方差很小,fp16 會捨進成 0 變成 NaN。工具裡已經處理了。
- **不要對等一下還要用的模型呼叫 `.val()`。** 它會原地把 head 的部分層設成 `None`,
  之後模型不報錯、只回傳空結果。要驗證就驗存檔的 `.pt`。

---

## 授權

如果你要附範例資料集,**該資料集的授權檔案必須跟著**。
例如 **CC BY 4.0** 的資料集**要求標示出處** ——
對應的 `README.dataset.txt` / `README.roboflow.txt` 要一起附上,不能只給影像。
⚠️ **授權只涵蓋資料集本身,不涵蓋「別人用那個資料集訓練出來的模型」** —— 那是不同的東西。
