# vendor/nuvoton — 來源

這個目錄的檔案**原封不動**複製自 Nuvoton 的範例(Apache-2.0,見同目錄 `LICENSE.txt`):

- repo:https://github.com/OpenNuvoton/ML_M55M1_SampleCode
- commit:`6403ebdf3da26eed53f82474f7374cb0ba977377`(2026-07-17)
- 路徑:`M55M1BSP-3.01.004/SampleCode/NuEdgeWise/ObjectDetection_YOLOv8n/`

| 這裡 | 原始位置 |
|---|---|
| `Device/ImageSensor/*`、`Device/Display/*`、`Device/include/{ImageSensor,Display}.h` | 同名路徑 |
| `NPU/*`、`ProfilerCounter/*` | 同名路徑 |
| `board_config.h`、`mpu_config_M55M1.h`、`BoardInit.hpp` | 專案根目錄 |
| `../../keil/template.uvprojx`、`template.uvoptx`、`Nu_Link_Driver.ini` | `KEIL/`(target 名稱、define、include、檔案群組換成 `{{placeholder}}`) |

**刻意沒有帶過來的**:`Device/HyperRAM`、`Device/SDCard`、`Device/UVC`、`ModelFileReader.*`、
FatFs、OpenMV —— 這個產品沒有外接記憶體,模型直接編進內部 Flash。

要改這裡的檔案時,請在 commit message 寫清楚改了什麼,方便之後對照 Nuvoton 的新版。

## 改過的檔案

| 檔案 | 改了什麼 | 為什麼 |
|---|---|---|
| `NPU/ethosu_cpu_cache.c` | `ethosu_invalidate_dcache()`:範圍大於 32 KiB 時改成整個 D-cache 用 set/way 先 clean 再 invalidate,不再逐行 by address(2026-10-15) | 驅動在**每個** NPU job 之後對每個 base address 做 invalidate,包括 ~800 KB 的 arena 和 Flash 裡 ~1.5 MB 的模型:逐行約 7 萬行、每個 job 約 2.4 ms,YOLO26 一次推論 13 個 job ≈ 31 ms。改完 ethos-u 的時間 74 → 40 ms(NPU 實際運算 38 ms),一致性檢查仍逐位元相同 |
