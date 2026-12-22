# vendor/nuvoton — 來源

複製自 Nuvoton 的範例（Apache-2.0，見同目錄 `LICENSE.txt`），修改處列在最後：

- repo:https://github.com/OpenNuvoton/ML_M55M1_SampleCode
- commit:`6403ebdf3da26eed53f82474f7374cb0ba977377`(2026-07-17)
- 路徑:`M55M1BSP-3.01.004/SampleCode/NuEdgeWise/ObjectDetection_YOLOv8n/`

| 這裡 | 原始位置 |
|---|---|
| `Device/ImageSensor/*`、`Device/Display/*`、`Device/include/{ImageSensor,Display}.h` | 同名路徑 |
| `NPU/*`、`ProfilerCounter/*` | 同名路徑 |
| `board_config.h`、`mpu_config_M55M1.h`、`BoardInit.hpp` | 專案根目錄 |
| `../../keil/template.uvprojx`、`template.uvoptx`、`Nu_Link_Driver.ini` | `KEIL/`(target 名稱、define、include、檔案群組換成 `{{placeholder}}`) |

未包含：`Device/HyperRAM`、`Device/SDCard`、`Device/UVC`、`ModelFileReader.*`、FatFs、OpenMV（模型直接編進內部 Flash）。

## 修改過的檔案

| 檔案 | 修改 |
|---|---|
| `NPU/ethosu_cpu_cache.c` | `ethosu_invalidate_dcache()`：範圍大於 32 KiB 時改為整個 D-cache 以 set/way clean + invalidate |
| `Device/ImageSensor/Sensor/Sensor_HM1055.c` | 暫存器 0x0006 由 0x11 改為 0x13（水平、垂直都翻轉，畫面方向正確） |
