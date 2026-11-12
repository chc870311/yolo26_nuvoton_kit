/**************************************************************************//**
 * @file     main.cpp
 * @brief    YOLO26 detect / segment on NuMaker-M55M1: CMOS sensor -> Ethos-U55 -> UART
 *           (LCD optional, gen_project.py --display).
 *
 * Structure follows the Nuvoton ObjectDetection_YOLOv8n sample (Apache-2.0), changed for
 * this product:
 *   - the model is linked into internal Flash (generated/model_data.cpp); no SD card,
 *     no HyperRAM -- the board has no external memory
 *   - YOLO26 post-processing (yolo26_postprocess.cpp), not the YOLOv8 one
 *   - letterboxed input, like the PC references the manifests were measured with
 *   - no OpenMV dependency (saves Flash): drawing is in yolo26_draw.cpp
 *   - the output tensor table is checked against the live model at boot
 *   - per-stage timing printed over UART, in the units measurements/board.json asks for
 ******************************************************************************/
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "BoardInit.hpp"
#include "BufAttributes.hpp"
#include "log_macros.h"

#include "model_config.hpp"     /* generated */
#include "Yolo26Model.hpp"
#include "yolo26_draw.hpp"
#include "yolo26_postprocess.hpp"
#include "yolo26_preprocess.hpp"
#include "y26_kernels.hpp"

#undef PI /* PI macro conflict with CMSIS/DSP */
#include "NuMicro.h"

#if Y26_USE_DISPLAY
#include "Display.h"
#endif
#include "ImageSensor.h"
#include "pmu_counter.h"

#if Y26_PROFILE_NPU
#include "Profiler.hpp"
#endif

/* generated/model_data.cpp, generated/labels.cpp */
namespace arm { namespace app { namespace yolo26 {
const uint8_t *GetModelPointer();
size_t GetModelLen();
} } }
extern const char *const kY26Labels[];

/*----------------------------------------------------------------------------*/
/* Memory placement (see the generated M55M1.scatter):                        */
/*   tensor arena, candidates, mask -> SRAM0/1  (NPU-accessible, 1 MiB)       */
/*   camera frame buffers           -> SRAM2    (320 KiB, CPU/CCAP only)      */
/*----------------------------------------------------------------------------*/
namespace arm { namespace app {
static uint8_t tensorArena[ACTIVATION_BUF_SZ] ACTIVATION_BUF_ATTRIBUTE;
} }

#define FRAME_BYTES (Y26_CAMERA_W * Y26_CAMERA_H * 2)

__attribute__((section(".bss.vram.data"), aligned(32)))
static uint16_t s_frame[Y26_NUM_FRAMEBUF][Y26_CAMERA_W * Y26_CAMERA_H];

__attribute__((section(".bss.sram.data"), aligned(16)))
static y26::Detection s_candidates[Y26_MAX_CANDIDATES];

static y26::Detection s_dets[Y26_MAX_DET];

#if Y26_TASK == Y26_TASK_SEGMENT
__attribute__((section(".bss.sram.data"), aligned(16)))
static float s_maskProb[Y26_PROTO_H * Y26_PROTO_W];
#endif

static inline float CyclesToMs(uint64_t cycles)
{
    return (float)cycles * 1000.0f / (float)SystemCoreClock;
}

#if !Y26_USE_CAMERA
#if Y26_TEST_FRAME
extern "C" const uint16_t kY26TestFrame[Y26_CAMERA_W * Y26_CAMERA_H];   /* generated/test_frame.cpp */
#endif
/* No sensor: the fixed test frame (board-vs-PC parity check) or a flat grey frame (timing). */
static void LoadStillFrame(uint16_t *dst)
{
#if Y26_TEST_FRAME
    memcpy(dst, kY26TestFrame, FRAME_BYTES);
#else
    for (int i = 0; i < Y26_CAMERA_W * Y26_CAMERA_H; i++)
        dst[i] = 0x7BEF;
#endif
}
#endif

#if Y26_TEST_FRAME || Y26_PARITY_RX
/* Board-vs-PC parity (tools/parity_check.py): one pass over a known frame, reporting
 * everything the PC needs to replay it -- CRC-32 of the input tensor, CRC-32 + a hex dump of
 * every output tensor, the detections in model coordinates and (segment) the union mask.
 * Runs once before the timed loop, so it does not disturb the [perf] numbers. */
static uint32_t s_crcTable[256];

static uint32_t Crc32(const uint8_t *p, size_t n)
{
    if (s_crcTable[1] == 0) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++)
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            s_crcTable[i] = c;
        }
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++)
        c = s_crcTable[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static void HexDump(const char *tag, int id, const uint8_t *p, size_t n)
{
    static const char hex[] = "0123456789abcdef";
    char line[2 * 64 + 1];
    for (size_t off = 0; off < n; off += 64) {
        const size_t len = (n - off) < 64 ? (n - off) : 64;
        for (size_t i = 0; i < len; i++) {
            line[2 * i] = hex[p[off + i] >> 4];
            line[2 * i + 1] = hex[p[off + i] & 0xF];
        }
        line[2 * len] = '\0';
        printf("[%s] %d %lu %s\n", tag, id, (unsigned long)off, line);
    }
}

#if Y26_TASK == Y26_TASK_SEGMENT
__attribute__((section(".bss.sram.data"), aligned(16)))
static uint8_t s_union[Y26_INPUT_H * Y26_INPUT_W];
#endif

/* One parity pass over `frame` (fw x fh RGB565, any size the frame buffers can hold). */
static void ParityPass(arm::app::Model &model, TfLiteTensor *inputTensor, const int8_t *const *outputs,
                       y26::PostProcess &post, const y26::ModelSpec &spec, uint16_t *frame, int fw, int fh)
{
    const y26::Letterbox lb = y26::ComputeLetterbox(fw, fh, spec.input_w, spec.input_h);
    info("[parity] begin model=%s frame=%dx%d\n", Y26_MODEL_NAME, fw, fh);
    y26::LetterboxRGB565ToInt8(frame, fw, fh, inputTensor->data.int8, spec.input_w, spec.input_h,
                               spec.input_scale, spec.input_zero_point, lb, Y26_RGB565_BYTESWAP != 0);
    /* before inference: the arena planner may reuse the input buffer afterwards */
    info("[parity] input bytes=%lu crc32=%08lx\n", (unsigned long)inputTensor->bytes,
         (unsigned long)Crc32((const uint8_t *)inputTensor->data.int8, inputTensor->bytes));
    uint64_t c0 = pmu_get_systick_Count();
    model.RunInference();
    uint64_t c1 = pmu_get_systick_Count();
    const int n = post.Run(outputs, s_dets, Y26_MAX_DET);
    uint64_t c2 = pmu_get_systick_Count();
    info("[parity] inference_ms=%.2f postprocess_ms=%.2f candidates=%d dets=%d\n",
         (double)CyclesToMs(c1 - c0), (double)CyclesToMs(c2 - c1), post.LastCandidateCount(), n);
    for (int i = 0; i < Y26_NUM_OUTPUTS; i++) {
        const TfLiteTensor *t = model.GetOutputTensor((size_t)i);
        info("[parity] output %d bytes=%lu crc32=%08lx\n", i, (unsigned long)t->bytes,
             (unsigned long)Crc32((const uint8_t *)t->data.int8, t->bytes));
    }
    for (int i = 0; i < n; i++) {
        const y26::Detection &d = s_dets[i];
        info("[parity] det %d cls=%d score=%.7f box=%.5f %.5f %.5f %.5f\n", i, d.cls,
             (double)d.score, (double)d.x1, (double)d.y1, (double)d.x2, (double)d.y2);
    }
#if Y26_TASK == Y26_TASK_SEGMENT
    memset(s_union, 0, sizeof(s_union));
    for (int i = 0; i < n; i++) {
        c0 = pmu_get_systick_Count();
        post.MaskProbabilities(outputs, s_dets[i], s_maskProb);
        c1 = pmu_get_systick_Count();
        const int painted = y26::OverlayMask(frame, fw, fh, post, s_dets[i], s_maskProb, lb,
                                             y26::ClassColor(s_dets[i].cls));
        c2 = pmu_get_systick_Count();
        y26::AccumulateMaskUnion(s_union, post, s_dets[i], s_maskProb);
        info("[parity] mask det=%d coef_proto_sigmoid_ms=%.2f upsample_crop_ms=%.2f pixels=%d\n", i,
             (double)CyclesToMs(c1 - c0), (double)CyclesToMs(c2 - c1), painted);
    }
    int area = 0;
    for (size_t i = 0; i < sizeof(s_union); i++)
        area += s_union[i];
    info("[parity] union w=%ld h=%ld area=%d crc32=%08lx\n", (long)spec.input_w, (long)spec.input_h,
         area, (unsigned long)Crc32(s_union, sizeof(s_union)));
#endif
    for (int i = 0; i < Y26_NUM_OUTPUTS; i++) {
        const TfLiteTensor *t = model.GetOutputTensor((size_t)i);
        HexDump("pdump", i, (const uint8_t *)t->data.int8, t->bytes);
    }
    info("[parity] end\n");
}

#if Y26_PARITY_RX
/* tools/parity_check.py sends frames over the UART instead of linking one into Flash:
 * one flash per model, then any number of images.  Protocol, per frame:
 *   board: "[parity] ready max_bytes=N"
 *   PC   : "Y26F <w> <h>\n" then w*h RGB565 words, little-endian (raw bytes)
 *   board: "[parity] frame w h crc32" and one parity pass. */
static int RxByte(void)
{
    while (DEBUG_PORT->FIFOSTS & UART_FIFOSTS_RXEMPTY_Msk) {}
    return (int)(DEBUG_PORT->DAT & 0xFF);
}

static void ParityServer(arm::app::Model &model, TfLiteTensor *inputTensor, const int8_t *const *outputs,
                         y26::PostProcess &post, const y26::ModelSpec &spec)
{
    uint8_t *const buf = (uint8_t *)&s_frame[0][0];
    const size_t cap = sizeof(s_frame);
    pmu_reset_counters();
    while (1) {
        info("[parity] ready max_bytes=%lu\n", (unsigned long)cap);
        char line[48];
        int k = 0;
        for (int c = RxByte(); c != '\n'; c = RxByte()) {
            if (k < (int)sizeof(line) - 1)
                line[k++] = (char)c;
        }
        line[k] = '\0';
        const char *hdr = strstr(line, "Y26F ");
        int w = 0, h = 0;
        if (!hdr || sscanf(hdr, "Y26F %d %d", &w, &h) != 2 || w <= 0 || h <= 0 ||
            (size_t)w * (size_t)h * 2 > cap) {
            info("[parity] bad header\n");
            continue;
        }
        const size_t bytes = (size_t)w * (size_t)h * 2;
        for (size_t i = 0; i < bytes; i++)
            buf[i] = (uint8_t)RxByte();
        info("[parity] frame w=%d h=%d crc32=%08lx\n", w, h, (unsigned long)Crc32(buf, bytes));
        ParityPass(model, inputTensor, outputs, post, spec, (uint16_t *)buf, w, h);
    }
}
#endif
#endif /* Y26_TEST_FRAME || Y26_PARITY_RX */

#if Y26_STREAM_EVERY > 0
/* Live view (tools/live_view.py): every Y26_STREAM_EVERY frames, the raw camera frame
 * (subsampled by Y26_STREAM_STEP, before anything is painted on it) and then that frame's
 * results, as base64 text lines so the log stays readable:
 *   [sf] begin seq=.. w=.. h=.. step=.. byteswap=..   [sf] <row>   ...   [sf] end
 *   [sd] seq=.. cls=.. score=.. box=x1 y1 x2 y2        (frame coordinates)
 *   [sm] seq=.. w=.. h=.. <bitmap>                     (segment: full-res mask, LSB first)
 *   [se] seq=.. inference_ms=.. end_to_end_ms=.. dets=..
 * All of it is sent outside the timed part of the loop. */
__attribute__((section(".bss.sram.data"), aligned(16)))
static uint8_t s_streamMask[(Y26_CAMERA_W * Y26_CAMERA_H + 7) / 8];

static void PrintBase64(const uint8_t *p, size_t n)
{
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char out[4 * 16 + 1];
    for (size_t i = 0; i < n;) {
        char *o = out;
        for (int k = 0; k < 16 && i < n; k++, i += 3) {
            const uint32_t a = p[i], b = i + 1 < n ? p[i + 1] : 0, c = i + 2 < n ? p[i + 2] : 0;
            const uint32_t v = (a << 16) | (b << 8) | c;
            *o++ = tbl[(v >> 18) & 63];
            *o++ = tbl[(v >> 12) & 63];
            *o++ = i + 1 < n ? tbl[(v >> 6) & 63] : '=';
            *o++ = i + 2 < n ? tbl[v & 63] : '=';
        }
        *o = '\0';
        printf("%s", out);
    }
}

static void StreamFrame(uint32_t seq, const uint16_t *frame)
{
    static uint16_t row[Y26_CAMERA_W / Y26_STREAM_STEP];
    const int w = Y26_CAMERA_W / Y26_STREAM_STEP, h = Y26_CAMERA_H / Y26_STREAM_STEP;
    printf("[sf] begin seq=%lu w=%d h=%d step=%d byteswap=%d\n", (unsigned long)seq, w, h,
           Y26_STREAM_STEP, Y26_RGB565_BYTESWAP);
    for (int y = 0; y < h; y++) {
        const uint16_t *src = frame + (size_t)y * Y26_STREAM_STEP * Y26_CAMERA_W;
        for (int x = 0; x < w; x++)
            row[x] = src[x * Y26_STREAM_STEP];
        printf("[sf] ");
        PrintBase64((const uint8_t *)row, sizeof(row));
        printf("\n");
    }
    printf("[sf] end\n");
}
#endif /* Y26_STREAM_EVERY */

#if Y26_USE_CAMERA
/* Camera health, measured on a frame before anything is drawn on it: a sensor that delivers
 * nothing leaves the buffer flat (luma_std ~ 0), a frozen one stops changing
 * (changed_pct ~ 0 while the scene moves).  Sampled on a 4x4 grid. */
#define CAM_STEP 4
#define CAM_SW   (Y26_CAMERA_W / CAM_STEP)
#define CAM_SH   (Y26_CAMERA_H / CAM_STEP)

struct CamStats {
    float mean_r, mean_g, mean_b, luma_mean, luma_std, changed_pct;
    int luma_min, luma_max;
};

static uint8_t s_camPrev[CAM_SW * CAM_SH];
static bool s_camPrevValid = false;
static uint32_t s_camTimeouts = 0;

static inline void Unpack565(uint16_t px, int *r, int *g, int *b)
{
#if Y26_RGB565_BYTESWAP
    px = (uint16_t)((px >> 8) | (px << 8));
#endif
    const int r5 = (px >> 11) & 0x1F, g6 = (px >> 5) & 0x3F, b5 = px & 0x1F;
    *r = (r5 << 3) | (r5 >> 2);
    *g = (g6 << 2) | (g6 >> 4);
    *b = (b5 << 3) | (b5 >> 2);
}

static CamStats MeasureFrame(const uint16_t *frame)
{
    uint32_t sr = 0, sg = 0, sb = 0, sl = 0;
    uint64_t sl2 = 0;
    int lmin = 255, lmax = 0, changed = 0, idx = 0;
    for (int y = 0; y < CAM_SH; y++) {
        const uint16_t *row = frame + (size_t)y * CAM_STEP * Y26_CAMERA_W;
        for (int x = 0; x < CAM_SW; x++, idx++) {
            int r, g, b;
            Unpack565(row[x * CAM_STEP], &r, &g, &b);
            const int l = (77 * r + 150 * g + 29 * b) >> 8;
            sr += r;
            sg += g;
            sb += b;
            sl += l;
            sl2 += (uint64_t)(l * l);
            if (l < lmin)
                lmin = l;
            if (l > lmax)
                lmax = l;
            const int d = l - s_camPrev[idx];
            if (s_camPrevValid && (d > 8 || d < -8))
                changed++;
            s_camPrev[idx] = (uint8_t)l;
        }
    }
    const float n = (float)(CAM_SW * CAM_SH);
    CamStats s;
    s.mean_r = sr / n;
    s.mean_g = sg / n;
    s.mean_b = sb / n;
    s.luma_mean = sl / n;
    const float var = (float)sl2 / n - s.luma_mean * s.luma_mean;
    s.luma_std = var > 0.0f ? sqrtf(var) : 0.0f;
    s.luma_min = lmin;
    s.luma_max = lmax;
    s.changed_pct = s_camPrevValid ? 100.0f * changed / n : -1.0f;
    s_camPrevValid = true;
    return s;
}

#if Y26_UART_SNAPSHOT
/* One half-size camera frame over the UART as raw RGB565 words in hex (~7 s at 115200);
 * tools/board_run.py turns it into a PNG.  The quickest way to see what the sensor delivers,
 * and whether --rgb565-byteswap is needed. */
#define SNAP_STEP 2
static void DumpSnapshot(const uint16_t *frame)
{
    static const char hex[] = "0123456789abcdef";
    static char line[(Y26_CAMERA_W / SNAP_STEP) * 4 + 1];
    printf("[snap] begin w=%d h=%d step=%d byteswap=%d\n", Y26_CAMERA_W / SNAP_STEP,
           Y26_CAMERA_H / SNAP_STEP, SNAP_STEP, Y26_RGB565_BYTESWAP);
    for (int y = 0; y < Y26_CAMERA_H / SNAP_STEP; y++) {
        const uint16_t *row = frame + (size_t)y * SNAP_STEP * Y26_CAMERA_W;
        char *p = line;
        for (int x = 0; x < Y26_CAMERA_W / SNAP_STEP; x++) {
            const uint16_t v = row[x * SNAP_STEP];
            *p++ = hex[(v >> 12) & 0xF];
            *p++ = hex[(v >> 8) & 0xF];
            *p++ = hex[(v >> 4) & 0xF];
            *p++ = hex[v & 0xF];
        }
        *p = '\0';
        printf("[snap] %s\n", line);
    }
    printf("[snap] end\n");
}
#endif
#endif /* Y26_USE_CAMERA */

/* The firmware's output table was generated from manifest.json + the .tflite on the PC.
 * Check it against what TFLM actually built, so a stale table halts here instead of
 * producing wrong boxes without any error. */
static bool CheckTensor(arm::app::Model &model, const y26::TensorSpec &s, const char *what)
{
    if (s.index < 0)
        return true;
    TfLiteTensor *t = model.GetOutputTensor((size_t)s.index);
    if (t == nullptr || t->type != kTfLiteInt8) {
        printf_err("output %ld (%s): missing or not int8\n", (long)s.index, what);
        return false;
    }
    if (t->dims->size != s.rank) {
        printf_err("output %ld (%s): rank %d, table says %ld\n", (long)s.index, what,
                   t->dims->size, (long)s.rank);
        return false;
    }
    for (int i = 0; i < s.rank; i++) {
        if (t->dims->data[i] != s.dims[i]) {
            printf_err("output %ld (%s): dim %d is %d, table says %ld\n", (long)s.index, what,
                       i, t->dims->data[i], (long)s.dims[i]);
            return false;
        }
    }
    const float ds = t->params.scale - s.scale;
    if (t->params.zero_point != s.zero_point || ds > 1e-6f * s.scale || -ds > 1e-6f * s.scale) {
        printf_err("output %ld (%s): quant (%f, %ld), table says (%f, %ld)\n", (long)s.index, what,
                   (double)t->params.scale, (long)t->params.zero_point, (double)s.scale,
                   (long)s.zero_point);
        return false;
    }
    return true;
}

static bool ValidateModel(arm::app::Model &model, const y26::ModelSpec &spec)
{
    bool ok = true;
    if ((int)model.GetNumOutputs() != spec.num_outputs) {
        printf_err("model has %u outputs, table says %ld\n", (unsigned)model.GetNumOutputs(),
                   (long)spec.num_outputs);
        return false;
    }
    TfLiteTensor *in = model.GetInputTensor(0);
    if (in->type != kTfLiteInt8 || in->dims->size != 4 ||
        in->dims->data[1] != spec.input_h || in->dims->data[2] != spec.input_w ||
        in->dims->data[3] != 3) {
        printf_err("input tensor is not int8 [1,%ld,%ld,3]\n", (long)spec.input_h, (long)spec.input_w);
        ok = false;
    }
    for (int l = 0; l < spec.num_levels; l++) {
        ok &= CheckTensor(model, spec.levels[l].box, "box");
        ok &= CheckTensor(model, spec.levels[l].cls, "cls");
        ok &= CheckTensor(model, spec.levels[l].coef, "coef");
    }
    ok &= CheckTensor(model, spec.proto, "proto");
    ok &= CheckTensor(model, spec.decoded, "decoded");
    return ok;
}

static void SetupMPU(void)
{
    /* tensor arena: write-through / read-allocate, as in the Nuvoton samples;
     * frame buffers: non-cacheable, because CCAP writes them by DMA */
    static const ARM_MPU_Region_t regions[] = {
        {
            ARM_MPU_RBAR(((unsigned int)arm::app::tensorArena), ARM_MPU_SH_NON, 0, 1, 1),
            ARM_MPU_RLAR((((unsigned int)arm::app::tensorArena) + ACTIVATION_BUF_SZ - 1),
                         eMPU_ATTR_CACHEABLE_WTRA)
        },
        {
            ARM_MPU_RBAR(((unsigned int)&s_frame[0][0]), ARM_MPU_SH_NON, 0, 1, 1),
            ARM_MPU_RLAR((((unsigned int)&s_frame[0][0]) + sizeof(s_frame) - 1),
                         eMPU_ATTR_NON_CACHEABLE)
        },
    };
    InitPreDefMPURegion(&regions[0], sizeof(regions) / sizeof(regions[0]));
}

struct StageTimes {
    uint64_t pre, inf, post, mask, draw, disp, total;
    uint32_t frames;
    uint32_t candidates_max;
    uint32_t dets_max;
};

int main()
{
    BoardInit();

    info("==== YOLO26 deploy: %s (%s, %d classes) ====\n", Y26_MODEL_NAME,
         Y26_TASK == Y26_TASK_SEGMENT ? "segment" : "detect", Y26_NUM_CLASSES);
    info("model from %s @ %s\n", Y26_MODEL_REPO, Y26_MODEL_COMMIT);
    info("deploy tool %s, generated %s\n", Y26_TOOL_COMMIT, Y26_GENERATED_AT);

    arm::app::Yolo26Model model;
    if (!model.Init(arm::app::tensorArena, sizeof(arm::app::tensorArena),
                    arm::app::yolo26::GetModelPointer(), arm::app::yolo26::GetModelLen())) {
        printf_err("Failed to initialise model (arena %u bytes). If the log above says the\n"
                   "arena is too small, regenerate with a larger --arena-kib.\n",
                   (unsigned)sizeof(arm::app::tensorArena));
        while (1) {}
    }
    info("model: %u bytes in Flash, arena %u bytes reserved\n",
         (unsigned)arm::app::yolo26::GetModelLen(), (unsigned)sizeof(arm::app::tensorArena));

    const y26::ModelSpec &spec = y26cfg::kSpec;
    if (!ValidateModel(model, spec)) {
        printf_err("Output table does not match the model -- regenerate the project.\n");
        while (1) {}
    }
    info("output table verified against the model (%ld outputs)\n", (long)spec.num_outputs);

    SetupMPU();

    TfLiteTensor *inputTensor = model.GetInputTensor(0);
    const int8_t *outputs[Y26_NUM_OUTPUTS];
    for (int i = 0; i < Y26_NUM_OUTPUTS; i++)
        outputs[i] = model.GetOutputTensor((size_t)i)->data.int8;

    y26::Thresholds thr = y26cfg::kThresholds;
    y26::PostProcess post(spec, thr, s_candidates, Y26_MAX_CANDIDATES);
    const y26::Letterbox lb = y26::ComputeLetterbox(Y26_CAMERA_W, Y26_CAMERA_H, spec.input_w, spec.input_h);
    info("camera %dx%d -> model %ldx%ld, ratio %.3f, pad (%ld, %ld)\n", Y26_CAMERA_W, Y26_CAMERA_H,
         (long)spec.input_w, (long)spec.input_h, (double)lb.ratio, (long)lb.pad_x, (long)lb.pad_y);

#if Y26_USE_CAMERA
    if (ImageSensor_Init() != 0) {
        printf_err("camera: sensor did not answer on I2C -- is the sensor module attached?\n");
    } else {
        info("camera: sensor initialised\n");
    }
    ImageSensor_Config(eIMAGE_FMT_RGB565, Y26_CAMERA_W, Y26_CAMERA_H, true);
#else
    LoadStillFrame(&s_frame[0][0]);
#endif

#if Y26_PARITY_RX
    ParityServer(model, inputTensor, outputs, post, spec);      /* never returns */
#elif Y26_TEST_FRAME
    pmu_reset_counters();                   /* starts the cycle counter used for the timings */
    ParityPass(model, inputTensor, outputs, post, spec, &s_frame[0][0], Y26_CAMERA_W, Y26_CAMERA_H);
    LoadStillFrame(&s_frame[0][0]);
#endif

#if Y26_USE_DISPLAY
    /* The Nuvoton LCD driver waits for the panel without a timeout: no "ready" line after
     * this one means no panel answered (not attached?) -- regenerate with --no-display. */
    info("display: initialising the LCD panel\n");
    Display_Init();
    Display_ClearLCD(C_WHITE);
    info("display: ready\n");
#endif

#if Y26_PROFILE_NPU
    arm::app::Profiler profiler;
#endif
    pmu_reset_counters();

    StageTimes acc;
    memset(&acc, 0, sizeof(acc));
    char text[96];
    int ready = 0;

#if Y26_USE_CAMERA
    {
        const uint64_t c0 = pmu_get_systick_Count();
        ImageSensor_TriggerCapture((uint32_t)&s_frame[0][0]);
        const int rc = ImageSensor_WaitCaptureDone();
        const float ms = CyclesToMs(pmu_get_systick_Count() - c0);
        if (rc == 0) {
            info("camera: first frame in %.1f ms\n", (double)ms);
        } else {
            s_camTimeouts++;
            info("camera: TIMEOUT after %.0f ms waiting for the first frame -- no data from the sensor\n",
                 (double)ms);
        }
    }
    CamStats cam;
    memset(&cam, 0, sizeof(cam));
#if Y26_UART_SNAPSHOT
    bool snapshotDone = false;
#endif
#endif

#if Y26_STREAM_EVERY > 0
    uint32_t loopCount = 0, streamSeq = 0;
#endif

    while (1) {
#if Y26_STREAM_EVERY > 0
        const bool streamThis = (loopCount++ % Y26_STREAM_EVERY) == 0;
        if (streamThis) {
            StreamFrame(streamSeq, &s_frame[ready][0]);
            memset(s_streamMask, 0, sizeof(s_streamMask));
        }
        uint8_t *const maskBits = streamThis ? s_streamMask : nullptr;
#else
        uint8_t *const maskBits = nullptr;
#endif
        (void)maskBits;
#if Y26_USE_CAMERA
        /* the frame about to be processed, before boxes / masks are drawn on it */
        if (acc.frames + 1 == Y26_REPORT_EVERY_N) {
            cam = MeasureFrame(&s_frame[ready][0]);
#if Y26_UART_SNAPSHOT
            if (!snapshotDone) {
                DumpSnapshot(&s_frame[ready][0]);
                snapshotDone = true;
            }
#endif
        }
#endif
        const uint64_t t0 = pmu_get_systick_Count();

#if Y26_USE_CAMERA && (Y26_NUM_FRAMEBUF == 2)
        /* capture the next frame while this one is processed */
        ImageSensor_TriggerCapture((uint32_t)&s_frame[1 - ready][0]);
#endif
        uint16_t *frame = &s_frame[ready][0];

        /* 1. pre-process: letterbox + quantise straight into the input tensor */
        y26::LetterboxRGB565ToInt8(frame, Y26_CAMERA_W, Y26_CAMERA_H, inputTensor->data.int8,
                                   spec.input_w, spec.input_h, spec.input_scale,
                                   spec.input_zero_point, lb, Y26_RGB565_BYTESWAP != 0);
        const uint64_t t1 = pmu_get_systick_Count();

        /* 2. inference (NPU + the CPU fallback ops) */
        const bool profileThis = Y26_PROFILE_NPU && (acc.frames + 1 == Y26_REPORT_EVERY_N);
        (void)profileThis;
#if Y26_PROFILE_NPU
        if (profileThis)
            profiler.StartProfiling("Inference");
#endif
        model.RunInference();
#if Y26_PROFILE_NPU
        if (profileThis)
            profiler.StopProfiling();
#endif
        const uint64_t t2 = pmu_get_systick_Count();

        /* 3. decode + NMS */
        const int n = post.Run(outputs, s_dets, Y26_MAX_DET);
        const uint64_t t3 = pmu_get_systick_Count();

        /* 4. masks (segment) -- for the survivors only.  Kept without a display too:
         * coef @ proto + sigmoid + upsample + crop is what mask_ms has to measure; painting
         * the result into the frame buffer costs next to nothing on top. */
        uint64_t t4 = t3;
#if Y26_TASK == Y26_TASK_SEGMENT
        for (int i = 0; i < n; i++) {
            post.MaskProbabilities(outputs, s_dets[i], s_maskProb);
            y26::OverlayMask(frame, Y26_CAMERA_W, Y26_CAMERA_H, post, s_dets[i], s_maskProb, lb,
                             y26::ClassColor(s_dets[i].cls), maskBits);
        }
        t4 = pmu_get_systick_Count();
#endif

        /* 5. boxes + labels (only someone looking at the LCD needs them) */
#if Y26_USE_DISPLAY
        for (int i = 0; i < n; i++) {
            float x1, y1, x2, y2;
            y26::ToFrame(s_dets[i], lb, Y26_CAMERA_W, Y26_CAMERA_H, &x1, &y1, &x2, &y2);
            const uint16_t color = y26::ClassColor(s_dets[i].cls);
            y26::DrawRect(frame, Y26_CAMERA_W, Y26_CAMERA_H, (int)x1, (int)y1, (int)x2 - 1,
                          (int)y2 - 1, color, 2);
            snprintf(text, sizeof(text), "%s %d", kY26Labels[s_dets[i].cls],
                     (int)(s_dets[i].score * 100.0f + 0.5f));
            y26::DrawText(frame, Y26_CAMERA_W, Y26_CAMERA_H, (int)x1, (int)y1 - 16 < 0 ? (int)y1 : (int)y1 - 16,
                          text, C_WHITE, color);
        }
#endif
        const uint64_t t5 = pmu_get_systick_Count();

        /* 6. display */
#if Y26_USE_DISPLAY
        S_DISP_RECT rect;
        rect.u32TopLeftX = 0;
        rect.u32TopLeftY = 0;
        rect.u32BottonRightX = Y26_CAMERA_W - 1;
        rect.u32BottonRightY = Y26_CAMERA_H - 1;
        Display_FillRect(frame, &rect, 1);
#endif
        const uint64_t t6 = pmu_get_systick_Count();

#if Y26_STREAM_EVERY > 0
        if (streamThis) {
            for (int i = 0; i < n; i++) {
                float x1, y1, x2, y2;
                y26::ToFrame(s_dets[i], lb, Y26_CAMERA_W, Y26_CAMERA_H, &x1, &y1, &x2, &y2);
                printf("[sd] seq=%lu cls=%d score=%.4f box=%.1f %.1f %.1f %.1f\n", (unsigned long)streamSeq,
                       s_dets[i].cls, (double)s_dets[i].score, (double)x1, (double)y1, (double)x2, (double)y2);
            }
#if Y26_TASK == Y26_TASK_SEGMENT
            if (n > 0) {                    /* no detection, no mask: saves ~0.14 s of UART */
                printf("[sm] seq=%lu w=%d h=%d ", (unsigned long)streamSeq, Y26_CAMERA_W, Y26_CAMERA_H);
                PrintBase64(s_streamMask, sizeof(s_streamMask));
                printf("\n");
            }
#endif
            printf("[se] seq=%lu inference_ms=%.2f end_to_end_ms=%.2f dets=%d\n", (unsigned long)streamSeq,
                   (double)CyclesToMs(t2 - t1), (double)CyclesToMs(t6 - t0), n);
            streamSeq++;
        }
#endif

        acc.pre += t1 - t0;
        acc.inf += t2 - t1;
        acc.post += t3 - t2;
        acc.mask += t4 - t3;
        acc.draw += t5 - t4;
        acc.disp += t6 - t5;
        acc.total += t6 - t0;
        acc.frames++;
        if ((uint32_t)post.LastCandidateCount() > acc.candidates_max)
            acc.candidates_max = (uint32_t)post.LastCandidateCount();
        if ((uint32_t)n > acc.dets_max)
            acc.dets_max = (uint32_t)n;
        if (post.LastRunOverflowed()) {     /* braces: info() expands to two printf calls */
            info("warning: more than %d candidates passed conf=%.2f; weakest dropped\n",
                 Y26_MAX_CANDIDATES, (double)thr.conf);
        }

        if (acc.frames == Y26_REPORT_EVERY_N) {
            const float f = (float)acc.frames;
            /* One line, grep-able, same field names as measurements/board.json */
            info("[perf] frames=%lu end_to_end_ms=%.2f preprocess_ms=%.2f inference_ms=%.2f "
                 "postprocess_ms=%.2f mask_ms=%.2f draw_ms=%.2f display_ms=%.2f "
                 "max_candidates=%lu max_dets=%lu\n",
                 (unsigned long)acc.frames, (double)(CyclesToMs(acc.total) / f),
                 (double)(CyclesToMs(acc.pre) / f), (double)(CyclesToMs(acc.inf) / f),
                 (double)(CyclesToMs(acc.post) / f), (double)(CyclesToMs(acc.mask) / f),
                 (double)(CyclesToMs(acc.draw) / f), (double)(CyclesToMs(acc.disp) / f),
                 (unsigned long)acc.candidates_max, (unsigned long)acc.dets_max);
#if Y26_USE_CAMERA
            info("[cam] timeouts=%lu luma_mean=%.1f luma_std=%.1f luma_min=%d luma_max=%d "
                 "mean_r=%.1f mean_g=%.1f mean_b=%.1f changed_pct=%.1f\n",
                 (unsigned long)s_camTimeouts, (double)cam.luma_mean, (double)cam.luma_std,
                 cam.luma_min, cam.luma_max, (double)cam.mean_r, (double)cam.mean_g,
                 (double)cam.mean_b, (double)cam.changed_pct);
#endif
#if Y26_PROFILE_NPU
            profiler.PrintProfilingResult();
#endif
#if Y26_OP_PROFILE
            y26::PrintOpProfile(acc.frames);
#endif
            for (int i = 0; i < n; i++) {
                float x1, y1, x2, y2;
                y26::ToFrame(s_dets[i], lb, Y26_CAMERA_W, Y26_CAMERA_H, &x1, &y1, &x2, &y2);
                info("  det %d: %s %.3f [%.1f %.1f %.1f %.1f]\n", i, kY26Labels[s_dets[i].cls],
                     (double)s_dets[i].score, (double)x1, (double)y1, (double)x2, (double)y2);
            }
#if Y26_USE_DISPLAY
            const float e2e = CyclesToMs(acc.total) / f;
            snprintf(text, sizeof(text), "%.1f fps  inf %.1f ms  e2e %.1f ms  ",
                     (double)(1000.0f / e2e), (double)(CyclesToMs(acc.inf) / f), (double)e2e);
            Display_PutText(text, strlen(text), 0, Y26_CAMERA_H, C_BLUE, C_WHITE, false, 1);
#endif
            memset(&acc, 0, sizeof(acc));
        }

#if Y26_USE_CAMERA
#if (Y26_NUM_FRAMEBUF == 2)
        if (ImageSensor_WaitCaptureDone() != 0)
            s_camTimeouts++;
        ready = 1 - ready;
#else
        ImageSensor_TriggerCapture((uint32_t)&s_frame[0][0]);
        if (ImageSensor_WaitCaptureDone() != 0)
            s_camTimeouts++;
#endif
#else
        /* restore the still frame the masks / boxes were drawn on */
        LoadStillFrame(&s_frame[0][0]);
#endif
    }

    return 0;
}
