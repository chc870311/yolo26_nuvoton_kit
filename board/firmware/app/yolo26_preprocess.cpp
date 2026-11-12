/**
 * @file  yolo26_preprocess.cpp
 */
#include "yolo26_preprocess.hpp"

#include <math.h>
#include <string.h>

namespace y26 {

static const uint8_t kPadValue = 114;   /* letterbox(color=114) */

static inline void Unpack565(uint16_t px, bool byteswap, uint8_t *r, uint8_t *g, uint8_t *b)
{
    if (byteswap)
        px = (uint16_t)((px >> 8) | (px << 8));
    const uint8_t r5 = (uint8_t)((px >> 11) & 0x1F);
    const uint8_t g6 = (uint8_t)((px >> 5) & 0x3F);
    const uint8_t b5 = (uint8_t)(px & 0x1F);
    *r = (uint8_t)((r5 << 3) | (r5 >> 2));
    *g = (uint8_t)((g6 << 2) | (g6 >> 4));
    *b = (uint8_t)((b5 << 3) | (b5 >> 2));
}

void LetterboxRGB565ToInt8(const uint16_t *frame, int frame_w, int frame_h,
                           int8_t *dst, int model_w, int model_h,
                           float in_scale, int32_t in_zero_point,
                           const Letterbox &lb, bool byteswap)
{
    /* uint8 -> int8 lookup: q = clip(round(v/255/scale + zp), -128, 127).
     * For scale = 1/255, zp = -128 this is exactly v - 128. */
    int8_t lut[256];
    for (int v = 0; v < 256; v++) {
        float q = roundf(((float)v / 255.0f) / in_scale + (float)in_zero_point);
        if (q < -128.0f) q = -128.0f;
        if (q > 127.0f) q = 127.0f;
        lut[v] = (int8_t)q;
    }

    /* grey padding everywhere first, then the resized frame on top */
    memset(dst, lut[kPadValue], (size_t)model_w * model_h * 3);

    const int rw = lb.resized_w;
    const int rh = lb.resized_h;

    if (rw == frame_w && rh == frame_h) {
        /* ratio 1: straight copy (the 320x240 -> 320x320 case) */
        for (int y = 0; y < frame_h; y++) {
            const uint16_t *src = frame + (size_t)y * frame_w;
            int8_t *d = dst + ((size_t)(y + lb.pad_y) * model_w + lb.pad_x) * 3;
            for (int x = 0; x < frame_w; x++) {
                uint8_t r, g, b;
                Unpack565(src[x], byteswap, &r, &g, &b);
                d[0] = lut[r];
                d[1] = lut[g];
                d[2] = lut[b];
                d += 3;
            }
        }
        return;
    }

    /* General case: bilinear resize with cv2's half-pixel convention. */
    const float sx_scale = (float)frame_w / (float)rw;
    const float sy_scale = (float)frame_h / (float)rh;
    for (int y = 0; y < rh; y++) {
        float fy = ((float)y + 0.5f) * sy_scale - 0.5f;
        int y0 = (int)floorf(fy);
        fy -= (float)y0;
        if (y0 < 0) { y0 = 0; fy = 0.0f; }
        if (y0 >= frame_h - 1) { y0 = frame_h - 1; fy = 0.0f; }
        const int y1 = (y0 + 1 < frame_h) ? y0 + 1 : y0;

        int8_t *d = dst + ((size_t)(y + lb.pad_y) * model_w + lb.pad_x) * 3;
        for (int x = 0; x < rw; x++) {
            float fx = ((float)x + 0.5f) * sx_scale - 0.5f;
            int x0 = (int)floorf(fx);
            fx -= (float)x0;
            if (x0 < 0) { x0 = 0; fx = 0.0f; }
            if (x0 >= frame_w - 1) { x0 = frame_w - 1; fx = 0.0f; }
            const int x1 = (x0 + 1 < frame_w) ? x0 + 1 : x0;

            uint8_t c00[3], c01[3], c10[3], c11[3];
            Unpack565(frame[(size_t)y0 * frame_w + x0], byteswap, &c00[0], &c00[1], &c00[2]);
            Unpack565(frame[(size_t)y0 * frame_w + x1], byteswap, &c01[0], &c01[1], &c01[2]);
            Unpack565(frame[(size_t)y1 * frame_w + x0], byteswap, &c10[0], &c10[1], &c10[2]);
            Unpack565(frame[(size_t)y1 * frame_w + x1], byteswap, &c11[0], &c11[1], &c11[2]);
            for (int ch = 0; ch < 3; ch++) {
                const float top = c00[ch] * (1.0f - fx) + c01[ch] * fx;
                const float bot = c10[ch] * (1.0f - fx) + c11[ch] * fx;
                int v = (int)lroundf(top * (1.0f - fy) + bot * fy);
                if (v < 0) v = 0;
                if (v > 255) v = 255;
                d[ch] = lut[v];
            }
            d += 3;
        }
    }
}

} /* namespace y26 */
