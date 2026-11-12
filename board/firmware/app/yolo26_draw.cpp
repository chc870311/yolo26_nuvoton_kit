/**
 * @file  yolo26_draw.cpp
 */
#include "yolo26_draw.hpp"

#include <math.h>

extern "C" uint8_t Font8x16[];   /* vendor/nuvoton/Device/Display/Font8_16.c */

namespace y26 {

static const uint16_t kPalette[] = {
    0xF800, /* red     */ 0x07E0, /* green  */ 0x001F, /* blue    */ 0xFFE0, /* yellow */
    0xF81F, /* magenta */ 0x07FF, /* cyan   */ 0xFC00, /* orange  */ 0x841F, /* violet */
};

uint16_t ClassColor(int cls)
{
    return kPalette[(unsigned)cls % (sizeof(kPalette) / sizeof(kPalette[0]))];
}

static inline void Put(uint16_t *fb, int fw, int fh, int x, int y, uint16_t c)
{
    if ((unsigned)x < (unsigned)fw && (unsigned)y < (unsigned)fh)
        fb[y * fw + x] = c;
}

void DrawRect(uint16_t *fb, int fw, int fh, int x1, int y1, int x2, int y2,
              uint16_t color, int thickness)
{
    for (int t = 0; t < thickness; t++) {
        for (int x = x1; x <= x2; x++) {
            Put(fb, fw, fh, x, y1 + t, color);
            Put(fb, fw, fh, x, y2 - t, color);
        }
        for (int y = y1; y <= y2; y++) {
            Put(fb, fw, fh, x1 + t, y, color);
            Put(fb, fw, fh, x2 - t, y, color);
        }
    }
}

void DrawText(uint16_t *fb, int fw, int fh, int x, int y, const char *text,
              uint16_t fg, uint16_t bg)
{
    for (; *text; text++, x += 8) {
        const uint8_t *glyph = &Font8x16[(uint8_t)*text * 16];
        for (int row = 0; row < 16; row++) {
            const uint8_t bits = glyph[row];
            for (int col = 0; col < 8; col++)
                Put(fb, fw, fh, x + col, y + row, (bits & (0x80 >> col)) ? fg : bg);
        }
    }
}

static inline uint16_t Blend50(uint16_t a, uint16_t b)
{
    /* average two RGB565 pixels per channel */
    return (uint16_t)(((a & 0xF7DE) >> 1) + ((b & 0xF7DE) >> 1));
}

int OverlayMask(uint16_t *fb, int fw, int fh, const PostProcess &pp, const Detection &d,
                const float *prob, const Letterbox &lb, uint16_t color, uint8_t *bits)
{
    float fx1, fy1, fx2, fy2;
    ToFrame(d, lb, fw, fh, &fx1, &fy1, &fx2, &fy2);
    const int x_begin = (int)fx1, x_end = (int)ceilf(fx2);
    const int y_begin = (int)fy1, y_end = (int)ceilf(fy2);
    int painted = 0;

    for (int y = y_begin; y < y_end && y < fh; y++) {
        /* frame pixel centre -> model pixel (exact identity + pad when ratio == 1) */
        const int my = (int)floorf(((float)y + 0.5f) * lb.ratio) + lb.pad_y;
        for (int x = x_begin; x < x_end && x < fw; x++) {
            const int mx = (int)floorf(((float)x + 0.5f) * lb.ratio) + lb.pad_x;
            if (!pp.InsideCrop(d, mx, my))
                continue;
            if (pp.UpsampledAt(prob, mx, my) > 0.5f) {
                fb[y * fw + x] = Blend50(fb[y * fw + x], color);
                if (bits)
                    bits[(y * fw + x) >> 3] |= (uint8_t)(1u << ((y * fw + x) & 7));
                painted++;
            }
        }
    }
    return painted;
}

void AccumulateMaskUnion(uint8_t *union_mask, const PostProcess &pp, const Detection &d,
                         const float *prob)
{
    const ModelSpec &s = pp.Spec();
    for (int y = 0; y < s.input_h; y++)
        for (int x = 0; x < s.input_w; x++)
            if (pp.InsideCrop(d, x, y) && pp.UpsampledAt(prob, x, y) > 0.5f)
                union_mask[y * s.input_w + x] = 1;
}

} /* namespace y26 */
