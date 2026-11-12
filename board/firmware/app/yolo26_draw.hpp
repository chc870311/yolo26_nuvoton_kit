/**
 * @file  yolo26_draw.hpp
 * @brief Minimal RGB565 drawing (boxes, labels, mask overlay) straight into the camera
 *        frame buffer.  Replaces the OpenMV imlib calls of the Nuvoton sample so the
 *        firmware does not link omv.lib -- Flash is the tight budget on this board.
 */
#ifndef YOLO26_DRAW_HPP
#define YOLO26_DRAW_HPP

#include <stdint.h>

#include "yolo26_postprocess.hpp"

namespace y26 {

uint16_t ClassColor(int cls);

void DrawRect(uint16_t *fb, int fw, int fh, int x1, int y1, int x2, int y2,
              uint16_t color, int thickness);

/** 8x16 font (vendor Font8_16.c); text is clipped to the frame. */
void DrawText(uint16_t *fb, int fw, int fh, int x, int y, const char *text,
              uint16_t fg, uint16_t bg);

/**
 * Blend one detection's mask onto the frame, using exactly the reference rule:
 * upsampled probability > 0.5 AND inside the detection's crop, in model space.
 * @param prob  output of PostProcess::MaskProbabilities for this detection
 * @param bits  optional fw x fh bitmap (LSB first, row-major): painted pixels are set to 1
 *              (the live view sends it; one store per painted pixel)
 * @return number of frame pixels painted (the mask area, useful for logging)
 */
int OverlayMask(uint16_t *fb, int fw, int fh, const PostProcess &pp, const Detection &d,
                const float *prob, const Letterbox &lb, uint16_t color, uint8_t *bits = nullptr);

/** Same rule, accumulated into a model_w x model_h 0/1 map (host tests, board-vs-PC). */
void AccumulateMaskUnion(uint8_t *union_mask, const PostProcess &pp, const Detection &d,
                         const float *prob);

} /* namespace y26 */

#endif /* YOLO26_DRAW_HPP */
