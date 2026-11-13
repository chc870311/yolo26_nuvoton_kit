/**
 * @file  yolo26_preprocess.hpp
 * @brief Camera frame (RGB565) -> letterboxed, quantised int8 model input.
 *
 * Matches the PC references: letterbox with grey 114 padding, RGB order, x/255, then
 * quantise with the input tensor's (scale, zero_point).  For these models that is
 * scale = 1/255, zp = -128, i.e. int8 = uint8 - 128 exactly.
 *
 * The Nuvoton YOLOv8 sample stretches the frame to the model size instead of
 * letterboxing; the accuracy in the manifests was measured with letterboxing, so we keep it.
 * With a 320x240 frame and a 320x320 model the ratio is exactly 1: no resampling at all,
 * just 40 grey rows above and below.
 *
 * Order matters for anyone simulating the board on a PC: the camera quantises to RGB565
 * FIRST; every image pixel is expanded from 5/6 bits (bit replication, Unpack565) before
 * any resizing, and the 114 padding is written in 8-bit afterwards, never quantised.  So a
 * PC model of the board does the RGB565 round trip on the camera frame, before resize and
 * letterbox -- doing it after the letterbox also quantises the 114 border and gives a
 * different (softer) input than the board's.
 */
#ifndef YOLO26_PREPROCESS_HPP
#define YOLO26_PREPROCESS_HPP

#include <stdint.h>

#include "yolo26_spec.hpp"

namespace y26 {

/**
 * @param frame        RGB565 pixels, frame_w * frame_h, row-major
 * @param dst          model input tensor, model_w * model_h * 3 int8 (NHWC)
 * @param byteswap     true if the camera delivers byte-swapped RGB565
 */
void LetterboxRGB565ToInt8(const uint16_t *frame, int frame_w, int frame_h,
                           int8_t *dst, int model_w, int model_h,
                           float in_scale, int32_t in_zero_point,
                           const Letterbox &lb, bool byteswap);

} /* namespace y26 */

#endif /* YOLO26_PREPROCESS_HPP */
