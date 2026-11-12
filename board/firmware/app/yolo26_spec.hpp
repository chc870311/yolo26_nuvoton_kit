/**
 * @file  yolo26_spec.hpp
 * @brief Plain-data description of a YOLO26 (reg_max=1, one2many head) INT8 model.
 *
 * The values are filled in by gen_project.py into generated/model_config.hpp, read from
 * the model's manifest.json AND cross-checked against the .tflite flatbuffer itself.
 * main.cpp re-checks them against the live TFLM output tensors at boot, so a table that
 * drifted from the model stops the board instead of producing silently wrong boxes.
 *
 * Nothing in this header depends on TFLM or the BSP, so the post-processing can be
 * compiled and tested on a PC (tests/host).
 */
#ifndef YOLO26_SPEC_HPP
#define YOLO26_SPEC_HPP

#include <stdint.h>

namespace y26 {

struct TensorSpec {
    int32_t index;          /* model output index; -1 = not present */
    float   scale;
    int32_t zero_point;
    int32_t dims[4];        /* as stored in the tflite, unused dims = 0 */
    int32_t rank;
};

struct LevelSpec {
    int32_t stride;         /* 8, 16, 32 */
    int32_t grid_w;
    int32_t grid_h;
    TensorSpec box;         /* [1, grid_h*grid_w, 4]   ltrb in stride units */
    TensorSpec cls;         /* [1, grid_h*grid_w, nc]  raw logits */
    TensorSpec coef;        /* [1, grid_h*grid_w, nm]  segment only */
    int32_t anchor_offset;  /* this level's first row in box/cls/coef: 0 when each level has
                             * its own tensors, P3/P4/P5 offsets when the model concatenates
                             * the levels into one tensor per branch */
};

enum Task { kTaskDetect = 0, kTaskSegment = 1 };

constexpr int kMaxLevels = 3;

struct ModelSpec {
    Task       task;
    int32_t    num_classes;
    int32_t    input_w;
    int32_t    input_h;
    float      input_scale;
    int32_t    input_zero_point;
    int32_t    num_outputs;
    int32_t    num_levels;
    LevelSpec  levels[kMaxLevels];
    TensorSpec proto;       /* [1, ph, pw, nm]  segment only */
    int32_t    proto_h;
    int32_t    proto_w;
    int32_t    num_masks;   /* nm */
    TensorSpec decoded;     /* [1, 4+nc, anchors] stock ultralytics single-output head (decoded
                             * cx cy w h / input size + sigmoid'd scores, one scale); detect only.
                             * index -1 = the model uses the per-level tensors above */
};

struct Thresholds {
    float   conf;           /* score threshold on sigmoid(logit) */
    float   iou;            /* NMS IoU threshold */
    int32_t max_det;        /* detections kept after NMS */
    bool    class_agnostic_nms;
};

/* One detection, in MODEL INPUT pixel coordinates (letterboxed space). */
struct Detection {
    float   x1, y1, x2, y2;
    float   score;
    int32_t cls;
    int16_t level;          /* which pyramid level it came from */
    int32_t anchor;         /* anchor index inside that level (for the mask coefficients) */
};

/* Letterbox geometry: model = frame * ratio + pad. */
struct Letterbox {
    float   ratio;
    int32_t pad_x;
    int32_t pad_y;
    int32_t resized_w;
    int32_t resized_h;
};

} /* namespace y26 */

#endif /* YOLO26_SPEC_HPP */
