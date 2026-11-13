/**
 * @file  yolo26_postprocess.hpp
 * @brief YOLO26 detect / segment post-processing for the Cortex-M55.
 *
 * Behaviour follows the PC INT8 reference post-processing exactly, because the accuracy
 * in every manifest was measured with it:
 *   detect : kit detect/scripts/eval_tflite.py (same decode: ltrb x stride, anchors at
 *            cell centres +0.5, class-aware NMS)
 *   segment: kit seg/scripts/eval_seg_int8.py (the same box decode and NMS, plus the mask
 *            head: sigmoid(coef @ proto), upsample, crop to the box, threshold 0.5 -- and
 *            for survivors only, which is why proto @ coef is kept out of the NPU graph)
 *
 * YOLO26 differences from the Nuvoton YOLOv8 sample (all silent if done wrong):
 *   - reg_max = 1: the box branch is 4 raw ltrb distances, NO DFL softmax
 *   - distances are in stride units; anchors are cell centres (col+0.5, row+0.5)
 *   - class outputs are raw logits (sigmoid not in the graph)
 *   - the one2many head is exported, so NMS IS required
 *   - each of the 6 / 10 outputs has its own scale / zero_point
 */
#ifndef YOLO26_POSTPROCESS_HPP
#define YOLO26_POSTPROCESS_HPP

#include "yolo26_spec.hpp"

namespace y26 {

class PostProcess {
public:
    /**
     * @param cand_buf  caller-owned workspace for pre-NMS candidates (place it in a large
     *                  SRAM section on the board; DTCM is small)
     * @param cand_cap  its capacity; when more anchors pass the threshold than fit, the
     *                  lowest-scoring ones are dropped
     */
    PostProcess(const ModelSpec &spec, const Thresholds &thr, Detection *cand_buf, int cand_cap);

    /**
     * Decode + threshold + NMS.
     * @param outputs  outputs[i] = raw int8 data of model output i
     * @param out      receives up to min(max_out, thr.max_det) detections, best first,
     *                 in model-input (letterboxed) pixel coordinates
     * @return number of detections written
     */
    int Run(const int8_t *const *outputs, Detection *out, int max_out);

    /** Number of anchors that passed the score threshold in the last Run (before NMS). */
    int LastCandidateCount() const { return m_lastCandidates; }
    /** True when the last Run had more candidates than cand_cap. */
    bool LastRunOverflowed() const { return m_overflow; }

    /**
     * Segment only: sigmoid(coef . proto) for one detection, at proto resolution.
     * @param prob  receives proto_h * proto_w floats, row-major
     */
    void MaskProbabilities(const int8_t *const *outputs, const Detection &d, float *prob) const;

    /**
     * Probability at model pixel (x, y) after upsampling proto -> model input size the way
     * cv2.resize(INTER_LINEAR) does it (half-pixel centres, clamped borders).
     * The reference thresholds this value at > 0.5.
     */
    float UpsampledAt(const float *prob, int x, int y) const;

    /** Reference crop rule: is model pixel (x, y) inside the detection's box? */
    bool InsideCrop(const Detection &d, int x, int y) const;

    const ModelSpec &Spec() const { return m_spec; }
    void SetThresholds(const Thresholds &thr);

private:
    void AddCandidate(const Detection &d);
    void CollectDecoded(const int8_t *const *outputs);

    ModelSpec  m_spec;
    Thresholds m_thr;
    Detection *m_cand;
    int        m_candCap;
    int        m_candCount;
    int        m_lastCandidates;
    bool       m_overflow;
    int32_t    m_clsQThr[kMaxLevels];   /* int8 pre-filter: a logit must exceed this raw value */
    int32_t    m_decQThr;               /* the same for the single-output head's scores */
};

/** Letterbox geometry for a frame_w x frame_h camera frame into the model input. */
Letterbox ComputeLetterbox(int frame_w, int frame_h, int model_w, int model_h);

/** Map a model-space detection back to frame pixels (undo letterbox, clip to frame). */
void ToFrame(const Detection &d, const Letterbox &lb, int frame_w, int frame_h,
             float *x1, float *y1, float *x2, float *y2);

} /* namespace y26 */

#endif /* YOLO26_POSTPROCESS_HPP */
