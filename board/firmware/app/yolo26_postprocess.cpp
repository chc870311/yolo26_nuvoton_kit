/**
 * @file  yolo26_postprocess.cpp
 * @brief See yolo26_postprocess.hpp. Every step is annotated with the line of the PC
 *        reference it reproduces, so a mismatch can be traced to one place.
 */
#include "yolo26_postprocess.hpp"

#include <math.h>
#include <algorithm>

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
#include <arm_mve.h>
#endif

namespace y26 {

static inline float Sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/* max of n >= 1 int8 values.  Helium from 16 values on (16 per instruction, the tail
 * predicated); below that, e.g. one-class hair, the plain loop, which costs nothing at n = 1. */
static inline int8_t MaxS8(const int8_t *v, int n)
{
#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
    if (n >= 16) {
        int8x16_t acc = vld1q_s8(v);
        int k = 16;
        for (; k + 16 <= n; k += 16)
            acc = vmaxq_s8(acc, vld1q_s8(v + k));
        if (k < n) {
            const mve_pred16_t p = vctp8q((uint32_t)(n - k));
            acc = vmaxq_m_s8(acc, acc, vldrbq_z_s8(v + k, p), p);
        }
        return vmaxvq_s8(-128, acc);
    }
#endif
    int8_t m = v[0];
    for (int k = 1; k < n; k++)
        if (v[k] > m) m = v[k];
    return m;
}

/* NMS order: score descending, then level, then anchor (i.e. decode order) */
static inline bool Before(const Detection &a, const Detection &b)
{
    if (a.score != b.score)
        return a.score > b.score;
    if (a.level != b.level)
        return a.level < b.level;
    return a.anchor < b.anchor;
}

PostProcess::PostProcess(const ModelSpec &spec, const Thresholds &thr, Detection *cand_buf, int cand_cap)
    : m_spec(spec), m_thr(thr), m_cand(cand_buf), m_candCap(cand_cap), m_candCount(0),
      m_lastCandidates(0), m_overflow(false)
{
    SetThresholds(thr);
}

void PostProcess::SetThresholds(const Thresholds &thr)
{
    m_thr = thr;

    /* sigmoid is monotonic, so "sigmoid(logit) > conf" is "logit > log(conf/(1-conf))", and
     * logit = (q - zp) * scale.  Pre-filter on the raw int8 value with one step of margin;
     * the exact float test is applied afterwards, so the margin only costs a few sigmoids
     * and never changes which anchors pass. */
    float conf = thr.conf;
    if (conf < 1e-6f) conf = 1e-6f;
    if (conf > 1.0f - 1e-6f) conf = 1.0f - 1e-6f;
    const float logit_thr = logf(conf / (1.0f - conf));

    for (int l = 0; l < m_spec.num_levels; l++) {
        const TensorSpec &c = m_spec.levels[l].cls;
        int32_t q = (int32_t)floorf(logit_thr / c.scale + (float)c.zero_point) - 1;
        if (q < -129) q = -129;
        if (q > 127) q = 127;
        m_clsQThr[l] = q;
    }

    /* single-output head: the scores are already probabilities, (q - zp) * scale > conf */
    m_decQThr = 127;
    if (m_spec.decoded.index >= 0) {
        int32_t q = (int32_t)floorf(thr.conf / m_spec.decoded.scale + (float)m_spec.decoded.zero_point) - 1;
        if (q < -129) q = -129;
        if (q > 127) q = 127;
        m_decQThr = q;
    }
}

/* Stock ultralytics single-output head, [1, 4+nc, A] channel-major.  Reference: ultralytics
 * non_max_suppression(multi_label=False) -- best class per anchor (first maximum), keep if
 * score > conf, boxes cx cy w h scaled by the input size -- then the same NMS as below.
 * Scanned in blocks of anchors so every class row is read contiguously. */
void PostProcess::CollectDecoded(const int8_t *const *outputs)
{
    const TensorSpec &t = m_spec.decoded;
    const int8_t *q = outputs[t.index];
    const int A = t.dims[2];
    const int nc = m_spec.num_classes;
    const float s = t.scale;
    const int32_t zp = t.zero_point;
    const float iw = (float)m_spec.input_w;
    const float ih = (float)m_spec.input_h;
    enum { kBlock = 256 };
    int8_t best_q[kBlock];
    uint8_t best_k[kBlock];

    for (int a0 = 0; a0 < A; a0 += kBlock) {
        const int n = (A - a0 < kBlock) ? A - a0 : kBlock;
        const int8_t *row = q + (size_t)4 * A + a0;
        for (int i = 0; i < n; i++) {
            best_q[i] = row[i];
            best_k[i] = 0;
        }
        for (int k = 1; k < nc; k++) {
            row = q + (size_t)(4 + k) * A + a0;
            for (int i = 0; i < n; i++) {
                if (row[i] > best_q[i]) {
                    best_q[i] = row[i];
                    best_k[i] = (uint8_t)k;
                }
            }
        }
        for (int i = 0; i < n; i++) {
            if ((int32_t)best_q[i] <= m_decQThr)
                continue;
            const float p = (float)((int32_t)best_q[i] - zp) * s;
            if (!(p > m_thr.conf))
                continue;
            const int a = a0 + i;
            const float cx = (float)((int32_t)q[a] - zp) * s * iw;
            const float cy = (float)((int32_t)q[A + a] - zp) * s * ih;
            const float w = (float)((int32_t)q[2 * A + a] - zp) * s * iw;
            const float h = (float)((int32_t)q[3 * A + a] - zp) * s * ih;
            Detection d;
            d.x1 = cx - w / 2.0f;
            d.y1 = cy - h / 2.0f;
            d.x2 = cx + w / 2.0f;
            d.y2 = cy + h / 2.0f;
            d.score = p;
            d.cls = best_k[i];
            d.level = 0;
            d.anchor = a;
            AddCandidate(d);
        }
    }
}

void PostProcess::AddCandidate(const Detection &d)
{
    if (m_candCount < m_candCap) {
        m_cand[m_candCount++] = d;
        return;
    }
    /* Full: replace the weakest candidate if this one is better. Rare, and it keeps the
     * result identical to the reference whenever the survivors fit in max_det. */
    m_overflow = true;
    int worst = 0;
    for (int i = 1; i < m_candCount; i++)
        if (Before(m_cand[worst], m_cand[i])) worst = i;
    if (Before(d, m_cand[worst]))
        m_cand[worst] = d;
}

int PostProcess::Run(const int8_t *const *outputs, Detection *out, int max_out)
{
    m_candCount = 0;
    m_overflow = false;
    const int nc = m_spec.num_classes;

    if (m_spec.decoded.index >= 0)
        CollectDecoded(outputs);            /* num_levels is 0 for this head */

    for (int l = 0; l < m_spec.num_levels; l++) {
        const LevelSpec &L = m_spec.levels[l];
        const int8_t *box = outputs[L.box.index] + L.anchor_offset * 4;
        const int8_t *cls = outputs[L.cls.index] + L.anchor_offset * nc;
        const int anchors = L.grid_w * L.grid_h;
        const int32_t qthr = m_clsQThr[l];
        const float stride = (float)L.stride;

        for (int a = 0; a < anchors; a++) {
            const int8_t *c = cls + a * nc;

            /* best = p.argmax(1); conf = p[best]   (first maximum, like numpy).
             * Most anchors fail the threshold: take the maximum first and look for its
             * (first) index only when it passes. */
            const int8_t bq = MaxS8(c, nc);
            if ((int32_t)bq <= qthr)
                continue;
            int best = 0;
            while (c[best] != bq)
                best++;

            /* p = 1/(1+exp(-c)) on the dequantised logit; keep if conf > thr */
            const float p = Sigmoid((float)((int32_t)bq - L.cls.zero_point) * L.cls.scale);
            if (!(p > m_thr.conf))
                continue;

            /* ltrb in stride units, dequantised with the BOX tensor's own (scale, zp) */
            const int8_t *b = box + a * 4;
            const float lt_l = (float)((int32_t)b[0] - L.box.zero_point) * L.box.scale;
            const float lt_t = (float)((int32_t)b[1] - L.box.zero_point) * L.box.scale;
            const float rb_r = (float)((int32_t)b[2] - L.box.zero_point) * L.box.scale;
            const float rb_b = (float)((int32_t)b[3] - L.box.zero_point) * L.box.scale;

            /* anchors at cell centres; x1y1 = anc - lt, x2y2 = anc + rb, times stride */
            const float ax = (float)(a % L.grid_w) + 0.5f;
            const float ay = (float)(a / L.grid_w) + 0.5f;

            Detection d;
            d.x1 = (ax - lt_l) * stride;
            d.y1 = (ay - lt_t) * stride;
            d.x2 = (ax + rb_r) * stride;
            d.y2 = (ay + rb_b) * stride;
            d.score = p;
            d.cls = best;
            d.level = (int16_t)l;
            d.anchor = a;
            AddCandidate(d);
        }
    }
    m_lastCandidates = m_candCount;

    /* order = scores.argsort()[::-1] -- with ties (common, scores come from int8 logits)
     * broken by level, then anchor, so the result is deterministic and independent of
     * buffer replacement on overflow.  numpy's default argsort breaks ties arbitrarily,
     * which is the only place the PC reference and the board may legitimately differ.
     * Insertion sort: no heap, n is small. */
    for (int i = 1; i < m_candCount; i++) {
        const Detection key = m_cand[i];
        int j = i - 1;
        while (j >= 0 && Before(key, m_cand[j])) {
            m_cand[j + 1] = m_cand[j];
            j--;
        }
        m_cand[j + 1] = key;
    }

    /* Greedy NMS: suppress iou > thr (keep iou <= thr).  Class-aware unless agnostic --
     * eval_tflite.py and eval_seg_coco_int8.py do class-aware via a per-class coordinate
     * offset, which is the same thing; postprocess_reference.py (one-class hair) is agnostic. */
    int limit = max_out < m_thr.max_det ? max_out : m_thr.max_det;
    int kept = 0;
    for (int i = 0; i < m_candCount && kept < limit; i++) {
        const Detection &di = m_cand[i];
        if (di.score < 0.0f)
            continue;                       /* suppressed */
        out[kept++] = di;

        const float area_i = (di.x2 - di.x1) * (di.y2 - di.y1);
        for (int j = i + 1; j < m_candCount; j++) {
            Detection &dj = m_cand[j];
            if (dj.score < 0.0f)
                continue;
            if (!m_thr.class_agnostic_nms && dj.cls != di.cls)
                continue;
            const float xx1 = std::max(di.x1, dj.x1);
            const float yy1 = std::max(di.y1, dj.y1);
            const float xx2 = std::min(di.x2, dj.x2);
            const float yy2 = std::min(di.y2, dj.y2);
            const float w = std::max(xx2 - xx1, 0.0f);
            const float h = std::max(yy2 - yy1, 0.0f);
            const float inter = w * h;
            const float area_j = (dj.x2 - dj.x1) * (dj.y2 - dj.y1);
            const float iou = inter / (area_i + area_j - inter + 1e-9f);
            if (iou > m_thr.iou)
                dj.score = -1.0f;
        }
    }
    return kept;
}

void PostProcess::MaskProbabilities(const int8_t *const *outputs, const Detection &d, float *prob) const
{
    const LevelSpec &L = m_spec.levels[d.level];
    const int nm = m_spec.num_masks;
    const int8_t *cq = outputs[L.coef.index] + (L.anchor_offset + d.anchor) * nm;

    /* coef dequantised with the coef tensor's own (scale, zp) */
    float coef[64];
    float coef_sum = 0.0f;
    for (int c = 0; c < nm; c++) {
        coef[c] = (float)((int32_t)cq[c] - L.coef.zero_point) * L.coef.scale;
        coef_sum += coef[c];
    }

    /* logits = proto(ph*pw, nm) @ coef ; proto dequantised per element:
     *   sum_c (q - zp) * s * coef_c  =  s * (sum_c q * coef_c  -  zp * sum_c coef_c) */
    const int8_t *pq = outputs[m_spec.proto.index];
    const float ps = m_spec.proto.scale;
    const float pzp_sum = (float)m_spec.proto.zero_point * coef_sum;
    const int npix = m_spec.proto_h * m_spec.proto_w;

    for (int p = 0; p < npix; p++) {
        const int8_t *v = pq + p * nm;
        float acc = 0.0f;
        for (int c = 0; c < nm; c++)
            acc += (float)v[c] * coef[c];
        prob[p] = Sigmoid(ps * (acc - pzp_sum));
    }
}

float PostProcess::UpsampledAt(const float *prob, int x, int y) const
{
    const int pw = m_spec.proto_w;
    const int ph = m_spec.proto_h;

    /* cv2 INTER_LINEAR: src = (dst + 0.5) * scale - 0.5, floor, clamp with zero weight */
    float fx = ((float)x + 0.5f) * ((float)pw / (float)m_spec.input_w) - 0.5f;
    int sx = (int)floorf(fx);
    fx -= (float)sx;
    if (sx < 0) { fx = 0.0f; sx = 0; }
    if (sx >= pw - 1) { fx = 0.0f; sx = pw - 1; }

    float fy = ((float)y + 0.5f) * ((float)ph / (float)m_spec.input_h) - 0.5f;
    int sy = (int)floorf(fy);
    fy -= (float)sy;
    if (sy < 0) { fy = 0.0f; sy = 0; }
    if (sy >= ph - 1) { fy = 0.0f; sy = ph - 1; }

    const int sx1 = (sx + 1 < pw) ? sx + 1 : sx;
    const int sy1 = (sy + 1 < ph) ? sy + 1 : sy;
    const float v00 = prob[sy * pw + sx], v01 = prob[sy * pw + sx1];
    const float v10 = prob[sy1 * pw + sx], v11 = prob[sy1 * pw + sx1];
    const float top = v00 * (1.0f - fx) + v01 * fx;
    const float bot = v10 * (1.0f - fx) + v11 * fx;
    return top * (1.0f - fy) + bot * fy;
}

bool PostProcess::InsideCrop(const Detection &d, int x, int y) const
{
    /* cx1, cy1 = max(int(bx1), 0), max(int(by1), 0)
     * cx2, cy2 = min(int(ceil(bx2)), W), min(int(ceil(by2)), H)  ; crop[cy1:cy2, cx1:cx2] */
    int cx1 = (int)d.x1; if (cx1 < 0) cx1 = 0;
    int cy1 = (int)d.y1; if (cy1 < 0) cy1 = 0;
    int cx2 = (int)ceilf(d.x2); if (cx2 > m_spec.input_w) cx2 = m_spec.input_w;
    int cy2 = (int)ceilf(d.y2); if (cy2 > m_spec.input_h) cy2 = m_spec.input_h;
    return x >= cx1 && x < cx2 && y >= cy1 && y < cy2;
}

Letterbox ComputeLetterbox(int frame_w, int frame_h, int model_w, int model_h)
{
    /* letterbox(): r = min(new/h, new/w); nh, nw = round(h*r), round(w*r);
     * top = round(dh - 0.1), left = round(dw - 0.1) */
    Letterbox lb;
    const float rw = (float)model_w / (float)frame_w;
    const float rh = (float)model_h / (float)frame_h;
    lb.ratio = rw < rh ? rw : rh;
    lb.resized_w = (int)lroundf((float)frame_w * lb.ratio);
    lb.resized_h = (int)lroundf((float)frame_h * lb.ratio);
    const float dw = (float)(model_w - lb.resized_w) / 2.0f;
    const float dh = (float)(model_h - lb.resized_h) / 2.0f;
    lb.pad_x = (int)lroundf(dw - 0.1f);
    lb.pad_y = (int)lroundf(dh - 0.1f);
    return lb;
}

void ToFrame(const Detection &d, const Letterbox &lb, int frame_w, int frame_h,
             float *x1, float *y1, float *x2, float *y2)
{
    float a = (d.x1 - (float)lb.pad_x) / lb.ratio;
    float b = (d.y1 - (float)lb.pad_y) / lb.ratio;
    float c = (d.x2 - (float)lb.pad_x) / lb.ratio;
    float e = (d.y2 - (float)lb.pad_y) / lb.ratio;
    *x1 = a < 0.0f ? 0.0f : (a > (float)frame_w ? (float)frame_w : a);
    *y1 = b < 0.0f ? 0.0f : (b > (float)frame_h ? (float)frame_h : b);
    *x2 = c < 0.0f ? 0.0f : (c > (float)frame_w ? (float)frame_w : c);
    *y2 = e < 0.0f ? 0.0f : (e > (float)frame_h ? (float)frame_h : e);
}

} /* namespace y26 */
