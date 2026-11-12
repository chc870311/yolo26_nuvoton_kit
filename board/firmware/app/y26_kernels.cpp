/**
 * @file  y26_kernels.cpp
 * @brief See y26_kernels.hpp.  Correctness bar: tools/parity_check.py must stay bit-exact
 *        against the PC int8 model with the TFLite reference kernels.
 */
#include "y26_kernels.hpp"

#include <cstdio>
#include <cstring>

#include "model_config.hpp"     /* generated: Y26_FAST_KERNELS, Y26_OP_PROFILE */
#include "pmu_counter.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/schema/schema_generated.h"

extern "C" uint32_t SystemCoreClock;     /* system_M55M1.c */

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
#include <arm_mve.h>
#define Y26_MVE 1
#else
#define Y26_MVE 0
#endif

namespace y26 {
namespace {

/*------------------------------------------------------------------------------------------*/
/* shared helpers                                                                           */
/*------------------------------------------------------------------------------------------*/

/* out[c][r] = in[r][c] for one rows x cols int8 matrix.  Helium: gather 8 rows of one
 * column (16-bit offsets) and store them as 8 contiguous bytes -- the arena is
 * write-through, so byte-sized scattered stores are what made the scalar version slow. */
void Transpose2D(const int8_t *in, int8_t *out, int rows, int cols)
{
#if Y26_MVE
    if (cols <= 9000) {                         /* 7 * cols must fit the 16-bit offsets */
        const uint16x8_t offs = vmulq_n_u16(vidupq_n_u16(0u, 1), (uint16_t)cols);
        for (int c = 0; c < cols; c++) {
            const int8_t *src = in + c;
            int8_t *dst = out + (size_t)c * rows;
            for (int r = 0; r < rows; r += 8) {
                const mve_pred16_t p = vctp16q((uint32_t)(rows - r));
                vstrbq_p_s16(dst + r, vldrbq_gather_offset_z_s16(src + (size_t)r * cols, offs, p), p);
            }
        }
        return;
    }
#endif
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int r1 = r0 + 8 < rows ? r0 + 8 : rows;
        for (int c0 = 0; c0 < cols; c0 += 8) {
            const int c1 = c0 + 8 < cols ? c0 + 8 : cols;
            for (int r = r0; r < r1; r++) {
                const int8_t *src = in + (size_t)r * cols;
                for (int c = c0; c < c1; c++)
                    out[(size_t)c * rows + r] = src[c];
            }
        }
    }
}

/* sum(a[i] * b[i]) over k int8 values, exact in int32 */
inline int32_t DotS8(const int8_t *a, const int8_t *b, int k)
{
#if Y26_MVE
    int32_t acc = 0;
    for (; k > 0; k -= 16, a += 16, b += 16) {
        const mve_pred16_t p = vctp8q((uint32_t)k);
        acc = vmladavaq_p_s8(acc, vldrbq_z_s8(a, p), vldrbq_z_s8(b, p), p);
    }
    return acc;
#else
    int32_t acc = 0;
    for (int i = 0; i < k; i++)
        acc += (int32_t)a[i] * b[i];
    return acc;
#endif
}

inline int32_t SumS8(const int8_t *a, int k)
{
#if Y26_MVE
    int32_t s = 0;
    for (; k > 0; k -= 16, a += 16)
        s = vaddvaq_s8(s, vldrbq_z_s8(a, vctp8q((uint32_t)k)));
    return s;
#else
    int32_t s = 0;
    for (int i = 0; i < k; i++)
        s += a[i];
    return s;
#endif
}

#if Y26_MVE
/* tflite::MultiplyByQuantizedMultiplier on 4 lanes: gemmlowp's SaturatingRoundingDoubling-
 * HighMul is VQRDMULH, and RoundingDivideByPOT is the fixup + VRSHL sequence gemmlowp /
 * TFLite use on NEON.  Only used after VerifyRequant() has matched it against tflu.lib's
 * scalar function for the op's multiplier (tflu.lib could have been built with
 * TFLITE_SINGLE_ROUNDING, which rounds differently). */
inline int32x4_t RequantMve(int32x4_t x, int32_t multiplier, int shift)
{
    const int left = shift > 0 ? shift : 0, right = shift > 0 ? 0 : -shift;
    x = vshlq_s32(x, vdupq_n_s32(left));
    x = vqrdmulhq_n_s32(x, multiplier);
    const int32x4_t sh = vdupq_n_s32(-right);
    const int32x4_t fixup = vshrq_n_s32(vandq_s32(x, sh), 31);
    return vrshlq_s32(vqaddq_s32(x, fixup), sh);
}

bool VerifyRequant(int32_t multiplier, int shift)
{
    uint32_t seed = 0x12345678u ^ (uint32_t)multiplier;
    for (int i = 0; i < 4096; i += 4) {
        int32_t v[4], got[4];
        for (int j = 0; j < 4; j++) {
            seed = seed * 1664525u + 1013904223u;
            /* mostly the range a K<=128 int8 dot product reaches, plus some huge values */
            v[j] = (i & 64) ? (int32_t)seed : (int32_t)seed >> 9;
        }
        if (i == 0) {
            v[0] = 0; v[1] = -1; v[2] = 1 << 22; v[3] = -(1 << 22);
        }
        vst1q_s32(got, RequantMve(vld1q_s32(v), multiplier, shift));
        for (int j = 0; j < 4; j++)
            if (got[j] != tflite::MultiplyByQuantizedMultiplier(v[j], multiplier, shift))
                return false;
    }
    return true;
}
#endif

/*------------------------------------------------------------------------------------------*/
/* TRANSPOSE: batched 2-D transposes; anything else -> reference kernel                     */
/*------------------------------------------------------------------------------------------*/
TFLMRegistration s_refTranspose;

/* perm = [0..s-1, m..n-1, s..m-1]  <=>  out[b][C][R] = in[b][R][C], R = dims s..m-1,
 * C = dims m..n-1.  YOLO26: (0,3,1,2), (0,2,3,1), (0,1,3,2). */
bool PlanTranspose(const TfLiteIntArray *dims, const int32_t *perm, int n, int *b, int *r, int *c)
{
    int s = 0;
    while (s < n && perm[s] == s)
        s++;
    if (s >= n - 1)
        return false;
    const int m = perm[s];
    if (m <= s)
        return false;
    for (int i = 0; i < n - m; i++)
        if (perm[s + i] != m + i)
            return false;
    for (int i = 0; i < m - s; i++)
        if (perm[s + (n - m) + i] != s + i)
            return false;
    *b = *r = *c = 1;
    for (int i = 0; i < s; i++)
        *b *= dims->data[i];
    for (int i = s; i < m; i++)
        *r *= dims->data[i];
    for (int i = m; i < n; i++)
        *c *= dims->data[i];
    return true;
}

TfLiteStatus TransposeEval(TfLiteContext *context, TfLiteNode *node)
{
    const TfLiteEvalTensor *input = tflite::micro::GetEvalInput(context, node, 0);
    const TfLiteEvalTensor *perm = tflite::micro::GetEvalInput(context, node, 1);
    TfLiteEvalTensor *output = tflite::micro::GetEvalOutput(context, node, 0);
    int b, r, c;
    if (input->type == kTfLiteInt8 &&
        PlanTranspose(input->dims, perm->data.i32, input->dims->size, &b, &r, &c)) {
        const int8_t *in = input->data.int8;
        int8_t *out = output->data.int8;
        for (int i = 0; i < b; i++)
            Transpose2D(in + (size_t)i * r * c, out + (size_t)i * r * c, r, c);
        return kTfLiteOk;
    }
    return s_refTranspose.invoke(context, node);
}

/*------------------------------------------------------------------------------------------*/
/* BATCH_MATMUL: int8, no broadcasting, rank 2..4; anything else -> reference kernel        */
/*------------------------------------------------------------------------------------------*/
TFLMRegistration s_refBatchMatMul;

struct BmmData {
    void *ref;                  /* the reference kernel's user_data (fallback path) */
    bool fast;
    bool adj_x, adj_y;
    int batches, rows, depth, cols;
    int32_t multiplier;
    int shift;
    bool vec_requant;           /* RequantMve verified bit-exact for this multiplier */
    int32_t lhs_zp, rhs_zp, out_zp;
    int scratch_lhs, scratch_rhs, scratch_sums;   /* arena scratch buffer indices, -1 = none */
};

void *BmmInit(TfLiteContext *context, const char *buffer, size_t length)
{
    BmmData *d = static_cast<BmmData *>(context->AllocatePersistentBuffer(context, sizeof(BmmData)));
    if (d == nullptr)
        return nullptr;
    memset(d, 0, sizeof(*d));
    d->ref = s_refBatchMatMul.init ? s_refBatchMatMul.init(context, buffer, length) : nullptr;
    d->scratch_lhs = d->scratch_rhs = d->scratch_sums = -1;
    return d;
}

TfLiteStatus RefPrepare(TfLiteContext *context, TfLiteNode *node, BmmData *d)
{
    node->user_data = d->ref;
    const TfLiteStatus s = s_refBatchMatMul.prepare(context, node);
    node->user_data = d;
    return s;
}

TfLiteStatus BmmPrepare(TfLiteContext *context, TfLiteNode *node)
{
    BmmData *d = static_cast<BmmData *>(node->user_data);
    const auto *params = static_cast<const TfLiteBatchMatMulParams *>(node->builtin_data);
    tflite::MicroContext *mc = tflite::GetMicroContext(context);
    TfLiteTensor *lhs = mc->AllocateTempInputTensor(node, 0);
    TfLiteTensor *rhs = mc->AllocateTempInputTensor(node, 1);
    TfLiteTensor *out = mc->AllocateTempOutputTensor(node, 0);

    bool ok = lhs && rhs && out && params && lhs->type == kTfLiteInt8 && rhs->type == kTfLiteInt8 &&
              out->type == kTfLiteInt8;
    const int n = ok ? tflite::NumDimensions(lhs) : 0;
    ok = ok && n >= 2 && n <= 4 && tflite::NumDimensions(rhs) == n && tflite::NumDimensions(out) == n;
    int batches = 1;
    for (int i = 0; ok && i < n - 2; i++) {
        ok = lhs->dims->data[i] == rhs->dims->data[i] && lhs->dims->data[i] == out->dims->data[i];
        batches *= lhs->dims->data[i];
    }
    if (ok) {
        d->adj_x = params->adj_x;
        d->adj_y = params->adj_y;
        d->batches = batches;
        d->rows = lhs->dims->data[d->adj_x ? n - 1 : n - 2];
        d->depth = lhs->dims->data[d->adj_x ? n - 2 : n - 1];
        d->cols = rhs->dims->data[d->adj_y ? n - 2 : n - 1];
        ok = rhs->dims->data[d->adj_y ? n - 1 : n - 2] == d->depth && out->dims->data[n - 2] == d->rows &&
             out->dims->data[n - 1] == d->cols;
    }
    if (ok) {
        /* exactly what the reference Prepare computes */
        double real_multiplier = 0.0;
        ok = tflite::GetQuantizedConvolutionMultipler(context, lhs, rhs, out, &real_multiplier) == kTfLiteOk;
        tflite::QuantizeMultiplier(real_multiplier, &d->multiplier, &d->shift);
        d->lhs_zp = lhs->params.zero_point;
        d->rhs_zp = rhs->params.zero_point;
        d->out_zp = out->params.zero_point;
#if Y26_MVE
        d->vec_requant = VerifyRequant(d->multiplier, d->shift);
#endif
        printf("[y26] BATCH_MATMUL %dx%dx%d x%d: Helium kernel, %s requantisation\n", d->rows, d->depth,
               d->cols, d->batches, d->vec_requant ? "vector (verified against tflu.lib)" : "tflu.lib scalar");
    }
    mc->DeallocateTempTfLiteTensor(lhs);
    mc->DeallocateTempTfLiteTensor(rhs);
    mc->DeallocateTempTfLiteTensor(out);

    if (!ok) {
        d->fast = false;
        return RefPrepare(context, node, d);
    }
    d->fast = true;
    /* operands with the accumulation dimension contiguous: lhs as [rows][depth], rhs as
     * [cols][depth]; one batch at a time, so one batch worth of scratch */
    if (d->adj_x)
        TF_LITE_ENSURE_OK(context, context->RequestScratchBufferInArena(
                                       context, (size_t)d->rows * d->depth, &d->scratch_lhs));
    if (!d->adj_y)
        TF_LITE_ENSURE_OK(context, context->RequestScratchBufferInArena(
                                       context, (size_t)d->cols * d->depth, &d->scratch_rhs));
    return context->RequestScratchBufferInArena(context, sizeof(int32_t) * (size_t)(d->rows + d->cols),
                                                &d->scratch_sums);
}

TfLiteStatus BmmEval(TfLiteContext *context, TfLiteNode *node)
{
    BmmData *d = static_cast<BmmData *>(node->user_data);
    if (!d->fast) {
        node->user_data = d->ref;
        const TfLiteStatus s = s_refBatchMatMul.invoke(context, node);
        node->user_data = d;
        return s;
    }
    const TfLiteEvalTensor *lhs = tflite::micro::GetEvalInput(context, node, 0);
    const TfLiteEvalTensor *rhs = tflite::micro::GetEvalInput(context, node, 1);
    TfLiteEvalTensor *out = tflite::micro::GetEvalOutput(context, node, 0);
    int8_t *lhs_t = d->scratch_lhs >= 0 ? static_cast<int8_t *>(context->GetScratchBuffer(context, d->scratch_lhs)) : nullptr;
    int8_t *rhs_t = d->scratch_rhs >= 0 ? static_cast<int8_t *>(context->GetScratchBuffer(context, d->scratch_rhs)) : nullptr;
    int32_t *row_sum = static_cast<int32_t *>(context->GetScratchBuffer(context, d->scratch_sums));
    int32_t *col_sum = row_sum + d->rows;

    const int R = d->rows, K = d->depth, C = d->cols;
    /* sum((l - zl) * (r - zr)) = sum(l * r) - zr * sum(l) - zl * sum(r) + K * zl * zr, exact */
    const int32_t zl = d->lhs_zp, zr = d->rhs_zp, zo = d->out_zp;
    const int32_t constant = K * zl * zr;

    for (int b = 0; b < d->batches; b++) {
        const int8_t *a = lhs->data.int8 + (size_t)b * R * K;
        const int8_t *w = rhs->data.int8 + (size_t)b * K * C;
        int8_t *o = out->data.int8 + (size_t)b * R * C;
        if (d->adj_x) {                 /* lhs stored [K][R] */
            Transpose2D(a, lhs_t, K, R);
            a = lhs_t;
        }
        if (!d->adj_y) {                /* rhs stored [K][C] */
            Transpose2D(w, rhs_t, K, C);
            w = rhs_t;
        }
        for (int r = 0; r < R; r++)
            row_sum[r] = SumS8(a + (size_t)r * K, K);
        for (int c = 0; c < C; c++)
            col_sum[c] = SumS8(w + (size_t)c * K, K);

        for (int r = 0; r < R; r++) {
            const int8_t *ar = a + (size_t)r * K;
            const int32_t row_term = constant - zr * row_sum[r];
            int8_t *orow = o + (size_t)r * C;
            int c = 0;
#if Y26_MVE
            if (d->vec_requant) {
                /* 4 outputs per pass: the lhs row is loaded once for 4 rhs rows */
                for (; c + 4 <= C; c += 4) {
                    const int8_t *w0 = w + (size_t)c * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
                    int32_t s[4] = {0, 0, 0, 0};
                    for (int k = 0; k < K; k += 16) {
                        const mve_pred16_t p = vctp8q((uint32_t)(K - k));
                        const int8x16_t va = vldrbq_z_s8(ar + k, p);
                        s[0] = vmladavaq_s8(s[0], va, vldrbq_z_s8(w0 + k, p));
                        s[1] = vmladavaq_s8(s[1], va, vldrbq_z_s8(w1 + k, p));
                        s[2] = vmladavaq_s8(s[2], va, vldrbq_z_s8(w2 + k, p));
                        s[3] = vmladavaq_s8(s[3], va, vldrbq_z_s8(w3 + k, p));
                    }
                    int32x4_t t = vaddq_n_s32(vld1q_s32(s), row_term);
                    t = vmlaq_n_s32(t, vld1q_s32(col_sum + c), -zl);
                    t = vaddq_n_s32(RequantMve(t, d->multiplier, d->shift), zo);
                    t = vminq_s32(vmaxq_s32(t, vdupq_n_s32(-128)), vdupq_n_s32(127));
                    vstrbq_s32(orow + c, t);
                }
            }
#endif
            for (; c < C; c++) {
                const int32_t total = DotS8(ar, w + (size_t)c * K, K) + row_term - zl * col_sum[c];
                int32_t v = tflite::MultiplyByQuantizedMultiplier(total, d->multiplier, d->shift) + zo;
                v = v < -128 ? -128 : (v > 127 ? 127 : v);
                orow[c] = (int8_t)v;
            }
        }
    }
    return kTfLiteOk;
}

/* Built from the registration the generated resolver holds, not from Register_XXX():
 * MicroMutableOpResolver fills in builtin_code, and the interpreter picks the op's
 * option parser by it (a copy with builtin_code 0 reads as ADD and fails to load). */
const TFLMRegistration *FastTranspose(const TFLMRegistration *base)
{
    static TFLMRegistration reg;
    static bool made = false;
    if (!made) {
        s_refTranspose = *base;
        reg = s_refTranspose;               /* reference Prepare validates the perm tensor */
        reg.invoke = TransposeEval;
        made = true;
    }
    return &reg;
}

const TFLMRegistration *FastBatchMatMul(const TFLMRegistration *base)
{
    static TFLMRegistration reg;
    static bool made = false;
    if (!made) {
        s_refBatchMatMul = *base;
        reg = s_refBatchMatMul;
        reg.init = BmmInit;
        reg.prepare = BmmPrepare;
        reg.invoke = BmmEval;
        made = true;
    }
    return &reg;
}

/*------------------------------------------------------------------------------------------*/
/* per-operator timing (--op-profile)                                                        */
/*------------------------------------------------------------------------------------------*/
#if Y26_OP_PROFILE
constexpr int kSlots = 8;
const TFLMRegistration *s_profOrig[kSlots];
TFLMRegistration s_profReg[kSlots];
int s_profSlots = 0;

struct ProfEntry {
    const TfLiteNode *node;
    int slot;
    uint32_t calls;
    uint64_t cycles;
};
ProfEntry s_prof[96];
int s_profN = 0;

void Record(int slot, const TfLiteNode *node, uint64_t cycles)
{
    for (int i = 0; i < s_profN; i++) {
        if (s_prof[i].node == node) {
            s_prof[i].calls++;
            s_prof[i].cycles += cycles;
            return;
        }
    }
    if (s_profN < (int)(sizeof(s_prof) / sizeof(s_prof[0])))
        s_prof[s_profN++] = {node, slot, 1, cycles};
}

template <int S>
TfLiteStatus ProfInvoke(TfLiteContext *context, TfLiteNode *node)
{
    const uint64_t t0 = pmu_get_systick_Count();
    const TfLiteStatus s = s_profOrig[S]->invoke(context, node);
    Record(S, node, pmu_get_systick_Count() - t0);
    return s;
}

TfLiteStatus (*const kProfInvoke[kSlots])(TfLiteContext *, TfLiteNode *) = {
    ProfInvoke<0>, ProfInvoke<1>, ProfInvoke<2>, ProfInvoke<3>,
    ProfInvoke<4>, ProfInvoke<5>, ProfInvoke<6>, ProfInvoke<7>,
};

const TFLMRegistration *Wrap(const TFLMRegistration *r)
{
    if (r == nullptr)
        return r;
    for (int i = 0; i < s_profSlots; i++)
        if (s_profOrig[i] == r)
            return &s_profReg[i];
    if (s_profSlots == kSlots)
        return r;
    s_profOrig[s_profSlots] = r;
    s_profReg[s_profSlots] = *r;
    s_profReg[s_profSlots].invoke = kProfInvoke[s_profSlots];
    return &s_profReg[s_profSlots++];
}

const char *SlotName(int slot)
{
    const TFLMRegistration *r = s_profOrig[slot];
    if (r->custom_name)
        return r->custom_name;
    return tflite::EnumNameBuiltinOperator(static_cast<tflite::BuiltinOperator>(r->builtin_code));
}
#endif /* Y26_OP_PROFILE */

} /* namespace */

const TFLMRegistration *OpResolver::FindOp(tflite::BuiltinOperator op) const
{
    const TFLMRegistration *r = m_base.FindOp(op);
#if Y26_FAST_KERNELS
    if (r && op == tflite::BuiltinOperator_TRANSPOSE)
        r = FastTranspose(r);
    if (r && op == tflite::BuiltinOperator_BATCH_MATMUL)
        r = FastBatchMatMul(r);
#endif
#if Y26_OP_PROFILE
    r = Wrap(r);
#endif
    return r;
}

const TFLMRegistration *OpResolver::FindOp(const char *op) const
{
#if Y26_OP_PROFILE
    return Wrap(m_base.FindOp(op));
#else
    return m_base.FindOp(op);
#endif
}

tflite::TfLiteBridgeBuiltinParseFunction OpResolver::GetOpDataParser(tflite::BuiltinOperator op) const
{
    return m_base.GetOpDataParser(op);
}

void PrintOpProfile(uint32_t frames)
{
#if Y26_OP_PROFILE
    if (frames == 0)
        return;
    const float to_ms = 1000.0f / (float)SystemCoreClock / (float)frames;
    float per_slot[kSlots] = {0};
    for (int i = 0; i < s_profN; i++) {
        const float ms = (float)s_prof[i].cycles * to_ms;
        per_slot[s_prof[i].slot] += ms;
        printf("[op] #%d %s ms=%.3f\n", i, SlotName(s_prof[i].slot), (double)ms);
        s_prof[i].calls = 0;
        s_prof[i].cycles = 0;
    }
    printf("[ops]");
    for (int s = 0; s < s_profSlots; s++)
        printf(" %s=%.2f", SlotName(s), (double)per_slot[s]);
    printf(" kernels=%s\n", Y26_FAST_KERNELS ? "y26" : "reference");
#else
    (void)frames;
#endif
}

} /* namespace y26 */
