/**
 * @file  y26_kernels.hpp
 * @brief Faster CPU kernels for the operators Vela leaves on the Cortex-M55, and per-operator
 *        timing.
 *
 * YOLO26's two attention blocks (10x10 maps) leave 4 BATCH_MATMUL + 10 TRANSPOSE on the CPU.
 * The TFLM reference kernels in the BSP's tflu.lib run them element by element (and
 * BATCH_MATMUL first transposes its operands into temporaries): ~75-85 ms per inference,
 * two thirds of it.  OpResolver wraps the generated MicroMutableOpResolver and hands out
 *   - TRANSPOSE   : batched 2-D transpose (every permutation in YOLO26 is one of those)
 *   - BATCH_MATMUL: int8, Helium dot products; requantised with tflu.lib's own
 *                   MultiplyByQuantizedMultiplier, so the output is bit-identical
 * and falls back to the reference kernel for anything else.  tflu.lib is not rebuilt.
 */
#ifndef Y26_KERNELS_HPP
#define Y26_KERNELS_HPP

#include <stdint.h>

#include "tensorflow/lite/micro/micro_op_resolver.h"

namespace y26 {

class OpResolver : public tflite::MicroOpResolver {
public:
    explicit OpResolver(const tflite::MicroOpResolver &base) : m_base(base) {}

    const TFLMRegistration *FindOp(tflite::BuiltinOperator op) const override;
    const TFLMRegistration *FindOp(const char *op) const override;
    tflite::TfLiteBridgeBuiltinParseFunction GetOpDataParser(tflite::BuiltinOperator op) const override;

private:
    const tflite::MicroOpResolver &m_base;
};

/** --op-profile builds: print the per-operator time of the last `frames` inferences, reset. */
void PrintOpProfile(uint32_t frames);

} /* namespace y26 */

#endif /* Y26_KERNELS_HPP */
