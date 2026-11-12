/**
 * @file  Yolo26Model.hpp
 * @brief TFLM model wrapper.  The op resolver list is GENERATED from the operator codes
 *        found in the vela .tflite (generated/model_config.hpp), so a model that needs an
 *        extra CPU operator (YOLO26 needs BATCH_MATMUL, YOLOv8 did not) cannot be
 *        forgotten -- forgetting it makes model loading fail on the board.
 */
#ifndef YOLO26_MODEL_HPP
#define YOLO26_MODEL_HPP

#include "Model.hpp"
#include "model_config.hpp"
#include "y26_kernels.hpp"

namespace arm {
namespace app {

class Yolo26Model : public Model {
public:
    static constexpr uint32_t ms_inputRowsIdx     = 1;
    static constexpr uint32_t ms_inputColsIdx     = 2;
    static constexpr uint32_t ms_inputChannelsIdx = 3;

protected:
    const tflite::MicroOpResolver &GetOpResolver() override;
    bool EnlistOperations() override;

private:
    tflite::MicroMutableOpResolver<Y26_NUM_OP_TYPES> m_opResolver;
    y26::OpResolver m_resolver{m_opResolver};   /* faster CPU kernels + op timing */
};

} /* namespace app */
} /* namespace arm */

#endif /* YOLO26_MODEL_HPP */
