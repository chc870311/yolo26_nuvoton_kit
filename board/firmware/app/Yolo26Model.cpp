/**
 * @file  Yolo26Model.cpp
 */
#include "Yolo26Model.hpp"
#include "log_macros.h"

const tflite::MicroOpResolver &arm::app::Yolo26Model::GetOpResolver()
{
    return this->m_resolver;
}

bool arm::app::Yolo26Model::EnlistOperations()
{
    /* Expands to one m_opResolver.AddXxx() per CPU operator type in the model. */
    Y26_ENLIST_CPU_OPS(this->m_opResolver);

#if defined(ARM_NPU)
    if (kTfLiteOk == this->m_opResolver.AddEthosU()) {
        info("Added %s support to op resolver\n", tflite::GetString_ETHOSU());
    } else {
        printf_err("Failed to add Arm NPU support to op resolver.");
        return false;
    }
#endif /* ARM_NPU */
    return true;
}
