/**************************************************************************//**
 * @file     BoardInit.cpp
 * @brief    Board init for the YOLO26 deployment.
 *
 * Derived from the Nuvoton ObjectDetection_YOLOv8n sample (Apache-2.0), with the
 * HyperRAM and SD-card setup removed: this product has NO external memory, and the model
 * is linked into internal Flash instead of being copied from an SD card at boot.
 ******************************************************************************/
#include <cstdio>

#include "NuMicro.h"
#include "log_macros.h"

#include "ethosu_npu_init.h"
#include "model_config.hpp"     /* generated: Y26_UART_BAUD */

#define DESIGN_NAME "M55M1"

/* Replaces the BSP's weak InitDebugUart() (fixed 115200): gen_project.py --uart-baud.
 * The UART runs from HIRC 12 MHz, so 921600 is 12 MHz / 13 (0.16 % off). */
extern "C" void InitDebugUart(void)
{
    UART_Open(DEBUG_PORT, Y26_UART_BAUD);
}

static void SYS_Init(void)
{
    /* Enable Internal RC 12MHz clock */
    CLK_EnableXtalRC(CLK_SRCCTL_HIRCEN_Msk);
    CLK_WaitClockReady(CLK_STATUS_HIRCSTB_Msk);

    /* Enable HXT clock */
    CLK_EnableXtalRC(CLK_SRCCTL_HXTEN_Msk);
    CLK_WaitClockReady(CLK_STATUS_HXTSTB_Msk);

    /* Switch SCLK clock source to APLL0 and Enable APLL0 220MHz clock */
    CLK_SetBusClock(CLK_SCLKSEL_SCLKSEL_APLL0, CLK_APLLCTL_APLLSRC_HXT, FREQ_220MHZ);

    /* Enable APLL1 clock */
    CLK_EnableAPLL(CLK_APLLCTL_APLLSRC_HXT, FREQ_220MHZ, CLK_APLL1_SELECT);

    SystemCoreClockUpdate();

    CLK_EnableModuleClock(GPIOA_MODULE);
    CLK_EnableModuleClock(GPIOB_MODULE);
    CLK_EnableModuleClock(GPIOC_MODULE);
    CLK_EnableModuleClock(GPIOD_MODULE);
    CLK_EnableModuleClock(GPIOE_MODULE);
    CLK_EnableModuleClock(GPIOF_MODULE);
    CLK_EnableModuleClock(GPIOG_MODULE);
    CLK_EnableModuleClock(GPIOH_MODULE);
    CLK_EnableModuleClock(GPIOI_MODULE);
    CLK_EnableModuleClock(GPIOJ_MODULE);

    /* Keep FMC clock when CPU idles while the NPU runs -- the NPU reads the model
     * weights straight out of Flash */
    CLK_EnableModuleClock(FMC0_MODULE);

    CLK_EnableModuleClock(NPU0_MODULE);
    CLK_EnableModuleClock(CCAP0_MODULE);

    SetDebugUartCLK();
    SetDebugUartMFP();
}

int BoardInit(void)
{
    SYS_UnlockReg();
    SYS_Init();
    InitDebugUart();
    SYS_LockReg();

    info("%s: complete\n", __FUNCTION__);

#if defined(ARM_NPU)
    int state;
    if (0 != (state = arm_ethosu_npu_init()))
        return state;
#endif /* ARM_NPU */

    info("Target system: %s\n", DESIGN_NAME);
    return 0;
}
