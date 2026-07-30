#pragma once

#include "BetterAEGlass.h"

PF_Err GlassGPUDeviceSetup(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_GPUDeviceSetupExtra* extra);

PF_Err GlassGPUDeviceSetdown(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_GPUDeviceSetdownExtra* extra);

PF_Err GlassSmartRenderGPU(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_SmartRenderExtra* extra);
