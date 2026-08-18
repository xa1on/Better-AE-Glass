#pragma once

#ifndef BETTER_AE_GLASS_H
#define BETTER_AE_GLASS_H

#define PF_DEEP_COLOR_AWARE 1

#include "AEConfig.h"
#include "entry.h"
#include "AE_Effect.h"
#include "AE_EffectCB.h"
#include "AE_EffectCBSuites.h"
#include "AE_GeneralPlug.h"
#include "AE_Macros.h"
#include "AEFX_SuiteHelper.h"
#include "AEGP_SuiteHandler.h"
#include "Param_Utils.h"
#include "Smart_Utils.h"

#ifdef AE_OS_WIN
#include <Windows.h>
#endif

#define GLASS_NAME "Better AE Glass"
#define GLASS_MATCH_NAME "com.betterae.glass"
#define GLASS_CATEGORY "Better AE"
#define GLASS_DESCRIPTION "Refractive liquid-glass material with frost, edge lighting, and dispersion."

#define GLASS_MAJOR_VERSION 1
#define GLASS_MINOR_VERSION 0
#define GLASS_BUG_VERSION 0
#define GLASS_STAGE_VERSION PF_Stage_DEVELOP
#define GLASS_BUILD_VERSION 28

#define GLASS_MAX_SHAPES 8

enum GlassShapeType {
    GLASS_SHAPE_ROUNDED_RECT = 1,
    GLASS_SHAPE_ELLIPSE = 2
};

struct GlassShapeDescriptor {
    A_long type;
    float center_x;
    float center_y;
    float half_width;
    float half_height;
    float corner_radius;
    float rotation_radians;
};

enum GlassRenderMode {
    GLASS_RENDER_MODE_AUTO = 1,
    GLASS_RENDER_MODE_GPU = 2,
    GLASS_RENDER_MODE_CPU = 3
};

enum GlassParamIndex {
    GLASS_INPUT = 0,
    GLASS_RENDER_MODE,

    GLASS_MATTE_SOURCE,
    GLASS_MATTE_ACTIVE,
    GLASS_MATTE_INVERT,

    GLASS_OPTICAL_START,
    GLASS_REFRACTION,
    GLASS_DEPTH,
    GLASS_DISPERSION,
    GLASS_FROST,
    GLASS_OPTICAL_END,

    GLASS_LIGHT_START,
    GLASS_LIGHT_ANGLE,
    GLASS_LIGHT_INTENSITY,
    GLASS_FRESNEL_RANGE,
    GLASS_FRESNEL_HARDNESS,
    GLASS_GLARE_RANGE,
    GLASS_GLARE_CONVERGENCE,
    GLASS_BACKLIGHT_GLARE,
    GLASS_LIGHT_END,

    GLASS_COLOR_START,
    GLASS_TINT_COLOR,
    GLASS_TINT_INTENSITY,
    GLASS_SATURATION,
    GLASS_COLOR_END,

    GLASS_ADJUSTMENTS_START,
    GLASS_MAGNIFY,
    GLASS_EFFECT_SCALE,
    GLASS_RIM_SCALE,
    GLASS_EDGE_SMOOTHING,
    GLASS_ADJUSTMENTS_END,

    GLASS_NUM_PARAMS
};

enum GlassDiskId {
    // Preserve the IDs used by earlier builds so saved effect instances keep
    // the correct values even though the visible control order is now simpler.
    DISK_ADJUSTMENTS_START = 1,
    DISK_REFRACTION = 2,
    DISK_DEPTH = 3,
    DISK_MAGNIFY = 4,
    DISK_EFFECT_SCALE = 5,
    DISK_RIM_SCALE = 6,
    DISK_ADJUSTMENTS_END = 8,

    DISK_LIGHT_START = 9,
    DISK_LIGHT_ANGLE = 10,
    DISK_LIGHT_INTENSITY = 11,
    DISK_LIGHT_END = 14,

    DISK_FROST = 16,
    DISK_DISPERSION = 18,
    DISK_SPLAY = 26,
    DISK_MATTE_SOURCE = 27,
    DISK_MATTE_ACTIVE = 28,
    DISK_MATTE_INVERT = 29,
    DISK_RENDER_MODE = 30,

    DISK_OPTICAL_START = 31,
    DISK_SPLAY_DETAIL = 32,
    DISK_OPTICAL_END = 33,

    DISK_FRESNEL_RANGE = 34,
    DISK_FRESNEL_HARDNESS = 35,
    DISK_GLARE_RANGE = 36,
    DISK_GLARE_CONVERGENCE = 37,
    DISK_BACKLIGHT_GLARE = 38,

    DISK_COLOR_START = 39,
    DISK_TINT_COLOR = 40,
    DISK_TINT_INTENSITY = 41,
    DISK_SATURATION = 42,
    DISK_COLOR_END = 43,
    DISK_EDGE_SMOOTHING = 44
};

struct GlassRenderParams {
    A_long render_mode;
    float refraction;
    float depth;
    float magnify;
    float effect_scale;
    float rim_scale;
    float edge_smoothing;
    float light_angle_radians;
    float light_intensity;
    float fresnel_range;
    float fresnel_hardness;
    float glare_range;
    float glare_convergence;
    float backlight_glare;
    float frost;
    float dispersion;
    float tint_r;
    float tint_g;
    float tint_b;
    float tint_intensity;
    float saturation;
    A_Boolean use_alpha_matte;
    A_Boolean invert_matte;
    PF_LRect output_rect;
    PF_LRect source_rect;
    PF_LRect shape_rect;
    PF_LRect backdrop_rect;
    PF_LRect matte_rect;
    A_long canvas_width;
    A_long canvas_height;
    A_long shape_count;
    GlassShapeDescriptor shapes[GLASS_MAX_SHAPES];
};

struct GlassGlobalData {
    AEGP_PluginID plugin_id;
};

extern "C" {

DllExport PF_Err EffectMain(
    PF_Cmd cmd,
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_ParamDef* params[],
    PF_LayerDef* output,
    void* extra);

}

#endif
