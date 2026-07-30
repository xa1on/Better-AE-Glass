#include "BetterAEGlassGpu.h"
#include "BetterAEGlassGpuShared.h"

#include "AEFX_SuiteHelper.h"
#include "AEGP_SuiteHandler.h"

#include <algorithm>

#if defined(BETTER_GLASS_ENABLE_CUDA)
#include <cuda_runtime.h>

extern "C" cudaError_t LaunchBetterAEGlassCuda(
    const float* source,
    const float* backdrop,
    float* output,
    const GlassGpuParams& params,
    cudaStream_t stream);
#endif

namespace {

constexpr A_long kSourceCheckoutId = 1;
constexpr A_long kBackdropCheckoutId = 2;

int worldOriginX(const PF_EffectWorld* world, const PF_LRect&) {
    return world->origin_x;
}

int worldOriginY(const PF_EffectWorld* world, const PF_LRect&) {
    return world->origin_y;
}

}  // namespace

PF_Err GlassGPUDeviceSetup(
    PF_InData*,
    PF_OutData* out_data,
    PF_GPUDeviceSetupExtra* extra) {
#if defined(BETTER_GLASS_ENABLE_CUDA)
    if (extra->input->what_gpu == PF_GPU_Framework_CUDA) {
        out_data->out_flags2 |= PF_OutFlag2_SUPPORTS_GPU_RENDER_F32;
        return PF_Err_NONE;
    }
#else
    (void)out_data;
    (void)extra;
#endif
    return PF_Err_NONE;
}

PF_Err GlassGPUDeviceSetdown(
    PF_InData*,
    PF_OutData*,
    PF_GPUDeviceSetdownExtra*) {
    return PF_Err_NONE;
}

PF_Err GlassSmartRenderGPU(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_SmartRenderExtra* extra) {
#if !defined(BETTER_GLASS_ENABLE_CUDA)
    (void)in_data;
    (void)out_data;
    (void)extra;
    return PF_Err_UNRECOGNIZED_PARAM_TYPE;
#else
    if (extra->input->what_gpu != PF_GPU_Framework_CUDA) {
        return PF_Err_UNRECOGNIZED_PARAM_TYPE;
    }

    PF_Err err = PF_Err_NONE;
    PF_Err err2 = PF_Err_NONE;
    PF_EffectWorld* source_world = nullptr;
    PF_EffectWorld* backdrop_world = nullptr;
    PF_EffectWorld* output_world = nullptr;
    const auto* render_params =
        static_cast<const GlassRenderParams*>(extra->input->pre_render_data);
    if (!render_params) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    ERR(extra->cb->checkout_layer_pixels(
        in_data->effect_ref, kSourceCheckoutId, &source_world));
    ERR(extra->cb->checkout_layer_pixels(
        in_data->effect_ref, kBackdropCheckoutId, &backdrop_world));
    ERR(extra->cb->checkout_output(in_data->effect_ref, &output_world));

    AEFX_SuiteScoper<PF_WorldSuite2> world_suite(
        in_data,
        kPFWorldSuite,
        kPFWorldSuiteVersion2,
        out_data);
    PF_PixelFormat format = PF_PixelFormat_INVALID;
    if (!err) {
        ERR(world_suite->PF_GetPixelFormat(output_world, &format));
    }
    if (!err && format != PF_PixelFormat_GPU_BGRA128) {
        err = PF_Err_UNRECOGNIZED_PARAM_TYPE;
    }

    AEFX_SuiteScoper<PF_GPUDeviceSuite1> gpu_suite(
        in_data,
        kPFGPUDeviceSuite,
        kPFGPUDeviceSuiteVersion1,
        out_data);
    PF_GPUDeviceInfo device_info;
    AEFX_CLR_STRUCT(device_info);
    if (!err) {
        ERR(gpu_suite->GetDeviceInfo(
            in_data->effect_ref, extra->input->device_index, &device_info));
    }

    void* source_memory = nullptr;
    void* backdrop_memory = nullptr;
    void* output_memory = nullptr;
    if (!err) {
        ERR(gpu_suite->GetGPUWorldData(
            in_data->effect_ref, source_world, &source_memory));
        ERR(gpu_suite->GetGPUWorldData(
            in_data->effect_ref, backdrop_world, &backdrop_memory));
        ERR(gpu_suite->GetGPUWorldData(
            in_data->effect_ref, output_world, &output_memory));
    }

    if (!err) {
        GlassGpuParams gpu_params{};
        gpu_params.refraction = render_params->refraction;
        gpu_params.depth = render_params->depth;
        gpu_params.magnify = render_params->magnify;
        gpu_params.effect_scale = render_params->effect_scale;
        gpu_params.rim_scale = render_params->rim_scale;
        gpu_params.light_angle_radians = render_params->light_angle_radians;
        gpu_params.light_intensity = render_params->light_intensity;
        gpu_params.edge_light = render_params->edge_light;
        gpu_params.edge_softness = render_params->edge_softness;
        gpu_params.frost = render_params->frost;
        gpu_params.frost_radius = render_params->frost_radius;
        gpu_params.dispersion = render_params->dispersion;
        gpu_params.tint = render_params->tint;
        gpu_params.saturation = render_params->saturation;
        gpu_params.mix = render_params->mix;
        gpu_params.opacity = render_params->opacity;

        gpu_params.source_width = source_world->width;
        gpu_params.source_height = source_world->height;
        gpu_params.source_pitch = source_world->rowbytes / 16;
        gpu_params.source_origin_x = worldOriginX(source_world, render_params->source_rect);
        gpu_params.source_origin_y = worldOriginY(source_world, render_params->source_rect);

        gpu_params.backdrop_width = backdrop_world->width;
        gpu_params.backdrop_height = backdrop_world->height;
        gpu_params.backdrop_pitch = backdrop_world->rowbytes / 16;
        gpu_params.backdrop_origin_x = worldOriginX(backdrop_world, render_params->backdrop_rect);
        gpu_params.backdrop_origin_y = worldOriginY(backdrop_world, render_params->backdrop_rect);

        gpu_params.output_width = output_world->width;
        gpu_params.output_height = output_world->height;
        gpu_params.output_pitch = output_world->rowbytes / 16;
        gpu_params.output_origin_x = worldOriginX(output_world, render_params->output_rect);
        gpu_params.output_origin_y = worldOriginY(output_world, render_params->output_rect);

        gpu_params.shape_center_x =
            0.5f * (render_params->shape_rect.left + render_params->shape_rect.right);
        gpu_params.shape_center_y =
            0.5f * (render_params->shape_rect.top + render_params->shape_rect.bottom);
        gpu_params.shape_half_width = std::max(
            1.0f,
            0.5f * static_cast<float>(
                render_params->shape_rect.right - render_params->shape_rect.left));
        gpu_params.shape_half_height = std::max(
            1.0f,
            0.5f * static_cast<float>(
                render_params->shape_rect.bottom - render_params->shape_rect.top));

        const cudaError_t cuda_err = LaunchBetterAEGlassCuda(
            static_cast<const float*>(source_memory),
            static_cast<const float*>(backdrop_memory),
            static_cast<float*>(output_memory),
            gpu_params,
            static_cast<cudaStream_t>(device_info.command_queuePV));
        if (cuda_err != cudaSuccess) {
            err = PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
    }

    ERR2(extra->cb->checkin_layer_pixels(in_data->effect_ref, kBackdropCheckoutId));
    ERR2(extra->cb->checkin_layer_pixels(in_data->effect_ref, kSourceCheckoutId));
    return err;
#endif
}
