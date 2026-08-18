#include "BetterAEGlassGpu.h"
#include "BetterAEGlassGpuShared.h"

#include "AEFX_SuiteHelper.h"
#include "AE_EffectGPUSuites.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#if defined(BETTER_GLASS_ENABLE_CUDA)
#include <cuda_runtime.h>

extern "C" cudaError_t LaunchBetterAEGlassGaussianCuda(
    const float* input,
    float* intermediate,
    float* output,
    const GlassGpuBlurParams& horizontal_params,
    const GlassGpuBlurParams& vertical_params,
    cudaStream_t stream);

extern "C" cudaError_t LaunchBetterAEGlassCuda(
    const float* sharp_backdrop,
    const float* material_backdrop,
    const float* alpha_input,
    const float* alpha_distance,
    const unsigned int* alpha_state,
    float* output,
    const GlassGpuParams& params,
    cudaStream_t stream);

extern "C" cudaError_t LaunchBetterAEGlassAlphaDistanceCuda(
    const float* alpha_input,
    float* field_a,
    float* field_b,
    unsigned int* alpha_state,
    const GlassGpuDistanceParams& params,
    cudaStream_t stream);
#endif

namespace {

constexpr A_long kBackdropCheckoutId = 1;
constexpr A_long kMatteCheckoutId = 2;
constexpr A_long kGpuBytesPerPixel = 16;

bool checkedBufferBytes(
    A_long width,
    A_long height,
    std::size_t bytes_per_pixel,
    std::size_t* bytes) {
    if (!bytes || width <= 0 || height <= 0) {
        return false;
    }
    const std::size_t width_size = static_cast<std::size_t>(width);
    const std::size_t height_size = static_cast<std::size_t>(height);
    if (bytes_per_pixel == 0) {
        return false;
    }
    if (width_size >
        std::numeric_limits<std::size_t>::max() / height_size /
            bytes_per_pixel) {
        return false;
    }
    *bytes = width_size * height_size * bytes_per_pixel;
    return true;
}

bool validGpuWorld(const PF_EffectWorld* world) {
    return world &&
           world->width > 0 &&
           world->height > 0 &&
           world->rowbytes >= world->width * kGpuBytesPerPixel &&
           (world->rowbytes % kGpuBytesPerPixel) == 0;
}

void fillGaussianWeights(A_long radius, GlassGpuBlurParams* params) {
    radius = std::max<A_long>(
        0,
        std::min<A_long>(kGlassGpuMaxBlurRadius, radius));
    params->radius = static_cast<int>(radius);
    const float sigma =
        std::max(1.0f / 3.0f, static_cast<float>(radius) / 3.0f);
    float weight_sum = 0.0f;
    for (A_long offset = 0; offset <= radius; ++offset) {
        const float distance = static_cast<float>(offset);
        const float weight = std::exp(
            -0.5f * distance * distance / (sigma * sigma));
        params->weights[offset] = weight;
        weight_sum += offset == 0 ? weight : weight * 2.0f;
    }
    for (A_long offset = 0; offset <= radius; ++offset) {
        params->weights[offset] /= weight_sum;
    }
}

}  // namespace

PF_Err GlassGPUDeviceSetup(
    PF_InData*,
    PF_OutData* out_data,
    PF_GPUDeviceSetupExtra* extra) {
#if defined(BETTER_GLASS_ENABLE_CUDA)
    if (!out_data || !extra || !extra->input) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    if (extra->input->what_gpu == PF_GPU_Framework_CUDA) {
        out_data->out_flags2 = PF_OutFlag2_SUPPORTS_GPU_RENDER_F32;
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
    if (!in_data || !out_data || !extra || !extra->input || !extra->cb) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    if (extra->input->what_gpu != PF_GPU_Framework_CUDA) {
        return PF_Err_UNRECOGNIZED_PARAM_TYPE;
    }
    const auto* render_params =
        static_cast<const GlassRenderParams*>(extra->input->pre_render_data);
    if (!render_params) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    PF_Err err = PF_Err_NONE;
    PF_Err err2 = PF_Err_NONE;
    PF_EffectWorld* backdrop_world = nullptr;
    PF_EffectWorld* matte_world = nullptr;
    PF_EffectWorld* output_world = nullptr;
    bool backdrop_checked_out = false;
    bool matte_checked_out = false;

    // AE has already pushed the CUDA context for this device on this thread.
    // Do not call cudaSetDevice here: AE device indices are not CUDA ordinals,
    // and switching contexts makes checked-out GPU-world pointers invalid.
    AEFX_SuiteScoper<PF_GPUDeviceSuite1> gpu_suite(
        in_data,
        kPFGPUDeviceSuite,
        kPFGPUDeviceSuiteVersion1,
        out_data);
    AEFX_SuiteScoper<PF_WorldSuite2> world_suite(
        in_data,
        kPFWorldSuite,
        kPFWorldSuiteVersion2,
        out_data);

    PF_GPUDeviceInfo device_info;
    AEFX_CLR_STRUCT(device_info);
    ERR(gpu_suite->GetDeviceInfo(
        in_data->effect_ref,
        extra->input->device_index,
        &device_info));
    cudaStream_t cuda_stream =
        static_cast<cudaStream_t>(device_info.command_queuePV);

    if (!err) {
        ERR(extra->cb->checkout_layer_pixels(
            in_data->effect_ref,
            kBackdropCheckoutId,
            &backdrop_world));
        backdrop_checked_out = !err;
    }
    if (!err && render_params->use_alpha_matte) {
        ERR(extra->cb->checkout_layer_pixels(
            in_data->effect_ref,
            kMatteCheckoutId,
            &matte_world));
        matte_checked_out = !err;
    }
    if (!err) {
        ERR(extra->cb->checkout_output(in_data->effect_ref, &output_world));
    }

    PF_PixelFormat backdrop_format = PF_PixelFormat_INVALID;
    PF_PixelFormat matte_format = PF_PixelFormat_INVALID;
    PF_PixelFormat output_format = PF_PixelFormat_INVALID;
    if (!err) {
        ERR(world_suite->PF_GetPixelFormat(backdrop_world, &backdrop_format));
        if (render_params->use_alpha_matte) {
            ERR(world_suite->PF_GetPixelFormat(matte_world, &matte_format));
        }
        ERR(world_suite->PF_GetPixelFormat(output_world, &output_format));
    }
    if (!err &&
        (backdrop_format != PF_PixelFormat_GPU_BGRA128 ||
         output_format != PF_PixelFormat_GPU_BGRA128 ||
         (render_params->use_alpha_matte &&
          matte_format != PF_PixelFormat_GPU_BGRA128))) {
        err = PF_Err_UNRECOGNIZED_PARAM_TYPE;
    }
    if (!err &&
        (!validGpuWorld(backdrop_world) ||
         !validGpuWorld(output_world) ||
         (render_params->use_alpha_matte && !validGpuWorld(matte_world)))) {
        err = PF_Err_BAD_CALLBACK_PARAM;
    }

    void* backdrop_memory = nullptr;
    void* matte_memory = nullptr;
    void* output_memory = nullptr;
    if (!err) {
        ERR(gpu_suite->GetGPUWorldData(
            in_data->effect_ref, backdrop_world, &backdrop_memory));
        if (render_params->use_alpha_matte) {
            ERR(gpu_suite->GetGPUWorldData(
                in_data->effect_ref, matte_world, &matte_memory));
        }
        ERR(gpu_suite->GetGPUWorldData(
            in_data->effect_ref, output_world, &output_memory));
    }
    if (!err &&
        (!backdrop_memory || !output_memory ||
         (render_params->use_alpha_matte && !matte_memory))) {
        err = PF_Err_BAD_CALLBACK_PARAM;
    }

    const float resolution_scale = std::max(
        0.001f,
        static_cast<float>(render_params->canvas_height) / 1080.0f);
    const A_long requested_blur_radius =
        render_params->frost > 0.0f
            ? std::max<A_long>(
                  1,
                  static_cast<A_long>(std::ceil(
                      render_params->frost * 200.0f * resolution_scale)))
            : 0;
    // The parameter block has a fixed, launch-safe maximum. Pre-render avoids
    // GPU dispatch above it; keep this guard for malformed/stale pre-render data.
    if (!err && requested_blur_radius > kGlassGpuMaxBlurRadius) {
        err = PF_Err_UNRECOGNIZED_PARAM_TYPE;
    }

    void* distance_memory_a = nullptr;
    void* distance_memory_b = nullptr;
    void* alpha_state_memory = nullptr;
    void* horizontal_memory = nullptr;
    void* blurred_memory = nullptr;
    bool work_submitted = false;

    const auto allocate_device = [&](std::size_t bytes, void** memory) {
        if (err || !memory || bytes == 0) {
            return;
        }
        ERR(gpu_suite->AllocateDeviceMemory(
            in_data->effect_ref,
            extra->input->device_index,
            bytes,
            memory));
        if (!err && !*memory) {
            err = PF_Err_OUT_OF_MEMORY;
        }
    };

    if (!err && render_params->use_alpha_matte) {
        std::size_t distance_bytes = 0;
        if (!checkedBufferBytes(
                matte_world->width,
                matte_world->height,
                2u * sizeof(float),
                &distance_bytes)) {
            err = PF_Err_OUT_OF_MEMORY;
        } else {
            allocate_device(distance_bytes, &distance_memory_a);
            allocate_device(distance_bytes, &distance_memory_b);
            allocate_device(sizeof(unsigned int), &alpha_state_memory);
        }
    }

    if (!err && render_params->use_alpha_matte) {
        GlassGpuDistanceParams distance_params{};
        distance_params.width = matte_world->width;
        distance_params.height = matte_world->height;
        distance_params.alpha_pitch =
            matte_world->rowbytes / kGpuBytesPerPixel;
        distance_params.field_pitch = matte_world->width;
        distance_params.invert_matte = render_params->invert_matte ? 1 : 0;
        const cudaError_t cuda_error =
            LaunchBetterAEGlassAlphaDistanceCuda(
                static_cast<const float*>(matte_memory),
                static_cast<float*>(distance_memory_a),
                static_cast<float*>(distance_memory_b),
                static_cast<unsigned int*>(alpha_state_memory),
                distance_params,
                cuda_stream);
        work_submitted = true;
        if (cuda_error != cudaSuccess) {
            err = PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
    }

    void* material_memory = backdrop_memory;
    A_long material_pitch =
        backdrop_world ? backdrop_world->rowbytes / kGpuBytesPerPixel : 0;
    if (!err && requested_blur_radius > 0) {
        std::size_t backdrop_bytes = 0;
        if (!checkedBufferBytes(
                backdrop_world->width,
                backdrop_world->height,
                4u * sizeof(float),
                &backdrop_bytes)) {
            err = PF_Err_OUT_OF_MEMORY;
        } else {
            allocate_device(backdrop_bytes, &horizontal_memory);
            allocate_device(backdrop_bytes, &blurred_memory);
        }
    }
    if (!err && requested_blur_radius > 0) {
        GlassGpuBlurParams horizontal_params{};
        horizontal_params.width = backdrop_world->width;
        horizontal_params.height = backdrop_world->height;
        horizontal_params.input_pitch =
            backdrop_world->rowbytes / kGpuBytesPerPixel;
        horizontal_params.output_pitch = backdrop_world->width;
        fillGaussianWeights(requested_blur_radius, &horizontal_params);

        GlassGpuBlurParams vertical_params = horizontal_params;
        vertical_params.input_pitch = backdrop_world->width;
        vertical_params.output_pitch = backdrop_world->width;

        const cudaError_t cuda_error = LaunchBetterAEGlassGaussianCuda(
            static_cast<const float*>(backdrop_memory),
            static_cast<float*>(horizontal_memory),
            static_cast<float*>(blurred_memory),
            horizontal_params,
            vertical_params,
            cuda_stream);
        work_submitted = true;
        if (cuda_error == cudaSuccess) {
            material_memory = blurred_memory;
            material_pitch = backdrop_world->width;
        } else {
            err = PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
    }

    if (!err) {
        GlassGpuParams gpu_params{};
        gpu_params.refraction = render_params->refraction;
        gpu_params.depth = render_params->depth;
        gpu_params.magnify = render_params->magnify;
        gpu_params.effect_scale =
            std::max(0.05f, render_params->effect_scale);
        gpu_params.rim_scale = std::max(0.05f, render_params->rim_scale);
        gpu_params.edge_smoothing =
            std::max(0.0f, render_params->edge_smoothing);
        gpu_params.light_angle_radians = render_params->light_angle_radians;
        gpu_params.light_intensity = render_params->light_intensity;
        gpu_params.fresnel_range = render_params->fresnel_range;
        gpu_params.fresnel_hardness = render_params->fresnel_hardness;
        gpu_params.glare_range = render_params->glare_range;
        gpu_params.glare_convergence = render_params->glare_convergence;
        gpu_params.backlight_glare = render_params->backlight_glare;
        gpu_params.dispersion = render_params->dispersion;
        gpu_params.tint_r = render_params->tint_r;
        gpu_params.tint_g = render_params->tint_g;
        gpu_params.tint_b = render_params->tint_b;
        gpu_params.tint_intensity = render_params->tint_intensity;
        gpu_params.saturation = render_params->saturation;
        gpu_params.use_alpha_matte = render_params->use_alpha_matte ? 1 : 0;
        gpu_params.invert_matte = render_params->invert_matte ? 1 : 0;
        gpu_params.canvas_width = render_params->canvas_width;
        gpu_params.canvas_height = render_params->canvas_height;

        gpu_params.backdrop_width = backdrop_world->width;
        gpu_params.backdrop_height = backdrop_world->height;
        gpu_params.backdrop_pitch =
            backdrop_world->rowbytes / kGpuBytesPerPixel;
        gpu_params.backdrop_origin_x = backdrop_world->origin_x;
        gpu_params.backdrop_origin_y = backdrop_world->origin_y;
        gpu_params.material_pitch = material_pitch;
        if (render_params->use_alpha_matte) {
            gpu_params.alpha_width = matte_world->width;
            gpu_params.alpha_height = matte_world->height;
            gpu_params.alpha_pitch = matte_world->rowbytes / kGpuBytesPerPixel;
            gpu_params.alpha_origin_x = matte_world->origin_x;
            gpu_params.alpha_origin_y = matte_world->origin_y;
            gpu_params.alpha_field_pitch = matte_world->width;
        }

        gpu_params.output_width = output_world->width;
        gpu_params.output_height = output_world->height;
        gpu_params.output_pitch = output_world->rowbytes / kGpuBytesPerPixel;
        gpu_params.output_origin_x = output_world->origin_x;
        gpu_params.output_origin_y = output_world->origin_y;

        gpu_params.shape_center_x =
            0.5f * static_cast<float>(
                render_params->shape_rect.left +
                render_params->shape_rect.right);
        gpu_params.shape_center_y =
            0.5f * static_cast<float>(
                render_params->shape_rect.top +
                render_params->shape_rect.bottom);
        gpu_params.shape_half_width = std::max(
            1.0f,
            0.5f * static_cast<float>(
                render_params->shape_rect.right -
                render_params->shape_rect.left));
        gpu_params.shape_half_height = std::max(
            1.0f,
            0.5f * static_cast<float>(
                render_params->shape_rect.bottom -
                render_params->shape_rect.top));
        gpu_params.shape_count = std::max(
            0,
            std::min(
                static_cast<int>(render_params->shape_count),
                kGlassGpuMaxShapes));
        for (int index = 0; index < gpu_params.shape_count; ++index) {
            const GlassShapeDescriptor& source = render_params->shapes[index];
            GlassGpuShapeDescriptor& destination = gpu_params.shapes[index];
            destination.type = static_cast<int>(source.type);
            destination.center_x = source.center_x;
            destination.center_y = source.center_y;
            destination.half_width = source.half_width;
            destination.half_height = source.half_height;
            destination.corner_radius = source.corner_radius;
            destination.rotation_radians = source.rotation_radians;
        }

        const cudaError_t cuda_error = LaunchBetterAEGlassCuda(
            static_cast<const float*>(backdrop_memory),
            static_cast<const float*>(material_memory),
            static_cast<const float*>(matte_memory),
            static_cast<const float*>(distance_memory_a),
            static_cast<const unsigned int*>(alpha_state_memory),
            static_cast<float*>(output_memory),
            gpu_params,
            cuda_stream);
        work_submitted = true;
        if (cuda_error != cudaSuccess) {
            err = PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
    }

    // Scratch buffers may only be returned to AE after every queued use has
    // completed. Synchronization also turns asynchronous illegal accesses and
    // launch failures into a controlled plug-in error instead of a later crash.
    if (work_submitted) {
        const cudaError_t sync_error = cudaStreamSynchronize(cuda_stream);
        if (!err && sync_error != cudaSuccess) {
            err = PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
    }

    const auto free_device = [&](void*& memory) {
        if (!memory) {
            return;
        }
        const PF_Err free_err = gpu_suite->FreeDeviceMemory(
            in_data->effect_ref,
            extra->input->device_index,
            memory);
        memory = nullptr;
        if (!err && free_err) {
            err = free_err;
        }
    };
    free_device(distance_memory_a);
    free_device(distance_memory_b);
    free_device(alpha_state_memory);
    free_device(horizontal_memory);
    free_device(blurred_memory);

    if (matte_checked_out) {
        ERR2(extra->cb->checkin_layer_pixels(
            in_data->effect_ref,
            kMatteCheckoutId));
    }
    if (backdrop_checked_out) {
        ERR2(extra->cb->checkin_layer_pixels(
            in_data->effect_ref,
            kBackdropCheckoutId));
    }
    return err;
#endif
}
