#include "BetterAEGlassGpu.h"
#include "BetterAEGlassGpuShared.h"

#include "AEFX_SuiteHelper.h"
#include "AE_EffectGPUSuites.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <map>
#include <unordered_map>
#include <vector>

#if defined(BETTER_GLASS_ENABLE_CUDA)
#include <cuda_runtime.h>

class GpuScratchPool {
public:
    void* acquire(std::size_t bytes) {
        if (bytes == 0) return nullptr;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = pool_.lower_bound(bytes);
        if (it != pool_.end() && !it->second.empty()) {
            void* ptr = it->second.back();
            it->second.pop_back();
            return ptr;
        }
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, bytes) == cudaSuccess) {
            allocated_[ptr] = bytes;
            return ptr;
        }
        // Emergency memory pressure cleanup: flush pooled buffers and retry
        for (auto& pair : pool_) {
            for (void* p : pair.second) {
                cudaFree(p);
            }
        }
        pool_.clear();
        if (cudaMalloc(&ptr, bytes) == cudaSuccess) {
            allocated_[ptr] = bytes;
            return ptr;
        }
        return nullptr;
    }

    void release(void* ptr) {
        if (!ptr) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = allocated_.find(ptr);
        if (it != allocated_.end()) {
            pool_[it->second].push_back(ptr);
        } else {
            cudaFree(ptr);
        }
    }

    void releaseAll() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& pair : pool_) {
            for (void* ptr : pair.second) {
                cudaFree(ptr);
            }
        }
        pool_.clear();
        allocated_.clear();
    }

private:
    std::mutex mutex_;
    std::map<std::size_t, std::vector<void*>> pool_;
    std::unordered_map<void*, std::size_t> allocated_;
};

static GpuScratchPool g_gpu_scratch_pool;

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

bool extractCpuWorldToHostBgra(
    PF_EffectWorld* world,
    PF_PixelFormat format,
    std::vector<float>* host_bgra) {
    if (!world || !world->data || world->width <= 0 || world->height <= 0) {
        return false;
    }
    const A_long width = world->width;
    const A_long height = world->height;
    host_bgra->resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4);

    #pragma omp parallel for schedule(static)
    for (A_long y = 0; y < height; ++y) {
        const auto* row = reinterpret_cast<const std::uint8_t*>(world->data) +
                          static_cast<std::ptrdiff_t>(y) * world->rowbytes;
        for (A_long x = 0; x < width; ++x) {
            float alpha = 1.0f, r = 0.0f, g = 0.0f, b = 0.0f;
            if (format == PF_PixelFormat_ARGB32) {
                const auto& px = reinterpret_cast<const PF_Pixel8*>(row)[x];
                alpha = px.alpha / 255.0f;
                r = px.red / 255.0f;
                g = px.green / 255.0f;
                b = px.blue / 255.0f;
            } else if (format == PF_PixelFormat_ARGB64) {
                const auto& px = reinterpret_cast<const PF_Pixel16*>(row)[x];
                alpha = px.alpha / 32768.0f;
                r = px.red / 32768.0f;
                g = px.green / 32768.0f;
                b = px.blue / 32768.0f;
            } else if (format == PF_PixelFormat_ARGB128) {
                const auto& px = reinterpret_cast<const PF_PixelFloat*>(row)[x];
                alpha = px.alpha;
                r = px.red;
                g = px.green;
                b = px.blue;
            }
            const std::size_t index = (static_cast<std::size_t>(y) * width + x) * 4;
            (*host_bgra)[index + 0] = b;
            (*host_bgra)[index + 1] = g;
            (*host_bgra)[index + 2] = r;
            (*host_bgra)[index + 3] = alpha;
        }
    }
    return true;
}

bool writeHostBgraToCpuWorld(
    const std::vector<float>& host_bgra,
    PF_PixelFormat format,
    PF_EffectWorld* world) {
    if (!world || !world->data || world->width <= 0 || world->height <= 0) {
        return false;
    }
    const A_long width = world->width;
    const A_long height = world->height;

    #pragma omp parallel for schedule(static)
    for (A_long y = 0; y < height; ++y) {
        auto* row = reinterpret_cast<std::uint8_t*>(world->data) +
                    static_cast<std::ptrdiff_t>(y) * world->rowbytes;
        for (A_long x = 0; x < width; ++x) {
            const std::size_t index = (static_cast<std::size_t>(y) * width + x) * 4;
            const float b = host_bgra[index + 0];
            const float g = host_bgra[index + 1];
            const float r = host_bgra[index + 2];
            const float a = host_bgra[index + 3];

            if (format == PF_PixelFormat_ARGB32) {
                auto& px = reinterpret_cast<PF_Pixel8*>(row)[x];
                px.alpha = static_cast<std::uint8_t>(std::clamp(a * 255.0f + 0.5f, 0.0f, 255.0f));
                px.red   = static_cast<std::uint8_t>(std::clamp(r * 255.0f + 0.5f, 0.0f, 255.0f));
                px.green = static_cast<std::uint8_t>(std::clamp(g * 255.0f + 0.5f, 0.0f, 255.0f));
                px.blue  = static_cast<std::uint8_t>(std::clamp(b * 255.0f + 0.5f, 0.0f, 255.0f));
            } else if (format == PF_PixelFormat_ARGB64) {
                auto& px = reinterpret_cast<PF_Pixel16*>(row)[x];
                px.alpha = static_cast<std::uint16_t>(std::clamp(a * 32768.0f + 0.5f, 0.0f, 32768.0f));
                px.red   = static_cast<std::uint16_t>(std::clamp(r * 32768.0f + 0.5f, 0.0f, 32768.0f));
                px.green = static_cast<std::uint16_t>(std::clamp(g * 32768.0f + 0.5f, 0.0f, 32768.0f));
                px.blue  = static_cast<std::uint16_t>(std::clamp(b * 32768.0f + 0.5f, 0.0f, 32768.0f));
            } else if (format == PF_PixelFormat_ARGB128) {
                auto& px = reinterpret_cast<PF_PixelFloat*>(row)[x];
                px.alpha = a;
                px.red   = r;
                px.green = g;
                px.blue  = b;
            }
        }
    }
    return true;
}

}  // namespace

PF_Err GlassGPUDeviceSetup(
    PF_InData*,
    PF_OutData* out_data,
    PF_GPUDeviceSetupExtra* extra) {
#if defined(BETTER_GLASS_ENABLE_CUDA)
    if (extra && extra->input && extra->input->what_gpu == PF_GPU_Framework_CUDA) {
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
#if defined(BETTER_GLASS_ENABLE_CUDA)
    g_gpu_scratch_pool.releaseAll();
#endif
    return PF_Err_NONE;
}

#if defined(BETTER_GLASS_ENABLE_CUDA)
static int selectBestCudaDevice() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        return 0;
    }
    int best_device = 0;
    std::size_t max_vram = 0;
    for (int i = 0; i < device_count; ++i) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
            if (prop.totalGlobalMem > max_vram) {
                max_vram = prop.totalGlobalMem;
                best_device = i;
            }
        }
    }
    return best_device;
}
#endif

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
    const auto* render_params =
        static_cast<const GlassRenderParams*>(extra->input->pre_render_data);
    if (!render_params) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }
    // Only run CUDA kernels when AE is actually in CUDA mode.
    // DirectX/OpenGL GPU worlds contain non-CUDA pointers that would crash.
    if (extra->input->what_gpu != PF_GPU_Framework_CUDA) {
        return PF_Err_UNRECOGNIZED_PARAM_TYPE;
    }

    PF_Err err = PF_Err_NONE;
    PF_Err err2 = PF_Err_NONE;
    PF_EffectWorld* backdrop_world = nullptr;
    PF_EffectWorld* matte_world = nullptr;
    PF_EffectWorld* output_world = nullptr;
    bool backdrop_checked_out = false;
    bool matte_checked_out = false;
    void* uploaded_backdrop_device = nullptr;
    void* uploaded_matte_device = nullptr;
    void* uploaded_output_device = nullptr;
    std::vector<float> host_backdrop_bgra;
    std::vector<float> host_matte_bgra;
    std::vector<float> host_output_bgra;

    ERR(extra->cb->checkout_layer_pixels(
        in_data->effect_ref,
        kBackdropCheckoutId,
        &backdrop_world));
    backdrop_checked_out = !err;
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

    AEFX_SuiteScoper<PF_WorldSuite2> world_suite(
        in_data,
        kPFWorldSuite,
        kPFWorldSuiteVersion2,
        out_data);
    PF_PixelFormat backdrop_format = PF_PixelFormat_INVALID;
    PF_PixelFormat matte_format = PF_PixelFormat_INVALID;
    PF_PixelFormat output_format = PF_PixelFormat_INVALID;
    if (!err) {
        ERR(world_suite->PF_GetPixelFormat(backdrop_world, &backdrop_format));
        if (render_params->use_alpha_matte && matte_world) {
            ERR(world_suite->PF_GetPixelFormat(matte_world, &matte_format));
        }
        ERR(world_suite->PF_GetPixelFormat(output_world, &output_format));
    }

    cudaStream_t cuda_stream = nullptr;
    int target_device = -1;

    if (!err && extra->input->what_gpu == PF_GPU_Framework_CUDA && extra->input->device_index != -1) {
        target_device = static_cast<int>(extra->input->device_index);
        AEFX_SuiteScoper<PF_GPUDeviceSuite1> gpu_suite(
            in_data,
            kPFGPUDeviceSuite,
            kPFGPUDeviceSuiteVersion1,
            out_data);
        PF_GPUDeviceInfo device_info;
        AEFX_CLR_STRUCT(device_info);
        if (gpu_suite->GetDeviceInfo(
                in_data->effect_ref,
                extra->input->device_index,
                &device_info) == PF_Err_NONE) {
            cuda_stream = static_cast<cudaStream_t>(device_info.command_queuePV);
        }
    } else {
        target_device = selectBestCudaDevice();
    }
    if (target_device >= 0) {
        cudaSetDevice(target_device);
    }

    void* backdrop_memory = nullptr;
    void* matte_memory = nullptr;
    void* output_memory = nullptr;
    if (!err) {
        // Backdrop upload logic
        if (backdrop_format == PF_PixelFormat_GPU_BGRA128) {
            AEFX_SuiteScoper<PF_GPUDeviceSuite1> gpu_suite(
                in_data,
                kPFGPUDeviceSuite,
                kPFGPUDeviceSuiteVersion1,
                out_data);
            gpu_suite->GetGPUWorldData(
                in_data->effect_ref,
                backdrop_world,
                &backdrop_memory);
        }
        if (!backdrop_memory && extractCpuWorldToHostBgra(backdrop_world, backdrop_format, &host_backdrop_bgra)) {
            const std::size_t bytes = host_backdrop_bgra.size() * sizeof(float);
            uploaded_backdrop_device = g_gpu_scratch_pool.acquire(bytes);
            if (uploaded_backdrop_device) {
                cudaMemcpyAsync(
                    uploaded_backdrop_device,
                    host_backdrop_bgra.data(),
                    bytes,
                    cudaMemcpyHostToDevice,
                    cuda_stream);
                backdrop_memory = uploaded_backdrop_device;
            } else {
                err = PF_Err_OUT_OF_MEMORY;
            }
        } else if (!backdrop_memory) {
            err = PF_Err_BAD_CALLBACK_PARAM;
        }

        // Matte upload logic
        if (!err && render_params->use_alpha_matte && matte_world) {
            if (matte_format == PF_PixelFormat_GPU_BGRA128) {
                AEFX_SuiteScoper<PF_GPUDeviceSuite1> gpu_suite(
                    in_data,
                    kPFGPUDeviceSuite,
                    kPFGPUDeviceSuiteVersion1,
                    out_data);
                gpu_suite->GetGPUWorldData(
                    in_data->effect_ref,
                    matte_world,
                    &matte_memory);
            }
            if (!matte_memory && extractCpuWorldToHostBgra(matte_world, matte_format, &host_matte_bgra)) {
                const std::size_t bytes = host_matte_bgra.size() * sizeof(float);
                uploaded_matte_device = g_gpu_scratch_pool.acquire(bytes);
                if (uploaded_matte_device) {
                    cudaMemcpyAsync(
                        uploaded_matte_device,
                        host_matte_bgra.data(),
                        bytes,
                        cudaMemcpyHostToDevice,
                        cuda_stream);
                    matte_memory = uploaded_matte_device;
                } else {
                    err = PF_Err_OUT_OF_MEMORY;
                }
            } else if (!matte_memory) {
                err = PF_Err_BAD_CALLBACK_PARAM;
            }
        }

        // Output buffer allocation
        if (!err) {
            if (output_format == PF_PixelFormat_GPU_BGRA128) {
                AEFX_SuiteScoper<PF_GPUDeviceSuite1> gpu_suite(
                    in_data,
                    kPFGPUDeviceSuite,
                    kPFGPUDeviceSuiteVersion1,
                    out_data);
                gpu_suite->GetGPUWorldData(
                    in_data->effect_ref,
                    output_world,
                    &output_memory);
            }
            if (!output_memory && output_world && output_world->width > 0 && output_world->height > 0) {
                const std::size_t bytes = static_cast<std::size_t>(output_world->width) *
                                          static_cast<std::size_t>(output_world->height) * 4 * sizeof(float);
                uploaded_output_device = g_gpu_scratch_pool.acquire(bytes);
                if (uploaded_output_device) {
                    output_memory = uploaded_output_device;
                } else {
                    err = PF_Err_OUT_OF_MEMORY;
                }
            } else if (!output_memory) {
                err = PF_Err_BAD_CALLBACK_PARAM;
            }
        }
    }

    void* distance_memory_a = nullptr;
    void* distance_memory_b = nullptr;
    void* alpha_state_memory = nullptr;
    if (!err && render_params->use_alpha_matte && matte_world && matte_world->width > 0 && matte_world->height > 0) {
        const std::size_t distance_bytes = static_cast<std::size_t>(matte_world->width) *
                                           static_cast<std::size_t>(matte_world->height) * 4 * sizeof(float);
        const std::size_t state_bytes = 2 * sizeof(unsigned int);

        distance_memory_a = g_gpu_scratch_pool.acquire(distance_bytes);
        distance_memory_b = g_gpu_scratch_pool.acquire(distance_bytes);
        alpha_state_memory = g_gpu_scratch_pool.acquire(state_bytes);
        if (!distance_memory_a || !distance_memory_b || !alpha_state_memory) {
            err = PF_Err_OUT_OF_MEMORY;
        }
    }

    if (!err && render_params->use_alpha_matte && matte_world && distance_memory_a && distance_memory_b && alpha_state_memory) {
        GlassGpuDistanceParams distance_params{};
        distance_params.width = matte_world->width;
        distance_params.height = matte_world->height;
        distance_params.alpha_pitch =
            (matte_format == PF_PixelFormat_GPU_BGRA128)
                ? (matte_world->rowbytes / kGpuBytesPerPixel)
                : matte_world->width;
        distance_params.field_pitch = matte_world->width;
        distance_params.invert_matte =
            render_params->invert_matte ? 1 : 0;
        const cudaError_t cuda_error =
            LaunchBetterAEGlassAlphaDistanceCuda(
                static_cast<const float*>(matte_memory),
                static_cast<float*>(distance_memory_a),
                static_cast<float*>(distance_memory_b),
                static_cast<unsigned int*>(alpha_state_memory),
                distance_params,
                cuda_stream);
        if (cuda_error != cudaSuccess) {
            err = PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
    }

    const A_long blur_radius =
        render_params->frost > 0.0f
            ? std::max<A_long>(
                  1,
                  std::min<A_long>(
                      kGlassGpuMaxBlurRadius,
                      static_cast<A_long>(std::ceil(
                          render_params->frost *
                          static_cast<float>(kGlassGpuMaxBlurRadius)))))
            : 0;
    void* material_memory = backdrop_memory;
    A_long material_pitch = (backdrop_format == PF_PixelFormat_GPU_BGRA128)
                                ? backdrop_world->rowbytes
                                : (backdrop_world->width * kGpuBytesPerPixel);

    void* horizontal_memory = nullptr;
    void* blurred_memory = nullptr;
    if (!err && blur_radius > 0 && backdrop_world && backdrop_world->width > 0 && backdrop_world->height > 0) {
        const std::size_t backdrop_bytes = static_cast<std::size_t>(backdrop_world->width) *
                                            static_cast<std::size_t>(backdrop_world->height) * 4 * sizeof(float);
        horizontal_memory = g_gpu_scratch_pool.acquire(backdrop_bytes);
        blurred_memory = g_gpu_scratch_pool.acquire(backdrop_bytes);
        if (horizontal_memory && blurred_memory) {
            GlassGpuBlurParams horizontal_params{};
            horizontal_params.width = backdrop_world->width;
            horizontal_params.height = backdrop_world->height;
            horizontal_params.input_pitch =
                (backdrop_format == PF_PixelFormat_GPU_BGRA128)
                    ? (backdrop_world->rowbytes / kGpuBytesPerPixel)
                    : backdrop_world->width;
            horizontal_params.output_pitch = backdrop_world->width;
            fillGaussianWeights(blur_radius, &horizontal_params);

            GlassGpuBlurParams vertical_params = horizontal_params;
            vertical_params.input_pitch = backdrop_world->width;
            vertical_params.output_pitch = backdrop_world->width;

            const cudaError_t cuda_error =
                LaunchBetterAEGlassGaussianCuda(
                    static_cast<const float*>(backdrop_memory),
                    static_cast<float*>(horizontal_memory),
                    static_cast<float*>(blurred_memory),
                    horizontal_params,
                    vertical_params,
                    cuda_stream);
            if (cuda_error == cudaSuccess) {
                material_memory = blurred_memory;
                material_pitch = backdrop_world->width * kGpuBytesPerPixel;
            } else {
                err = PF_Err_INTERNAL_STRUCT_DAMAGED;
            }
        } else {
            err = PF_Err_OUT_OF_MEMORY;
        }
    }

    if (!err) {
        GlassGpuParams gpu_params{};
        gpu_params.refraction = render_params->refraction;
        gpu_params.depth = render_params->depth;
        gpu_params.magnify = render_params->magnify;
        gpu_params.effect_scale =
            std::max(0.05f, render_params->effect_scale);
        gpu_params.rim_scale =
            std::max(0.05f, render_params->rim_scale);
        gpu_params.edge_smoothing =
            std::max(0.0f, render_params->edge_smoothing);
        gpu_params.light_angle_radians =
            render_params->light_angle_radians;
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
        gpu_params.use_alpha_matte =
            render_params->use_alpha_matte ? 1 : 0;
        gpu_params.invert_matte =
            render_params->invert_matte ? 1 : 0;
        gpu_params.canvas_width = render_params->canvas_width;
        gpu_params.canvas_height = render_params->canvas_height;

        gpu_params.backdrop_width = backdrop_world->width;
        gpu_params.backdrop_height = backdrop_world->height;
        gpu_params.backdrop_pitch =
            (backdrop_format == PF_PixelFormat_GPU_BGRA128)
                ? (backdrop_world->rowbytes / kGpuBytesPerPixel)
                : backdrop_world->width;
        gpu_params.backdrop_origin_x = backdrop_world->origin_x;
        gpu_params.backdrop_origin_y = backdrop_world->origin_y;
        gpu_params.material_pitch =
            material_pitch / kGpuBytesPerPixel;
        if (render_params->use_alpha_matte && matte_world) {
            gpu_params.alpha_width = matte_world->width;
            gpu_params.alpha_height = matte_world->height;
            gpu_params.alpha_pitch =
                (matte_format == PF_PixelFormat_GPU_BGRA128)
                    ? (matte_world->rowbytes / kGpuBytesPerPixel)
                    : matte_world->width;
            gpu_params.alpha_origin_x = matte_world->origin_x;
            gpu_params.alpha_origin_y = matte_world->origin_y;
            gpu_params.alpha_field_pitch = matte_world->width;
        }

        gpu_params.output_width = output_world->width;
        gpu_params.output_height = output_world->height;
        gpu_params.output_pitch =
            uploaded_output_device ? output_world->width : (output_world->rowbytes / kGpuBytesPerPixel);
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
        gpu_params.shape_half_width =
            std::max(
                1.0f,
                0.5f * static_cast<float>(
                    render_params->shape_rect.right -
                    render_params->shape_rect.left));
        gpu_params.shape_half_height =
            std::max(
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
            const GlassShapeDescriptor& source =
                render_params->shapes[index];
            GlassGpuShapeDescriptor& destination =
                gpu_params.shapes[index];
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
        if (cuda_error != cudaSuccess) {
            err = PF_Err_INTERNAL_STRUCT_DAMAGED;
        } else if (uploaded_output_device) {
            const std::size_t bytes = static_cast<std::size_t>(output_world->width) *
                                      static_cast<std::size_t>(output_world->height) * 4 * sizeof(float);
            host_output_bgra.resize(static_cast<std::size_t>(output_world->width) * output_world->height * 4);
            if (cudaMemcpyAsync(
                    host_output_bgra.data(),
                    uploaded_output_device,
                    bytes,
                    cudaMemcpyDeviceToHost,
                    cuda_stream) == cudaSuccess) {
                cudaStreamSynchronize(cuda_stream);
                writeHostBgraToCpuWorld(host_output_bgra, output_format, output_world);
            } else {
                err = PF_Err_INTERNAL_STRUCT_DAMAGED;
            }
        }
    }

    if (distance_memory_a) {
        g_gpu_scratch_pool.release(distance_memory_a);
        distance_memory_a = nullptr;
    }
    if (distance_memory_b) {
        g_gpu_scratch_pool.release(distance_memory_b);
        distance_memory_b = nullptr;
    }
    if (alpha_state_memory) {
        g_gpu_scratch_pool.release(alpha_state_memory);
        alpha_state_memory = nullptr;
    }
    if (horizontal_memory) {
        g_gpu_scratch_pool.release(horizontal_memory);
        horizontal_memory = nullptr;
    }
    if (blurred_memory) {
        g_gpu_scratch_pool.release(blurred_memory);
        blurred_memory = nullptr;
    }
    if (uploaded_backdrop_device) {
        g_gpu_scratch_pool.release(uploaded_backdrop_device);
        uploaded_backdrop_device = nullptr;
    }
    if (uploaded_matte_device) {
        g_gpu_scratch_pool.release(uploaded_matte_device);
        uploaded_matte_device = nullptr;
    }
    if (uploaded_output_device) {
        g_gpu_scratch_pool.release(uploaded_output_device);
        uploaded_output_device = nullptr;
    }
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
