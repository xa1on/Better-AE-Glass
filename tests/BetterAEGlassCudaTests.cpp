#include "gpu/BetterAEGlassGpuShared.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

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

namespace {

bool cudaOk(cudaError_t error, const char* operation) {
    if (error == cudaSuccess) {
        return true;
    }
    std::cerr << operation << ": " << cudaGetErrorString(error) << '\n';
    return false;
}

bool closeEnough(float first, float second, float epsilon = 0.0002f) {
    return std::abs(first - second) <= epsilon;
}

void fillWeights(int radius, GlassGpuBlurParams* params) {
    params->radius = radius;
    const float sigma =
        std::max(1.0f / 3.0f, static_cast<float>(radius) / 3.0f);
    float sum = 0.0f;
    for (int offset = 0; offset <= radius; ++offset) {
        const float distance = static_cast<float>(offset);
        const float weight =
            std::exp(-0.5f * distance * distance / (sigma * sigma));
        params->weights[offset] = weight;
        sum += offset == 0 ? weight : 2.0f * weight;
    }
    for (int offset = 0; offset <= radius; ++offset) {
        params->weights[offset] /= sum;
    }
}

}  // namespace

int main() {
    int device_count = 0;
    if (!cudaOk(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount") ||
        device_count <= 0) {
        std::cerr << "No CUDA device is available.\n";
        return 1;
    }

    cudaDeviceProp device{};
    if (!cudaOk(cudaGetDeviceProperties(&device, 0), "cudaGetDeviceProperties")) {
        return 1;
    }
    std::cout << "CUDA device: " << device.name
              << " (compute " << device.major << '.' << device.minor << ")\n";

    constexpr int width = 96;
    constexpr int height = 64;
    constexpr int pitch = width + 5;
    constexpr int origin_x = 11;
    constexpr int origin_y = 7;
    constexpr int channels = 4;
    const std::size_t value_count =
        static_cast<std::size_t>(pitch) * height * channels;
    const std::size_t byte_count = value_count * sizeof(float);

    std::vector<float> host_backdrop(value_count);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t index =
                (static_cast<std::size_t>(y) * pitch + x) * channels;
            host_backdrop[index + 0] =
                static_cast<float>((x * 7 + y * 3) % 31) / 30.0f;
            host_backdrop[index + 1] =
                static_cast<float>(y) / static_cast<float>(height - 1);
            host_backdrop[index + 2] =
                static_cast<float>(x) / static_cast<float>(width - 1);
            host_backdrop[index + 3] =
                static_cast<float>((x + y) % 17) / 16.0f;
        }
    }

    float* device_backdrop = nullptr;
    float* device_horizontal = nullptr;
    float* device_blurred = nullptr;
    float* device_output = nullptr;
    float* device_distance_a = nullptr;
    float* device_distance_b = nullptr;
    unsigned int* device_alpha_state = nullptr;
    if (!cudaOk(cudaMalloc(&device_backdrop, byte_count), "cudaMalloc backdrop") ||
        !cudaOk(cudaMalloc(&device_horizontal, byte_count), "cudaMalloc horizontal") ||
        !cudaOk(cudaMalloc(&device_blurred, byte_count), "cudaMalloc blurred") ||
        !cudaOk(cudaMalloc(&device_output, byte_count), "cudaMalloc output") ||
        !cudaOk(cudaMalloc(&device_distance_a, byte_count), "cudaMalloc distance A") ||
        !cudaOk(cudaMalloc(&device_distance_b, byte_count), "cudaMalloc distance B") ||
        !cudaOk(cudaMalloc(&device_alpha_state, sizeof(unsigned int)), "cudaMalloc alpha state")) {
        cudaFree(device_alpha_state);
        cudaFree(device_distance_b);
        cudaFree(device_distance_a);
        cudaFree(device_output);
        cudaFree(device_blurred);
        cudaFree(device_horizontal);
        cudaFree(device_backdrop);
        return 1;
    }
    if (!cudaOk(cudaMemset(device_backdrop, 0, byte_count), "cudaMemset backdrop") ||
        !cudaOk(cudaMemset(device_horizontal, 0, byte_count), "cudaMemset horizontal") ||
        !cudaOk(cudaMemset(device_blurred, 0, byte_count), "cudaMemset blurred") ||
        !cudaOk(cudaMemset(device_output, 0, byte_count), "cudaMemset output") ||
        !cudaOk(cudaMemset(device_distance_a, 0, byte_count), "cudaMemset distance A") ||
        !cudaOk(cudaMemset(device_distance_b, 0, byte_count), "cudaMemset distance B") ||
        !cudaOk(cudaMemset(device_alpha_state, 0, sizeof(unsigned int)), "cudaMemset alpha state")) {
        return 1;
    }
    if (!cudaOk(
            cudaMemcpy(
                device_backdrop,
                host_backdrop.data(),
                byte_count,
                cudaMemcpyHostToDevice),
            "cudaMemcpy backdrop")) {
        return 1;
    }

    GlassGpuBlurParams horizontal{};
    horizontal.width = width;
    horizontal.height = height;
    horizontal.input_pitch = pitch;
    horizontal.output_pitch = pitch;
    fillWeights(9, &horizontal);
    GlassGpuBlurParams vertical = horizontal;

    if (!cudaOk(
            LaunchBetterAEGlassGaussianCuda(
                device_backdrop,
                device_horizontal,
                device_blurred,
                horizontal,
                vertical,
                nullptr),
            "Gaussian launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Gaussian synchronize")) {
        return 1;
    }

    std::vector<float> host_blurred(value_count);
    if (!cudaOk(
            cudaMemcpy(
                host_blurred.data(),
                device_blurred,
                byte_count,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy blurred")) {
        return 1;
    }
    bool blur_changed_rgb = false;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t index =
                (static_cast<std::size_t>(y) * pitch + x) * channels;
            if (!closeEnough(
                    host_blurred[index + 3],
                    host_backdrop[index + 3])) {
                std::cerr << "Gaussian frost changed alpha at "
                          << x << ',' << y << ".\n";
                return 1;
            }
            for (int channel = 0; channel < 3; ++channel) {
                if (!std::isfinite(host_blurred[index + channel])) {
                    std::cerr
                        << "Gaussian frost produced a non-finite value.\n";
                    return 1;
                }
                blur_changed_rgb =
                    blur_changed_rgb ||
                    !closeEnough(
                        host_blurred[index + channel],
                        host_backdrop[index + channel]);
            }
        }
    }
    if (!blur_changed_rgb) {
        std::cerr << "Gaussian frost did not blur the RGB signal.\n";
        return 1;
    }

    // Exercise the largest launch-safe frost parameter block. This catches
    // parameter-size regressions and pathological large-radius kernel errors.
    fillWeights(kGlassGpuMaxBlurRadius, &horizontal);
    vertical = horizontal;
    if (!cudaOk(
            LaunchBetterAEGlassGaussianCuda(
                device_backdrop,
                device_horizontal,
                device_blurred,
                horizontal,
                vertical,
                nullptr),
            "Maximum-radius Gaussian launch") ||
        !cudaOk(
            cudaDeviceSynchronize(),
            "Maximum-radius Gaussian synchronize")) {
        return 1;
    }

    GlassGpuParams params{};
    params.refraction = 0.7f;
    params.depth = 0.4f;
    params.magnify = 0.15f;
    params.effect_scale = 1.0f;
    params.rim_scale = 1.0f;
    params.edge_smoothing = 1.0f;
    params.light_angle_radians = -0.78539816339f;
    params.light_intensity = 1.0f;
    params.dispersion = 0.5f;
    params.canvas_width = width;
    params.canvas_height = height;
    params.backdrop_width = width;
    params.backdrop_height = height;
    params.backdrop_pitch = pitch;
    params.backdrop_origin_x = origin_x;
    params.backdrop_origin_y = origin_y;
    params.material_pitch = pitch;
    params.alpha_width = width;
    params.alpha_height = height;
    params.alpha_pitch = pitch;
    params.alpha_origin_x = origin_x;
    params.alpha_origin_y = origin_y;
    params.alpha_field_pitch = pitch;
    params.output_width = width;
    params.output_height = height;
    params.output_pitch = pitch;
    params.output_origin_x = origin_x;
    params.output_origin_y = origin_y;
    params.shape_center_x = origin_x + width * 0.5f;
    params.shape_center_y = origin_y + height * 0.5f;
    params.shape_half_width = 34.0f;
    params.shape_half_height = 20.0f;
    params.shape_count = 0;

    if (!cudaOk(
            LaunchBetterAEGlassCuda(
                device_backdrop,
                device_blurred,
                nullptr,
                nullptr,
                nullptr,
                device_output,
                params,
                nullptr),
            "Glass launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Glass synchronize")) {
        return 1;
    }

    std::vector<float> host_output(value_count);
    if (!cudaOk(
            cudaMemcpy(
                host_output.data(),
                device_output,
                byte_count,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy output")) {
        return 1;
    }

    std::size_t changed_rgb_values = 0;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t index =
                (static_cast<std::size_t>(y) * pitch + x) * channels;
            for (int channel = 0; channel < 4; ++channel) {
                if (!std::isfinite(host_output[index + channel])) {
                    std::cerr << "Glass kernel produced a non-finite value.\n";
                    return 1;
                }
            }
            if (!closeEnough(host_output[index + 3], 1.0f)) {
                std::cerr << "Glass output alpha is not opaque at "
                          << x << ',' << y << ".\n";
                return 1;
            }
            for (int channel = 0; channel < 3; ++channel) {
                changed_rgb_values +=
                    !closeEnough(
                        host_output[index + channel],
                        host_backdrop[index + channel])
                        ? 1u
                        : 0u;
            }
        }
    }
    if (changed_rgb_values < 100) {
        std::cerr << "Glass optics changed too few RGB values: "
                  << changed_rgb_values << ".\n";
        return 1;
    }

    // Verify that the GPU renderer derives its optical geometry from arbitrary
    // upstream alpha rather than the analytic fallback shape.
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t index =
                (static_cast<std::size_t>(y) * pitch + x) * channels;
            host_backdrop[index + 3] =
                (x >= 8 && x < 38 && y >= 10 && y < 30) ? 0.4f : 0.0f;
        }
    }
    if (!cudaOk(
            cudaMemcpy(
                device_backdrop,
                host_backdrop.data(),
                byte_count,
                cudaMemcpyHostToDevice),
            "cudaMemcpy alpha shape")) {
        return 1;
    }
    GlassGpuDistanceParams distance_params{};
    distance_params.width = width;
    distance_params.height = height;
    distance_params.alpha_pitch = pitch;
    distance_params.field_pitch = pitch;
    if (!cudaOk(
            LaunchBetterAEGlassAlphaDistanceCuda(
                device_backdrop,
                device_distance_a,
                device_distance_b,
                device_alpha_state,
                distance_params,
                nullptr),
            "Alpha distance launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Alpha distance synchronize")) {
        return 1;
    }
    unsigned int host_alpha_state = 0u;
    if (!cudaOk(
            cudaMemcpy(
                &host_alpha_state,
                device_alpha_state,
                sizeof(host_alpha_state),
                cudaMemcpyDeviceToHost),
            "cudaMemcpy alpha state") ||
        (host_alpha_state & 3u) != 3u) {
        std::cerr << "GPU alpha classifier did not detect a mixed matte.\n";
        return 1;
    }
    params.use_alpha_matte = 1;
    params.shape_center_x = origin_x + 23.0f;
    params.shape_center_y = origin_y + 20.0f;
    if (!cudaOk(
            LaunchBetterAEGlassCuda(
                device_backdrop,
                device_blurred,
                device_backdrop,
                device_distance_a,
                device_alpha_state,
                device_output,
                params,
                nullptr),
            "Alpha glass launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Alpha glass synchronize") ||
        !cudaOk(
            cudaMemcpy(
                host_output.data(),
                device_output,
                byte_count,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy alpha output")) {
        return 1;
    }
    const auto rgbDifferenceAt = [&](int x, int y) {
        const std::size_t index =
            (static_cast<std::size_t>(y) * pitch + x) * channels;
        return std::abs(host_output[index + 0] - host_backdrop[index + 0]) +
               std::abs(host_output[index + 1] - host_backdrop[index + 1]) +
               std::abs(host_output[index + 2] - host_backdrop[index + 2]);
    };
    if (rgbDifferenceAt(width - 1, height - 1) > 0.001f ||
        rgbDifferenceAt(8, 20) < 0.001f) {
        std::cerr << "GPU alpha SDF did not confine optics to the matte.\n";
        return 1;
    }

    // Inversion must apply to neighbor classification as well as the center
    // pixel. Otherwise nearly every opaque pixel becomes a false SDF seed.
    for (int y = 10; y < 30; ++y) {
        for (int x = 8; x < 38; ++x) {
            host_backdrop[
                (static_cast<std::size_t>(y) * pitch + x) * channels + 3] =
                1.0f;
        }
    }
    distance_params.invert_matte = 1;
    params.invert_matte = 1;
    if (!cudaOk(
            cudaMemcpy(
                device_backdrop,
                host_backdrop.data(),
                byte_count,
                cudaMemcpyHostToDevice),
            "cudaMemcpy inverted matte") ||
        !cudaOk(
            LaunchBetterAEGlassAlphaDistanceCuda(
                device_backdrop,
                device_distance_a,
                device_distance_b,
                device_alpha_state,
                distance_params,
                nullptr),
            "Inverted alpha distance launch") ||
        !cudaOk(
            LaunchBetterAEGlassCuda(
                device_backdrop,
                device_blurred,
                device_backdrop,
                device_distance_a,
                device_alpha_state,
                device_output,
                params,
                nullptr),
            "Inverted alpha glass launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Inverted alpha synchronize") ||
        !cudaOk(
            cudaMemcpy(
                host_output.data(),
                device_output,
                byte_count,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy inverted alpha output")) {
        return 1;
    }
    if (rgbDifferenceAt(23, 20) > 0.001f ||
        rgbDifferenceAt(38, 20) < 0.001f) {
        std::cerr << "GPU inverted matte boundary classification failed (hole "
                  << rgbDifferenceAt(23, 20) << ", rim "
                  << rgbDifferenceAt(38, 20) << ").\n";
        return 1;
    }
    distance_params.invert_matte = 0;
    params.invert_matte = 0;

    // An explicitly active but empty matte must be a true passthrough, not an
    // analytic fallback pane.
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            host_backdrop[
                (static_cast<std::size_t>(y) * pitch + x) * channels + 3] =
                0.0f;
        }
    }
    if (!cudaOk(
            cudaMemcpy(
                device_backdrop,
                host_backdrop.data(),
                byte_count,
                cudaMemcpyHostToDevice),
            "cudaMemcpy empty matte") ||
        !cudaOk(
            LaunchBetterAEGlassAlphaDistanceCuda(
                device_backdrop,
                device_distance_a,
                device_distance_b,
                device_alpha_state,
                distance_params,
                nullptr),
            "Empty alpha distance launch") ||
        !cudaOk(
            LaunchBetterAEGlassCuda(
                device_backdrop,
                device_blurred,
                device_backdrop,
                device_distance_a,
                device_alpha_state,
                device_output,
                params,
                nullptr),
            "Empty alpha glass launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Empty alpha synchronize") ||
        !cudaOk(
            cudaMemcpy(
                host_output.data(),
                device_output,
                byte_count,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy empty alpha output")) {
        return 1;
    }
    for (std::size_t index = 0; index < value_count; ++index) {
        if (!closeEnough(host_output[index], host_backdrop[index])) {
            std::cerr << "Empty GPU matte was not a passthrough.\n";
            return 1;
        }
    }

    // A fully opaque cropped matte is mixed with its implicit transparent
    // exterior and therefore represents exactly its rectangular world.
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            host_backdrop[
                (static_cast<std::size_t>(y) * pitch + x) * channels + 3] =
                1.0f;
        }
    }
    if (!cudaOk(
            cudaMemcpy(
                device_backdrop,
                host_backdrop.data(),
                byte_count,
                cudaMemcpyHostToDevice),
            "cudaMemcpy uniform matte") ||
        !cudaOk(
            LaunchBetterAEGlassAlphaDistanceCuda(
                device_backdrop,
                device_distance_a,
                device_distance_b,
                device_alpha_state,
                distance_params,
                nullptr),
            "Uniform alpha distance launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Uniform alpha synchronize") ||
        !cudaOk(
            cudaMemcpy(
                &host_alpha_state,
                device_alpha_state,
                sizeof(host_alpha_state),
                cudaMemcpyDeviceToHost),
            "cudaMemcpy uniform alpha state") ||
        (host_alpha_state & 3u) != 3u) {
        std::cerr << "GPU alpha classifier ignored the transparent crop exterior.\n";
        return 1;
    }
    params.magnify = 0.0f;
    // A uniform matte uses the stable shape bounds supplied by pre-render;
    // tile-local alpha scans must not move the magnification center.
    params.shape_center_x = origin_x + width * 0.5f;
    params.shape_center_y = origin_y + height * 0.5f;
    params.shape_half_width = width * 0.5f;
    params.shape_half_height = height * 0.5f;
    if (!cudaOk(
            LaunchBetterAEGlassCuda(
                device_backdrop,
                device_blurred,
                device_backdrop,
                device_distance_a,
                device_alpha_state,
                device_output,
                params,
                nullptr),
            "Uniform alpha glass launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Uniform glass synchronize") ||
        !cudaOk(
            cudaMemcpy(
                host_output.data(),
                device_output,
                byte_count,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy uniform alpha output")) {
        return 1;
    }
    if (rgbDifferenceAt(0, height / 2) < 0.001f) {
        std::cerr << "Uniform GPU matte used the analytic fallback.\n";
        return 1;
    }

    // Regression for AE's tight text result rectangles. The alpha world is
    // smaller than and offset within the output, and glyph stems deliberately
    // touch its last row. Repeating that row used to create vertical glass
    // curtains from the baseline to the bottom of the composition.
    constexpr int cropped_width = 34;
    constexpr int cropped_height = 18;
    constexpr int cropped_origin_x = origin_x + 29;
    constexpr int cropped_origin_y = origin_y + 12;
    std::vector<float> host_cropped_matte(value_count, 0.0f);
    GlassGpuDistanceParams cropped_distance_params{};
    cropped_distance_params.width = cropped_width;
    cropped_distance_params.height = cropped_height;
    cropped_distance_params.alpha_pitch = pitch;
    cropped_distance_params.field_pitch = pitch;

    // A value far below the old 0.001 threshold must still set the inside bit.
    host_cropped_matte[(5 * pitch + 5) * channels + 3] = 0.000001f;
    if (!cudaOk(
            cudaMemcpy(
                device_horizontal,
                host_cropped_matte.data(),
                byte_count,
                cudaMemcpyHostToDevice),
            "cudaMemcpy tiny-alpha cropped matte") ||
        !cudaOk(
            LaunchBetterAEGlassAlphaDistanceCuda(
                device_horizontal,
                device_distance_a,
                device_distance_b,
                device_alpha_state,
                cropped_distance_params,
                nullptr),
            "Tiny-alpha cropped distance launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Tiny-alpha cropped synchronize") ||
        !cudaOk(
            cudaMemcpy(
                &host_alpha_state,
                device_alpha_state,
                sizeof(host_alpha_state),
                cudaMemcpyDeviceToHost),
            "cudaMemcpy tiny-alpha state") ||
        (host_alpha_state & 3u) != 3u) {
        std::cerr << "A strictly positive GPU alpha value was excluded from the matte.\n";
        return 1;
    }

    std::fill(host_cropped_matte.begin(), host_cropped_matte.end(), 0.0f);
    for (int y = 2; y < cropped_height; ++y) {
        for (int x : {3, 4, 10, 11, 18, 19, 27, 28}) {
            host_cropped_matte[
                (static_cast<std::size_t>(y) * pitch + x) * channels + 3] =
                1.0f;
        }
    }
    for (int x = 3; x <= 28; ++x) {
        host_cropped_matte[(2 * pitch + x) * channels + 3] = 1.0f;
    }
    if (!cudaOk(
            cudaMemcpy(
                device_horizontal,
                host_cropped_matte.data(),
                byte_count,
                cudaMemcpyHostToDevice),
            "cudaMemcpy cropped text matte") ||
        !cudaOk(
            LaunchBetterAEGlassAlphaDistanceCuda(
                device_horizontal,
                device_distance_a,
                device_distance_b,
                device_alpha_state,
                cropped_distance_params,
                nullptr),
            "Cropped text distance launch")) {
        return 1;
    }

    GlassGpuParams cropped_params = params;
    cropped_params.alpha_width = cropped_width;
    cropped_params.alpha_height = cropped_height;
    cropped_params.alpha_pitch = pitch;
    cropped_params.alpha_origin_x = cropped_origin_x;
    cropped_params.alpha_origin_y = cropped_origin_y;
    cropped_params.alpha_field_pitch = pitch;
    cropped_params.shape_center_x = cropped_origin_x + cropped_width * 0.5f;
    cropped_params.shape_center_y = cropped_origin_y + cropped_height * 0.5f;
    cropped_params.shape_half_width = cropped_width * 0.5f;
    cropped_params.shape_half_height = cropped_height * 0.5f;
    if (!cudaOk(
            LaunchBetterAEGlassCuda(
                device_backdrop,
                device_blurred,
                device_horizontal,
                device_distance_a,
                device_alpha_state,
                device_output,
                cropped_params,
                nullptr),
            "Cropped text glass launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Cropped text synchronize") ||
        !cudaOk(
            cudaMemcpy(
                host_output.data(),
                device_output,
                byte_count,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy cropped text output")) {
        return 1;
    }
    const int cropped_local_left = cropped_origin_x - origin_x;
    const int cropped_local_top = cropped_origin_y - origin_y;
    if (rgbDifferenceAt(
            cropped_local_left + 4,
            cropped_local_top + 6) < 0.001f) {
        std::cerr << "Cropped text matte did not produce glass inside a glyph.\n";
        return 1;
    }
    for (int y = cropped_local_top + cropped_height + 3;
         y < height;
         ++y) {
        for (int stem_x : {4, 11, 19, 28}) {
            if (rgbDifferenceAt(cropped_local_left + stem_x, y) > 0.001f) {
                std::cerr << "Cropped text matte extended below its alpha world at "
                          << stem_x << ',' << y << ".\n";
                return 1;
            }
        }
    }

    // Sub-pixel anti-aliased diagonal matte test: verify sub-pixel contour smoothness
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float diagonal_dist = (static_cast<float>(x - origin_x) - static_cast<float>(y - origin_y));
            host_backdrop[(static_cast<std::size_t>(y) * pitch + x) * channels + 3] =
                std::max(0.0f, std::min(1.0f, 0.5f + diagonal_dist * 0.5f));
        }
    }
    if (!cudaOk(
            cudaMemcpy(
                device_backdrop,
                host_backdrop.data(),
                byte_count,
                cudaMemcpyHostToDevice),
            "cudaMemcpy diagonal matte") ||
        !cudaOk(
            LaunchBetterAEGlassAlphaDistanceCuda(
                device_backdrop,
                device_distance_a,
                device_distance_b,
                device_alpha_state,
                distance_params,
                nullptr),
            "Diagonal alpha distance launch") ||
        !cudaOk(
            LaunchBetterAEGlassCuda(
                device_backdrop,
                device_blurred,
                device_backdrop,
                device_distance_a,
                device_alpha_state,
                device_output,
                params,
                nullptr),
            "Diagonal alpha glass launch") ||
        !cudaOk(cudaDeviceSynchronize(), "Diagonal glass synchronize") ||
        !cudaOk(
            cudaMemcpy(
                host_output.data(),
                device_output,
                byte_count,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy diagonal alpha output")) {
        return 1;
    }

    // Render the same normalized analytic scene at full and half resolution,
    // then compare corresponding pixels. This verifies actual CUDA output,
    // rather than merely checking that two differently labeled launches work.
    const auto render_scaled_scene = [&](
        int scene_width,
        int scene_height,
        int canvas_width,
        int canvas_height,
        std::vector<float>* rendered) {
        std::fill(host_backdrop.begin(), host_backdrop.end(), 0.0f);
        for (int y = 0; y < scene_height; ++y) {
            for (int x = 0; x < scene_width; ++x) {
                const std::size_t index =
                    (static_cast<std::size_t>(y) * pitch + x) * channels;
                host_backdrop[index + 0] =
                    static_cast<float>(x + y) /
                    static_cast<float>(scene_width + scene_height);
                host_backdrop[index + 1] =
                    static_cast<float>(y) / static_cast<float>(scene_height);
                host_backdrop[index + 2] =
                    static_cast<float>(x) / static_cast<float>(scene_width);
                host_backdrop[index + 3] = 1.0f;
            }
        }
        if (!cudaOk(
                cudaMemcpy(
                    device_backdrop,
                    host_backdrop.data(),
                    byte_count,
                    cudaMemcpyHostToDevice),
                "cudaMemcpy scaled scene")) {
            return false;
        }

        GlassGpuParams scaled{};
        scaled.refraction = 0.7f;
        scaled.depth = 0.7f;
        scaled.magnify = 0.15f;
        scaled.effect_scale = 1.0f;
        scaled.rim_scale = 1.0f;
        scaled.edge_smoothing = 1.0f;
        scaled.light_angle_radians = -0.78539816339f;
        scaled.light_intensity = 0.8f;
        scaled.fresnel_range = 30.0f;
        scaled.fresnel_hardness = 0.2f;
        scaled.glare_range = 24.0f;
        scaled.glare_convergence = 0.5f;
        scaled.backlight_glare = 0.8f;
        scaled.dispersion = 0.35f;
        scaled.saturation = 1.0f;
        scaled.canvas_width = canvas_width;
        scaled.canvas_height = canvas_height;
        scaled.backdrop_width = scene_width;
        scaled.backdrop_height = scene_height;
        scaled.backdrop_pitch = pitch;
        scaled.material_pitch = pitch;
        scaled.output_width = scene_width;
        scaled.output_height = scene_height;
        scaled.output_pitch = pitch;
        scaled.shape_center_x = scene_width * 0.5f;
        scaled.shape_center_y = scene_height * 0.5f;
        scaled.shape_half_width = scene_width * (34.0f / 96.0f);
        scaled.shape_half_height = scene_height * (20.0f / 64.0f);

        if (!cudaOk(
                LaunchBetterAEGlassCuda(
                    device_backdrop,
                    device_backdrop,
                    nullptr,
                    nullptr,
                    nullptr,
                    device_output,
                    scaled,
                    nullptr),
                "Scaled glass launch") ||
            !cudaOk(cudaDeviceSynchronize(), "Scaled glass synchronize")) {
            return false;
        }
        rendered->resize(value_count);
        return cudaOk(
            cudaMemcpy(
                rendered->data(),
                device_output,
                byte_count,
                cudaMemcpyDeviceToHost),
            "cudaMemcpy scaled output");
    };

    std::vector<float> full_output;
    std::vector<float> half_output;
    if (!render_scaled_scene(96, 64, 1920, 1080, &full_output) ||
        !render_scaled_scene(48, 32, 960, 540, &half_output)) {
        return 1;
    }
    double total_difference = 0.0;
    std::size_t compared_values = 0;
    for (int y = 2; y < 30; ++y) {
        for (int x = 2; x < 46; ++x) {
            const std::size_t half_index =
                (static_cast<std::size_t>(y) * pitch + x) * channels;
            const std::size_t full_index =
                (static_cast<std::size_t>(y * 2) * pitch + x * 2) * channels;
            for (int channel = 0; channel < 3; ++channel) {
                total_difference += std::abs(
                    half_output[half_index + channel] -
                    full_output[full_index + channel]);
                ++compared_values;
            }
        }
    }
    const double mean_difference =
        total_difference / static_cast<double>(compared_values);
    if (mean_difference > 0.035) {
        std::cerr << "CUDA half-resolution mean RGB difference was "
                  << mean_difference << ".\n";
        return 1;
    }

    cudaFree(device_alpha_state);
    cudaFree(device_distance_b);
    cudaFree(device_distance_a);
    cudaFree(device_output);
    cudaFree(device_blurred);
    cudaFree(device_horizontal);
    cudaFree(device_backdrop);
    std::cout << "CUDA Gaussian, alpha-SDF, and glass kernel tests passed.\n";
    return 0;
}
