#include "BetterAEGlassGpuShared.h"

#include <cuda_runtime.h>

namespace {

struct GColor {
    float r;
    float g;
    float b;
    float a;
};

__device__ float saturate(float value) {
    return fminf(1.0f, fmaxf(0.0f, value));
}

__device__ float lerpValue(float a, float b, float amount) {
    return a + (b - a) * amount;
}

__device__ float smoothStepValue(float edge0, float edge1, float value) {
    const float t = saturate((value - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

__device__ GColor lerpColor(const GColor& a, const GColor& b, float amount) {
    return {
        lerpValue(a.r, b.r, amount),
        lerpValue(a.g, b.g, amount),
        lerpValue(a.b, b.b, amount),
        lerpValue(a.a, b.a, amount)
    };
}

__device__ GColor loadBgra(
    const float* pixels,
    int pitch,
    int width,
    int height,
    int origin_x,
    int origin_y,
    int global_x,
    int global_y) {
    const int x = max(0, min(width - 1, global_x - origin_x));
    const int y = max(0, min(height - 1, global_y - origin_y));
    const float* pixel = pixels + (y * pitch + x) * 4;
    return {pixel[2], pixel[1], pixel[0], pixel[3]};
}

__device__ GColor bilinearBgra(
    const float* pixels,
    int pitch,
    int width,
    int height,
    int origin_x,
    int origin_y,
    float x,
    float y) {
    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const float tx = x - x0;
    const float ty = y - y0;
    const GColor c00 = loadBgra(
        pixels, pitch, width, height, origin_x, origin_y, x0, y0);
    const GColor c10 = loadBgra(
        pixels, pitch, width, height, origin_x, origin_y, x0 + 1, y0);
    const GColor c01 = loadBgra(
        pixels, pitch, width, height, origin_x, origin_y, x0, y0 + 1);
    const GColor c11 = loadBgra(
        pixels, pitch, width, height, origin_x, origin_y, x0 + 1, y0 + 1);
    return lerpColor(
        lerpColor(c00, c10, tx),
        lerpColor(c01, c11, tx),
        ty);
}

__device__ unsigned int hash2d(int x, int y) {
    unsigned int h = static_cast<unsigned int>(x) * 0x8da6b343u;
    h ^= static_cast<unsigned int>(y) * 0xd8163841u;
    h ^= h >> 13;
    h *= 0xcb1ab31fu;
    return h ^ (h >> 16);
}

__device__ GColor frostSample(
    const float* backdrop,
    const GlassGpuParams& p,
    float x,
    float y,
    int seed_x,
    int seed_y) {
    GColor result = bilinearBgra(
        backdrop,
        p.backdrop_pitch,
        p.backdrop_width,
        p.backdrop_height,
        p.backdrop_origin_x,
        p.backdrop_origin_y,
        x,
        y);
    const float radius = p.frost_radius * fmaxf(0.05f, p.effect_scale);
    if (p.frost <= 0.0001f || radius <= 0.01f) {
        return result;
    }

    constexpr float offsets[8][2] = {
        {0.9239f, 0.3827f}, {-0.3827f, 0.9239f},
        {-0.9239f, -0.3827f}, {0.3827f, -0.9239f},
        {0.2588f, 0.9659f}, {-0.9659f, 0.2588f},
        {-0.2588f, -0.9659f}, {0.9659f, -0.2588f}
    };
    const float rotation =
        static_cast<float>(hash2d(seed_x, seed_y) & 0xffffu) *
        (6.28318530718f / 65535.0f);
    const float cs = cosf(rotation);
    const float sn = sinf(rotation);
    GColor accumulated = result;
    for (int i = 0; i < 8; ++i) {
        const float ox = (offsets[i][0] * cs - offsets[i][1] * sn) * radius;
        const float oy = (offsets[i][0] * sn + offsets[i][1] * cs) * radius;
        const GColor sample = bilinearBgra(
            backdrop,
            p.backdrop_pitch,
            p.backdrop_width,
            p.backdrop_height,
            p.backdrop_origin_x,
            p.backdrop_origin_y,
            x + ox,
            y + oy);
        accumulated.r += sample.r;
        accumulated.g += sample.g;
        accumulated.b += sample.b;
        accumulated.a += sample.a;
    }
    accumulated.r /= 9.0f;
    accumulated.g /= 9.0f;
    accumulated.b /= 9.0f;
    accumulated.a /= 9.0f;
    return lerpColor(result, accumulated, p.frost);
}

__device__ float sourceAlpha(
    const float* source,
    const GlassGpuParams& p,
    int x,
    int y) {
    return saturate(loadBgra(
        source,
        p.source_pitch,
        p.source_width,
        p.source_height,
        p.source_origin_x,
        p.source_origin_y,
        x,
        y).a);
}

__global__ void glassKernel(
    const float* source,
    const float* backdrop,
    float* output,
    GlassGpuParams p) {
    const int local_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int local_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (local_x >= p.output_width || local_y >= p.output_height) {
        return;
    }

    const int x = p.output_origin_x + local_x;
    const int y = p.output_origin_y + local_y;
    const float mask = saturate(loadBgra(
        source,
        p.source_pitch,
        p.source_width,
        p.source_height,
        p.source_origin_x,
        p.source_origin_y,
        x,
        y).a);
    float* destination = output + (local_y * p.output_pitch + local_x) * 4;
    if (mask <= 0.00001f) {
        destination[0] = 0.0f;
        destination[1] = 0.0f;
        destination[2] = 0.0f;
        destination[3] = 0.0f;
        return;
    }

    const int normal_step = max(
        1,
        static_cast<int>(ceilf(
            (2.0f + p.depth * 28.0f) * fmaxf(0.05f, p.effect_scale))));
    const int inner_step = max(1, normal_step / 2);
    const float alpha_left = sourceAlpha(source, p, x - normal_step, y);
    const float alpha_right = sourceAlpha(source, p, x + normal_step, y);
    const float alpha_up = sourceAlpha(source, p, x, y - normal_step);
    const float alpha_down = sourceAlpha(source, p, x, y + normal_step);
    const float alpha_up_left =
        sourceAlpha(source, p, x - normal_step, y - normal_step);
    const float alpha_up_right =
        sourceAlpha(source, p, x + normal_step, y - normal_step);
    const float alpha_down_left =
        sourceAlpha(source, p, x - normal_step, y + normal_step);
    const float alpha_down_right =
        sourceAlpha(source, p, x + normal_step, y + normal_step);
    const float inner_left = sourceAlpha(source, p, x - inner_step, y);
    const float inner_right = sourceAlpha(source, p, x + inner_step, y);
    const float inner_up = sourceAlpha(source, p, x, y - inner_step);
    const float inner_down = sourceAlpha(source, p, x, y + inner_step);
    float nx =
        (alpha_left - alpha_right) +
        0.5f * (alpha_up_left + alpha_down_left -
                alpha_up_right - alpha_down_right) +
        0.45f * (inner_left - inner_right);
    float ny =
        (alpha_up - alpha_down) +
        0.5f * (alpha_up_left + alpha_up_right -
                alpha_down_left - alpha_down_right) +
        0.45f * (inner_up - inner_down);
    const float normal_length = sqrtf(nx * nx + ny * ny);
    if (normal_length > 0.00001f) {
        nx /= normal_length;
        ny /= normal_length;
    } else {
        nx = 0.0f;
        ny = 0.0f;
    }

    const float outer_coverage =
        (alpha_left + alpha_right + alpha_up + alpha_down +
         alpha_up_left + alpha_up_right + alpha_down_left + alpha_down_right) /
        8.0f;
    const float inner_coverage =
        0.25f * (inner_left + inner_right + inner_up + inner_down);
    const float boundary_signal =
        saturate(1.0f - (outer_coverage * 0.68f + inner_coverage * 0.32f));
    const float bevel_base = smoothStepValue(0.015f, 0.72f, boundary_signal);
    const float bevel = powf(
        bevel_base,
        0.55f + (1.0f - p.edge_softness) * 1.45f);
    const float rim = powf(
        bevel,
        2.5f + (1.0f - p.edge_softness) * 3.5f);
    const float radial_x = (x - p.shape_center_x) / p.shape_half_width;
    const float radial_y = (y - p.shape_center_y) / p.shape_half_height;
    const float magnify_scale = p.magnify * 0.15f;
    const float refraction_pixels =
        p.refraction * p.depth * 38.0f * fmaxf(0.05f, p.effect_scale);
    const float refract_x =
        x - nx * refraction_pixels * powf(bevel, 1.15f) -
        radial_x * magnify_scale * p.shape_half_width;
    const float refract_y =
        y - ny * refraction_pixels * powf(bevel, 1.15f) -
        radial_y * magnify_scale * p.shape_half_height;
    const float separation =
        p.dispersion * 8.0f * fmaxf(0.05f, p.rim_scale) *
        rim;

    const GColor red = frostSample(
        backdrop, p, refract_x + nx * separation, refract_y + ny * separation, x, y);
    const GColor green = frostSample(
        backdrop, p, refract_x, refract_y, x + 17, y - 11);
    const GColor blue = frostSample(
        backdrop, p, refract_x - nx * separation, refract_y - ny * separation, x - 23, y + 7);
    GColor glass{red.r, green.g, blue.b, green.a};

    const float gray =
        glass.r * 0.2126f + glass.g * 0.7152f + glass.b * 0.0722f;
    glass.r = gray + (glass.r - gray) * p.saturation;
    glass.g = gray + (glass.g - gray) * p.saturation;
    glass.b = gray + (glass.b - gray) * p.saturation;
    const float frost_whitening = p.frost * p.tint * 0.22f;
    glass.r = lerpValue(glass.r, 1.0f, frost_whitening);
    glass.g = lerpValue(glass.g, 1.0f, frost_whitening);
    glass.b = lerpValue(glass.b, 1.0f, frost_whitening);

    const float light_x = cosf(p.light_angle_radians);
    const float light_y = sinf(p.light_angle_radians);
    const float light_dot = nx * light_x + ny * light_y;
    const float directional = powf(
        saturate(light_dot),
        2.5f + p.edge_softness * 3.0f);
    const float ambient = 0.035f;
    const float highlight =
        rim * (directional + ambient) *
        p.light_intensity * p.edge_light * 0.55f;
    const float edge_shadow =
        rim * saturate(-light_dot) * p.edge_light * 0.10f;
    glass.r = fmaxf(0.0f, glass.r + highlight - edge_shadow);
    glass.g = fmaxf(0.0f, glass.g + highlight * 0.985f - edge_shadow);
    glass.b = fmaxf(
        0.0f,
        glass.b + highlight * 0.96f - edge_shadow * 0.94f);

    const GColor clear_backdrop = loadBgra(
        backdrop,
        p.backdrop_pitch,
        p.backdrop_width,
        p.backdrop_height,
        p.backdrop_origin_x,
        p.backdrop_origin_y,
        x,
        y);
    glass = lerpColor(clear_backdrop, glass, p.mix);

    const float alpha = mask * p.opacity;
    const GColor final_color{
        glass.r * alpha,
        glass.g * alpha,
        glass.b * alpha,
        alpha
    };
    destination[0] = fmaxf(0.0f, final_color.b);
    destination[1] = fmaxf(0.0f, final_color.g);
    destination[2] = fmaxf(0.0f, final_color.r);
    destination[3] = saturate(final_color.a);
}

}  // namespace

extern "C" cudaError_t LaunchBetterAEGlassCuda(
    const float* source,
    const float* backdrop,
    float* output,
    const GlassGpuParams& params,
    cudaStream_t stream) {
    const dim3 block(16, 16);
    const dim3 grid(
        (params.output_width + block.x - 1) / block.x,
        (params.output_height + block.y - 1) / block.y);
    glassKernel<<<grid, block, 0, stream>>>(source, backdrop, output, params);
    return cudaPeekAtLastError();
}
