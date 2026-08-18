#include "BetterAEGlassGpuShared.h"

#include <cuda_runtime.h>
#include <cfloat>

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct GColor {
    float r;
    float g;
    float b;
    float a;
};

__device__ float clamp01(float value) {
    return fminf(1.0f, fmaxf(0.0f, value));
}

__device__ int clampInt(int value, int low, int high) {
    return value < low ? low : (value > high ? high : value);
}

__device__ float mixValue(float from, float to, float amount) {
    return from + (to - from) * amount;
}

__device__ GColor mixColor(const GColor& from, const GColor& to, float amount) {
    return {
        mixValue(from.r, to.r, amount),
        mixValue(from.g, to.g, amount),
        mixValue(from.b, to.b, amount),
        mixValue(from.a, to.a, amount)
    };
}

__device__ float smoothStep(float edge0, float edge1, float value) {
    if (edge1 <= edge0) {
        return value >= edge1 ? 1.0f : 0.0f;
    }
    const float t = clamp01((value - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

__device__ float uncomandSrgb(float value) {
    return value > 0.04045f
               ? powf((value + 0.055f) / 1.055f, 2.4f)
               : value / 12.92f;
}

__device__ float compandRgb(float value) {
    return value <= 0.0031308f
               ? 12.92f * value
               : 1.055f * powf(value, 1.0f / 2.4f) - 0.055f;
}

__device__ float xyzToLabComponent(float value) {
    return value > 0.00885645167f
               ? powf(value, 1.0f / 3.0f)
               : 7.78703703704f * value + 0.13793103448f;
}

__device__ float labToXyzComponent(float value) {
    return value > 0.206897f
               ? value * value * value
               : 0.12841854934f * (value - 0.137931034f);
}

__device__ GColor srgbToLch(const GColor& srgb) {
    const float r = uncomandSrgb(srgb.r);
    const float g = uncomandSrgb(srgb.g);
    const float b = uncomandSrgb(srgb.b);
    const float x = r * 0.4124f + g * 0.3576f + b * 0.1805f;
    const float y = r * 0.2126f + g * 0.7152f + b * 0.0722f;
    const float z = r * 0.0193f + g * 0.1192f + b * 0.9505f;
    const float fx = xyzToLabComponent(x / 0.95045592705f);
    const float fy = xyzToLabComponent(y);
    const float fz = xyzToLabComponent(z / 1.08905775076f);
    const float lab_l = 116.0f * fy - 16.0f;
    const float lab_a = 500.0f * (fx - fy);
    const float lab_b = 200.0f * (fy - fz);
    return {
        lab_l,
        sqrtf(lab_a * lab_a + lab_b * lab_b),
        atan2f(lab_b, lab_a) * 57.2957795131f,
        srgb.a
    };
}

__device__ GColor lchToSrgb(const GColor& lch) {
    constexpr float degrees_to_radians = 0.01745329251f;
    const float lab_a = lch.g * cosf(lch.b * degrees_to_radians);
    const float lab_b = lch.g * sinf(lch.b * degrees_to_radians);
    const float w = (lch.r + 16.0f) / 116.0f;
    const float x =
        0.95045592705f * labToXyzComponent(w + lab_a / 500.0f);
    const float y = labToXyzComponent(w);
    const float z =
        1.08905775076f * labToXyzComponent(w - lab_b / 200.0f);
    const float linear_r =
        x * 3.2406255f + y * -1.537208f + z * -0.4986286f;
    const float linear_g =
        x * -0.9689307f + y * 1.8757561f + z * 0.0415175f;
    const float linear_b =
        x * 0.0557101f + y * -0.2040211f + z * 1.0569959f;
    return {
        compandRgb(linear_r),
        compandRgb(linear_g),
        compandRgb(linear_b),
        lch.a
    };
}

__device__ GColor loadBgraLocal(
    const float* pixels,
    int pitch,
    int width,
    int height,
    int x,
    int y) {
    const int local_x = clampInt(x, 0, width - 1);
    const int local_y = clampInt(y, 0, height - 1);
    const float4 px = reinterpret_cast<const float4*>(pixels)[local_y * pitch + local_x];
    return {px.z, px.y, px.x, px.w};
}

__device__ GColor loadBgraGlobal(
    const float* pixels,
    int pitch,
    int width,
    int height,
    int origin_x,
    int origin_y,
    int global_x,
    int global_y) {
    return loadBgraLocal(
        pixels,
        pitch,
        width,
        height,
        global_x - origin_x,
        global_y - origin_y);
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
    const float safe_x = fmaxf(
        static_cast<float>(origin_x),
        fminf(
            static_cast<float>(origin_x + width - 1),
            x));
    const float safe_y = fmaxf(
        static_cast<float>(origin_y),
        fminf(
            static_cast<float>(origin_y + height - 1),
            y));
    const int x0 = static_cast<int>(floorf(safe_x));
    const int y0 = static_cast<int>(floorf(safe_y));
    const float tx = safe_x - static_cast<float>(x0);
    const float ty = safe_y - static_cast<float>(y0);
    const GColor c00 = loadBgraGlobal(
        pixels, pitch, width, height, origin_x, origin_y, x0, y0);
    const GColor c10 = loadBgraGlobal(
        pixels, pitch, width, height, origin_x, origin_y, x0 + 1, y0);
    const GColor c01 = loadBgraGlobal(
        pixels, pitch, width, height, origin_x, origin_y, x0, y0 + 1);
    const GColor c11 = loadBgraGlobal(
        pixels, pitch, width, height, origin_x, origin_y, x0 + 1, y0 + 1);
    return mixColor(
        mixColor(c00, c10, tx),
        mixColor(c01, c11, tx),
        ty);
}

__device__ float roundedSuperellipseSdf(
    float x,
    float y,
    float center_x,
    float center_y,
    float half_width,
    float half_height,
    float corner_radius) {
    const float px = x - center_x;
    const float py = y - center_y;
    const float radius = fmaxf(
        0.0f,
        fminf(corner_radius, fminf(half_width, half_height)));
    const float dx = fabsf(px) - half_width;
    const float dy = fabsf(py) - half_height;

    if (radius > 0.0f && dx > -radius && dy > -radius) {
        const float corner_x = fabsf(px) - (half_width - radius);
        const float corner_y = fabsf(py) - (half_height - radius);
        constexpr float exponent = 5.0f;
        return powf(
                   powf(fabsf(corner_x), exponent) +
                       powf(fabsf(corner_y), exponent),
                   1.0f / exponent) -
               radius;
    }

    const float outside_x = fmaxf(dx, 0.0f);
    const float outside_y = fmaxf(dy, 0.0f);
    return fminf(fmaxf(dx, dy), 0.0f) +
           sqrtf(outside_x * outside_x + outside_y * outside_y);
}

__device__ float ellipseSdf(
    float x,
    float y,
    float half_width,
    float half_height) {
    const float safe_width = fmaxf(0.0001f, half_width);
    const float safe_height = fmaxf(0.0001f, half_height);
    const float nx = x / safe_width;
    const float ny = y / safe_height;
    return (sqrtf(nx * nx + ny * ny) - 1.0f) *
           fminf(safe_width, safe_height);
}



__device__ float analyticSceneSdf(const GlassGpuParams& p, float x, float y) {
    if (p.shape_count <= 0) {
        return roundedSuperellipseSdf(
            x,
            y,
            p.shape_center_x,
            p.shape_center_y,
            p.shape_half_width,
            p.shape_half_height,
            fminf(p.shape_half_width, p.shape_half_height));
    }

    float merged_distance = 0.0f;
    bool has_distance = false;
    for (int index = 0; index < p.shape_count; ++index) {
        const GlassGpuShapeDescriptor& shape = p.shapes[index];
        const float dx = x - shape.center_x;
        const float dy = y - shape.center_y;
        const float cosine = cosf(shape.rotation_radians);
        const float sine = sinf(shape.rotation_radians);
        const float local_x = cosine * dx + sine * dy;
        const float local_y = -sine * dx + cosine * dy;
        const float distance =
            shape.type == 2
                ? ellipseSdf(
                      local_x,
                      local_y,
                      shape.half_width,
                      shape.half_height)
                : roundedSuperellipseSdf(
                      local_x,
                      local_y,
                      0.0f,
                      0.0f,
                      shape.half_width,
                      shape.half_height,
                      shape.corner_radius);
        merged_distance =
            has_distance
                ? fminf(merged_distance, distance)
                : distance;
        has_distance = true;
    }
    return merged_distance;
}

__device__ float effectiveAlphaAtLocal(
    const float* alpha_input,
    int alpha_pitch,
    int width,
    int height,
    bool invert,
    int x,
    int y) {
    // Sparse AE sources such as text may be checked out as tightly cropped
    // worlds. Source pixels beyond that world are transparent, not repeated
    // edge pixels. Apply inversion only after supplying that exterior alpha.
    float raw_alpha = 0.0f;
    if (x >= 0 && x < width && y >= 0 && y < height) {
        raw_alpha = clamp01(
            alpha_input[(y * alpha_pitch + x) * 4 + 3]);
    }
    return invert ? (1.0f - raw_alpha) : raw_alpha;
}

__device__ bool validAlphaSeed(const float2& seed) {
    // A real crop-edge contour may lie at coordinate -0.5. The invalid field
    // sentinel is (-1,-1), so merely requiring non-negative coordinates would
    // discard valid left/top boundaries.
    return seed.x > -0.75f && seed.y > -0.75f;
}

__device__ float alphaSceneSdf(
    const float* alpha_input,
    const float* alpha_distance,
    const unsigned int* alpha_state,
    const GlassGpuParams& p,
    float global_x,
    float global_y) {
    if (!p.use_alpha_matte ||
        !alpha_input ||
        !alpha_distance ||
        !alpha_state) {
        return analyticSceneSdf(p, global_x, global_y);
    }
    const unsigned int coverage_state = *alpha_state & 3u;
    if (coverage_state == 1u) {
        // The classifier includes the implicit exterior. State 1 is therefore
        // a truly full-plane matte (an inverted transparent source), not a
        // tile-local rectangle.
        return -fmaxf(
            1.0f,
            hypotf(
                static_cast<float>(p.canvas_width),
                static_cast<float>(p.canvas_height)));
    }
    if (coverage_state != 3u) {
        return analyticSceneSdf(p, global_x, global_y);
    }

    const float lx = global_x - static_cast<float>(p.alpha_origin_x);
    const float ly = global_y - static_cast<float>(p.alpha_origin_y);

    const int alpha_x0 = static_cast<int>(floorf(lx));
    const int alpha_y0 = static_cast<int>(floorf(ly));
    const int alpha_x1 = alpha_x0 + 1;
    const int alpha_y1 = alpha_y0 + 1;
    const float tx = lx - static_cast<float>(alpha_x0);
    const float ty = ly - static_cast<float>(alpha_y0);
    const float a00 = effectiveAlphaAtLocal(
        alpha_input, p.alpha_pitch, p.alpha_width, p.alpha_height,
        p.invert_matte != 0, alpha_x0, alpha_y0);
    const float a10 = effectiveAlphaAtLocal(
        alpha_input, p.alpha_pitch, p.alpha_width, p.alpha_height,
        p.invert_matte != 0, alpha_x1, alpha_y0);
    const float a01 = effectiveAlphaAtLocal(
        alpha_input, p.alpha_pitch, p.alpha_width, p.alpha_height,
        p.invert_matte != 0, alpha_x0, alpha_y1);
    const float a11 = effectiveAlphaAtLocal(
        alpha_input, p.alpha_pitch, p.alpha_width, p.alpha_height,
        p.invert_matte != 0, alpha_x1, alpha_y1);
    const float alpha = mixValue(mixValue(a00, a10, tx), mixValue(a01, a11, tx), ty);
    const bool inside = alpha > 0.0f;

    float best_dist_sq = FLT_MAX;
    bool found_valid_seed = false;
    const int field_x0 = clampInt(alpha_x0, 0, p.alpha_width - 1);
    const int field_y0 = clampInt(alpha_y0, 0, p.alpha_height - 1);
    const int field_x1 = clampInt(alpha_x1, 0, p.alpha_width - 1);
    const int field_y1 = clampInt(alpha_y1, 0, p.alpha_height - 1);
    const int sample_xs[4] = {field_x0, field_x1, field_x0, field_x1};
    const int sample_ys[4] = {field_y0, field_y0, field_y1, field_y1};
    for (int i = 0; i < 4; ++i) {
        const float2 field =
            reinterpret_cast<const float2*>(alpha_distance)[
                sample_ys[i] * p.alpha_field_pitch + sample_xs[i]];
        if (validAlphaSeed(field)) {
            const float dx = lx - field.x;
            const float dy = ly - field.y;
            const float dist_sq = dx * dx + dy * dy;
            if (dist_sq < best_dist_sq) {
                best_dist_sq = dist_sq;
                found_valid_seed = true;
            }
        }
    }

    if (!found_valid_seed) {
        return analyticSceneSdf(p, global_x, global_y);
    }

    float distance = sqrtf(best_dist_sq);
    if (alpha > 0.0f && alpha < 0.999f && distance < 1.0f) {
        return -0.5f * alpha;
    }
    return inside ? -distance : distance;
}

__device__ float liquidGlassIor(float refraction) {
    return 1.0f + fmaxf(0.0f, refraction) * (4.0f / 7.0f);
}

__device__ float liquidGlassEdgeFactor(
    float inside_distance,
    float thickness,
    float ior) {
    if (inside_distance >= thickness || thickness <= 0.0f || ior <= 1.0f) {
        return 0.0f;
    }
    const float edge_ratio =
        clamp01(1.0f - fmaxf(0.0f, inside_distance) / thickness);
    const float theta_i = asinf(edge_ratio * edge_ratio);
    const float theta_t = asinf(clamp01(sinf(theta_i) / ior));
    return fmaxf(0.0f, tanf(theta_i - theta_t));
}

__device__ float liquidGlassRayScale(float dispersion, float channel_offset) {
    const float gain = fmaxf(0.0f, dispersion) * 14.0f;
    return fmaxf(0.05f, 1.0f - channel_offset * gain);
}

__device__ float liquidGlassRimResponse(
    float inside_distance,
    float range_pixels,
    float hardness = 0.2f,
    float canvas_height = 1080.0f) {
    const float safe_range = fmaxf(0.5f, range_pixels);
    const float ref_scale = fmaxf(1.0f, canvas_height) / 1080.0f;
    const float response = clamp01(
        1.0f -
        fmaxf(0.0f, inside_distance) / (1500.0f * ref_scale) *
            powf((500.0f * ref_scale) / safe_range, 2.0f) +
        hardness);
    return powf(response, 5.0f);
}

__device__ float liquidGlassNormalResponse(
    float central_difference_length,
    float canvas_height) {
    return fmaxf(0.0f, central_difference_length) * 0.5f *
           1414.213562f / fmaxf(1.0f, canvas_height);
}

__device__ float centeredMagnifyCoordinate(
    float coordinate,
    float center,
    float magnify) {
    const float scale = 1.0f + fmaxf(0.0f, magnify) * 1.5f;
    return center + (coordinate - center) / scale;
}

// Gaussian tap pairing only interpolates along one axis. Avoid the generic
// four-sample bilinear path, which doubles memory traffic for these integer
// row/column coordinates and greatly increases the risk of a Windows TDR at
// large frost radii.
__device__ GColor linearBgraX(
    const float* pixels,
    int pitch,
    int width,
    int height,
    float x,
    int y) {
    const float safe_x = fmaxf(0.0f, fminf(static_cast<float>(width - 1), x));
    const int x0 = static_cast<int>(floorf(safe_x));
    const int x1 = clampInt(x0 + 1, 0, width - 1);
    return mixColor(
        loadBgraLocal(pixels, pitch, width, height, x0, y),
        loadBgraLocal(pixels, pitch, width, height, x1, y),
        safe_x - static_cast<float>(x0));
}

__device__ GColor linearBgraY(
    const float* pixels,
    int pitch,
    int width,
    int height,
    int x,
    float y) {
    const float safe_y = fmaxf(0.0f, fminf(static_cast<float>(height - 1), y));
    const int y0 = static_cast<int>(floorf(safe_y));
    const int y1 = clampInt(y0 + 1, 0, height - 1);
    return mixColor(
        loadBgraLocal(pixels, pitch, width, height, x, y0),
        loadBgraLocal(pixels, pitch, width, height, x, y1),
        safe_y - static_cast<float>(y0));
}

__global__ void gaussianHorizontalKernel(
    const float* input,
    float* output,
    GlassGpuBlurParams p) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height) {
        return;
    }

    const GColor center =
        loadBgraLocal(input, p.input_pitch, p.width, p.height, x, y);
    GColor blurred{
        center.r * p.weights[0],
        center.g * p.weights[0],
        center.b * p.weights[0],
        center.a
    };
    for (int offset = 1; offset <= p.radius; offset += 2) {
        const float w1 = p.weights[offset];
        if (offset + 1 <= p.radius) {
            const float w2 = p.weights[offset + 1];
            const float w = w1 + w2;
            const float tap_offset = static_cast<float>(offset) + (w2 / (w > 1.0e-8f ? w : 1.0f));
            const GColor left = linearBgraX(
                input, p.input_pitch, p.width, p.height,
                static_cast<float>(x) - tap_offset, y);
            const GColor right = linearBgraX(
                input, p.input_pitch, p.width, p.height,
                static_cast<float>(x) + tap_offset, y);
            blurred.r += (left.r + right.r) * w;
            blurred.g += (left.g + right.g) * w;
            blurred.b += (left.b + right.b) * w;
        } else {
            const GColor left = loadBgraLocal(
                input, p.input_pitch, p.width, p.height, x - offset, y);
            const GColor right = loadBgraLocal(
                input, p.input_pitch, p.width, p.height, x + offset, y);
            blurred.r += (left.r + right.r) * w1;
            blurred.g += (left.g + right.g) * w1;
            blurred.b += (left.b + right.b) * w1;
        }
    }
    reinterpret_cast<float4*>(output)[y * p.output_pitch + x] =
        make_float4(blurred.b, blurred.g, blurred.r, blurred.a);
}

__global__ void gaussianVerticalKernel(
    const float* input,
    float* output,
    GlassGpuBlurParams p) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height) {
        return;
    }

    const GColor center =
        loadBgraLocal(input, p.input_pitch, p.width, p.height, x, y);
    GColor blurred{
        center.r * p.weights[0],
        center.g * p.weights[0],
        center.b * p.weights[0],
        center.a
    };
    for (int offset = 1; offset <= p.radius; offset += 2) {
        const float w1 = p.weights[offset];
        if (offset + 1 <= p.radius) {
            const float w2 = p.weights[offset + 1];
            const float w = w1 + w2;
            const float tap_offset = static_cast<float>(offset) + (w2 / (w > 1.0e-8f ? w : 1.0f));
            const GColor top = linearBgraY(
                input, p.input_pitch, p.width, p.height,
                x, static_cast<float>(y) - tap_offset);
            const GColor bottom = linearBgraY(
                input, p.input_pitch, p.width, p.height,
                x, static_cast<float>(y) + tap_offset);
            blurred.r += (top.r + bottom.r) * w;
            blurred.g += (top.g + bottom.g) * w;
            blurred.b += (top.b + bottom.b) * w;
        } else {
            const GColor top = loadBgraLocal(
                input, p.input_pitch, p.width, p.height, x, y - offset);
            const GColor bottom = loadBgraLocal(
                input, p.input_pitch, p.width, p.height, x, y + offset);
            blurred.r += (top.r + bottom.r) * w1;
            blurred.g += (top.g + bottom.g) * w1;
            blurred.b += (top.b + bottom.b) * w1;
        }
    }
    reinterpret_cast<float4*>(output)[y * p.output_pitch + x] =
        make_float4(blurred.b, blurred.g, blurred.r, blurred.a);
}

__global__ void seedAlphaDistanceKernel(
    const float* alpha_input,
    float* field,
    unsigned int* alpha_state,
    GlassGpuDistanceParams p) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height) {
        return;
    }

    const float alpha = effectiveAlphaAtLocal(
        alpha_input,
        p.alpha_pitch,
        p.width,
        p.height,
        p.invert_matte != 0,
        x,
        y);
    const bool inside = alpha > 0.0f;
    atomicOr(alpha_state, inside ? 1u : 2u);

    bool boundary = false;
    constexpr int dx[4] = {-1, 1, 0, 0};
    constexpr int dy[4] = {0, 0, -1, 1};
    for (int direction = 0; direction < 4 && !boundary; ++direction) {
        const int neighbor_x = x + dx[direction];
        const int neighbor_y = y + dy[direction];
        const float neighbor_alpha = effectiveAlphaAtLocal(
            alpha_input,
            p.alpha_pitch,
            p.width,
            p.height,
            p.invert_matte != 0,
            neighbor_x,
            neighbor_y);
        boundary = (neighbor_alpha > 0.0f) != inside;
    }

    float seed_x = static_cast<float>(x);
    float seed_y = static_cast<float>(y);
    if (boundary) {
        const float a_left = effectiveAlphaAtLocal(
            alpha_input, p.alpha_pitch, p.width, p.height,
            p.invert_matte != 0, x - 1, y);
        const float a_right = effectiveAlphaAtLocal(
            alpha_input, p.alpha_pitch, p.width, p.height,
            p.invert_matte != 0, x + 1, y);
        const float a_top = effectiveAlphaAtLocal(
            alpha_input, p.alpha_pitch, p.width, p.height,
            p.invert_matte != 0, x, y - 1);
        const float a_bottom = effectiveAlphaAtLocal(
            alpha_input, p.alpha_pitch, p.width, p.height,
            p.invert_matte != 0, x, y + 1);

        const float grad_x = (a_right - a_left) * 0.5f;
        const float grad_y = (a_bottom - a_top) * 0.5f;
        const float grad_sq = grad_x * grad_x + grad_y * grad_y;
        if (grad_sq > 1.0e-5f) {
            const float factor = (0.5f - alpha) / grad_sq;
            const float offset_x = fmaxf(-0.5f, fminf(0.5f, factor * grad_x));
            const float offset_y = fmaxf(-0.5f, fminf(0.5f, factor * grad_y));
            seed_x += offset_x;
            seed_y += offset_y;
        }
    }

    reinterpret_cast<float2*>(field)[y * p.field_pitch + x] =
        boundary ? make_float2(seed_x, seed_y) : make_float2(-1.0f, -1.0f);
}

__global__ void initializeAlphaStateKernel(
    unsigned int* alpha_state,
    int invert_matte) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // AE's implicit source exterior is transparent. Include its effective
        // classification so a tight opaque crop has a real outer boundary.
        alpha_state[0] = invert_matte ? 1u : 2u;
    }
}

__global__ void jumpFloodKernel(
    const float* input,
    float* output,
    GlassGpuDistanceParams p,
    int step) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height) {
        return;
    }

    float best_x = 0.0f;
    float best_y = 0.0f;
    float best_distance = FLT_MAX;
    bool valid = false;
    for (int offset_y = -1; offset_y <= 1; ++offset_y) {
        for (int offset_x = -1; offset_x <= 1; ++offset_x) {
            const int sample_x = x + offset_x * step;
            const int sample_y = y + offset_y * step;
            if (sample_x < 0 ||
                sample_x >= p.width ||
                sample_y < 0 ||
                sample_y >= p.height) {
                continue;
            }
            const float2 candidate =
                reinterpret_cast<const float2*>(input)[
                    sample_y * p.field_pitch + sample_x];
            if (!validAlphaSeed(candidate)) {
                continue;
            }
            const float dx = static_cast<float>(x) - candidate.x;
            const float dy = static_cast<float>(y) - candidate.y;
            const float squared_distance = dx * dx + dy * dy;
            if (squared_distance < best_distance) {
                best_distance = squared_distance;
                best_x = candidate.x;
                best_y = candidate.y;
                valid = true;
            }
        }
    }

    reinterpret_cast<float2*>(output)[y * p.field_pitch + x] =
        valid ? make_float2(best_x, best_y) : make_float2(-1.0f, -1.0f);
}

__global__ void glassKernel(
    const float* sharp_backdrop,
    const float* material_backdrop,
    const float* alpha_input,
    const float* alpha_distance,
    const unsigned int* alpha_state,
    float* output,
    GlassGpuParams p) {
    const int local_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int local_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (local_x >= p.output_width || local_y >= p.output_height) {
        return;
    }

    const int x = p.output_origin_x + local_x;
    const int y = p.output_origin_y + local_y;
    if (p.use_alpha_matte &&
        alpha_state &&
        ((*alpha_state & 3u) == 2u)) {
        const GColor clear_backdrop = loadBgraGlobal(
            sharp_backdrop,
            p.backdrop_pitch,
            p.backdrop_width,
            p.backdrop_height,
            p.backdrop_origin_x,
            p.backdrop_origin_y,
            x,
            y);
        float* destination =
            output + (local_y * p.output_pitch + local_x) * 4;
        destination[0] = clear_backdrop.b;
        destination[1] = clear_backdrop.g;
        destination[2] = clear_backdrop.r;
        destination[3] = clear_backdrop.a;
        return;
    }
    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    const float shape_center_x = p.shape_center_x;
    const float shape_center_y = p.shape_center_y;
    const float dx = fx - shape_center_x;
    const float dy = fy - shape_center_y;
    const float signed_distance = alphaSceneSdf(
        alpha_input,
        alpha_distance,
        alpha_state,
        p,
        fx,
        fy);
    const float inside_distance = fmaxf(0.0f, -signed_distance);

    const float res_scale = fmaxf(0.001f, static_cast<float>(p.canvas_height) / 1080.0f);
    const float normal_step = 1.5f * res_scale *
        fmaxf(0.2f, (p.edge_smoothing > 0.001f ? p.edge_smoothing : 1.0f));
    const float left_top = alphaSceneSdf(
        alpha_input, alpha_distance, alpha_state, p,
        fx - normal_step, fy - normal_step);
    const float left = alphaSceneSdf(
        alpha_input, alpha_distance, alpha_state, p,
        fx - normal_step, fy);
    const float left_bottom = alphaSceneSdf(
        alpha_input, alpha_distance, alpha_state, p,
        fx - normal_step, fy + normal_step);
    const float right_top = alphaSceneSdf(
        alpha_input, alpha_distance, alpha_state, p,
        fx + normal_step, fy - normal_step);
    const float right = alphaSceneSdf(
        alpha_input, alpha_distance, alpha_state, p,
        fx + normal_step, fy);
    const float right_bottom = alphaSceneSdf(
        alpha_input, alpha_distance, alpha_state, p,
        fx + normal_step, fy + normal_step);
    const float top = alphaSceneSdf(
        alpha_input, alpha_distance, alpha_state, p,
        fx, fy - normal_step);
    const float bottom = alphaSceneSdf(
        alpha_input, alpha_distance, alpha_state, p,
        fx, fy + normal_step);
    const float sobel_scale = 1.0f / (4.0f * normal_step);
    float nx =
        (right_top + 2.0f * right + right_bottom -
         left_top - 2.0f * left - left_bottom) *
        sobel_scale;
    float ny =
        (left_bottom + 2.0f * bottom + right_bottom -
         left_top - 2.0f * top - right_top) *
        sobel_scale;
    const float normal_length = sqrtf(nx * nx + ny * ny);
    const float normal_response =
        liquidGlassNormalResponse(
            normal_length,
            1080.0f);
    if (normal_length > 0.00001f) {
        nx /= normal_length;
        ny /= normal_length;
    } else {
        const float radial_length =
            fmaxf(0.00001f, sqrtf(dx * dx + dy * dy));
        nx = dx / radial_length;
        ny = dy / radial_length;
    }

    const float effect_scale = fmaxf(0.05f, p.effect_scale);
    const float thickness = fmaxf(0.01f, p.depth * 50.0f * effect_scale * res_scale);
    const float edge_factor =
        p.depth > 0.0001f
            ? liquidGlassEdgeFactor(
                  inside_distance,
                  thickness,
                  liquidGlassIor(p.refraction))
            : 0.0f;
    const float refraction_scale =
        0.05f * fmaxf(1.0f, static_cast<float>(p.canvas_height)) *
        effect_scale;
    const float bend_pixels = edge_factor * refraction_scale;
    const float base_x =
        centeredMagnifyCoordinate(fx, shape_center_x, p.magnify);
    const float base_y =
        centeredMagnifyCoordinate(fy, shape_center_y, p.magnify);
    const float red_ray_scale =
        liquidGlassRayScale(p.dispersion, -0.02f);
    const float blue_ray_scale =
        liquidGlassRayScale(p.dispersion, 0.02f);

    const GColor red_sample = bilinearBgra(
        material_backdrop,
        p.material_pitch,
        p.backdrop_width,
        p.backdrop_height,
        p.backdrop_origin_x,
        p.backdrop_origin_y,
        base_x - nx * normal_response * bend_pixels * red_ray_scale,
        base_y - ny * normal_response * bend_pixels * red_ray_scale);
    const GColor green_sample = bilinearBgra(
        material_backdrop,
        p.material_pitch,
        p.backdrop_width,
        p.backdrop_height,
        p.backdrop_origin_x,
        p.backdrop_origin_y,
        base_x - nx * normal_response * bend_pixels,
        base_y - ny * normal_response * bend_pixels);
    const GColor blue_sample = bilinearBgra(
        material_backdrop,
        p.material_pitch,
        p.backdrop_width,
        p.backdrop_height,
        p.backdrop_origin_x,
        p.backdrop_origin_y,
        base_x - nx * normal_response * bend_pixels * blue_ray_scale,
        base_y - ny * normal_response * bend_pixels * blue_ray_scale);
    GColor glass{
        red_sample.r,
        green_sample.g,
        blue_sample.b,
        green_sample.a
    };
    if (p.saturation != 1.0f) {
        const float gray = glass.r * 0.2126f + glass.g * 0.7152f + glass.b * 0.0722f;
        glass.r = gray + (glass.r - gray) * p.saturation;
        glass.g = gray + (glass.g - gray) * p.saturation;
        glass.b = gray + (glass.b - gray) * p.saturation;
    }
    if (p.tint_intensity > 0.0001f) {
        glass.r = mixValue(glass.r, glass.r * p.tint_r, clamp01(p.tint_intensity));
        glass.g = mixValue(glass.g, glass.g * p.tint_g, clamp01(p.tint_intensity));
        glass.b = mixValue(glass.b, glass.b * p.tint_b, clamp01(p.tint_intensity));
    }
    const GColor refracted_glass = glass;

    const float rim_range =
        p.fresnel_range > 0.001f ? (p.fresnel_range * res_scale) : fmaxf(0.5f, 30.0f * res_scale * p.rim_scale * effect_scale);
    const float rim_response =
        liquidGlassRimResponse(inside_distance, rim_range, p.fresnel_hardness, static_cast<float>(p.canvas_height));
    const float glare_range =
        p.glare_range > 0.001f
            ? p.glare_range * res_scale
            : rim_range;
    const float glare_response =
        liquidGlassRimResponse(inside_distance, glare_range, p.fresnel_hardness, static_cast<float>(p.canvas_height));
    if (edge_factor > 0.0f) {
        const GColor neutral_reflection{1.0f, 1.0f, 1.0f, glass.a};
        glass = mixColor(
            glass,
            neutral_reflection,
            clamp01(
                rim_response *
                (0.2f * p.light_intensity) *
                0.7f *
                normal_response));

        float normal_angle = atan2f(ny, nx);
        if (normal_angle < 0.0f) {
            normal_angle += 2.0f * kPi;
        }
        const float glare_angle =
            (normal_angle - kPi * 0.25f + p.light_angle_radians) * 2.0f;
        const bool glare_farside =
            (glare_angle > kPi * 1.5f && glare_angle < kPi * 3.5f) ||
            glare_angle < -kPi * 0.5f;
        const float backlight_mult =
            p.backlight_glare > 0.001f ? p.backlight_glare : 0.8f;
        float glare_angle_factor = clamp01(
            (0.5f + sinf(glare_angle) * 0.5f) *
            (glare_farside ? 1.2f * backlight_mult : 1.2f) *
            (0.9f * p.light_intensity));
        const float glare_exponent =
            p.glare_convergence > 0.001f ? (0.5f + p.glare_convergence * 1.2f) : 1.1f;
        glare_angle_factor = clamp01(
            powf(glare_angle_factor, glare_exponent));

        GColor glare_lch = srgbToLch(refracted_glass);
        glare_lch.r +=
            150.0f * glare_angle_factor * glare_response;
        glare_lch.g +=
            30.0f * glare_angle_factor * glare_response;
        glare_lch.r = fmaxf(0.0f, fminf(120.0f, glare_lch.r));
        const GColor glare_color = lchToSrgb(glare_lch);
        glass = mixColor(
            glass,
            glare_color,
            clamp01(
                glare_angle_factor *
                glare_response *
                normal_response));
    }

    const GColor clear_backdrop = loadBgraGlobal(
        sharp_backdrop,
        p.backdrop_pitch,
        p.backdrop_width,
        p.backdrop_height,
        p.backdrop_origin_x,
        p.backdrop_origin_y,
        x,
        y);
    const float antialias_width = fmaxf(
        0.75f * res_scale,
        0.001f * static_cast<float>(p.canvas_height));
    glass = mixColor(
        glass,
        clear_backdrop,
        clamp01(smoothStep(
            -antialias_width,
            antialias_width,
            signed_distance)));

    reinterpret_cast<float4*>(output)[local_y * p.output_pitch + local_x] =
        make_float4(glass.b, glass.g, glass.r, 1.0f);
}

}  // namespace

extern "C" cudaError_t LaunchBetterAEGlassGaussianCuda(
    const float* input,
    float* intermediate,
    float* output,
    const GlassGpuBlurParams& horizontal_params,
    const GlassGpuBlurParams& vertical_params,
    cudaStream_t stream) {
    if (!input ||
        !intermediate ||
        !output ||
        horizontal_params.width <= 0 ||
        horizontal_params.height <= 0 ||
        horizontal_params.input_pitch < horizontal_params.width ||
        horizontal_params.output_pitch < horizontal_params.width ||
        horizontal_params.radius < 0 ||
        horizontal_params.radius > kGlassGpuMaxBlurRadius ||
        vertical_params.width != horizontal_params.width ||
        vertical_params.height != horizontal_params.height ||
        vertical_params.input_pitch < vertical_params.width ||
        vertical_params.output_pitch < vertical_params.width ||
        vertical_params.radius != horizontal_params.radius) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(16, 16);
    const dim3 grid(
        (horizontal_params.width + block.x - 1) / block.x,
        (horizontal_params.height + block.y - 1) / block.y);
    gaussianHorizontalKernel<<<grid, block, 0, stream>>>(
        input,
        intermediate,
        horizontal_params);
    cudaError_t error = cudaPeekAtLastError();
    if (error != cudaSuccess) {
        return error;
    }
    gaussianVerticalKernel<<<grid, block, 0, stream>>>(
        intermediate,
        output,
        vertical_params);
    return cudaPeekAtLastError();
}

extern "C" cudaError_t LaunchBetterAEGlassCuda(
    const float* sharp_backdrop,
    const float* material_backdrop,
    const float* alpha_input,
    const float* alpha_distance,
    const unsigned int* alpha_state,
    float* output,
    const GlassGpuParams& params,
    cudaStream_t stream) {
    if (!sharp_backdrop ||
        !material_backdrop ||
        !output ||
        params.backdrop_width <= 0 ||
        params.backdrop_height <= 0 ||
        params.backdrop_pitch < params.backdrop_width ||
        params.material_pitch < params.backdrop_width ||
        params.output_width <= 0 ||
        params.output_height <= 0 ||
        params.output_pitch < params.output_width ||
        params.shape_count < 0 ||
        params.shape_count > kGlassGpuMaxShapes ||
        (params.use_alpha_matte &&
         (!alpha_input ||
          !alpha_distance ||
          !alpha_state ||
          params.alpha_width <= 0 ||
          params.alpha_height <= 0 ||
          params.alpha_pitch < params.alpha_width ||
          params.alpha_field_pitch < params.alpha_width))) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(16, 16);
    const dim3 grid(
        (params.output_width + block.x - 1) / block.x,
        (params.output_height + block.y - 1) / block.y);
    glassKernel<<<grid, block, 0, stream>>>(
        sharp_backdrop,
        material_backdrop,
        alpha_input,
        alpha_distance,
        alpha_state,
        output,
        params);
    return cudaPeekAtLastError();
}

extern "C" cudaError_t LaunchBetterAEGlassAlphaDistanceCuda(
    const float* alpha_input,
    float* field_a,
    float* field_b,
    unsigned int* alpha_state,
    const GlassGpuDistanceParams& params,
    cudaStream_t stream) {
    if (!alpha_input ||
        !field_a ||
        !field_b ||
        !alpha_state ||
        params.width <= 0 ||
        params.height <= 0 ||
        params.alpha_pitch < params.width ||
        params.field_pitch < params.width) {
        return cudaErrorInvalidValue;
    }

    initializeAlphaStateKernel<<<1, 1, 0, stream>>>(
        alpha_state,
        params.invert_matte);
    cudaError_t error = cudaPeekAtLastError();
    if (error != cudaSuccess) {
        return error;
    }

    const dim3 block(16, 16);
    const dim3 grid(
        (params.width + block.x - 1) / block.x,
        (params.height + block.y - 1) / block.y);
    seedAlphaDistanceKernel<<<grid, block, 0, stream>>>(
        alpha_input,
        field_a,
        alpha_state,
        params);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) {
        return error;
    }

    int step = 1;
    const int maximum_dimension =
        params.width > params.height ? params.width : params.height;
    while (step < maximum_dimension) {
        step <<= 1;
    }
    step >>= 1;

    float* source = field_a;
    float* destination = field_b;
    while (step >= 1) {
        jumpFloodKernel<<<grid, block, 0, stream>>>(
            source,
            destination,
            params,
            step);
        error = cudaPeekAtLastError();
        if (error != cudaSuccess) {
            return error;
        }
        float* temporary = source;
        source = destination;
        destination = temporary;
        step >>= 1;
    }

    if (source != field_a) {
        error = cudaMemcpy2DAsync(
            field_a,
            static_cast<std::size_t>(params.field_pitch) * sizeof(float2),
            source,
            static_cast<std::size_t>(params.field_pitch) * sizeof(float2),
            static_cast<std::size_t>(params.width) * sizeof(float2),
            static_cast<std::size_t>(params.height),
            cudaMemcpyDeviceToDevice,
            stream);
    }
    return error;
}
