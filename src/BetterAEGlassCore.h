#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace better_glass {

struct Color {
    float r;
    float g;
    float b;
    float a;
};

inline float uncomandSrgb(float value) {
    return value > 0.04045f
               ? std::pow((value + 0.055f) / 1.055f, 2.4f)
               : value / 12.92f;
}

inline float compandRgb(float value) {
    return value <= 0.0031308f
               ? 12.92f * value
               : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f;
}

inline float xyzToLabComponent(float value) {
    return value > 0.00885645167f
               ? std::pow(value, 1.0f / 3.0f)
               : 7.78703703704f * value + 0.13793103448f;
}

inline float labToXyzComponent(float value) {
    return value > 0.206897f
               ? value * value * value
               : 0.12841854934f * (value - 0.137931034f);
}

inline Color srgbToLch(const Color& srgb) {
    const float r = uncomandSrgb(std::max(0.0f, srgb.r));
    const float g = uncomandSrgb(std::max(0.0f, srgb.g));
    const float b = uncomandSrgb(std::max(0.0f, srgb.b));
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
        std::sqrt(lab_a * lab_a + lab_b * lab_b),
        std::atan2(lab_b, lab_a) * 57.2957795131f,
        srgb.a
    };
}

inline Color lchToSrgb(const Color& lch) {
    constexpr float degrees_to_radians = 0.01745329251f;
    const float lab_a =
        lch.g * std::cos(lch.b * degrees_to_radians);
    const float lab_b =
        lch.g * std::sin(lch.b * degrees_to_radians);
    const float w = (lch.r + 16.0f) / 116.0f;
    const float x =
        0.95045592705f *
        labToXyzComponent(w + lab_a / 500.0f);
    const float y = labToXyzComponent(w);
    const float z =
        1.08905775076f *
        labToXyzComponent(w - lab_b / 200.0f);
    const float linear_r =
        x * 3.2406255f + y * -1.537208f + z * -0.4986286f;
    const float linear_g =
        x * -0.9689307f + y * 1.8757561f + z * 0.0415175f;
    const float linear_b =
        x * 0.0557101f + y * -0.2040211f + z * 1.0569959f;
    return {
        compandRgb(std::max(0.0f, linear_r)),
        compandRgb(std::max(0.0f, linear_g)),
        compandRgb(std::max(0.0f, linear_b)),
        lch.a
    };
}

inline float clamp01(float value) {
    return std::max(0.0f, std::min(1.0f, value));
}

inline float mix(float a, float b, float amount) {
    return a + (b - a) * amount;
}

inline float smoothstep(float edge0, float edge1, float value) {
    if (edge1 <= edge0) {
        return value >= edge1 ? 1.0f : 0.0f;
    }
    const float t = clamp01((value - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

inline float liquidGlassIor(float refraction) {
    // liquid-glass-studio defaults to 1.4. The AE control defaults to 70%,
    // so this mapping preserves the same optical baseline.
    return 1.0f + std::max(0.0f, refraction) * (4.0f / 7.0f);
}

inline float liquidGlassEdgeFactor(
    float inside_distance,
    float thickness,
    float ior) {
    if (inside_distance >= thickness || thickness <= 0.0f || ior <= 1.0f) {
        return 0.0f;
    }
    const float edge_ratio =
        clamp01(1.0f - std::max(0.0f, inside_distance) / thickness);
    const float theta_i = std::asin(edge_ratio * edge_ratio);
    const float theta_t = std::asin(
        clamp01(std::sin(theta_i) / ior));
    return std::max(0.0f, std::tan(theta_i - theta_t));
}

inline float liquidGlassMaxEdgeFactor(float ior) {
    return ior > 1.0f
               ? std::sqrt(std::max(0.0f, ior * ior - 1.0f))
               : 0.0f;
}

inline float liquidGlassRayScale(float dispersion, float channel_offset) {
    const float gain = std::max(0.0f, dispersion) * 14.0f;
    return std::max(0.05f, 1.0f - channel_offset * gain);
}

inline float liquidGlassRimResponse(
    float inside_distance,
    float range_pixels,
    float hardness = 0.2f) {
    const float safe_range = std::max(0.5f, range_pixels);
    const float response = clamp01(
        1.0f -
        std::max(0.0f, inside_distance) / 1500.0f *
            std::pow(500.0f / safe_range, 2.0f) +
        hardness);
    return std::pow(response, 5.0f);
}

inline float liquidGlassNormalResponse(
    float central_difference_length,
    float canvas_height) {
    // liquid-glass-studio keeps the magnitude of getNormal():
    // gradient * sqrt(2) * 1000. Its SDF is normalized by resolution.y.
    // Our SDF is measured in pixels and the two-sided difference is 2*grad,
    // so convert it back to the same response instead of discarding it when
    // the direction is normalized.
    return std::max(0.0f, central_difference_length) * 0.5f *
           1414.213562f / std::max(1.0f, canvas_height);
}

inline float centeredMagnifyCoordinate(
    float coordinate,
    float center,
    float magnify) {
    const float scale = 1.0f + std::max(0.0f, magnify) * 1.5f;
    return center + (coordinate - center) / scale;
}

inline float roundedSuperellipseSdf(
    float x,
    float y,
    float center_x,
    float center_y,
    float half_width,
    float half_height,
    float corner_radius,
    float exponent = 5.0f) {
    const float px = x - center_x;
    const float py = y - center_y;
    const float radius = std::max(
        0.0f,
        std::min(corner_radius, std::min(half_width, half_height)));
    const float dx = std::abs(px) - half_width;
    const float dy = std::abs(py) - half_height;

    if (radius > 0.0f && dx > -radius && dy > -radius) {
        const float corner_x =
            std::abs(px) - (half_width - radius);
        const float corner_y =
            std::abs(py) - (half_height - radius);
        const float n = std::max(2.0f, exponent);
        return std::pow(
                   std::pow(std::abs(corner_x), n) +
                       std::pow(std::abs(corner_y), n),
                   1.0f / n) -
               radius;
    }

    const float outside_x = std::max(dx, 0.0f);
    const float outside_y = std::max(dy, 0.0f);
    return std::min(std::max(dx, dy), 0.0f) +
           std::sqrt(outside_x * outside_x + outside_y * outside_y);
}

inline float ellipseSdf(
    float x,
    float y,
    float center_x,
    float center_y,
    float half_width,
    float half_height) {
    const float safe_width = std::max(0.0001f, half_width);
    const float safe_height = std::max(0.0001f, half_height);
    const float nx = (x - center_x) / safe_width;
    const float ny = (y - center_y) / safe_height;
    return (std::sqrt(nx * nx + ny * ny) - 1.0f) *
           std::min(safe_width, safe_height);
}

inline float smoothMin(float first, float second, float amount) {
    if (amount <= 0.0001f) {
        return std::min(first, second);
    }
    const float h = clamp01(
        0.5f + 0.5f * (second - first) / amount);
    return second + (first - second) * h -
           amount * h * (1.0f - h);
}

inline Color mix(const Color& a, const Color& b, float amount) {
    return {
        mix(a.r, b.r, amount),
        mix(a.g, b.g, amount),
        mix(a.b, b.b, amount),
        mix(a.a, b.a, amount)
    };
}

inline float luminance(const Color& color) {
    return color.r * 0.2126f + color.g * 0.7152f + color.b * 0.0722f;
}

inline Color applySaturation(const Color& color, float saturation) {
    const float gray = luminance(color);
    return {
        gray + (color.r - gray) * saturation,
        gray + (color.g - gray) * saturation,
        gray + (color.b - gray) * saturation,
        color.a
    };
}

inline Color compositeGlassMatte(
    float source_alpha,
    float opacity,
    const Color& clear_backdrop,
    const Color& treated_backdrop,
    float treatment_mix) {
    const Color material = mix(clear_backdrop, treated_backdrop, clamp01(treatment_mix));
    const float alpha = clamp01(source_alpha) * clamp01(opacity);
    return {
        material.r * alpha,
        material.g * alpha,
        material.b * alpha,
        alpha
    };
}

inline std::uint32_t hash2d(int x, int y) {
    std::uint32_t h = static_cast<std::uint32_t>(x) * 0x8da6b343u;
    h ^= static_cast<std::uint32_t>(y) * 0xd8163841u;
    h ^= h >> 13;
    h *= 0xcb1ab31fu;
    return h ^ (h >> 16);
}

inline float hashUnit(int x, int y) {
    return static_cast<float>(hash2d(x, y) & 0xffffu) / 65535.0f;
}

template <typename Reader>
Color bilinear(const Reader& reader, float x, float y) {
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const float tx = x - static_cast<float>(x0);
    const float ty = y - static_cast<float>(y0);

    const Color c00 = reader(x0, y0);
    const Color c10 = reader(x0 + 1, y0);
    const Color c01 = reader(x0, y0 + 1);
    const Color c11 = reader(x0 + 1, y0 + 1);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

}  // namespace better_glass
