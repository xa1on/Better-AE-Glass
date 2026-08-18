#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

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
        compandRgb(linear_r),
        compandRgb(linear_g),
        compandRgb(linear_b),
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

inline float renderResolutionScale(float canvas_height) {
    return std::max(0.001f, canvas_height / 1080.0f);
}

inline int scaledCanvasDimension(
    int full_resolution_dimension,
    int scale_numerator,
    int scale_denominator) {
    if (full_resolution_dimension <= 0) {
        return 1;
    }
    if (scale_numerator <= 0 || scale_denominator <= 0) {
        return full_resolution_dimension;
    }
    const double scaled =
        static_cast<double>(full_resolution_dimension) *
        static_cast<double>(scale_numerator) /
        static_cast<double>(scale_denominator);
    return std::max(1, static_cast<int>(std::ceil(scaled)));
}

inline float liquidGlassAntialiasWidth(float canvas_height) {
    const float scale = renderResolutionScale(canvas_height);
    return std::max(0.75f * scale, 0.001f * canvas_height);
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
    float hardness = 0.2f,
    float canvas_height = 1080.0f) {
    const float safe_range = std::max(0.5f, range_pixels);
    const float ref_scale = std::max(1.0f, canvas_height) / 1080.0f;
    const float response = clamp01(
        1.0f -
        std::max(0.0f, inside_distance) / (1500.0f * ref_scale) *
            std::pow((500.0f * ref_scale) / safe_range, 2.0f) +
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



// Exact squared Euclidean distance transform from
// Felzenszwalb/Huttenlocher. Infinite samples are excluded from the lower
// envelope explicitly; allowing inf-inf into the intersection formula can
// otherwise produce NaNs when the first feature is not at index zero.
inline void distanceTransform1D(
    const float* source,
    int count,
    float* destination,
    std::vector<int>* locations,
    std::vector<double>* intersections) {
    constexpr float kInfiniteDistance = 1.0e20f;
    int first_feature = -1;
    for (int index = 0; index < count; ++index) {
        if (source[index] < kInfiniteDistance * 0.5f) {
            first_feature = index;
            break;
        }
    }
    if (first_feature < 0) {
        std::fill(
            destination,
            destination + count,
            kInfiniteDistance);
        return;
    }

    locations->resize(static_cast<std::size_t>(count));
    intersections->resize(static_cast<std::size_t>(count) + 1);
    int envelope_index = 0;
    (*locations)[0] = first_feature;
    (*intersections)[0] = -std::numeric_limits<double>::infinity();
    (*intersections)[1] = std::numeric_limits<double>::infinity();

    for (int q = first_feature + 1; q < count; ++q) {
        if (source[q] >= kInfiniteDistance * 0.5f) {
            continue;
        }
        double intersection = 0.0;
        while (true) {
            const int previous = (*locations)[envelope_index];
            intersection =
                (static_cast<double>(source[q]) +
                     static_cast<double>(q) * q -
                 static_cast<double>(source[previous]) -
                     static_cast<double>(previous) * previous) /
                (2.0 * static_cast<double>(q - previous));
            if (intersection > (*intersections)[envelope_index] ||
                envelope_index == 0) {
                break;
            }
            --envelope_index;
        }
        if (intersection <= (*intersections)[envelope_index]) {
            (*locations)[0] = q;
            (*intersections)[0] =
                -std::numeric_limits<double>::infinity();
            (*intersections)[1] =
                std::numeric_limits<double>::infinity();
            envelope_index = 0;
        } else {
            ++envelope_index;
            (*locations)[envelope_index] = q;
            (*intersections)[envelope_index] = intersection;
            (*intersections)[envelope_index + 1] =
                std::numeric_limits<double>::infinity();
        }
    }

    envelope_index = 0;
    for (int q = 0; q < count; ++q) {
        while ((*intersections)[envelope_index + 1] <
               static_cast<double>(q)) {
            ++envelope_index;
        }
        const int nearest = (*locations)[envelope_index];
        const double delta = static_cast<double>(q - nearest);
        destination[q] = static_cast<float>(
            delta * delta + static_cast<double>(source[nearest]));
    }
}

struct DistanceTransformWorkspace {
    std::vector<float> vertical;
    std::vector<float> input_line;
    std::vector<float> output_line;
    std::vector<int> locations;
    std::vector<double> intersections;

    void ensureCapacity(int width, int height) {
        const std::size_t pixel_count =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        if (vertical.size() < pixel_count) {
            vertical.resize(pixel_count);
        }
        const int maximum_dimension = std::max(width, height);
        const std::size_t max_dim_sz = static_cast<std::size_t>(maximum_dimension);
        if (input_line.size() < max_dim_sz) {
            input_line.resize(max_dim_sz);
            output_line.resize(max_dim_sz);
            locations.resize(max_dim_sz);
            intersections.resize(max_dim_sz + 1);
        }
    }
};

inline void squaredDistanceTransform(
    const std::vector<std::uint8_t>& features,
    int width,
    int height,
    std::vector<float>* result,
    DistanceTransformWorkspace* workspace = nullptr) {
    constexpr float kInfiniteDistance = 1.0e20f;
    const std::size_t pixel_count =
        static_cast<std::size_t>(width) *
        static_cast<std::size_t>(height);
    result->resize(pixel_count);
    DistanceTransformWorkspace local_workspace;
    DistanceTransformWorkspace& ws = workspace ? *workspace : local_workspace;
    ws.ensureCapacity(width, height);

    #pragma omp parallel for schedule(static)
    for (int x = 0; x < width; ++x) {
        std::vector<float> input_line(height);
        std::vector<float> output_line(height);
        std::vector<int> locations(height);
        std::vector<double> intersections(height + 1);

        for (int y = 0; y < height; ++y) {
            const std::size_t index =
                static_cast<std::size_t>(y) * width + x;
            input_line[y] = features[index] ? 0.0f : kInfiniteDistance;
        }
        distanceTransform1D(
            input_line.data(),
            height,
            output_line.data(),
            &locations,
            &intersections);
        for (int y = 0; y < height; ++y) {
            ws.vertical[static_cast<std::size_t>(y) * width + x] =
                output_line[y];
        }
    }

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        std::vector<float> input_line(width);
        std::vector<float> output_line(width);
        std::vector<int> locations(width);
        std::vector<double> intersections(width + 1);

        const std::size_t row = static_cast<std::size_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            input_line[x] = ws.vertical[row + x];
        }
        distanceTransform1D(
            input_line.data(),
            width,
            output_line.data(),
            &locations,
            &intersections);
        for (int x = 0; x < width; ++x) {
            (*result)[row + x] = output_line[x];
        }
    }
}

inline void buildSignedDistance(
    const std::vector<std::uint8_t>& inside,
    const std::vector<float>& alpha,
    int width,
    int height,
    std::vector<float>* signed_distance) {
    std::vector<std::uint8_t> outside(inside.size());
    #pragma omp parallel for schedule(static)
    for (std::int64_t index = 0; index < static_cast<std::int64_t>(inside.size()); ++index) {
        outside[static_cast<std::size_t>(index)] = inside[static_cast<std::size_t>(index)] ? 0u : 1u;
    }
    std::vector<float> distance_to_inside;
    std::vector<float> distance_to_outside;
    DistanceTransformWorkspace workspace;
    workspace.ensureCapacity(width, height);
    squaredDistanceTransform(
        inside,
        width,
        height,
        &distance_to_inside,
        &workspace);
    squaredDistanceTransform(
        outside,
        width,
        height,
        &distance_to_outside,
        &workspace);

    signed_distance->resize(inside.size());
    #pragma omp parallel for schedule(static)
    for (std::int64_t index = 0; index < static_cast<std::int64_t>(inside.size()); ++index) {
        const std::size_t i = static_cast<std::size_t>(index);
        float distance =
            inside[i]
                ? -std::max(
                      0.0f,
                      std::sqrt(distance_to_outside[i]) - 0.5f)
                : std::max(
                      0.0f,
                      std::sqrt(distance_to_inside[i]) - 0.5f);
        const int x = static_cast<int>(
            i % static_cast<std::size_t>(width));
        const int y = static_cast<int>(
            i / static_cast<std::size_t>(width));
        bool touches_opposite_coverage = false;
        for (int offset_y = -1;
             offset_y <= 1 && !touches_opposite_coverage;
             ++offset_y) {
            for (int offset_x = -1;
                 offset_x <= 1 && !touches_opposite_coverage;
                 ++offset_x) {
                if ((offset_x == 0 && offset_y == 0) ||
                    x + offset_x < 0 ||
                    x + offset_x >= width ||
                    y + offset_y < 0 ||
                    y + offset_y >= height) {
                    continue;
                }
                const std::size_t neighbor =
                    static_cast<std::size_t>(y + offset_y) *
                        static_cast<std::size_t>(width) +
                    static_cast<std::size_t>(x + offset_x);
                touches_opposite_coverage =
                    inside[neighbor] != inside[i];
            }
        }
        // Every strictly positive coverage value belongs to the pane. Refine
        // covered boundary pixels over the inside half-pixel without moving
        // even extremely low-opacity shapes outside.
        if (touches_opposite_coverage &&
            alpha[i] > 0.0f &&
            alpha[i] < 0.999f) {
            distance = -0.5f * alpha[i];
        }
        (*signed_distance)[i] = distance;
    }
}

// AE is allowed to return a tightly cropped effect world for sparse sources
// such as text. Pixels beyond that world are transparent source pixels, not
// repetitions of its outermost row or column. Add one explicit exterior ring
// before constructing the SDF so contours that touch a crop edge still have a
// boundary. For an inverted matte the same transparent source exterior is,
// correctly, inside the effective matte.
inline void buildSignedDistanceWithExterior(
    const std::vector<std::uint8_t>& inside,
    const std::vector<float>& alpha,
    int width,
    int height,
    bool exterior_inside,
    std::vector<float>* signed_distance,
    int* field_width,
    int* field_height) {
    const int padded_width = width + 2;
    const int padded_height = height + 2;
    const std::size_t padded_count =
        static_cast<std::size_t>(padded_width) *
        static_cast<std::size_t>(padded_height);
    std::vector<std::uint8_t> padded_inside(
        padded_count,
        exterior_inside ? 1u : 0u);
    std::vector<float> padded_alpha(
        padded_count,
        exterior_inside ? 1.0f : 0.0f);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t source_index =
                static_cast<std::size_t>(y) * width + x;
            const std::size_t destination_index =
                static_cast<std::size_t>(y + 1) * padded_width + x + 1;
            padded_inside[destination_index] = inside[source_index];
            padded_alpha[destination_index] = alpha[source_index];
        }
    }
    buildSignedDistance(
        padded_inside,
        padded_alpha,
        padded_width,
        padded_height,
        signed_distance);
    *field_width = padded_width;
    *field_height = padded_height;
}

// Extend an SDF beyond its finite storage without extending the stored edge
// pixels themselves. The sign is dictated by the implicit source exterior;
// the magnitude continues to grow away from the nearest stored sample. This
// prevents a cropped glyph baseline from becoming an infinite vertical pane.
inline float sampleExtendedSignedDistance(
    const std::vector<float>& pixels,
    int width,
    int height,
    bool exterior_inside,
    float x,
    float y) {
    if (pixels.empty() || width <= 0 || height <= 0) {
        return exterior_inside ? -1.0e10f : 1.0e10f;
    }
    const float clamped_x =
        std::max(0.0f, std::min(static_cast<float>(width - 1), x));
    const float clamped_y =
        std::max(0.0f, std::min(static_cast<float>(height - 1), y));
    const int x0 = static_cast<int>(std::floor(clamped_x));
    const int y0 = static_cast<int>(std::floor(clamped_y));
    const int x1 = std::min(width - 1, x0 + 1);
    const int y1 = std::min(height - 1, y0 + 1);
    const float tx = clamped_x - static_cast<float>(x0);
    const float ty = clamped_y - static_cast<float>(y0);
    const auto sample = [&](int sample_x, int sample_y) {
        return pixels[
            static_cast<std::size_t>(sample_y) * width + sample_x];
    };
    const float top = mix(sample(x0, y0), sample(x1, y0), tx);
    const float bottom = mix(sample(x0, y1), sample(x1, y1), tx);
    const float edge_value = mix(top, bottom, ty);
    const float dx = x - clamped_x;
    const float dy = y - clamped_y;
    if (dx == 0.0f && dy == 0.0f) {
        return edge_value;
    }
    const float magnitude =
        std::abs(edge_value) + std::sqrt(dx * dx + dy * dy);
    return exterior_inside ? -magnitude : magnitude;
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

inline Color applyTintAndSaturation(
    const Color& base_color,
    const Color& tint_color,
    float tint_intensity,
    float saturation) {
    Color color = applySaturation(base_color, saturation);
    if (tint_intensity > 0.0001f) {
        color.r = mix(color.r, color.r * tint_color.r, clamp01(tint_intensity));
        color.g = mix(color.g, color.g * tint_color.g, clamp01(tint_intensity));
        color.b = mix(color.b, color.b * tint_color.b, clamp01(tint_intensity));
    }
    return color;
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
