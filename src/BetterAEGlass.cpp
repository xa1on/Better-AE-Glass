#include "BetterAEGlass.h"
#include "BetterAEGlassCore.h"

#if defined(BETTER_GLASS_ENABLE_CUDA)
#include "gpu/BetterAEGlassGpu.h"
#include "gpu/BetterAEGlassGpuShared.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <string>
#include <vector>

using better_glass::Color;
using better_glass::clamp01;

namespace {

constexpr A_long kBackdropCheckoutId = 1;
constexpr A_long kMatteCheckoutId = 2;
constexpr float kPi = 3.14159265358979323846f;
AEGP_PluginID g_plugin_id = 0;

template <typename PixelT>
struct PixelCodec;

template <>
struct PixelCodec<PF_Pixel8> {
    static Color decode(const PF_Pixel8& pixel) {
        constexpr float scale = 1.0f / static_cast<float>(PF_MAX_CHAN8);
        return {
            pixel.red * scale,
            pixel.green * scale,
            pixel.blue * scale,
            pixel.alpha * scale
        };
    }

    static PF_Pixel8 encode(const Color& color) {
        PF_Pixel8 pixel{};
        pixel.red = static_cast<A_u_char>(clamp01(color.r) * PF_MAX_CHAN8 + 0.5f);
        pixel.green = static_cast<A_u_char>(clamp01(color.g) * PF_MAX_CHAN8 + 0.5f);
        pixel.blue = static_cast<A_u_char>(clamp01(color.b) * PF_MAX_CHAN8 + 0.5f);
        pixel.alpha = static_cast<A_u_char>(clamp01(color.a) * PF_MAX_CHAN8 + 0.5f);
        return pixel;
    }
};

template <>
struct PixelCodec<PF_Pixel16> {
    static Color decode(const PF_Pixel16& pixel) {
        constexpr float scale = 1.0f / static_cast<float>(PF_MAX_CHAN16);
        return {
            pixel.red * scale,
            pixel.green * scale,
            pixel.blue * scale,
            pixel.alpha * scale
        };
    }

    static PF_Pixel16 encode(const Color& color) {
        PF_Pixel16 pixel{};
        pixel.red = static_cast<A_u_short>(clamp01(color.r) * PF_MAX_CHAN16 + 0.5f);
        pixel.green = static_cast<A_u_short>(clamp01(color.g) * PF_MAX_CHAN16 + 0.5f);
        pixel.blue = static_cast<A_u_short>(clamp01(color.b) * PF_MAX_CHAN16 + 0.5f);
        pixel.alpha = static_cast<A_u_short>(clamp01(color.a) * PF_MAX_CHAN16 + 0.5f);
        return pixel;
    }
};

template <>
struct PixelCodec<PF_PixelFloat> {
    static Color decode(const PF_PixelFloat& pixel) {
        return {pixel.red, pixel.green, pixel.blue, pixel.alpha};
    }

    static PF_PixelFloat encode(const Color& color) {
        PF_PixelFloat pixel{};
        // Float projects may intentionally carry scene-linear values outside
        // [0, 1]. Preserve them exactly; only alpha is a coverage value.
        pixel.red = color.r;
        pixel.green = color.g;
        pixel.blue = color.b;
        pixel.alpha = clamp01(color.a);
        return pixel;
    }
};

template <typename PixelT>
class WorldView {
public:
    WorldView(PF_EffectWorld* world, const PF_LRect& requested_rect)
        : world_(world) {
        (void)requested_rect;
        origin_x_ = world_ ? world_->origin_x : 0;
        origin_y_ = world_ ? world_->origin_y : 0;
    }

    Color read(A_long global_x, A_long global_y) const {
        if (!world_ || !world_->data || world_->width <= 0 || world_->height <= 0) {
            return {0.0f, 0.0f, 0.0f, 0.0f};
        }

        const A_long local_x = std::max<A_long>(
            0, std::min<A_long>(world_->width - 1, global_x - origin_x_));
        const A_long local_y = std::max<A_long>(
            0, std::min<A_long>(world_->height - 1, global_y - origin_y_));
        const auto* row = reinterpret_cast<const std::uint8_t*>(world_->data) +
                          static_cast<std::ptrdiff_t>(local_y) * world_->rowbytes;
        return PixelCodec<PixelT>::decode(reinterpret_cast<const PixelT*>(row)[local_x]);
    }

    void writeLocal(A_long local_x, A_long local_y, const Color& color) const {
        auto* row = reinterpret_cast<std::uint8_t*>(world_->data) +
                    static_cast<std::ptrdiff_t>(local_y) * world_->rowbytes;
        reinterpret_cast<PixelT*>(row)[local_x] = PixelCodec<PixelT>::encode(color);
    }

    A_long globalX(A_long local_x) const { return origin_x_ + local_x; }
    A_long globalY(A_long local_y) const { return origin_y_ + local_y; }

private:
    PF_EffectWorld* world_;
    A_long origin_x_{};
    A_long origin_y_{};
};

class ColorBufferView {
public:
    ColorBufferView(
        const std::vector<Color>* pixels,
        A_long width,
        A_long height,
        A_long origin_x,
        A_long origin_y)
        : pixels_(pixels),
          width_(width),
          height_(height),
          origin_x_(origin_x),
          origin_y_(origin_y) {}

    Color read(A_long global_x, A_long global_y) const {
        const A_long x = std::max<A_long>(
            0, std::min<A_long>(width_ - 1, global_x - origin_x_));
        const A_long y = std::max<A_long>(
            0, std::min<A_long>(height_ - 1, global_y - origin_y_));
        return (*pixels_)[
            static_cast<std::size_t>(y) * static_cast<std::size_t>(width_) +
            static_cast<std::size_t>(x)];
    }

private:
    const std::vector<Color>* pixels_;
    A_long width_;
    A_long height_;
    A_long origin_x_;
    A_long origin_y_;
};

class SignedDistanceFieldView {
public:
    float read(float global_x, float global_y) const {
        const float local_x = global_x - static_cast<float>(origin_x);
        const float local_y = global_y - static_cast<float>(origin_y);
        return better_glass::sampleExtendedSignedDistance(
            pixels,
            width,
            height,
            exterior_inside,
            local_x,
            local_y);
    }

    std::vector<float> pixels;
    A_long width{};
    A_long height{};
    A_long origin_x{};
    A_long origin_y{};
    bool exterior_inside{};
    PF_LRect bounds{};
};

enum class AlphaGeometryKind {
    Empty,
    UniformInside,
    DistanceField
};

template <typename PixelT>
AlphaGeometryKind buildAlphaDistanceField(
    const WorldView<PixelT>& source,
    PF_EffectWorld* source_world,
    bool invert,
    SignedDistanceFieldView* field) {
    if (!source_world || !source_world->data || source_world->width <= 0 ||
        source_world->height <= 0 || !field) {
        return AlphaGeometryKind::Empty;
    }
    const A_long width = source_world->width;
    const A_long height = source_world->height;
    const std::size_t pixel_count =
        static_cast<std::size_t>(width) *
        static_cast<std::size_t>(height);
    std::vector<float> alpha(pixel_count);
    std::vector<std::uint8_t> inside(pixel_count);
    const bool exterior_inside = invert;
    bool has_inside = exterior_inside;
    PF_LRect bounds{
        source.globalX(width),
        source.globalY(height),
        source.globalX(0),
        source.globalY(0)
    };

    for (A_long y = 0; y < height; ++y) {
        for (A_long x = 0; x < width; ++x) {
            const std::size_t index =
                static_cast<std::size_t>(y) * width + x;
            float value =
                clamp01(source.read(source.globalX(x), source.globalY(y)).a);
            if (invert) {
                value = 1.0f - value;
            }
            alpha[index] = value;
            // Any rendered coverage belongs to the pane. AE applies the
            // actual matte opacity after the adjustment effect, so using a
            // 0.5 topology threshold would incorrectly discard valid
            // low-opacity shapes.
            inside[index] = value > 0.0f ? 1u : 0u;
            has_inside = has_inside || inside[index] != 0;
            if (value > 0.0f) {
                bounds.left = std::min(bounds.left, source.globalX(x));
                bounds.top = std::min(bounds.top, source.globalY(y));
                bounds.right =
                    std::max(bounds.right, source.globalX(x) + 1);
                bounds.bottom =
                    std::max(bounds.bottom, source.globalY(y) + 1);
            }
        }
    }
    if (!has_inside) {
        return AlphaGeometryKind::Empty;
    }
    int field_width = 0;
    int field_height = 0;
    better_glass::buildSignedDistanceWithExterior(
        inside,
        alpha,
        width,
        height,
        exterior_inside,
        &field->pixels,
        &field_width,
        &field_height);

    field->width = field_width;
    field->height = field_height;
    field->origin_x = source.globalX(0) - 1;
    field->origin_y = source.globalY(0) - 1;
    field->exterior_inside = exterior_inside;
    field->bounds = bounds;
    return AlphaGeometryKind::DistanceField;
}


template <typename PixelT>
void buildCleanGaussianBlur(
    const WorldView<PixelT>& source,
    PF_EffectWorld* source_world,
    A_long radius,
    std::vector<Color>* pixels) {
    const A_long width = source_world->width;
    const A_long height = source_world->height;
    const std::size_t pixel_count =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    std::vector<Color> first(pixel_count);
    std::vector<Color> second(pixel_count);

    for (A_long y = 0; y < height; ++y) {
        for (A_long x = 0; x < width; ++x) {
            first[static_cast<std::size_t>(y) * width + x] =
                source.read(source.globalX(x), source.globalY(y));
        }
    }

    // Exact port of computeGaussianKernelByRadius(): sigma = radius / 3,
    // symmetric weights, normalized across both sides of the kernel.
    const float sigma =
        std::max(1.0f / 3.0f, static_cast<float>(radius) / 3.0f);
    std::vector<float> weights(
        static_cast<std::size_t>(radius) + 1);
    float weight_sum = 0.0f;
    for (A_long offset = 0; offset <= radius; ++offset) {
        const float distance = static_cast<float>(offset);
        const float weight = std::exp(
            -0.5f * distance * distance / (sigma * sigma));
        weights[static_cast<std::size_t>(offset)] = weight;
        weight_sum += offset == 0 ? weight : weight * 2.0f;
    }
    for (float& weight : weights) {
        weight /= weight_sum;
    }

    for (A_long y = 0; y < height; ++y) {
        for (A_long x = 0; x < width; ++x) {
            const std::size_t index =
                static_cast<std::size_t>(y) * width + x;
            const Color center = first[index];
            Color blurred{
                center.r * weights[0],
                center.g * weights[0],
                center.b * weights[0],
                center.a
            };
            for (A_long offset = 1; offset <= radius; ++offset) {
                const float weight =
                    weights[static_cast<std::size_t>(offset)];
                const A_long left = std::max<A_long>(0, x - offset);
                const A_long right =
                    std::min<A_long>(width - 1, x + offset);
                const Color first_sample =
                    first[static_cast<std::size_t>(y) * width + left];
                const Color second_sample =
                    first[static_cast<std::size_t>(y) * width + right];
                blurred.r +=
                    (first_sample.r + second_sample.r) * weight;
                blurred.g +=
                    (first_sample.g + second_sample.g) * weight;
                blurred.b +=
                    (first_sample.b + second_sample.b) * weight;
            }
            second[index] = blurred;
        }
    }

    for (A_long y = 0; y < height; ++y) {
        for (A_long x = 0; x < width; ++x) {
            const std::size_t index =
                static_cast<std::size_t>(y) * width + x;
            const Color center = second[index];
            Color blurred{
                center.r * weights[0],
                center.g * weights[0],
                center.b * weights[0],
                center.a
            };
            for (A_long offset = 1; offset <= radius; ++offset) {
                const float weight =
                    weights[static_cast<std::size_t>(offset)];
                const A_long top = std::max<A_long>(0, y - offset);
                const A_long bottom =
                    std::min<A_long>(height - 1, y + offset);
                const Color first_sample =
                    second[static_cast<std::size_t>(top) * width + x];
                const Color second_sample =
                    second[static_cast<std::size_t>(bottom) * width + x];
                blurred.r +=
                    (first_sample.r + second_sample.r) * weight;
                blurred.g +=
                    (first_sample.g + second_sample.g) * weight;
                blurred.b +=
                    (first_sample.b + second_sample.b) * weight;
            }
            first[index] = blurred;
        }
    }
    pixels->swap(first);
}

PF_LRect expandRect(PF_LRect rect, A_long amount) {
    rect.left -= amount;
    rect.top -= amount;
    rect.right += amount;
    rect.bottom += amount;
    return rect;
}

PF_LRect intersectRect(const PF_LRect& first, const PF_LRect& second) {
    PF_LRect result{
        std::max(first.left, second.left),
        std::max(first.top, second.top),
        std::min(first.right, second.right),
        std::min(first.bottom, second.bottom)
    };
    if (result.right < result.left) {
        result.right = result.left;
    }
    if (result.bottom < result.top) {
        result.bottom = result.top;
    }
    return result;
}

PF_Err checkoutFloat(
    PF_InData* in_data,
    A_long index,
    float* destination) {
    PF_ParamDef parameter;
    AEFX_CLR_STRUCT(parameter);
    PF_Err err = PF_CHECKOUT_PARAM(
        in_data,
        index,
        in_data->current_time,
        in_data->time_step,
        in_data->time_scale,
        &parameter);
    if (!err) {
        *destination = static_cast<float>(parameter.u.fs_d.value);
        const PF_Err checkin_err =
            PF_CHECKIN_PARAM(in_data, &parameter);
        if (!err) {
            err = checkin_err;
        }
    }
    return err;
}

PF_Err checkoutAngle(
    PF_InData* in_data,
    A_long index,
    float* destination_radians) {
    PF_ParamDef parameter;
    AEFX_CLR_STRUCT(parameter);
    PF_Err err = PF_CHECKOUT_PARAM(
        in_data,
        index,
        in_data->current_time,
        in_data->time_step,
        in_data->time_scale,
        &parameter);
    if (!err) {
        const float degrees = static_cast<float>(parameter.u.ad.value) / 65536.0f;
        *destination_radians = degrees * kPi / 180.0f;
        const PF_Err checkin_err =
            PF_CHECKIN_PARAM(in_data, &parameter);
        if (!err) {
            err = checkin_err;
        }
    }
    return err;
}

PF_Err checkoutBoolean(
    PF_InData* in_data,
    A_long index,
    A_Boolean* destination) {
    PF_ParamDef parameter;
    AEFX_CLR_STRUCT(parameter);
    PF_Err err = PF_CHECKOUT_PARAM(
        in_data,
        index,
        in_data->current_time,
        in_data->time_step,
        in_data->time_scale,
        &parameter);
    if (!err) {
        *destination = static_cast<A_Boolean>(parameter.u.bd.value != 0);
        const PF_Err checkin_err =
            PF_CHECKIN_PARAM(in_data, &parameter);
        if (!err) {
            err = checkin_err;
        }
    }
    return err;
}

PF_Err checkoutPopup(
    PF_InData* in_data,
    A_long index,
    A_long* destination) {
    PF_ParamDef parameter;
    AEFX_CLR_STRUCT(parameter);
    PF_Err err = PF_CHECKOUT_PARAM(
        in_data,
        index,
        in_data->current_time,
        in_data->time_step,
        in_data->time_scale,
        &parameter);
    if (!err) {
        *destination = static_cast<A_long>(parameter.u.pd.value);
        const PF_Err checkin_err =
            PF_CHECKIN_PARAM(in_data, &parameter);
        if (!err) {
            err = checkin_err;
        }
    }
    return err;
}

PF_Err checkoutColor(
    PF_InData* in_data,
    A_long index,
    float* r, float* g, float* b) {
    PF_ParamDef parameter;
    AEFX_CLR_STRUCT(parameter);
    PF_Err err = PF_CHECKOUT_PARAM(
        in_data,
        index,
        in_data->current_time,
        in_data->time_step,
        in_data->time_scale,
        &parameter);
    if (!err) {
        *r = static_cast<float>(parameter.u.cd.value.red) / 255.0f;
        *g = static_cast<float>(parameter.u.cd.value.green) / 255.0f;
        *b = static_cast<float>(parameter.u.cd.value.blue) / 255.0f;
        const PF_Err checkin_err = PF_CHECKIN_PARAM(in_data, &parameter);
        if (!err) {
            err = checkin_err;
        }
    }
    return err;
}

PF_Err checkoutSliderInt(
    PF_InData* in_data,
    A_long index,
    A_long* destination) {
    PF_ParamDef parameter;
    AEFX_CLR_STRUCT(parameter);
    PF_Err err = PF_CHECKOUT_PARAM(
        in_data,
        index,
        in_data->current_time,
        in_data->time_step,
        in_data->time_scale,
        &parameter);
    if (!err) {
        *destination = static_cast<A_long>(parameter.u.sd.value);
        const PF_Err checkin_err = PF_CHECKIN_PARAM(in_data, &parameter);
        if (!err) {
            err = checkin_err;
        }
    }
    return err;
}

void disposePreRenderData(void* data) {
    std::free(data);
}

template <typename SourceReader>
float alphaAt(const SourceReader& source, A_long x, A_long y) {
    return clamp01(source.read(x, y).a);
}

template <
    typename SharpBackdropView,
    typename MaterialBackdropView,
    typename OutputView>
void renderGlass(
    const SharpBackdropView& sharp_backdrop,
    const MaterialBackdropView& material_backdrop,
    const OutputView& output,
    PF_EffectWorld* output_world,
    const GlassRenderParams& params,
    const SignedDistanceFieldView* alpha_field) {
    const float res_scale = better_glass::renderResolutionScale(
        static_cast<float>(params.canvas_height));
    const float effect_scale = std::max(0.05f, params.effect_scale);
    const float thickness =
        std::max(0.01f, params.depth * 50.0f * effect_scale * res_scale);
    const float ior = better_glass::liquidGlassIor(params.refraction);
    const float refraction_scale =
        0.05f * std::max(1.0f, static_cast<float>(params.canvas_height)) *
        effect_scale;
    // The reference shader uses N_R/G/B = 0.98/1.00/1.02 and a default
    // dispersion gain of 7. Map the AE 50% default to that same value.
    const float red_ray_scale =
        better_glass::liquidGlassRayScale(params.dispersion, -0.02f);
    const float blue_ray_scale =
        better_glass::liquidGlassRayScale(params.dispersion, 0.02f);
    const float rim_range =
        std::max(0.5f, 30.0f * res_scale * params.rim_scale * effect_scale);
    const auto material_reader =
        [&material_backdrop](int sample_x, int sample_y) {
            return material_backdrop.read(sample_x, sample_y);
        };
    const auto sample_material =
        [&material_reader, &params](float sample_x, float sample_y) {
            const float minimum_x =
                static_cast<float>(params.backdrop_rect.left);
            const float minimum_y =
                static_cast<float>(params.backdrop_rect.top);
            const float maximum_x =
                static_cast<float>(
                    std::max(
                        params.backdrop_rect.left,
                        params.backdrop_rect.right - 1));
            const float maximum_y =
                static_cast<float>(
                    std::max(
                        params.backdrop_rect.top,
                        params.backdrop_rect.bottom - 1));
            return better_glass::bilinear(
                material_reader,
                std::max(minimum_x, std::min(maximum_x, sample_x)),
                std::max(minimum_y, std::min(maximum_y, sample_y)));
        };
    const auto mix_color = [](const Color& from, const Color& to, float amount) {
        return better_glass::mix(from, to, clamp01(amount));
    };

    const float shape_center_x =
        0.5f * static_cast<float>(params.shape_rect.left + params.shape_rect.right);
    const float shape_center_y =
        0.5f * static_cast<float>(params.shape_rect.top + params.shape_rect.bottom);
    const float shape_half_width =
        std::max(1.0f, 0.5f * static_cast<float>(params.shape_rect.right - params.shape_rect.left));
    const float shape_half_height =
        std::max(1.0f, 0.5f * static_cast<float>(params.shape_rect.bottom - params.shape_rect.top));
    const auto scene_sdf = [&](float sample_x, float sample_y) {
        if (alpha_field) {
            return alpha_field->read(sample_x, sample_y);
        }
        if (params.shape_count <= 0) {
            return better_glass::roundedSuperellipseSdf(
                sample_x,
                sample_y,
                shape_center_x,
                shape_center_y,
                shape_half_width,
                shape_half_height,
                std::min(shape_half_width, shape_half_height));
        }

        float merged_distance = 0.0f;
        bool has_distance = false;
        for (A_long shape_index = 0;
             shape_index < params.shape_count;
             ++shape_index) {
            const GlassShapeDescriptor& shape =
                params.shapes[shape_index];
            const float dx = sample_x - shape.center_x;
            const float dy = sample_y - shape.center_y;
            const float cosine = std::cos(shape.rotation_radians);
            const float sine = std::sin(shape.rotation_radians);
            const float local_x = cosine * dx + sine * dy;
            const float local_y = -sine * dx + cosine * dy;
            const float distance =
                shape.type == GLASS_SHAPE_ELLIPSE
                    ? better_glass::ellipseSdf(
                          local_x,
                          local_y,
                          0.0f,
                          0.0f,
                          shape.half_width,
                          shape.half_height)
                    : better_glass::roundedSuperellipseSdf(
                          local_x,
                          local_y,
                          0.0f,
                          0.0f,
                          shape.half_width,
                          shape.half_height,
                          shape.corner_radius);
            merged_distance =
                has_distance
                    ? std::min(merged_distance, distance)
                    : distance;
            has_distance = true;
        }
        return merged_distance;
    };

    for (A_long local_y = 0; local_y < output_world->height; ++local_y) {
        const A_long y = output.globalY(local_y);
        for (A_long local_x = 0; local_x < output_world->width; ++local_x) {
            const A_long x = output.globalX(local_x);
            // The exact-alpha carrier supplies a separate rendered matte.
            // Direct applications fall back to mask descriptors or the layer
            // extent without retaining or mutating project-layer handles.
            const float dx = static_cast<float>(x) - shape_center_x;
            const float dy = static_cast<float>(y) - shape_center_y;
            const float signed_distance =
                scene_sdf(
                    static_cast<float>(x),
                    static_cast<float>(y));
            const float inside_distance = std::max(0.0f, -signed_distance);

            // A 3x3 Sobel gradient suppresses one-pixel direction changes in
            // raster alpha. Dispersion otherwise magnifies those changes into
            // long colored spikes. The 1.5 px footprint smooths normals only;
            // the signed-distance boundary and coverage remain exact.
            const float normal_step = 1.5f * res_scale *
                std::max(0.2f, (params.edge_smoothing > 0.001f ? params.edge_smoothing : 1.0f));
            const float left_top = scene_sdf(
                static_cast<float>(x) - normal_step,
                static_cast<float>(y) - normal_step);
            const float left = scene_sdf(
                static_cast<float>(x) - normal_step,
                static_cast<float>(y));
            const float left_bottom = scene_sdf(
                static_cast<float>(x) - normal_step,
                static_cast<float>(y) + normal_step);
            const float right_top = scene_sdf(
                static_cast<float>(x) + normal_step,
                static_cast<float>(y) - normal_step);
            const float right = scene_sdf(
                static_cast<float>(x) + normal_step,
                static_cast<float>(y));
            const float right_bottom = scene_sdf(
                static_cast<float>(x) + normal_step,
                static_cast<float>(y) + normal_step);
            const float top = scene_sdf(
                static_cast<float>(x),
                static_cast<float>(y) - normal_step);
            const float bottom = scene_sdf(
                static_cast<float>(x),
                static_cast<float>(y) + normal_step);
            const float sobel_scale = 1.0f / (4.0f * normal_step);
            float nx =
                (right_top + 2.0f * right + right_bottom -
                 left_top - 2.0f * left - left_bottom) *
                sobel_scale;
            float ny =
                (left_bottom + 2.0f * bottom + right_bottom -
                 left_top - 2.0f * top - right_top) *
                sobel_scale;
            const float normal_length = std::sqrt(nx * nx + ny * ny);
            const float normal_response =
                better_glass::liquidGlassNormalResponse(
                    normal_length,
                    1080.0f);
            if (normal_length > 0.00001f) {
                nx /= normal_length;
                ny /= normal_length;
            } else {
                const float radial_length =
                    std::max(0.00001f, std::sqrt(dx * dx + dy * dy));
                nx = dx / radial_length;
                ny = dy / radial_length;
            }

            const float edge_factor =
                params.depth > 0.0001f
                    ? better_glass::liquidGlassEdgeFactor(
                          inside_distance, thickness, ior)
                    : 0.0f;
            const float bend_pixels = edge_factor * refraction_scale;
            const float base_x =
                better_glass::centeredMagnifyCoordinate(
                    static_cast<float>(x), shape_center_x, params.magnify);
            const float base_y =
                better_glass::centeredMagnifyCoordinate(
                    static_cast<float>(y), shape_center_y, params.magnify);

            const Color red_sample = sample_material(
                base_x - nx * normal_response * bend_pixels * red_ray_scale,
                base_y - ny * normal_response * bend_pixels * red_ray_scale);
            const Color green_sample = sample_material(
                base_x - nx * normal_response * bend_pixels,
                base_y - ny * normal_response * bend_pixels);
            const Color blue_sample = sample_material(
                base_x - nx * normal_response * bend_pixels * blue_ray_scale,
                base_y - ny * normal_response * bend_pixels * blue_ray_scale);

            Color glass{
                red_sample.r,
                green_sample.g,
                blue_sample.b,
                green_sample.a
            };
            glass = better_glass::applyTintAndSaturation(
                glass,
                Color{params.tint_r, params.tint_g, params.tint_b, glass.a},
                params.tint_intensity,
                params.saturation);
            const Color refracted_glass = glass;

            const float rim_response =
                better_glass::liquidGlassRimResponse(
                    inside_distance,
                    params.fresnel_range > 0.001f ? (params.fresnel_range * res_scale) : rim_range,
                    params.fresnel_hardness,
                    static_cast<float>(params.canvas_height));
            const float glare_response =
                better_glass::liquidGlassRimResponse(
                    inside_distance,
                    params.glare_range > 0.001f
                        ? params.glare_range * res_scale
                        : rim_range,
                    params.fresnel_hardness,
                    static_cast<float>(params.canvas_height));
            const Color neutral_reflection{
                1.0f, 1.0f, 1.0f, glass.a
            };
            // The reference applies both Fresnel and glare only in the curved
            // refractive band. Fresnel is omnidirectional; glare is the
            // intentionally selective angular lobe. Both retain the SDF
            // normal magnitude, which keeps a thin continuous rim visible.
            if (edge_factor > 0.0f) {
                // Reference defaults: Fresnel intensity 0.2 and mix gain 0.7.
                glass = mix_color(
                    glass,
                    neutral_reflection,
                    rim_response *
                        (0.2f * params.light_intensity) *
                        0.7f *
                        normal_response);

                float normal_angle = std::atan2(ny, nx);
                if (normal_angle < 0.0f) {
                    normal_angle += 2.0f * kPi;
                }
                const float glare_angle =
                    (normal_angle - kPi * 0.25f +
                     params.light_angle_radians) *
                    2.0f;
                const bool glare_farside =
                    (glare_angle > kPi * 1.5f &&
                     glare_angle < kPi * 3.5f) ||
                    glare_angle < -kPi * 0.5f;
                const float backlight_mult =
                    params.backlight_glare > 0.001f ? params.backlight_glare : 0.8f;
                float glare_angle_factor =
                    clamp01(
                        (0.5f + std::sin(glare_angle) * 0.5f) *
                        (glare_farside ? 1.2f * backlight_mult : 1.2f) *
                        (0.9f * params.light_intensity));
                const float glare_exponent =
                    params.glare_convergence > 0.001f ? (0.5f + params.glare_convergence * 1.2f) : 1.1f;
                glare_angle_factor = clamp01(
                    std::pow(glare_angle_factor, glare_exponent));

                // Port the active shader's LCH glare coloration. This raises
                // perceptual lightness and chroma along the angular lobe
                // instead of painting a white gradient over the edge.
                Color glare_lch =
                    better_glass::srgbToLch(refracted_glass);
                glare_lch.r +=
                    150.0f * glare_angle_factor * glare_response;
                glare_lch.g +=
                    30.0f * glare_angle_factor * glare_response;
                glare_lch.r =
                    std::max(0.0f, std::min(120.0f, glare_lch.r));
                const Color glare_color =
                    better_glass::lchToSrgb(glare_lch);
                glass = mix_color(
                    glass,
                    glare_color,
                    glare_angle_factor *
                        glare_response *
                        normal_response);
            }

            const Color clear_backdrop = sharp_backdrop.read(x, y);
            // The GLSL final pass blends the treated result back to the sharp
            // background across a +/-0.001-resolution SDF band.
            const float antialias_width =
                better_glass::liquidGlassAntialiasWidth(
                    static_cast<float>(params.canvas_height));
            glass = mix_color(
                glass,
                clear_backdrop,
                better_glass::smoothstep(
                    -antialias_width,
                    antialias_width,
                    signed_distance));
            output.writeLocal(
                local_x,
                local_y,
                better_glass::compositeGlassMatte(
                    1.0f,
                    1.0f,
                    clear_backdrop,
                    glass,
                    1.0f));
        }
    }
}

PF_Err about(PF_InData* in_data, PF_OutData* out_data) {
    PF_SPRINTF(
        out_data->return_msg,
        "%s v%d.%d\r\r%s",
        GLASS_NAME,
        GLASS_MAJOR_VERSION,
        GLASS_MINOR_VERSION,
        GLASS_DESCRIPTION);
    return PF_Err_NONE;
}

PF_Err globalSetup(PF_InData* in_data, PF_OutData* out_data) {
    PF_Err err = PF_Err_NONE;
    AEGP_SuiteHandler suites(in_data->pica_basicP);

    out_data->my_version = PF_VERSION(
        GLASS_MAJOR_VERSION,
        GLASS_MINOR_VERSION,
        GLASS_BUG_VERSION,
        GLASS_STAGE_VERSION,
        GLASS_BUILD_VERSION);

    out_data->out_flags =
        PF_OutFlag_PIX_INDEPENDENT |
        PF_OutFlag_DEEP_COLOR_AWARE |
        PF_OutFlag_USE_OUTPUT_EXTENT |
        PF_OutFlag_SEND_UPDATE_PARAMS_UI;
    out_data->out_flags2 =
        PF_OutFlag2_PARAM_GROUP_START_COLLAPSED_FLAG |
        PF_OutFlag2_REVEALS_ZERO_ALPHA |
        PF_OutFlag2_SUPPORTS_SMART_RENDER |
        PF_OutFlag2_FLOAT_COLOR_AWARE |
        PF_OutFlag2_DEPENDS_ON_UNREFERENCED_MASKS |
        PF_OutFlag2_SUPPORTS_THREADED_RENDERING
#if defined(BETTER_GLASS_ENABLE_CUDA)
        | PF_OutFlag2_SUPPORTS_GPU_RENDER_F32
#endif
        ;
    PF_Handle global_handle =
        suites.HandleSuite1()->host_new_handle(sizeof(GlassGlobalData));
    if (!global_handle) {
        return PF_Err_OUT_OF_MEMORY;
    }
    auto* global_data = static_cast<GlassGlobalData*>(
        suites.HandleSuite1()->host_lock_handle(global_handle));
    if (!global_data) {
        suites.HandleSuite1()->host_dispose_handle(global_handle);
        return PF_Err_OUT_OF_MEMORY;
    }
    AEFX_CLR_STRUCT(*global_data);
    if (in_data->appl_id == kAppID_AfterEffects) {
        ERR(suites.UtilitySuite3()->AEGP_RegisterWithAEGP(
            nullptr, GLASS_NAME, &global_data->plugin_id));
        if (!err) {
            g_plugin_id = global_data->plugin_id;
        }
    }
    suites.HandleSuite1()->host_unlock_handle(global_handle);

    if (err) {
        suites.HandleSuite1()->host_dispose_handle(global_handle);
    } else {
        out_data->global_data = global_handle;
    }
    return err;
}

PF_Err globalSetdown(PF_InData* in_data) {
    if (in_data->global_data) {
        AEGP_SuiteHandler suites(in_data->pica_basicP);
        suites.HandleSuite1()->host_dispose_handle(in_data->global_data);
    }
    g_plugin_id = 0;
    return PF_Err_NONE;
}

#if 0
// Retired after AE 2026 crash analysis. Project-layer mutation from an effect
// callback is not safe; keep this code excluded only until the next cleanup.
std::basic_string<A_UTF16Char> helperLayerName(AEGP_LayerIDVal owner_id) {
    const std::string ascii = "__BetterAEGlassMatte_" +
                              std::to_string(static_cast<long long>(owner_id));
    std::basic_string<A_UTF16Char> utf16;
    utf16.reserve(ascii.size());
    for (const char character : ascii) {
        utf16.push_back(static_cast<A_UTF16Char>(
            static_cast<unsigned char>(character)));
    }
    return utf16;
}

bool layerNameEquals(
    AEGP_SuiteHandler& suites,
    AEGP_PluginID plugin_id,
    AEGP_LayerH layer,
    const std::basic_string<A_UTF16Char>& expected) {
    AEGP_MemHandle name_handle = nullptr;
    if (suites.LayerSuite9()->AEGP_GetLayerName(
            plugin_id, layer, &name_handle, nullptr) != A_Err_NONE ||
        !name_handle) {
        return false;
    }

    void* name_memory = nullptr;
    bool matches = false;
    if (suites.MemorySuite1()->AEGP_LockMemHandle(
            name_handle, &name_memory) == A_Err_NONE &&
        name_memory) {
        const auto* name = static_cast<const A_UTF16Char*>(name_memory);
        std::size_t index = 0;
        while (index < expected.size() && name[index] == expected[index]) {
            ++index;
        }
        matches = index == expected.size() && name[index] == 0;
        suites.MemorySuite1()->AEGP_UnlockMemHandle(name_handle);
    }
    suites.MemorySuite1()->AEGP_FreeMemHandle(name_handle);
    return matches;
}

bool layerNameHasHelperPrefix(
    AEGP_SuiteHandler& suites,
    AEGP_PluginID plugin_id,
    AEGP_LayerH layer) {
    constexpr char prefix[] = "__BetterAEGlassMatte_";
    AEGP_MemHandle name_handle = nullptr;
    if (suites.LayerSuite9()->AEGP_GetLayerName(
            plugin_id, layer, &name_handle, nullptr) != A_Err_NONE ||
        !name_handle) {
        return false;
    }

    void* name_memory = nullptr;
    bool matches = false;
    if (suites.MemorySuite1()->AEGP_LockMemHandle(
            name_handle, &name_memory) == A_Err_NONE &&
        name_memory) {
        const auto* name = static_cast<const A_UTF16Char*>(name_memory);
        matches = true;
        for (std::size_t index = 0; prefix[index] != '\0'; ++index) {
            if (name[index] != static_cast<A_UTF16Char>(prefix[index])) {
                matches = false;
                break;
            }
        }
        suites.MemorySuite1()->AEGP_UnlockMemHandle(name_handle);
    }
    suites.MemorySuite1()->AEGP_FreeMemHandle(name_handle);
    return matches;
}

PF_Err findHelperLayer(
    AEGP_SuiteHandler& suites,
    AEGP_PluginID plugin_id,
    AEGP_LayerH owner_layer,
    AEGP_LayerH* helper_layer) {
    PF_Err err = PF_Err_NONE;
    AEGP_CompH comp = nullptr;
    AEGP_LayerIDVal owner_id = 0;
    A_long layer_count = 0;
    *helper_layer = nullptr;

    ERR(suites.LayerSuite9()->AEGP_GetLayerParentComp(owner_layer, &comp));
    ERR(suites.LayerSuite9()->AEGP_GetLayerID(owner_layer, &owner_id));
    ERR(suites.LayerSuite9()->AEGP_GetCompNumLayers(comp, &layer_count));
    if (!err) {
        const auto expected_name = helperLayerName(owner_id);
        for (A_long index = 0; index < layer_count && !*helper_layer; ++index) {
            AEGP_LayerH candidate = nullptr;
            ERR(suites.LayerSuite9()->AEGP_GetCompLayerByIndex(
                comp, index, &candidate));
            if (!err &&
                candidate != owner_layer &&
                layerNameEquals(suites, plugin_id, candidate, expected_name)) {
                *helper_layer = candidate;
            }
        }
    }
    return err;
}

PF_Err findGlassEffectOnLayer(
    AEGP_SuiteHandler& suites,
    AEGP_PluginID plugin_id,
    AEGP_LayerH layer,
    AEGP_EffectRefH* glass_effect) {
    PF_Err err = PF_Err_NONE;
    A_long effect_count = 0;
    *glass_effect = nullptr;
    ERR(suites.EffectSuite5()->AEGP_GetLayerNumEffects(
        layer, &effect_count));
    for (A_long index = 0;
         index < effect_count && !err && !*glass_effect;
         ++index) {
        AEGP_EffectRefH effect = nullptr;
        AEGP_InstalledEffectKey key = AEGP_InstalledEffectKey_NONE;
        A_char match_name[AEGP_MAX_EFFECT_MATCH_NAME_SIZE]{};
        ERR(suites.EffectSuite5()->AEGP_GetLayerEffectByIndex(
            plugin_id, layer, index, &effect));
        if (!err) {
            ERR(suites.EffectSuite5()->AEGP_GetInstalledKeyFromLayerEffect(
                effect, &key));
        }
        if (!err) {
            ERR(suites.EffectSuite5()->AEGP_GetEffectMatchName(
                key, match_name));
        }
        if (!err && std::strcmp(match_name, GLASS_MATCH_NAME) == 0) {
            *glass_effect = effect;
            effect = nullptr;
        }
        if (effect && !*glass_effect) {
            const PF_Err dispose_err =
                suites.EffectSuite5()->AEGP_DisposeEffect(effect);
            if (!err) {
                err = dispose_err;
            }
        }
    }
    return err;
}

PF_Err ensureHelperLayer(
    AEGP_SuiteHandler& suites,
    AEGP_PluginID plugin_id,
    AEGP_LayerH owner_layer,
    AEGP_LayerH* helper_layer) {
    PF_Err err = findHelperLayer(
        suites, plugin_id, owner_layer, helper_layer);
    if (err || *helper_layer) {
        return err;
    }

    AEGP_LayerIDVal owner_id = 0;
    A_long owner_index = 0;
    ERR(suites.LayerSuite9()->AEGP_GetLayerID(owner_layer, &owner_id));
    ERR(suites.LayerSuite9()->AEGP_GetLayerIndex(owner_layer, &owner_index));
    ERR(suites.LayerSuite9()->AEGP_DuplicateLayer(
        owner_layer, helper_layer));
    if (!err && *helper_layer) {
        const auto name = helperLayerName(owner_id);
        ERR(suites.LayerSuite9()->AEGP_SetLayerName(
            *helper_layer, name.c_str()));
        ERR(suites.LayerSuite9()->AEGP_SetLayerFlag(
            *helper_layer, AEGP_LayerFlag_ADJUSTMENT_LAYER, FALSE));
        ERR(suites.LayerSuite9()->AEGP_SetLayerFlag(
            *helper_layer, AEGP_LayerFlag_VIDEO_ACTIVE, FALSE));
        ERR(suites.LayerSuite9()->AEGP_SetLayerFlag(
            *helper_layer, AEGP_LayerFlag_SHY, TRUE));
        ERR(suites.LayerSuite9()->AEGP_SetLayerFlag(
            *helper_layer, AEGP_LayerFlag_GUIDE_LAYER, TRUE));
        ERR(suites.LayerSuite9()->AEGP_ReorderLayer(
            *helper_layer, owner_index + 1));
    }
    return err;
}
#endif

PF_Err updateParamsUI(PF_InData* in_data, PF_OutData* out_data) {
    if (in_data->appl_id != kAppID_AfterEffects) {
        return PF_Err_NONE;
    }

    PF_Err err = PF_Err_NONE;
    AEGP_SuiteHandler suites(in_data->pica_basicP);
    AEGP_LayerH effect_layer = nullptr;
    ERR(suites.PFInterfaceSuite1()->AEGP_GetEffectLayer(
        in_data->effect_ref, &effect_layer));
    if (!err && effect_layer) {
        AEGP_LayerFlags flags = AEGP_LayerFlag_NONE;
        ERR(suites.LayerSuite9()->AEGP_GetLayerFlags(effect_layer, &flags));
        if (!err && !(flags & AEGP_LayerFlag_ADJUSTMENT_LAYER)) {
            ERR(suites.LayerSuite9()->AEGP_SetLayerFlag(
                effect_layer, AEGP_LayerFlag_ADJUSTMENT_LAYER, TRUE));
            out_data->out_flags |= PF_OutFlag_FORCE_RERENDER;
        }
    }
    return err;
}

PF_Err paramsSetup(PF_InData* in_data, PF_OutData* out_data) {
    PF_ParamDef def;
    AEFX_CLR_STRUCT(def);

    PF_ADD_POPUP(
        "Render Mode",
        3,
        GLASS_RENDER_MODE_AUTO,
        "Auto|GPU (Hardware)|CPU (Software)",
        DISK_RENDER_MODE);

    AEFX_CLR_STRUCT(def);
    PF_ADD_LAYER(
        "Glass Shape Layer",
        PF_LayerDefault_MYSELF,
        DISK_MATTE_SOURCE);
    AEFX_CLR_STRUCT(def);
    PF_ADD_CHECKBOX(
        "Enable Shape Layer",
        "On",
        TRUE,
        0,
        DISK_MATTE_ACTIVE);
    AEFX_CLR_STRUCT(def);
    PF_ADD_CHECKBOX(
        "Invert Shape",
        "On",
        FALSE,
        0,
        DISK_MATTE_INVERT);

    // Optical Controls Group
    AEFX_CLR_STRUCT(def);
    def.flags = PF_ParamFlag_START_COLLAPSED;
    PF_ADD_TOPIC("Optical Controls", DISK_OPTICAL_START);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Refraction", 0, 1000000, 0, 100, 70,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_REFRACTION);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Depth", 0, 1000000, 0, 100, 40,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_DEPTH);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Dispersion", 0, 1000000, 0, 100, 50,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_DISPERSION);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Frost", 0, 1000000, 0, 100, 0,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_FROST);
    AEFX_CLR_STRUCT(def);
    PF_END_TOPIC(DISK_OPTICAL_END);

    // Light & Glare Group
    AEFX_CLR_STRUCT(def);
    def.flags = PF_ParamFlag_START_COLLAPSED;
    PF_ADD_TOPIC("Light & Glare", DISK_LIGHT_START);
    AEFX_CLR_STRUCT(def);
    PF_ADD_ANGLE("Light Angle", -45.0f, DISK_LIGHT_ANGLE);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Light Intensity", 0, 1000000, 0, 200, 100,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_LIGHT_INTENSITY);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Fresnel Range", 0, 1000000, 0, 100, 30,
        PF_Precision_TENTHS, 0, 0, DISK_FRESNEL_RANGE);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Fresnel Hardness", 0, 1000000, 0, 100, 20,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_FRESNEL_HARDNESS);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Glare Range", 0, 1000000, 0, 100, 30,
        PF_Precision_TENTHS, 0, 0, DISK_GLARE_RANGE);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Glare Convergence", 0, 1000000, 0, 100, 50,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_GLARE_CONVERGENCE);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Backlight Glare", 0, 1000000, 0, 100, 80,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_BACKLIGHT_GLARE);
    AEFX_CLR_STRUCT(def);
    PF_END_TOPIC(DISK_LIGHT_END);

    // Color & Tinting Group
    AEFX_CLR_STRUCT(def);
    def.flags = PF_ParamFlag_START_COLLAPSED;
    PF_ADD_TOPIC("Color & Tinting", DISK_COLOR_START);
    AEFX_CLR_STRUCT(def);
    PF_ADD_COLOR(
        "Tint Color",
        255, 255, 255,
        DISK_TINT_COLOR);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Tint Intensity", 0, 1000000, 0, 100, 0,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_TINT_INTENSITY);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Refraction Saturation", 0, 1000000, 0, 200, 100,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_SATURATION);
    AEFX_CLR_STRUCT(def);
    PF_END_TOPIC(DISK_COLOR_END);

    // Adjustments Group
    AEFX_CLR_STRUCT(def);
    def.flags = PF_ParamFlag_START_COLLAPSED;
    PF_ADD_TOPIC("Adjustments", DISK_ADJUSTMENTS_START);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Magnify", 0, 1000000, 0, 100, 0,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_MAGNIFY);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Effect Scale", 0.05, 1000000, 0.1, 4, 1,
        PF_Precision_HUNDREDTHS, 0, 0, DISK_EFFECT_SCALE);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Rim Scale", 0.05, 1000000, 0.1, 4, 1,
        PF_Precision_HUNDREDTHS, 0, 0, DISK_RIM_SCALE);
    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX(
        "Edge Smoothing", 0, 1000000, 0, 200, 100,
        PF_Precision_TENTHS, PF_ValueDisplayFlag_PERCENT, 0, DISK_EDGE_SMOOTHING);
    AEFX_CLR_STRUCT(def);
    PF_END_TOPIC(DISK_ADJUSTMENTS_END);

    out_data->num_params = GLASS_NUM_PARAMS;
    return PF_Err_NONE;
}

#if 0
// Retired Build 16 path: DynamicStream/LayerSuite calls are not supported
// from Smart Pre-Render and their results are invisible to AE's render cache.
// The active path below uses the render-safe PF Path suites instead.
struct ShapeMatrix2D {
    double a{1.0};
    double b{0.0};
    double c{0.0};
    double d{1.0};
    double tx{0.0};
    double ty{0.0};
};

ShapeMatrix2D composeShapeMatrix(
    const ShapeMatrix2D& local,
    const ShapeMatrix2D& parent) {
    return {
        parent.a * local.a + parent.c * local.b,
        parent.b * local.a + parent.d * local.b,
        parent.a * local.c + parent.c * local.d,
        parent.b * local.c + parent.d * local.d,
        parent.a * local.tx + parent.c * local.ty + parent.tx,
        parent.b * local.tx + parent.d * local.ty + parent.ty
    };
}

A_FloatPoint transformShapePoint(
    const ShapeMatrix2D& matrix,
    double x,
    double y) {
    return {
        matrix.a * x + matrix.c * y + matrix.tx,
        matrix.b * x + matrix.d * y + matrix.ty
    };
}

bool readTwoDShapeValue(
    AEGP_SuiteHandler& suites,
    AEGP_StreamRefH parent,
    const char* match_name,
    const A_Time& time,
    AEGP_TwoDVal* result) {
    AEGP_StreamRefH stream = nullptr;
    AEGP_StreamValue2 value{};
    bool success = false;
    if (suites.DynamicStreamSuite4()->AEGP_GetNewStreamRefByMatchname(
            g_plugin_id, parent, match_name, &stream) == A_Err_NONE &&
        stream &&
        suites.StreamSuite6()->AEGP_GetNewStreamValue(
            g_plugin_id,
            stream,
            AEGP_LTimeMode_LayerTime,
            &time,
            FALSE,
            &value) == A_Err_NONE) {
        *result = value.val.two_d;
        success = true;
        suites.StreamSuite6()->AEGP_DisposeStreamValue(&value);
    }
    if (stream) {
        suites.StreamSuite6()->AEGP_DisposeStream(stream);
    }
    return success;
}

bool readOneDShapeValue(
    AEGP_SuiteHandler& suites,
    AEGP_StreamRefH parent,
    const char* match_name,
    const A_Time& time,
    double* result) {
    AEGP_StreamRefH stream = nullptr;
    AEGP_StreamValue2 value{};
    bool success = false;
    if (suites.DynamicStreamSuite4()->AEGP_GetNewStreamRefByMatchname(
            g_plugin_id, parent, match_name, &stream) == A_Err_NONE &&
        stream &&
        suites.StreamSuite6()->AEGP_GetNewStreamValue(
            g_plugin_id,
            stream,
            AEGP_LTimeMode_LayerTime,
            &time,
            FALSE,
            &value) == A_Err_NONE) {
        *result = value.val.one_d;
        success = true;
        suites.StreamSuite6()->AEGP_DisposeStreamValue(&value);
    }
    if (stream) {
        suites.StreamSuite6()->AEGP_DisposeStream(stream);
    }
    return success;
}

ShapeMatrix2D readVectorGroupTransform(
    AEGP_SuiteHandler& suites,
    AEGP_StreamRefH vector_group,
    const A_Time& time) {
    AEGP_StreamRefH transform_group = nullptr;
    ShapeMatrix2D matrix{};
    if (suites.DynamicStreamSuite4()->AEGP_GetNewStreamRefByMatchname(
            g_plugin_id,
            vector_group,
            "ADBE Vector Transform Group",
            &transform_group) != A_Err_NONE ||
        !transform_group) {
        return matrix;
    }

    AEGP_TwoDVal anchor{0.0, 0.0};
    AEGP_TwoDVal position{0.0, 0.0};
    AEGP_TwoDVal scale{100.0, 100.0};
    double rotation_degrees = 0.0;
    readTwoDShapeValue(
        suites, transform_group, "ADBE Vector Anchor", time, &anchor);
    readTwoDShapeValue(
        suites, transform_group, "ADBE Vector Position", time, &position);
    readTwoDShapeValue(
        suites, transform_group, "ADBE Vector Scale", time, &scale);
    readOneDShapeValue(
        suites, transform_group, "ADBE Vector Rotation", time,
        &rotation_degrees);
    suites.StreamSuite6()->AEGP_DisposeStream(transform_group);

    const double radians = rotation_degrees * kPi / 180.0;
    const double cosine = std::cos(radians);
    const double sine = std::sin(radians);
    const double scale_x = scale.x / 100.0;
    const double scale_y = scale.y / 100.0;
    matrix.a = cosine * scale_x;
    matrix.b = sine * scale_x;
    matrix.c = -sine * scale_y;
    matrix.d = cosine * scale_y;
    matrix.tx =
        position.x - matrix.a * anchor.x - matrix.c * anchor.y;
    matrix.ty =
        position.y - matrix.b * anchor.x - matrix.d * anchor.y;
    return matrix;
}

void collectVectorShapeDescriptors(
    PF_InData* in_data,
    AEGP_LayerH layer,
    const A_Time& time,
    const PF_LRect& final_bounds,
    GlassRenderParams* params) {
    if (!layer || !g_plugin_id || !params) {
        return;
    }

    AEGP_SuiteHandler suites(in_data->pica_basicP);
    AEGP_StreamRefH root = nullptr;
    if (suites.DynamicStreamSuite4()->AEGP_GetNewStreamRefForLayer(
            g_plugin_id, layer, &root) != A_Err_NONE ||
        !root) {
        return;
    }

    std::vector<GlassShapeDescriptor> raw_shapes;
    std::function<void(AEGP_StreamRefH, const ShapeMatrix2D&)> visit;
    visit = [&](AEGP_StreamRefH stream, const ShapeMatrix2D& parent_matrix) {
        if (raw_shapes.size() >= GLASS_MAX_SHAPES) {
            return;
        }
        A_char match_name[AEGP_MAX_STREAM_MATCH_NAME_SIZE]{};
        suites.DynamicStreamSuite4()->AEGP_GetMatchName(
            stream, match_name);

        if (std::strcmp(match_name, "ADBE Vector Group") == 0) {
            const ShapeMatrix2D group_matrix =
                composeShapeMatrix(
                    readVectorGroupTransform(suites, stream, time),
                    parent_matrix);
            AEGP_StreamRefH contents = nullptr;
            if (suites.DynamicStreamSuite4()->
                    AEGP_GetNewStreamRefByMatchname(
                        g_plugin_id,
                        stream,
                        "ADBE Vectors Group",
                        &contents) == A_Err_NONE &&
                contents) {
                visit(contents, group_matrix);
                suites.StreamSuite6()->AEGP_DisposeStream(contents);
            }
            return;
        }

        const bool is_rectangle =
            std::strcmp(match_name, "ADBE Vector Shape - Rect") == 0;
        const bool is_ellipse =
            std::strcmp(match_name, "ADBE Vector Shape - Ellipse") == 0;
        if (is_rectangle || is_ellipse) {
            AEGP_TwoDVal size{0.0, 0.0};
            AEGP_TwoDVal position{0.0, 0.0};
            double roundness = 0.0;
            const char* size_name =
                is_rectangle
                    ? "ADBE Vector Rect Size"
                    : "ADBE Vector Ellipse Size";
            const char* position_name =
                is_rectangle
                    ? "ADBE Vector Rect Position"
                    : "ADBE Vector Ellipse Position";
            if (!readTwoDShapeValue(
                    suites, stream, size_name, time, &size)) {
                return;
            }
            readTwoDShapeValue(
                suites, stream, position_name, time, &position);
            if (is_rectangle) {
                readOneDShapeValue(
                    suites,
                    stream,
                    "ADBE Vector Rect Roundness",
                    time,
                    &roundness);
            }
            const A_FloatPoint center =
                transformShapePoint(
                    parent_matrix, position.x, position.y);
            const double scale_x = std::sqrt(
                parent_matrix.a * parent_matrix.a +
                parent_matrix.b * parent_matrix.b);
            const double scale_y = std::sqrt(
                parent_matrix.c * parent_matrix.c +
                parent_matrix.d * parent_matrix.d);
            GlassShapeDescriptor descriptor{};
            descriptor.type =
                is_rectangle
                    ? GLASS_SHAPE_ROUNDED_RECT
                    : GLASS_SHAPE_ELLIPSE;
            descriptor.center_x = static_cast<float>(center.x);
            descriptor.center_y = static_cast<float>(center.y);
            descriptor.half_width = static_cast<float>(
                std::abs(size.x) * 0.5 * scale_x);
            descriptor.half_height = static_cast<float>(
                std::abs(size.y) * 0.5 * scale_y);
            descriptor.corner_radius = static_cast<float>(
                is_rectangle
                    ? std::max(0.0, roundness) *
                          std::min(scale_x, scale_y)
                    : std::min(
                          descriptor.half_width,
                          descriptor.half_height));
            descriptor.rotation_radians = static_cast<float>(
                std::atan2(parent_matrix.b, parent_matrix.a));
            raw_shapes.push_back(descriptor);
            return;
        }

        AEGP_StreamGroupingType grouping =
            AEGP_StreamGroupingType_NONE;
        if (suites.DynamicStreamSuite4()->AEGP_GetStreamGroupingType(
                stream, &grouping) != A_Err_NONE ||
            (grouping != AEGP_StreamGroupingType_NAMED_GROUP &&
             grouping != AEGP_StreamGroupingType_INDEXED_GROUP)) {
            return;
        }
        A_long child_count = 0;
        if (suites.DynamicStreamSuite4()->AEGP_GetNumStreamsInGroup(
                stream, &child_count) != A_Err_NONE) {
            return;
        }
        for (A_long index = 0;
             index < child_count &&
             raw_shapes.size() < GLASS_MAX_SHAPES;
             ++index) {
            AEGP_StreamRefH child = nullptr;
            if (suites.DynamicStreamSuite4()->
                    AEGP_GetNewStreamRefByIndex(
                        g_plugin_id, stream, index, &child) ==
                    A_Err_NONE &&
                child) {
                visit(child, parent_matrix);
                suites.StreamSuite6()->AEGP_DisposeStream(child);
            }
        }
    };

    visit(root, ShapeMatrix2D{});
    suites.StreamSuite6()->AEGP_DisposeStream(root);
    if (raw_shapes.empty()) {
        return;
    }

    double raw_left = raw_shapes[0].center_x;
    double raw_top = raw_shapes[0].center_y;
    double raw_right = raw_left;
    double raw_bottom = raw_top;
    for (const auto& shape : raw_shapes) {
        const double cosine = std::cos(shape.rotation_radians);
        const double sine = std::sin(shape.rotation_radians);
        const double extent_x =
            std::abs(cosine) * shape.half_width +
            std::abs(sine) * shape.half_height;
        const double extent_y =
            std::abs(sine) * shape.half_width +
            std::abs(cosine) * shape.half_height;
        raw_left = std::min(
            raw_left,
            static_cast<double>(shape.center_x) - extent_x);
        raw_top = std::min(
            raw_top,
            static_cast<double>(shape.center_y) - extent_y);
        raw_right = std::max(
            raw_right,
            static_cast<double>(shape.center_x) + extent_x);
        raw_bottom = std::max(
            raw_bottom,
            static_cast<double>(shape.center_y) + extent_y);
    }
    const double raw_width = std::max(0.0001, raw_right - raw_left);
    const double raw_height = std::max(0.0001, raw_bottom - raw_top);
    const double final_width =
        std::max<A_long>(1, final_bounds.right - final_bounds.left);
    const double final_height =
        std::max<A_long>(1, final_bounds.bottom - final_bounds.top);
    const double map_x = final_width / raw_width;
    const double map_y = final_height / raw_height;
    const double radius_scale = std::min(map_x, map_y);

    params->shape_count = static_cast<A_long>(raw_shapes.size());
    for (A_long index = 0; index < params->shape_count; ++index) {
        GlassShapeDescriptor mapped = raw_shapes[
            static_cast<std::size_t>(index)];
        mapped.center_x = static_cast<float>(
            final_bounds.left +
            (mapped.center_x - raw_left) * map_x);
        mapped.center_y = static_cast<float>(
            final_bounds.top +
            (mapped.center_y - raw_top) * map_y);
        mapped.half_width *= static_cast<float>(map_x);
        mapped.half_height *= static_cast<float>(map_y);
        mapped.corner_radius *= static_cast<float>(radius_scale);
        params->shapes[index] = mapped;
    }
}

PF_LRect getMaskedLayerBounds(
    PF_InData* in_data,
    const PF_LRect& fallback) {
    if (in_data->appl_id != kAppID_AfterEffects) {
        return fallback;
    }

    AEGP_SuiteHandler suites(in_data->pica_basicP);
    AEGP_LayerH layer = nullptr;
    A_FloatRect bounds{};
    const A_Time time{in_data->current_time, in_data->time_scale};
    if (suites.PFInterfaceSuite1()->AEGP_GetEffectLayer(
            in_data->effect_ref, &layer) != A_Err_NONE ||
        !layer ||
        suites.LayerSuite9()->AEGP_GetLayerMaskedBounds(
            layer, AEGP_LTimeMode_LayerTime, &time, &bounds) != A_Err_NONE) {
        return fallback;
    }

    PF_LRect result{
        static_cast<A_long>(std::floor(bounds.left)),
        static_cast<A_long>(std::floor(bounds.top)),
        static_cast<A_long>(std::ceil(bounds.right)),
        static_cast<A_long>(std::ceil(bounds.bottom))
    };
    if (result.right <= result.left || result.bottom <= result.top) {
        return fallback;
    }

    // Shape and text layers are continuously rasterized. Their masked bounds
    // are reported in layer space, while their adjustment-effect input is
    // rendered in composition space. Transform the four bounds corners and
    // choose the coordinate interpretation with the best overlap against the
    // active render extent. This avoids the large center offset that occurs
    // when local shape coordinates are treated as backdrop coordinates.
    AEGP_LayerFlags flags = AEGP_LayerFlag_NONE;
    AEGP_ObjectType object_type = AEGP_ObjectType_NONE;
    if (suites.LayerSuite9()->AEGP_GetLayerFlags(layer, &flags) != A_Err_NONE ||
        suites.LayerSuite9()->AEGP_GetLayerObjectType(
            layer, &object_type) != A_Err_NONE ||
        (!(flags & AEGP_LayerFlag_COLLAPSE) &&
         object_type != AEGP_ObjectType_VECTOR &&
         object_type != AEGP_ObjectType_TEXT)) {
        return result;
    }

    A_Time comp_time{};
    A_Matrix4 layer_to_world{};
    if (suites.LayerSuite9()->AEGP_ConvertLayerToCompTime(
            layer, &time, &comp_time) != A_Err_NONE ||
        suites.LayerSuite9()->AEGP_GetLayerToWorldXform(
            layer, &comp_time, &layer_to_world) != A_Err_NONE) {
        return result;
    }

    auto transform_point = [&layer_to_world](double x, double y) {
        const double transformed_x =
            x * layer_to_world.mat[0][0] +
            y * layer_to_world.mat[1][0] +
            layer_to_world.mat[3][0];
        const double transformed_y =
            x * layer_to_world.mat[0][1] +
            y * layer_to_world.mat[1][1] +
            layer_to_world.mat[3][1];
        const double transformed_w =
            x * layer_to_world.mat[0][3] +
            y * layer_to_world.mat[1][3] +
            layer_to_world.mat[3][3];
        const double inverse_w =
            std::abs(transformed_w) > 0.000001
                ? 1.0 / transformed_w
                : 1.0;
        return A_FloatPoint{
            transformed_x * inverse_w,
            transformed_y * inverse_w
        };
    };

    const A_FloatPoint corners[4]{
        transform_point(bounds.left, bounds.top),
        transform_point(bounds.right, bounds.top),
        transform_point(bounds.left, bounds.bottom),
        transform_point(bounds.right, bounds.bottom)
    };
    double transformed_left = corners[0].x;
    double transformed_top = corners[0].y;
    double transformed_right = corners[0].x;
    double transformed_bottom = corners[0].y;
    for (const auto& corner : corners) {
        transformed_left = std::min(transformed_left, corner.x);
        transformed_top = std::min(transformed_top, corner.y);
        transformed_right = std::max(transformed_right, corner.x);
        transformed_bottom = std::max(transformed_bottom, corner.y);
    }
    const PF_LRect transformed{
        static_cast<A_long>(std::floor(transformed_left)),
        static_cast<A_long>(std::floor(transformed_top)),
        static_cast<A_long>(std::ceil(transformed_right)),
        static_cast<A_long>(std::ceil(transformed_bottom))
    };

    auto overlap_score = [&fallback](const PF_LRect& candidate) {
        const double width =
            std::max<A_long>(0, candidate.right - candidate.left);
        const double height =
            std::max<A_long>(0, candidate.bottom - candidate.top);
        const double area = width * height;
        if (area <= 0.0) {
            return 0.0;
        }
        const double overlap_width = std::max<A_long>(
            0,
            std::min(candidate.right, fallback.right) -
                std::max(candidate.left, fallback.left));
        const double overlap_height = std::max<A_long>(
            0,
            std::min(candidate.bottom, fallback.bottom) -
                std::max(candidate.top, fallback.top));
        return overlap_width * overlap_height / area;
    };

    return overlap_score(transformed) > overlap_score(result) + 0.001
               ? transformed
               : result;
}
#endif

void collectMaskShapeDescriptors(
    PF_InData* in_data,
    GlassRenderParams* params) {
    if (!in_data || !params || !in_data->pica_basicP) {
        return;
    }

    const PF_PathQuerySuite1* path_query = nullptr;
    const PF_PathDataSuite1* path_data = nullptr;
    const SPBasicSuite* basic = in_data->pica_basicP;
    if (basic->AcquireSuite(
            kPFPathQuerySuite,
            kPFPathQuerySuiteVersion1,
            reinterpret_cast<const void**>(&path_query)) != kSPNoError ||
        !path_query) {
        return;
    }
    if (basic->AcquireSuite(
            kPFPathDataSuite,
            kPFPathDataSuiteVersion1,
            reinterpret_cast<const void**>(&path_data)) != kSPNoError ||
        !path_data) {
        basic->ReleaseSuite(
            kPFPathQuerySuite,
            kPFPathQuerySuiteVersion1);
        return;
    }

    A_long path_count = 0;
    if (path_query->PF_NumPaths(
            in_data->effect_ref,
            &path_count) == PF_Err_NONE) {
        for (A_long path_index = 0;
             path_index < path_count &&
             params->shape_count < GLASS_MAX_SHAPES;
             ++path_index) {
            PF_PathID path_id = PF_PathID_NONE;
            PF_PathOutlinePtr path = nullptr;
            if (path_query->PF_PathInfo(
                    in_data->effect_ref,
                    path_index,
                    &path_id) != PF_Err_NONE ||
                path_id == PF_PathID_NONE) {
                continue;
            }
            const PF_Err checkout_err =
                path_query->PF_CheckoutPath(
                    in_data->effect_ref,
                    path_id,
                    in_data->current_time,
                    in_data->time_step,
                    in_data->time_scale,
                    &path);
            if (checkout_err != PF_Err_NONE) {
                continue;
            }
            if (!path) {
                path_query->PF_CheckinPath(
                    in_data->effect_ref,
                    path_id,
                    FALSE,
                    path);
                continue;
            }

            PF_Boolean open = TRUE;
            PF_Boolean inverted = FALSE;
            PF_MaskMode mode = PF_MaskMode_NONE;
            A_long segment_count = 0;
            const bool usable =
                path_data->PF_PathIsOpen(
                    in_data->effect_ref,
                    path,
                    &open) == PF_Err_NONE &&
                !open &&
                path_data->PF_PathNumSegments(
                    in_data->effect_ref,
                    path,
                    &segment_count) == PF_Err_NONE &&
                segment_count >= 3 &&
                path_data->PF_PathIsInverted(
                    in_data->effect_ref,
                    path_id,
                    &inverted) == PF_Err_NONE &&
                path_data->PF_PathGetMaskMode(
                    in_data->effect_ref,
                    path_id,
                    &mode) == PF_Err_NONE &&
                !inverted &&
                (mode == PF_MaskMode_NONE ||
                 mode == PF_MaskMode_ADD ||
                 mode == PF_MaskMode_LIGHTEN ||
                 mode == PF_MaskMode_ACCUM);

            if (usable) {
                const double downsample_x =
                    (in_data->downsample_x.den != 0)
                        ? (static_cast<double>(in_data->downsample_x.num) /
                           static_cast<double>(in_data->downsample_x.den))
                        : 1.0;
                const double downsample_y =
                    (in_data->downsample_y.den != 0)
                        ? (static_cast<double>(in_data->downsample_y.num) /
                           static_cast<double>(in_data->downsample_y.den))
                        : 1.0;
                bool have_bounds = false;
                double left = 0.0;
                double top = 0.0;
                double right = 0.0;
                double bottom = 0.0;
                double tangent_energy = 0.0;
                const auto include_point =
                    [&](double x, double y,
                        double* io_left, double* io_top,
                        double* io_right, double* io_bottom,
                        bool* io_have_bounds) {
                        if (!*io_have_bounds) {
                            *io_left = *io_right = x;
                            *io_top = *io_bottom = y;
                            *io_have_bounds = true;
                        } else {
                            *io_left = std::min(*io_left, x);
                            *io_top = std::min(*io_top, y);
                            *io_right = std::max(*io_right, x);
                            *io_bottom = std::max(*io_bottom, y);
                        }
                    };

                for (A_long vertex_index = 0;
                     vertex_index < segment_count;
                     ++vertex_index) {
                    PF_PathVertex vertex{};
                    if (path_data->PF_PathVertexInfo(
                            in_data->effect_ref,
                            path,
                            vertex_index,
                            &vertex) != PF_Err_NONE) {
                        have_bounds = false;
                        break;
                    }
                    include_point(
                        vertex.x * downsample_x,
                        vertex.y * downsample_y,
                        &left, &top, &right, &bottom,
                        &have_bounds);
                    include_point(
                        (vertex.x + vertex.tan_in_x) * downsample_x,
                        (vertex.y + vertex.tan_in_y) * downsample_y,
                        &left, &top, &right, &bottom,
                        &have_bounds);
                    include_point(
                        (vertex.x + vertex.tan_out_x) * downsample_x,
                        (vertex.y + vertex.tan_out_y) * downsample_y,
                        &left, &top, &right, &bottom,
                        &have_bounds);
                    tangent_energy +=
                        std::abs(vertex.tan_in_x * downsample_x) +
                        std::abs(vertex.tan_in_y * downsample_y) +
                        std::abs(vertex.tan_out_x * downsample_x) +
                        std::abs(vertex.tan_out_y * downsample_y);
                }

                if (have_bounds && right > left && bottom > top) {
                    GlassShapeDescriptor descriptor{};
                    const bool ellipse =
                        segment_count == 4 && tangent_energy > 0.001;
                    descriptor.type =
                        ellipse
                            ? GLASS_SHAPE_ELLIPSE
                            : GLASS_SHAPE_ROUNDED_RECT;
                    descriptor.center_x =
                        static_cast<float>(0.5 * (left + right));
                    descriptor.center_y =
                        static_cast<float>(0.5 * (top + bottom));
                    descriptor.half_width =
                        static_cast<float>(0.5 * (right - left));
                    descriptor.half_height =
                        static_cast<float>(0.5 * (bottom - top));
                    descriptor.corner_radius =
                        tangent_energy > 0.001
                            ? std::min(
                                  descriptor.half_width,
                                  descriptor.half_height)
                            : 0.0f;
                    descriptor.rotation_radians = 0.0f;
                    params->shapes[params->shape_count++] = descriptor;
                }
            }

            path_query->PF_CheckinPath(
                in_data->effect_ref,
                path_id,
                FALSE,
                path);
        }
    }

    basic->ReleaseSuite(
        kPFPathDataSuite,
        kPFPathDataSuiteVersion1);
    basic->ReleaseSuite(
        kPFPathQuerySuite,
        kPFPathQuerySuiteVersion1);

    if (params->shape_count <= 0) {
        return;
    }
    float left =
        params->shapes[0].center_x -
        params->shapes[0].half_width;
    float top =
        params->shapes[0].center_y -
        params->shapes[0].half_height;
    float right =
        params->shapes[0].center_x +
        params->shapes[0].half_width;
    float bottom =
        params->shapes[0].center_y +
        params->shapes[0].half_height;
    for (A_long index = 1; index < params->shape_count; ++index) {
        const auto& shape = params->shapes[index];
        left = std::min(left, shape.center_x - shape.half_width);
        top = std::min(top, shape.center_y - shape.half_height);
        right = std::max(right, shape.center_x + shape.half_width);
        bottom = std::max(bottom, shape.center_y + shape.half_height);
    }
    params->shape_rect = {
        static_cast<A_long>(std::floor(left)),
        static_cast<A_long>(std::floor(top)),
        static_cast<A_long>(std::ceil(right)),
        static_cast<A_long>(std::ceil(bottom))
    };
}

PF_Err preRender(
    PF_InData* in_data,
    PF_PreRenderExtra* extra) {
    PF_Err err = PF_Err_NONE;
    auto* render_params = static_cast<GlassRenderParams*>(
        std::calloc(1, sizeof(GlassRenderParams)));
    if (!render_params) {
        return PF_Err_OUT_OF_MEMORY;
    }

    render_params->output_rect = extra->input->output_request.rect;
    ERR(checkoutPopup(in_data, GLASS_RENDER_MODE, &render_params->render_mode));
    ERR(checkoutFloat(in_data, GLASS_REFRACTION, &render_params->refraction));
    ERR(checkoutFloat(in_data, GLASS_DEPTH, &render_params->depth));
    ERR(checkoutFloat(in_data, GLASS_DISPERSION, &render_params->dispersion));
    ERR(checkoutFloat(in_data, GLASS_FROST, &render_params->frost));
    ERR(checkoutAngle(in_data, GLASS_LIGHT_ANGLE, &render_params->light_angle_radians));
    ERR(checkoutFloat(in_data, GLASS_LIGHT_INTENSITY, &render_params->light_intensity));
    ERR(checkoutFloat(in_data, GLASS_FRESNEL_RANGE, &render_params->fresnel_range));
    ERR(checkoutFloat(in_data, GLASS_FRESNEL_HARDNESS, &render_params->fresnel_hardness));
    ERR(checkoutFloat(in_data, GLASS_GLARE_RANGE, &render_params->glare_range));
    ERR(checkoutFloat(in_data, GLASS_GLARE_CONVERGENCE, &render_params->glare_convergence));
    ERR(checkoutFloat(in_data, GLASS_BACKLIGHT_GLARE, &render_params->backlight_glare));
    ERR(checkoutColor(in_data, GLASS_TINT_COLOR, &render_params->tint_r, &render_params->tint_g, &render_params->tint_b));
    ERR(checkoutFloat(in_data, GLASS_TINT_INTENSITY, &render_params->tint_intensity));
    ERR(checkoutFloat(in_data, GLASS_SATURATION, &render_params->saturation));
    ERR(checkoutFloat(in_data, GLASS_MAGNIFY, &render_params->magnify));
    ERR(checkoutFloat(in_data, GLASS_EFFECT_SCALE, &render_params->effect_scale));
    ERR(checkoutFloat(in_data, GLASS_RIM_SCALE, &render_params->rim_scale));
    ERR(checkoutFloat(in_data, GLASS_EDGE_SMOOTHING, &render_params->edge_smoothing));
    ERR(checkoutBoolean(
        in_data,
        GLASS_MATTE_ACTIVE,
        &render_params->use_alpha_matte));
    ERR(checkoutBoolean(
        in_data,
        GLASS_MATTE_INVERT,
        &render_params->invert_matte));

    render_params->refraction /= 100.0f;
    render_params->depth /= 100.0f;
    render_params->dispersion /= 100.0f;
    render_params->frost =
        std::max(0.0f, render_params->frost / 100.0f);
    render_params->edge_smoothing =
        std::max(0.0f, render_params->edge_smoothing / 100.0f);
    render_params->magnify =
        std::max(0.0f, render_params->magnify / 100.0f);
    render_params->light_intensity /= 100.0f;
    if (render_params->fresnel_range <= 0.001f) render_params->fresnel_range = 30.0f;
    render_params->fresnel_hardness /= 100.0f;
    if (render_params->glare_range <= 0.001f) render_params->glare_range = 30.0f;
    render_params->glare_convergence /= 100.0f;
    render_params->backlight_glare /= 100.0f;
    render_params->tint_intensity /= 100.0f;
    render_params->saturation /= 100.0f;
    render_params->canvas_width =
        better_glass::scaledCanvasDimension(
            in_data->width,
            in_data->downsample_x.num,
            in_data->downsample_x.den);
    render_params->canvas_height =
        better_glass::scaledCanvasDimension(
            in_data->height,
            in_data->downsample_y.num,
            in_data->downsample_y.den);
    render_params->shape_rect = {
        in_data->extent_hint.left,
        in_data->extent_hint.top,
        in_data->extent_hint.right,
        in_data->extent_hint.bottom
    };
    if (render_params->shape_rect.right <=
            render_params->shape_rect.left ||
        render_params->shape_rect.bottom <=
            render_params->shape_rect.top) {
        render_params->shape_rect =
            extra->input->output_request.rect;
    }
    collectMaskShapeDescriptors(in_data, render_params);

    const float res_scale = better_glass::renderResolutionScale(
        static_cast<float>(render_params->canvas_height));
    const float effect_scale = std::max(0.05f, render_params->effect_scale);
    const float ior =
        better_glass::liquidGlassIor(render_params->refraction);
    const float max_edge_factor =
        render_params->depth > 0.0001f
            ? better_glass::liquidGlassMaxEdgeFactor(ior)
            : 0.0f;
    const float max_ray_scale =
        std::max(
            1.0f,
            better_glass::liquidGlassRayScale(
                render_params->dispersion, -0.02f));
    // A unit-distance SDF has two-sided component differences in [-2, 2].
    // sqrt(8) is therefore a conservative bound for the vector length, and
    // must be included because the reference deliberately preserves normal
    // magnitude in its refracted sampling ray.
    const float max_normal_response =
        better_glass::liquidGlassNormalResponse(
            std::sqrt(8.0f),
            1080.0f);
    const float max_refraction =
        max_edge_factor *
        0.05f * static_cast<float>(render_params->canvas_height) *
        effect_scale *
        max_ray_scale *
        max_normal_response;
    const A_long maximum_useful_blur_radius =
        std::max(
            render_params->canvas_width,
            render_params->canvas_height);
    const A_long blur_target_radius =
        render_params->frost > 0.0f
            ? std::max<A_long>(
                  1,
                  std::min<A_long>(
                      maximum_useful_blur_radius,
                      static_cast<A_long>(std::ceil(
                          render_params->frost * 200.0f * res_scale))))
            : 0;
    const float thickness_radius =
        std::max(
            0.0f,
            render_params->depth * 50.0f * effect_scale * res_scale);
    const float default_rim_radius =
        30.0f * render_params->rim_scale * effect_scale * res_scale;
    const float rim_radius = std::max(
        default_rim_radius,
        std::max(
            render_params->fresnel_range * res_scale,
            render_params->glare_range * res_scale));
    const float normal_radius =
        1.5f * res_scale *
        std::max(
            0.2f,
            render_params->edge_smoothing > 0.001f
                ? render_params->edge_smoothing
                : 1.0f);
    const float sampling_radius =
        3.0f + max_refraction +
        static_cast<float>(blur_target_radius);
    // The matte SDF needs its own geometry halo even when refraction is zero.
    // Otherwise a tile wholly inside a large pane is misclassified as a
    // uniform rectangle and its checkout edge becomes a visible false rim.
    const float required_radius = std::max(
        sampling_radius,
        normal_radius + std::max(thickness_radius, rim_radius));
    const float maximum_useful_expansion =
        static_cast<float>(
            std::max(
                render_params->canvas_width,
                render_params->canvas_height));
    const A_long expansion = static_cast<A_long>(
        std::ceil(std::min(required_radius, maximum_useful_expansion)));
    PF_RenderRequest request = extra->input->output_request;

    // Magnification samples toward the pane center. Include both the original
    // request and that centered sample rectangle before adding the optical
    // halo, so SmartFX tiles never clamp against a too-small checkout.
    const float shape_center_x =
        0.5f * static_cast<float>(
            render_params->shape_rect.left +
            render_params->shape_rect.right);
    const float shape_center_y =
        0.5f * static_cast<float>(
            render_params->shape_rect.top +
            render_params->shape_rect.bottom);
    const float magnification =
        1.0f + render_params->magnify * 1.5f;
    const PF_LRect& output_request = extra->input->output_request.rect;
    const PF_LRect magnified_rect{
        static_cast<A_long>(std::floor(
            shape_center_x +
            (static_cast<float>(output_request.left) - shape_center_x) /
                magnification)),
        static_cast<A_long>(std::floor(
            shape_center_y +
            (static_cast<float>(output_request.top) - shape_center_y) /
                magnification)),
        static_cast<A_long>(std::ceil(
            shape_center_x +
            (static_cast<float>(output_request.right) - shape_center_x) /
                magnification)),
        static_cast<A_long>(std::ceil(
            shape_center_y +
            (static_cast<float>(output_request.bottom) - shape_center_y) /
                magnification))
    };
    request.rect = {
        std::min(output_request.left, magnified_rect.left),
        std::min(output_request.top, magnified_rect.top),
        std::max(output_request.right, magnified_rect.right),
        std::max(output_request.bottom, magnified_rect.bottom)
    };
    request.rect = expandRect(request.rect, expansion);
    request.rect = intersectRect(
        request.rect,
        PF_LRect{0, 0, render_params->canvas_width, render_params->canvas_height});
    request.preserve_rgb_of_zero_alpha = TRUE;

    PF_CheckoutResult backdrop_result;
    AEFX_CLR_STRUCT(backdrop_result);
    ERR(extra->cb->checkout_layer(
        in_data->effect_ref,
        GLASS_INPUT,
        kBackdropCheckoutId,
        &request,
        in_data->current_time,
        in_data->time_step,
        in_data->time_scale,
        &backdrop_result));

    // Request the tile-local expanded rectangle for the matte source to keep AE's
    // SmartFX disk cache minimal across preview tiles and MFR render workers.
    PF_RenderRequest matte_request = extra->input->output_request;
    matte_request.rect = expandRect(matte_request.rect, expansion);
    matte_request.rect = intersectRect(
        matte_request.rect,
        PF_LRect{0, 0, render_params->canvas_width, render_params->canvas_height});
    matte_request.preserve_rgb_of_zero_alpha = FALSE;
    PF_CheckoutResult matte_result;
    AEFX_CLR_STRUCT(matte_result);
    if (!err && render_params->use_alpha_matte) {
        const PF_Err matte_err = extra->cb->checkout_layer(
            in_data->effect_ref,
            GLASS_MATTE_SOURCE,
            kMatteCheckoutId,
            &matte_request,
            in_data->current_time,
            in_data->time_step,
            in_data->time_scale,
            &matte_result);
        if (matte_err != PF_Err_NONE) {
            render_params->use_alpha_matte = false;
        }
    }

    render_params->backdrop_rect = backdrop_result.max_result_rect;
    render_params->matte_rect =
        render_params->use_alpha_matte
            ? matte_result.max_result_rect
            : PF_LRect{0, 0, 0, 0};
    if (render_params->use_alpha_matte &&
        matte_result.max_result_rect.right >
            matte_result.max_result_rect.left &&
        matte_result.max_result_rect.bottom >
            matte_result.max_result_rect.top) {
        // Mixed mattes replace this with their measured alpha bounds during
        // rendering. Uniform exact mattes need the complete dependency extent
        // rather than a tile-local adjustment extent.
        render_params->shape_rect = matte_result.max_result_rect;
    }
    // Inputs are checked out with a sampling halo for refraction and frost,
    // but AE requires reported output extents to remain within its request.
    PF_LRect clipped_result =
        intersectRect(backdrop_result.result_rect, extra->input->output_request.rect);
    extra->output->result_rect = clipped_result;
    extra->output->max_result_rect = clipped_result;

    extra->output->pre_render_data = render_params;
    extra->output->delete_pre_render_data_func = disposePreRenderData;

#if defined(BETTER_GLASS_ENABLE_CUDA)
    const A_long requested_gpu_blur_radius =
        render_params->frost > 0.0f
            ? std::max<A_long>(
                  1,
                  static_cast<A_long>(std::ceil(
                      render_params->frost * 200.0f * res_scale)))
            : 0;
    if (render_params->render_mode != GLASS_RENDER_MODE_CPU &&
        requested_gpu_blur_radius <= kGlassGpuMaxBlurRadius) {
        extra->output->flags |= PF_RenderOutputFlag_GPU_RENDER_POSSIBLE;
    }
#endif

    if (err) {
        std::free(render_params);
        extra->output->pre_render_data = nullptr;
        extra->output->delete_pre_render_data_func = nullptr;
    }
    return err;
}

template <typename PixelT>
PF_Err renderTyped(
    PF_EffectWorld* backdrop_world,
    PF_EffectWorld* matte_world,
    PF_EffectWorld* output_world,
    const GlassRenderParams& params) {
    if (!backdrop_world || !backdrop_world->data || !output_world ||
        !output_world->data) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    if (output_world->width <= 0 || output_world->height <= 0) {
        return PF_Err_NONE;
    }
    try {
        const WorldView<PixelT> backdrop(
            backdrop_world,
            params.backdrop_rect);
        const WorldView<PixelT> matte(
            matte_world,
            params.matte_rect);
        const WorldView<PixelT> output(
            output_world,
            params.output_rect);
        GlassRenderParams effective_params = params;
        SignedDistanceFieldView alpha_field;
        AlphaGeometryKind alpha_geometry = AlphaGeometryKind::Empty;
        const bool has_matte_pixels =
            (matte_world != nullptr && matte_world->data != nullptr &&
             matte_world->width > 0 && matte_world->height > 0);
        if (params.use_alpha_matte && has_matte_pixels) {
            alpha_geometry =
                buildAlphaDistanceField(
                    matte,
                    matte_world,
                    params.invert_matte != 0,
                    &alpha_field);
        }
        if (params.use_alpha_matte &&
            alpha_geometry == AlphaGeometryKind::Empty &&
            effective_params.shape_count == 0) {
            for (A_long local_y = 0;
                 local_y < output_world->height;
                 ++local_y) {
                const A_long y = output.globalY(local_y);
                for (A_long local_x = 0;
                     local_x < output_world->width;
                     ++local_x) {
                    output.writeLocal(
                        local_x,
                        local_y,
                        backdrop.read(output.globalX(local_x), y));
                }
            }
            return PF_Err_NONE;
        }
        const bool has_alpha_geometry =
            alpha_geometry == AlphaGeometryKind::DistanceField;
        if (has_alpha_geometry) {
            effective_params.shape_count = 0;
        }
        const float res_scale = better_glass::renderResolutionScale(
            static_cast<float>(params.canvas_height));
        const A_long maximum_useful_blur_radius =
            std::max(params.canvas_width, params.canvas_height);
        const A_long blur_radius =
            params.frost > 0.0f
                ? std::max<A_long>(
                      1,
                      std::min<A_long>(
                          maximum_useful_blur_radius,
                          static_cast<A_long>(std::ceil(
                              params.frost * 200.0f * res_scale))))
                : 0;
        if (blur_radius > 0) {
            std::vector<Color> blurred_pixels;
            buildCleanGaussianBlur(
                backdrop,
                backdrop_world,
                blur_radius,
                &blurred_pixels);
            const ColorBufferView blurred(
                &blurred_pixels,
                backdrop_world->width,
                backdrop_world->height,
                backdrop.globalX(0),
                backdrop.globalY(0));
            renderGlass(
                backdrop,
                blurred,
                output,
                output_world,
                effective_params,
                has_alpha_geometry ? &alpha_field : nullptr);
        } else {
            renderGlass(
                backdrop,
                backdrop,
                output,
                output_world,
                effective_params,
                has_alpha_geometry ? &alpha_field : nullptr);
        }
    } catch (const std::bad_alloc&) {
        return PF_Err_OUT_OF_MEMORY;
    }
    return PF_Err_NONE;
}

#if 0
// Retired managed-matte render path; see the project-mutation note above.
struct PlainLayerFrame {
    AEGP_FrameReceiptH receipt{};
    PF_EffectWorld world{};
    PF_LRect rendered_rect{};
};

AEGP_WorldType worldTypeForPixelFormat(PF_PixelFormat pixel_format) {
    switch (pixel_format) {
        case PF_PixelFormat_ARGB32:
            return AEGP_WorldType_8;
        case PF_PixelFormat_ARGB64:
            return AEGP_WorldType_16;
        case PF_PixelFormat_ARGB128:
            return AEGP_WorldType_32;
        default:
            return AEGP_WorldType_NONE;
    }
}

PF_Err checkoutPlainLayerFrame(
    PF_InData* in_data,
    PF_PixelFormat pixel_format,
    PlainLayerFrame* frame) {
    PF_Err err = PF_Err_NONE;
    AEGP_SuiteHandler suites(in_data->pica_basicP);
    AEGP_LayerRenderOptionsH options = nullptr;
    AEGP_LayerH effect_layer = nullptr;
    AEGP_LayerH helper_layer = nullptr;
    AEGP_EffectRefH helper_effect = nullptr;
    AEGP_WorldH world_handle = nullptr;
    A_LRect rendered_region{};
    AEGP_PluginID plugin_id = 0;

    if (!in_data->global_data || !frame) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    auto* global_data = static_cast<GlassGlobalData*>(
        suites.HandleSuite1()->host_lock_handle(in_data->global_data));
    if (!global_data) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }
    plugin_id = global_data->plugin_id;
    suites.HandleSuite1()->host_unlock_handle(in_data->global_data);

    const AEGP_WorldType world_type = worldTypeForPixelFormat(pixel_format);
    if (world_type == AEGP_WorldType_NONE) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }

    ERR(suites.PFInterfaceSuite1()->AEGP_GetEffectLayer(
        in_data->effect_ref, &effect_layer));
    if (!err) {
        ERR(findHelperLayer(
            suites, plugin_id, effect_layer, &helper_layer));
    }
    if (!err && !helper_layer) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    if (!err) {
        ERR(findGlassEffectOnLayer(
            suites, plugin_id, helper_layer, &helper_effect));
    }
    if (!err && !helper_effect) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    if (!err) {
        // The helper contains a copied Better AE Glass effect, but rendering
        // immediately upstream of it returns only the preserved source alpha
        // and cannot recurse back into this renderer.
        ERR(suites.LayerRenderOptionsSuite2()->AEGP_NewFromUpstreamOfEffect(
            plugin_id, helper_effect, &options));
    }
    if (helper_effect) {
        const PF_Err dispose_err =
            suites.EffectSuite5()->AEGP_DisposeEffect(helper_effect);
        helper_effect = nullptr;
        if (!err) {
            err = dispose_err;
        }
    }
    if (!err) {
        const A_Time time{in_data->current_time, in_data->time_scale};
        const A_Time time_step{in_data->time_step, in_data->time_scale};
        ERR(suites.LayerRenderOptionsSuite2()->AEGP_SetTime(options, time));
        ERR(suites.LayerRenderOptionsSuite2()->AEGP_SetTimeStep(options, time_step));
        ERR(suites.LayerRenderOptionsSuite2()->AEGP_SetWorldType(options, world_type));
    }
    if (!err) {
        ERR(suites.RenderSuite5()->AEGP_RenderAndCheckoutLayerFrame(
            options, nullptr, nullptr, &frame->receipt));
    }
    if (!err && frame->receipt) {
        ERR(suites.RenderSuite5()->AEGP_GetReceiptWorld(
            frame->receipt, &world_handle));
    }
    if (!err && world_handle) {
        ERR(suites.WorldSuite3()->AEGP_FillOutPFEffectWorld(
            world_handle, &frame->world));
        ERR(suites.RenderSuite5()->AEGP_GetRenderedRegion(
            frame->receipt, &rendered_region));
    }

    if (options) {
        const PF_Err dispose_err =
            suites.LayerRenderOptionsSuite2()->AEGP_Dispose(options);
        if (!err) {
            err = dispose_err;
        }
    }

    if (!err) {
        frame->rendered_rect = {
            rendered_region.left,
            rendered_region.top,
            rendered_region.right,
            rendered_region.bottom
        };
        const A_long rendered_width =
            frame->rendered_rect.right - frame->rendered_rect.left;
        const A_long rendered_height =
            frame->rendered_rect.bottom - frame->rendered_rect.top;
        if (frame->world.origin_x == 0 &&
            frame->world.origin_y == 0 &&
            frame->world.width == rendered_width &&
            frame->world.height == rendered_height) {
            frame->world.origin_x = frame->rendered_rect.left;
            frame->world.origin_y = frame->rendered_rect.top;
        }
    } else if (frame->receipt) {
        suites.RenderSuite5()->AEGP_CheckinFrame(frame->receipt);
        frame->receipt = nullptr;
    }
    return err;
}

void checkinPlainLayerFrame(PF_InData* in_data, PlainLayerFrame* frame) {
    if (frame && frame->receipt) {
        AEGP_SuiteHandler suites(in_data->pica_basicP);
        suites.RenderSuite5()->AEGP_CheckinFrame(frame->receipt);
        frame->receipt = nullptr;
    }
}

template <typename PixelT>
PF_LRect alphaBounds(
    PF_EffectWorld* source_world,
    const PF_LRect& source_rect,
    const PF_LRect& fallback_rect) {
    const WorldView<PixelT> source(source_world, source_rect);
    PF_LRect bounds{
        source.globalX(source_world->width),
        source.globalY(source_world->height),
        source.globalX(0),
        source.globalY(0)
    };
    bool found = false;
    for (A_long local_y = 0; local_y < source_world->height; ++local_y) {
        const A_long y = source.globalY(local_y);
        for (A_long local_x = 0; local_x < source_world->width; ++local_x) {
            const A_long x = source.globalX(local_x);
            if (source.read(x, y).a > 0.0f) {
                bounds.left = std::min(bounds.left, x);
                bounds.top = std::min(bounds.top, y);
                bounds.right = std::max(bounds.right, x + 1);
                bounds.bottom = std::max(bounds.bottom, y + 1);
                found = true;
            }
        }
    }
    return found ? bounds : fallback_rect;
}
#endif

PF_Err smartRender(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_SmartRenderExtra* extra) {
    PF_Err err = PF_Err_NONE;
    PF_Err err2 = PF_Err_NONE;
    PF_EffectWorld* backdrop_world = nullptr;
    PF_EffectWorld* matte_world = nullptr;
    PF_EffectWorld* output_world = nullptr;
    bool backdrop_checked_out = false;
    bool matte_checked_out = false;

    const auto* render_params =
        static_cast<const GlassRenderParams*>(extra->input->pre_render_data);
    if (!render_params) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    ERR(extra->cb->checkout_layer_pixels(
        in_data->effect_ref, kBackdropCheckoutId, &backdrop_world));
    backdrop_checked_out = !err;
    if (!err && render_params->use_alpha_matte) {
        ERR(extra->cb->checkout_layer_pixels(
            in_data->effect_ref, kMatteCheckoutId, &matte_world));
        matte_checked_out = !err;
    }
    if (!err) {
        ERR(extra->cb->checkout_output(in_data->effect_ref, &output_world));
    }

    if (!err && (!output_world || !backdrop_world)) {
        err = PF_Err_BAD_CALLBACK_PARAM;
    }

    if (!err) {
        if (output_world->width <= 0 || output_world->height <= 0) {
            // Empty output rectangle
        } else {
            AEFX_SuiteScoper<PF_WorldSuite2> world_suite(
                in_data,
                kPFWorldSuite,
                kPFWorldSuiteVersion2,
                out_data);
            PF_PixelFormat pixel_format = PF_PixelFormat_INVALID;
            ERR(world_suite->PF_GetPixelFormat(output_world, &pixel_format));
            if (!err) {
                switch (pixel_format) {
                    case PF_PixelFormat_ARGB32:
                        ERR(renderTyped<PF_Pixel8>(
                            backdrop_world,
                            matte_world,
                            output_world,
                            *render_params));
                        break;
                    case PF_PixelFormat_ARGB64:
                        ERR(renderTyped<PF_Pixel16>(
                            backdrop_world,
                            matte_world,
                            output_world,
                            *render_params));
                        break;
                    case PF_PixelFormat_ARGB128:
                        ERR(renderTyped<PF_PixelFloat>(
                            backdrop_world,
                            matte_world,
                            output_world,
                            *render_params));
                        break;
                    default:
                        err = PF_Err_BAD_CALLBACK_PARAM;
                        break;
                }
            }
        }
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
}

}  // namespace

extern "C" DllExport PF_Err PluginDataEntryFunction2(
    PF_PluginDataPtr in_ptr,
    PF_PluginDataCB2 registration_callback,
    SPBasicSuite*,
    const char*,
    const char*) {
    PF_Err result = PF_Err_INVALID_CALLBACK;
    PF_REGISTER_EFFECT_EXT2(
        in_ptr,
        registration_callback,
        GLASS_NAME,
        GLASS_MATCH_NAME,
        GLASS_CATEGORY,
        AE_RESERVED_INFO,
        "EffectMain",
        "https://github.com/");
    return result;
}

PF_Err EffectMain(
    PF_Cmd cmd,
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_ParamDef*[],
    PF_LayerDef*,
    void* extra) {
    PF_Err err = PF_Err_NONE;
    try {
        switch (cmd) {
            case PF_Cmd_ABOUT:
                err = about(in_data, out_data);
                break;
            case PF_Cmd_GLOBAL_SETUP:
                err = globalSetup(in_data, out_data);
                break;
            case PF_Cmd_GLOBAL_SETDOWN:
                err = globalSetdown(in_data);
                break;
            case PF_Cmd_PARAMS_SETUP:
                err = paramsSetup(in_data, out_data);
                break;
            case PF_Cmd_UPDATE_PARAMS_UI:
                err = updateParamsUI(in_data, out_data);
                break;
            case PF_Cmd_SMART_PRE_RENDER:
                err = preRender(in_data, static_cast<PF_PreRenderExtra*>(extra));
                break;
            case PF_Cmd_SMART_RENDER:
                err = smartRender(in_data, out_data, static_cast<PF_SmartRenderExtra*>(extra));
                break;
#if defined(BETTER_GLASS_ENABLE_CUDA)
            case PF_Cmd_GPU_DEVICE_SETUP:
                err = GlassGPUDeviceSetup(
                    in_data,
                    out_data,
                    static_cast<PF_GPUDeviceSetupExtra*>(extra));
                break;
            case PF_Cmd_GPU_DEVICE_SETDOWN:
                err = GlassGPUDeviceSetdown(
                    in_data,
                    out_data,
                    static_cast<PF_GPUDeviceSetdownExtra*>(extra));
                break;
            case PF_Cmd_SMART_RENDER_GPU:
                err = GlassSmartRenderGPU(
                    in_data,
                    out_data,
                    static_cast<PF_SmartRenderExtra*>(extra));
                if (err != PF_Err_NONE) {
                    const auto* render_extra = static_cast<PF_SmartRenderExtra*>(extra);
                    const auto* render_params = render_extra && render_extra->input
                        ? static_cast<const GlassRenderParams*>(render_extra->input->pre_render_data)
                        : nullptr;
                    if (render_params &&
                        render_params->render_mode == GLASS_RENDER_MODE_GPU &&
                        err != PF_Err_UNRECOGNIZED_PARAM_TYPE) {
                        PF_SPRINTF(
                            out_data->return_msg,
                            "Better AE Glass GPU Error: CUDA rendering failed (error %d). Falling back to CPU.",
                            static_cast<int>(err));
                        out_data->out_flags |= PF_OutFlag_DISPLAY_ERROR_MESSAGE;
                    }
                }
                break;
#endif
            default:
                break;
        }
    } catch (PF_Err& thrown_err) {
        err = thrown_err;
    } catch (...) {
        err = PF_Err_INTERNAL_STRUCT_DAMAGED;
    }
    return err;
}
