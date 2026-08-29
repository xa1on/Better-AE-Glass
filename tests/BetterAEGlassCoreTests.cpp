#include "BetterAEGlassCore.h"

#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

namespace {

bool closeEnough(float a, float b, float epsilon = 0.0001f) {
    return std::abs(a - b) <= epsilon;
}

}  // namespace

int main() {
    using better_glass::Color;

    assert(closeEnough(better_glass::clamp01(-1.0f), 0.0f));
    assert(closeEnough(better_glass::clamp01(2.0f), 1.0f));
    assert(closeEnough(better_glass::mix(0.0f, 10.0f, 0.25f), 2.5f));
    assert(closeEnough(better_glass::smoothstep(0.0f, 1.0f, 0.0f), 0.0f));
    assert(closeEnough(better_glass::smoothstep(0.0f, 1.0f, 0.5f), 0.5f));
    assert(closeEnough(better_glass::smoothstep(0.0f, 1.0f, 1.0f), 1.0f));

    const Color red{1.0f, 0.0f, 0.0f, 1.0f};
    const Color desaturated = better_glass::applySaturation(red, 0.0f);
    assert(closeEnough(desaturated.r, 0.2126f));
    assert(closeEnough(desaturated.g, 0.2126f));
    assert(closeEnough(desaturated.b, 0.2126f));

    const auto reader = [](int x, int y) {
        return Color{
            static_cast<float>(x),
            static_cast<float>(y),
            0.0f,
            1.0f
        };
    };
    const Color sampled = better_glass::bilinear(reader, 0.5f, 0.25f);
    assert(closeEnough(sampled.r, 0.5f));
    assert(closeEnough(sampled.g, 0.25f));
    assert(closeEnough(sampled.a, 1.0f));

    // A source shape contributes only its alpha. The output color is always
    // derived from the backdrop/material and is premultiplied by that matte.
    const Color clear{0.1f, 0.2f, 0.3f, 1.0f};
    const Color treated{0.9f, 0.6f, 0.2f, 1.0f};
    const Color glass = better_glass::compositeGlassMatte(
        0.5f, 0.8f, clear, treated, 0.25f);
    assert(closeEnough(glass.r, 0.12f));
    assert(closeEnough(glass.g, 0.12f));
    assert(closeEnough(glass.b, 0.11f));
    assert(closeEnough(glass.a, 0.4f));

    const Color lch = better_glass::srgbToLch(
        Color{0.3f, 0.6f, 0.9f, 0.75f});
    const Color lch_roundtrip = better_glass::lchToSrgb(lch);
    assert(closeEnough(lch_roundtrip.r, 0.3f, 0.001f));
    assert(closeEnough(lch_roundtrip.g, 0.6f, 0.001f));
    assert(closeEnough(lch_roundtrip.b, 0.9f, 0.001f));
    assert(closeEnough(lch_roundtrip.a, 0.75f));
    const Color negative_lch = better_glass::srgbToLch(
        Color{-0.05f, 0.2f, 1.4f, 1.0f});
    const Color negative_roundtrip =
        better_glass::lchToSrgb(negative_lch);
    assert(closeEnough(negative_roundtrip.r, -0.05f, 0.002f));
    assert(closeEnough(negative_roundtrip.g, 0.2f, 0.002f));
    assert(closeEnough(negative_roundtrip.b, 1.4f, 0.002f));

    assert(closeEnough(better_glass::liquidGlassIor(0.7f), 1.4f));
    assert(closeEnough(
        better_glass::liquidGlassEdgeFactor(20.0f, 20.0f, 1.4f),
        0.0f));
    assert(
        better_glass::liquidGlassEdgeFactor(0.0f, 20.0f, 1.4f) >
        better_glass::liquidGlassEdgeFactor(10.0f, 20.0f, 1.4f));
    assert(closeEnough(
        better_glass::liquidGlassMaxEdgeFactor(1.4f),
        std::sqrt(1.4f * 1.4f - 1.0f)));
    assert(
        better_glass::liquidGlassRayScale(0.5f, -0.02f) > 1.0f);
    assert(closeEnough(
        better_glass::liquidGlassRayScale(0.5f, 0.0f),
        1.0f));
    assert(
        better_glass::liquidGlassRayScale(0.5f, 0.02f) < 1.0f);
    assert(closeEnough(
        better_glass::centeredMagnifyCoordinate(50.0f, 50.0f, 1.0f),
        50.0f));
    assert(
        better_glass::centeredMagnifyCoordinate(100.0f, 50.0f, 1.0f) <
        100.0f);
    assert(
        better_glass::liquidGlassRimResponse(0.0f, 30.0f) >
        better_glass::liquidGlassRimResponse(5.0f, 30.0f));
    assert(closeEnough(
        better_glass::liquidGlassNormalResponse(2.0f, 1000.0f),
        std::sqrt(2.0f),
        0.0001f));
    assert(
        better_glass::roundedSuperellipseSdf(
            50.0f, 50.0f, 50.0f, 50.0f, 40.0f, 20.0f, 20.0f) <
        0.0f);
    assert(closeEnough(
        better_glass::roundedSuperellipseSdf(
            90.0f, 50.0f, 50.0f, 50.0f, 40.0f, 20.0f, 20.0f),
        0.0f));
    assert(
        better_glass::roundedSuperellipseSdf(
            95.0f, 75.0f, 50.0f, 50.0f, 40.0f, 20.0f, 20.0f) >
        0.0f);
    assert(closeEnough(
        better_glass::ellipseSdf(
            90.0f, 50.0f, 50.0f, 50.0f, 40.0f, 20.0f),
        0.0f));
    assert(
        better_glass::smoothMin(-2.0f, 3.0f, 10.0f) <
        std::min(-2.0f, 3.0f));

    // The first distance-transform feature is deliberately not at index zero;
    // this catches the inf-inf/NaN envelope failure that would corrupt alpha
    // shapes whose first opaque pixel occurs later in a row or column.
    const std::vector<std::uint8_t> alpha_inside{
        0, 0, 0, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 0, 0, 0
    };
    const std::vector<float> alpha_values{
        0, 0, 0, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 0, 0, 0
    };
    std::vector<float> alpha_sdf;
    better_glass::buildSignedDistance(
        alpha_inside,
        alpha_values,
        5,
        3,
        &alpha_sdf);
    assert(alpha_sdf.size() == 15);
    assert(closeEnough(alpha_sdf[7], -0.5f));
    assert(closeEnough(alpha_sdf[6], 0.5f));
    assert(closeEnough(
        alpha_sdf[0],
        std::sqrt(5.0f) - 0.5f));
    for (float distance : alpha_sdf) {
        assert(std::isfinite(distance));
    }

    // Coverage values refine only the antialiased contour. A translucent
    // interior must remain an interior, not collapse to a zero-distance edge.
    const std::vector<std::uint8_t> translucent_inside{
        0, 0, 0, 0, 0,
        0, 1, 1, 1, 0,
        0, 1, 1, 1, 0,
        0, 1, 1, 1, 0,
        0, 0, 0, 0, 0
    };
    const std::vector<float> translucent_alpha{
        0, 0, 0, 0, 0,
        0, 0.6f, 0.6f, 0.6f, 0,
        0, 0.6f, 0.6f, 0.6f, 0,
        0, 0.6f, 0.6f, 0.6f, 0,
        0, 0, 0, 0, 0
    };
    std::vector<float> translucent_sdf;
    better_glass::buildSignedDistance(
        translucent_inside,
        translucent_alpha,
        5,
        5,
        &translucent_sdf);
    assert(closeEnough(translucent_sdf[6], -0.1f));
    assert(translucent_sdf[12] < -1.0f);

    // Sub-pixel anti-aliased contour tests:
    const std::vector<std::uint8_t> subpixel_inside{
        0, 0, 0,
        0, 1, 0,
        0, 0, 0
    };
    const std::vector<float> subpixel_alpha{
        0, 0, 0,
        0, 0.75f, 0,
        0, 0, 0
    };
    std::vector<float> subpixel_sdf;
    better_glass::buildSignedDistance(
        subpixel_inside,
        subpixel_alpha,
        3,
        3,
        &subpixel_sdf);
    assert(closeEnough(subpixel_sdf[4], -0.25f));

    const int edt_width = 7;
    const int edt_height = 6;
    const std::vector<std::uint8_t> edt_features{
        0, 0, 0, 0, 0, 1, 0,
        0, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 1
    };
    std::vector<float> squared_distances;
    better_glass::squaredDistanceTransform(
        edt_features,
        edt_width,
        edt_height,
        &squared_distances);
    for (int y = 0; y < edt_height; ++y) {
        for (int x = 0; x < edt_width; ++x) {
            float expected = std::numeric_limits<float>::infinity();
            for (int feature_y = 0;
                 feature_y < edt_height;
                 ++feature_y) {
                for (int feature_x = 0;
                     feature_x < edt_width;
                     ++feature_x) {
                    if (!edt_features[
                            static_cast<std::size_t>(feature_y) *
                                edt_width +
                            feature_x]) {
                        continue;
                    }
                    const float dx =
                        static_cast<float>(x - feature_x);
                    const float dy =
                        static_cast<float>(y - feature_y);
                    expected =
                        std::min(expected, dx * dx + dy * dy);
                }
            }
            assert(closeEnough(
                squared_distances[
                    static_cast<std::size_t>(y) * edt_width + x],
                expected));
        }
    }

    assert(better_glass::hash2d(2, 3) == better_glass::hash2d(2, 3));
    assert(better_glass::hash2d(2, 3) != better_glass::hash2d(3, 2));

    // Test applyTintAndSaturation
    const Color tint{1.0f, 0.5f, 0.0f, 1.0f}; // Amber tint
    const Color tinted = better_glass::applyTintAndSaturation(red, tint, 0.5f, 1.0f);
    assert(tinted.r == 1.0f);
    assert(closeEnough(tinted.g, 0.0f));

    // Resolution invariance checks cover both higher-resolution output and
    // AE's quarter-resolution preview coordinates.
    assert(better_glass::scaledCanvasDimension(1920, 1, 4) == 480);
    assert(better_glass::scaledCanvasDimension(1080, 1, 4) == 270);
    assert(better_glass::scaledCanvasDimension(1919, 1, 4) == 480);
    assert(closeEnough(better_glass::renderResolutionScale(270.0f), 0.25f));

    // 1. Fresnel / glare rim response invariance:
    const float rim_1080 = better_glass::liquidGlassRimResponse(15.0f, 30.0f, 0.2f, 1080.0f);
    const float rim_quarter = better_glass::liquidGlassRimResponse(3.75f, 7.5f, 0.2f, 270.0f);
    const float rim_4k = better_glass::liquidGlassRimResponse(30.0f, 60.0f, 0.2f, 2160.0f);
    assert(closeEnough(rim_1080, rim_quarter, 0.0001f));
    assert(closeEnough(rim_1080, rim_4k, 0.0001f));

    // 2. Refractive edge factor invariance:
    const float edge_1080 = better_glass::liquidGlassEdgeFactor(25.0f, 50.0f, 1.4f);
    const float edge_quarter = better_glass::liquidGlassEdgeFactor(6.25f, 12.5f, 1.4f);
    const float edge_4k = better_glass::liquidGlassEdgeFactor(50.0f, 100.0f, 1.4f);
    assert(closeEnough(edge_1080, edge_quarter, 0.0001f));
    assert(closeEnough(edge_1080, edge_4k, 0.0001f));

    // 3. Proportional refraction displacement invariance:
    const float disp_1080 = edge_1080 * (0.05f * 1080.0f * 1.0f) * better_glass::liquidGlassNormalResponse(2.0f, 1080.0f);
    const float disp_quarter = edge_quarter * (0.05f * 270.0f * 1.0f) * better_glass::liquidGlassNormalResponse(2.0f, 1080.0f);
    const float disp_4k = edge_4k * (0.05f * 2160.0f * 1.0f) * better_glass::liquidGlassNormalResponse(2.0f, 1080.0f);
    assert(closeEnough(disp_1080 / 1080.0f, disp_quarter / 270.0f, 0.0001f));
    assert(closeEnough(disp_1080 / 1080.0f, disp_4k / 2160.0f, 0.0001f));

    // 4. The final SDF blend band scales in preview pixels as well.
    assert(closeEnough(
        better_glass::liquidGlassAntialiasWidth(1080.0f) * 0.25f,
        better_glass::liquidGlassAntialiasWidth(270.0f),
        0.0001f));

    // Every strictly positive alpha value, including one far below 0.001,
    // remains inside the pane topology.
    std::vector<std::uint8_t> low_coverage_inside(9, 0u);
    std::vector<float> low_coverage_alpha(9, 0.0f);
    low_coverage_inside[4] = 1u;
    low_coverage_alpha[4] = 0.000001f;
    std::vector<float> low_coverage_sdf;
    better_glass::buildSignedDistance(
        low_coverage_inside,
        low_coverage_alpha,
        3,
        3,
        &low_coverage_sdf);
    assert(low_coverage_sdf[4] < 0.0f);
    assert(low_coverage_sdf[0] > 0.0f);

    // A tight text-like matte may touch the bottom of its AE checkout. Its
    // implicit transparent exterior must terminate the glyph instead of
    // extending the last row indefinitely.
    const std::vector<std::uint8_t> cropped_inside{
        0, 1, 0,
        0, 1, 0,
        0, 1, 0
    };
    const std::vector<float> cropped_alpha{
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f
    };
    std::vector<float> cropped_sdf;
    int cropped_field_width = 0;
    int cropped_field_height = 0;
    better_glass::buildSignedDistanceWithExterior(
        cropped_inside,
        cropped_alpha,
        3,
        3,
        false,
        &cropped_sdf,
        &cropped_field_width,
        &cropped_field_height);
    assert(cropped_field_width == 5);
    assert(cropped_field_height == 5);
    assert(better_glass::sampleExtendedSignedDistance(
               cropped_sdf,
               cropped_field_width,
               cropped_field_height,
               false,
               2.0f,
               3.0f) < 0.0f);
    assert(better_glass::sampleExtendedSignedDistance(
               cropped_sdf,
               cropped_field_width,
               cropped_field_height,
               false,
               2.0f,
               12.0f) > 0.0f);

    // Inverting the same crop also inverts its implicit transparent exterior:
    // the glyph becomes a hole and the region beyond the crop remains inside.
    std::vector<std::uint8_t> inverted_cropped_inside(cropped_inside.size());
    std::vector<float> inverted_cropped_alpha(cropped_alpha.size());
    for (std::size_t i = 0; i < cropped_inside.size(); ++i) {
        inverted_cropped_inside[i] = cropped_inside[i] ? 0u : 1u;
        inverted_cropped_alpha[i] = 1.0f - cropped_alpha[i];
    }
    better_glass::buildSignedDistanceWithExterior(
        inverted_cropped_inside,
        inverted_cropped_alpha,
        3,
        3,
        true,
        &cropped_sdf,
        &cropped_field_width,
        &cropped_field_height);
    assert(better_glass::sampleExtendedSignedDistance(
               cropped_sdf,
               cropped_field_width,
               cropped_field_height,
               true,
               2.0f,
               3.0f) > 0.0f);
    assert(better_glass::sampleExtendedSignedDistance(
               std::vector<float>{},
               0,
               0,
               false,
               0.0f,
               0.0f) > 0.0f);
    assert(better_glass::sampleExtendedSignedDistance(
               std::vector<float>{},
               0,
               0,
               true,
               0.0f,
               0.0f) < 0.0f);

    return 0;
}
