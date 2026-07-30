#include "BetterAEGlassCore.h"

#include <cassert>
#include <cmath>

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

    assert(better_glass::hash2d(2, 3) == better_glass::hash2d(2, 3));
    assert(better_glass::hash2d(2, 3) != better_glass::hash2d(3, 2));
    return 0;
}
