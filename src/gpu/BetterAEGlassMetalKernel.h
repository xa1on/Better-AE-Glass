#pragma once

static const char* kBetterAEGlassMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct GlassGpuParams {
    float refraction;
    float depth;
    float magnify;
    float effect_scale;
    float rim_scale;
    float light_angle_radians;
    float light_intensity;
    float edge_light;
    float edge_softness;
    float frost;
    float frost_radius;
    float dispersion;
    float tint;
    float saturation;
    float mix_amount;
    float opacity;

    int source_width;
    int source_height;
    int source_pitch;
    int source_origin_x;
    int source_origin_y;

    int backdrop_width;
    int backdrop_height;
    int backdrop_pitch;
    int backdrop_origin_x;
    int backdrop_origin_y;

    int output_width;
    int output_height;
    int output_pitch;
    int output_origin_x;
    int output_origin_y;

    float shape_center_x;
    float shape_center_y;
    float shape_half_width;
    float shape_half_height;
};

inline float4 loadRGBA(
    device const float4* pixels,
    int pitch,
    int width,
    int height,
    int origin_x,
    int origin_y,
    int global_x,
    int global_y) {
    const int x = clamp(global_x - origin_x, 0, width - 1);
    const int y = clamp(global_y - origin_y, 0, height - 1);
    const float4 bgra = pixels[y * pitch + x];
    return float4(bgra.z, bgra.y, bgra.x, bgra.w);
}

inline float4 bilinearRGBA(
    device const float4* pixels,
    int pitch,
    int width,
    int height,
    int origin_x,
    int origin_y,
    float x,
    float y) {
    const int x0 = int(floor(x));
    const int y0 = int(floor(y));
    const float2 amount = float2(x - float(x0), y - float(y0));
    const float4 c00 = loadRGBA(
        pixels, pitch, width, height, origin_x, origin_y, x0, y0);
    const float4 c10 = loadRGBA(
        pixels, pitch, width, height, origin_x, origin_y, x0 + 1, y0);
    const float4 c01 = loadRGBA(
        pixels, pitch, width, height, origin_x, origin_y, x0, y0 + 1);
    const float4 c11 = loadRGBA(
        pixels, pitch, width, height, origin_x, origin_y, x0 + 1, y0 + 1);
    return mix(mix(c00, c10, amount.x), mix(c01, c11, amount.x), amount.y);
}

inline uint hash2d(int x, int y) {
    uint h = uint(x) * 0x8da6b343u;
    h ^= uint(y) * 0xd8163841u;
    h ^= h >> 13;
    h *= 0xcb1ab31fu;
    return h ^ (h >> 16);
}

inline float4 frostSample(
    device const float4* backdrop,
    constant GlassGpuParams& p,
    float x,
    float y,
    int seed_x,
    int seed_y) {
    float4 result = bilinearRGBA(
        backdrop,
        p.backdrop_pitch,
        p.backdrop_width,
        p.backdrop_height,
        p.backdrop_origin_x,
        p.backdrop_origin_y,
        x,
        y);
    const float radius = p.frost_radius * max(0.05f, p.effect_scale);
    if (p.frost <= 0.0001f || radius <= 0.01f) {
        return result;
    }

    const float2 offsets[8] = {
        float2(0.9239f, 0.3827f), float2(-0.3827f, 0.9239f),
        float2(-0.9239f, -0.3827f), float2(0.3827f, -0.9239f),
        float2(0.2588f, 0.9659f), float2(-0.9659f, 0.2588f),
        float2(-0.2588f, -0.9659f), float2(0.9659f, -0.2588f)
    };
    const float rotation =
        float(hash2d(seed_x, seed_y) & 0xffffu) *
        (6.28318530718f / 65535.0f);
    const float cs = cos(rotation);
    const float sn = sin(rotation);
    float4 accumulated = result;
    for (int i = 0; i < 8; ++i) {
        const float2 rotated = float2(
            offsets[i].x * cs - offsets[i].y * sn,
            offsets[i].x * sn + offsets[i].y * cs) * radius;
        accumulated += bilinearRGBA(
            backdrop,
            p.backdrop_pitch,
            p.backdrop_width,
            p.backdrop_height,
            p.backdrop_origin_x,
            p.backdrop_origin_y,
            x + rotated.x,
            y + rotated.y);
    }
    return mix(result, accumulated / 9.0f, p.frost);
}

inline float sourceAlpha(
    device const float4* source,
    constant GlassGpuParams& p,
    int x,
    int y) {
    return saturate(loadRGBA(
        source,
        p.source_pitch,
        p.source_width,
        p.source_height,
        p.source_origin_x,
        p.source_origin_y,
        x,
        y).a);
}

kernel void BetterAEGlassKernel(
    device const float4* source [[buffer(0)]],
    device const float4* backdrop [[buffer(1)]],
    device float4* output [[buffer(2)]],
    constant GlassGpuParams& p [[buffer(3)]],
    uint2 position [[thread_position_in_grid]]) {
    if (position.x >= uint(p.output_width) ||
        position.y >= uint(p.output_height)) {
        return;
    }

    const int local_x = int(position.x);
    const int local_y = int(position.y);
    const int x = p.output_origin_x + local_x;
    const int y = p.output_origin_y + local_y;
    const float mask = saturate(loadRGBA(
        source,
        p.source_pitch,
        p.source_width,
        p.source_height,
        p.source_origin_x,
        p.source_origin_y,
        x,
        y).a);
    if (mask <= 0.00001f) {
        output[local_y * p.output_pitch + local_x] = float4(0.0f);
        return;
    }

    const int normal_step = max(
        1,
        int(ceil((2.0f + p.depth * 28.0f) * max(0.05f, p.effect_scale))));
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
    float2 normal = float2(
        (alpha_left - alpha_right) +
            0.5f * (alpha_up_left + alpha_down_left -
                    alpha_up_right - alpha_down_right) +
            0.45f * (inner_left - inner_right),
        (alpha_up - alpha_down) +
            0.5f * (alpha_up_left + alpha_up_right -
                    alpha_down_left - alpha_down_right) +
            0.45f * (inner_up - inner_down));
    const float normal_length = length(normal);
    normal = normal_length > 0.00001f ? normal / normal_length : float2(0.0f);

    const float outer_coverage =
        (alpha_left + alpha_right + alpha_up + alpha_down +
         alpha_up_left + alpha_up_right + alpha_down_left + alpha_down_right) /
        8.0f;
    const float inner_coverage =
        0.25f * (inner_left + inner_right + inner_up + inner_down);
    const float boundary_signal =
        saturate(1.0f - (outer_coverage * 0.68f + inner_coverage * 0.32f));
    const float bevel_base = smoothstep(0.015f, 0.72f, boundary_signal);
    const float bevel = pow(
        bevel_base,
        0.55f + (1.0f - p.edge_softness) * 1.45f);
    const float rim = pow(
        bevel,
        2.5f + (1.0f - p.edge_softness) * 3.5f);
    const float2 radial = float2(
        (float(x) - p.shape_center_x) / p.shape_half_width,
        (float(y) - p.shape_center_y) / p.shape_half_height);
    const float2 half_size = float2(p.shape_half_width, p.shape_half_height);
    const float refraction_pixels =
        p.refraction * p.depth * 38.0f * max(0.05f, p.effect_scale);
    const float2 refracted =
        float2(float(x), float(y)) -
        normal * refraction_pixels * pow(bevel, 1.15f) -
        radial * (p.magnify * 0.15f) * half_size;
    const float separation =
        p.dispersion * 8.0f * max(0.05f, p.rim_scale) *
        rim;

    const float4 red = frostSample(
        backdrop,
        p,
        refracted.x + normal.x * separation,
        refracted.y + normal.y * separation,
        x,
        y);
    const float4 green = frostSample(
        backdrop, p, refracted.x, refracted.y, x + 17, y - 11);
    const float4 blue = frostSample(
        backdrop,
        p,
        refracted.x - normal.x * separation,
        refracted.y - normal.y * separation,
        x - 23,
        y + 7);
    float4 glass = float4(red.r, green.g, blue.b, green.a);

    const float gray = dot(glass.rgb, float3(0.2126f, 0.7152f, 0.0722f));
    glass.rgb = gray + (glass.rgb - gray) * p.saturation;
    glass.rgb = mix(
        glass.rgb,
        float3(1.0f),
        p.frost * p.tint * 0.22f);

    const float2 light_direction =
        float2(cos(p.light_angle_radians), sin(p.light_angle_radians));
    const float light_dot = dot(normal, light_direction);
    const float directional =
        pow(saturate(light_dot), 2.5f + p.edge_softness * 3.0f);
    const float ambient = 0.035f;
    const float highlight =
        rim * (directional + ambient) *
        p.light_intensity * p.edge_light * 0.55f;
    const float edge_shadow =
        rim * saturate(-light_dot) * p.edge_light * 0.10f;
    glass.rgb = max(
        float3(0.0f),
        glass.rgb +
            highlight * float3(1.0f, 0.985f, 0.96f) -
            edge_shadow * float3(1.0f, 1.0f, 0.94f));

    const float4 clear_backdrop = loadRGBA(
        backdrop,
        p.backdrop_pitch,
        p.backdrop_width,
        p.backdrop_height,
        p.backdrop_origin_x,
        p.backdrop_origin_y,
        x,
        y);
    glass = mix(clear_backdrop, glass, p.mix_amount);

    const float alpha = mask * p.opacity;
    const float4 final_color = float4(glass.rgb * alpha, alpha);
    output[local_y * p.output_pitch + local_x] =
        float4(
            max(0.0f, final_color.b),
            max(0.0f, final_color.g),
            max(0.0f, final_color.r),
            saturate(final_color.a));
}
)METAL";
