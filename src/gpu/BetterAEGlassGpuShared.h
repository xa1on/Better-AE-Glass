#pragma once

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
    float mix;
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
