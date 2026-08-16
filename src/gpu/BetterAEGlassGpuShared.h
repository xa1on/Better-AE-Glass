#pragma once

constexpr int kGlassGpuMaxShapes = 8;
constexpr int kGlassGpuMaxBlurRadius = 200;

struct GlassGpuShapeDescriptor {
    int type;
    float center_x;
    float center_y;
    float half_width;
    float half_height;
    float corner_radius;
    float rotation_radians;
};

struct GlassGpuParams {
    float refraction;
    float depth;
    float magnify;
    float effect_scale;
    float rim_scale;
    float edge_smoothing;
    float light_angle_radians;
    float light_intensity;
    float fresnel_range;
    float fresnel_hardness;
    float glare_range;
    float glare_convergence;
    float backlight_glare;
    float dispersion;
    float tint_r;
    float tint_g;
    float tint_b;
    float tint_intensity;
    float saturation;
    int use_alpha_matte;
    int invert_matte;

    int canvas_width;
    int canvas_height;

    int backdrop_width;
    int backdrop_height;
    int backdrop_pitch;
    int backdrop_origin_x;
    int backdrop_origin_y;
    int material_pitch;

    int alpha_width;
    int alpha_height;
    int alpha_pitch;
    int alpha_origin_x;
    int alpha_origin_y;
    int alpha_field_pitch;

    int output_width;
    int output_height;
    int output_pitch;
    int output_origin_x;
    int output_origin_y;

    float shape_center_x;
    float shape_center_y;
    float shape_half_width;
    float shape_half_height;
    int shape_count;
    GlassGpuShapeDescriptor shapes[kGlassGpuMaxShapes];
};

struct GlassGpuBlurParams {
    int width;
    int height;
    int input_pitch;
    int output_pitch;
    int radius;
    float weights[kGlassGpuMaxBlurRadius + 1];
};

struct GlassGpuDistanceParams {
    int width;
    int height;
    int alpha_pitch;
    int field_pitch;
    int invert_matte;
};
