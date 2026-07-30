# Architecture

Better AE Glass is a native After Effects SmartFX effect.

## Render flow

1. Smart Pre-Render checks out the ten visible parameters.
2. PF Path Query/Data suites read unreferenced masks from an untransformed,
   composition-size solid.
3. Supported masks become ellipse or rounded-superellipse descriptors.
4. Multiple descriptors are combined with a polynomial smooth minimum.
5. The renderer computes SDF normals, nonlinear refraction, RGB dispersion,
   Fresnel reflection, directional glare, and boundary anti-aliasing.
6. Frost uses a normalized separable Gaussian blur with alpha preserved.
7. After Effects composites the result as an adjustment layer.

Mask dependencies are declared with
`PF_OutFlag2_DEPENDS_ON_UNREFERENCED_MASKS`. Multi-Frame Rendering is enabled,
while pixel independence and GPU rendering are not advertised.

## Threading and host safety

- Per-frame render data is immutable after Smart Pre-Render.
- Blur storage and pixel buffers are local to each render.
- PF parameter and path checkouts are balanced.
- AEGP layer access is limited to setup/UI callbacks.
- Retired render-time AEGP and helper-layer implementations are compiled out.

## Optical reference

The CPU model is adapted from the MIT-licensed
[liquid-glass-studio](https://github.com/iyinchao/liquid-glass-studio)
shader pipeline. Attribution is recorded in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

The CPU renderer is the image-parity baseline for future CUDA and Metal work.
