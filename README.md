# Better AE Glass

Native After Effects SmartFX effect for an Apple-style liquid-glass material:
nonlinear refraction, centered magnification, clean frost, chromatic dispersion,
and directional edge light.

> Development status: CPU renderer available; CUDA and Metal parity work is
> planned. This is a development plug-in, not a signed production release.

[Architecture](docs/ARCHITECTURE.md) ·
[CUDA setup](docs/CUDA.md) ·
[Contributing](CONTRIBUTING.md) ·
[Changelog](CHANGELOG.md) ·
[Third-party notices](THIRD_PARTY_NOTICES.md)

## Current capabilities

- Native Effect Controls parameters; no custom panel or registration UI.
- CPU rendering for 8-, 16-, and 32-bit-per-channel projects.
- Multi-Frame Rendering-aware CPU SmartFX implementation. Render-time geometry
  uses thread-safe PF Path suites; AEGP project/stream inspection is excluded
  from the active render path.
- CPU fallback is used for the current analytic edge renderer at every bit depth.
- Stable match name: `com.betterae.glass`.
- CUDA/Metal capability is intentionally disabled until it matches the CPU
  renderer.

## Using the effect

### Masked-solid workflow

1. Create an untransformed, composition-size solid above the artwork
   (default Position/Scale/Rotation and centered Anchor Point).
2. Draw one or more ellipse or rounded-rectangle masks on the solid.
3. For unclipped liquid merging between masks, set their Mask Mode to **None**.
4. Apply **Effect > Better AE > Better AE Glass**.

The layer's RGB/fill is ignored. Only its alpha defines the pane, so a white,
colored, or textured shape produces the same transparent glass. The plug-in
automatically enables the layer's Adjustment Layer switch, receives the complete
lower composite from After Effects, and derives the optical edge field from the
render-safe PF Path suites. Four-segment curved masks are treated as ellipses;
other supported additive masks become Apple-like rounded superellipses, and
multiple masks use Splay's smooth-min merging. Mask Mode **None** keeps the
solid's full adjustment coverage while the analytic SDF limits the glass, which
allows the merged bridge to appear. Add/Lighten/Accum masks are also read, but
AE's own mask alpha can clip geometry outside their union. Arbitrary Bezier
contours currently use their analytic bounds rather than exact curve normals.
Moved, scaled, or rotated solids and shape/text layers are not supported by
this mask-path renderer; precompose them into an untransformed comp-size solid
before applying the effect.
The plug-in does not create or retain helper layers, and there is no backdrop
selector.

### Automatic setup

Select the untransformed masked solid and run:

```text
File > Scripts > Run Script File > scripts/CreateBetterAEGlass.jsx
```

The script is optional; it only applies the same effect to the selected layer.

## Controls

- **Light**
  - **Light Angle**: rotates the directional glare lobe.
  - **Light Intensity**: jointly scales the reference Fresnel reflection and
    directional glare. Fresnel remains continuous around the refractive rim;
    glare is intentionally stronger on the lit side and weaker opposite it.
- **Refraction**: changes the refractive index used by the edge lens.
- **Depth**: changes the thickness of the curved refractive region.
- **Dispersion**: separates red and blue sampling at the rim.
- **Frost**: changes only the clean background blur radius; it is independent
  of opacity, tint, and Effect Scale. The 0–100% control maps to a 0–60 px
  Gaussian radius to keep the simplified AE control practical.
- **Splay**: controls polynomial smooth merging between supported mask
  descriptors, producing the blob transition. Its 0–100%
  range maps to the reference merge-rate range of 0–0.3.
- **Adjustments**
  - **Magnify**: magnifies around the exact center of the pane bounds.
  - **Effect Scale**: scales the optical thickness and distortion.
  - **Rim Scale**: scales the Fresnel/glare rim width.

The optical model follows the active shader pipeline in
[liquid-glass-studio](https://github.com/iyinchao/liquid-glass-studio):
render-safe effect mask paths feed superellipse/ellipse SDFs,
multiple shapes use polynomial smooth-min blob merging, SDF gradients provide
surface normals, Snell-style nonlinear refraction drives per-channel
dispersion, Fresnel and angular glare use the reference fifth-power falloff,
SDF normal magnitude and LCH color space, and the shape boundary receives the
reference anti-aliasing blend. Frost uses a separately masked Gaussian
backdrop. Magnify, Effect Scale and Rim Scale are AE-specific convenience
controls rather than uniforms copied from the reference application.

## Windows build

Requirements:

- After Effects SDK extracted beneath `third_party`.
- Visual Studio Build Tools 2022 or newer (or the matching Visual Studio IDE) with:
  - Desktop development with C++
  - MSVC x64/x86 build tools
  - Windows 10 or 11 SDK
  - C++ CMake tools for Windows
- CMake 3.24 or newer.

Place the SDK under a directory matching:

```text
third_party/*AfterEffectsSDK
```

The Adobe SDK is intentionally ignored by Git and must not be redistributed.

Build:

```powershell
.\build.ps1 -Configuration Release
```

Output is written to:

```text
dist\BetterAEGlass.aex
```

Copy that file to an After Effects plug-in directory only when ready to install.
The build scripts themselves do not write outside this repository.

## Tests without the Adobe SDK

The portable optical tests and source invariants can run on a clean checkout:

```powershell
cmake -S . -B build-core `
  -DBETTER_GLASS_BUILD_PLUGIN=OFF `
  -DBUILD_TESTING=ON
cmake --build build-core --config Release --parallel
ctest --test-dir build-core -C Release --output-on-failure
.\tests\StaticChecks.ps1
```

GitHub Actions runs this SDK-independent test path on pushes and pull requests.

## macOS build

On a Mac with Xcode and the same SDK layout:

```zsh
zsh mac/build-metal.sh
```

This generates a universal arm64/x86_64 CPU `.plugin` bundle under `dist`.

## GPU status

The current renderer deliberately advertises no After Effects GPU capability.
The older CUDA and Metal kernels in `src/gpu` implement a retired parameter set
and do not match the current SDF, shape merging, Gaussian frost, Fresnel, glare,
or anti-aliasing pipeline. Their build paths are disabled so After Effects
cannot silently substitute a visually different renderer. The verified
8/16/32-bpc CPU SmartFX path is used on every host. CUDA and Metal should only
be re-enabled after they pass image-parity tests against this path. For the
supported Windows toolkit and verification steps, see
[docs/CUDA.md](docs/CUDA.md).

## Source layout

```text
src/BetterAEGlass.cpp              SmartFX lifecycle and CPU renderer
src/BetterAEGlassCore.h            portable color/sampling primitives
src/BetterAEGlassPiPL.r            After Effects PiPL metadata
src/gpu/                           quarantined legacy GPU prototypes
scripts/CreateBetterAEGlass.jsx    selected-shape/backdrop setup helper
tests/                             portable tests and static checks
docs/                              architecture and GPU setup notes
```

## Performance notes

Frost uses the reference implementation's normalized, separable Gaussian
kernel with `sigma = radius / 3`. It blurs RGB without whitening, fading,
blooming, or changing alpha. Large Frost, Refraction, and Effect Scale values
expand the SmartFX input request and cost more memory bandwidth.

## Licensing

No license has been selected for Better AE Glass itself yet. Add a project
license before publishing it as open source. The upstream optical reference is
MIT-licensed; its required attribution is included in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
