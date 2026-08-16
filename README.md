# Better AE Glass

Native After Effects SmartFX effect for an Apple-style liquid-glass material:
nonlinear refraction, centered magnification, clean frost, chromatic dispersion,
and directional edge light.

> Development status: CPU and CUDA renderers are available. This is a
> development plug-in, not a signed production release.

## Current capabilities

- Native Effect Controls parameters; no custom panel or registration UI.
- CPU rendering for 8-, 16-, and 32-bit-per-channel projects.
- Multi-Frame Rendering-aware CPU SmartFX implementation. Render-time geometry
  uses thread-safe PF Path suites; AEGP project/stream inspection is excluded
  from the active render path.
- Exact rendered alpha drives the optical silhouette in the one-click carrier
  workflow, so raster, vector, text, masks, and self-contained upstream effects
  can shape the glass.
- CUDA rendering is available for 32-bit float GPU frames on Windows, with
  automatic CPU fallback for unsupported formats/frameworks.
- Stable match name: `com.betterae.glass`.

## Using the effect

1. Apply **Better AE Glass** to any adjustment layer or layer above your background footage.
2. In the Effect Controls panel, select your target layer in the **Glass Shape Layer** dropdown (or leave it set to current layer / None to use the layer's own masks/bounds).
3. Ensure the source menu next to the layer dropdown is set to **Effects & Masks** if your shape layer uses effects or vector masks.
4. Adjust **Refraction**, **Depth**, **Light**, **Frost**, and **Dispersion** to achieve the desired liquid glass look.

The source layer's RGB/fill is ignored. Only its alpha defines the pane, so a white, colored, or textured shape produces the same transparent glass.

## Controls

- **Render Mode**: choose between **Auto** (prefers GPU acceleration, with transparent software fallback), **GPU (Hardware)**, or **CPU (Software)**.
- **Glass Shape Layer**: select any shape, text, solid, footage, or precomposition layer to drive the liquid glass silhouette via its rendered alpha channel.
  - **Enable Shape Layer**: toggle whether the shape layer alpha defines the glass. When unchecked or set to `None`, falls back to the current layer's own bounds or masks.
  - **Invert Shape**: inverts the matte alpha, turning negative space into glass.
- **Light**
  - **Light Angle**: rotates the directional glare lobe.
  - **Light Intensity**: jointly scales the reference Fresnel reflection and
    directional glare. Fresnel remains continuous around the refractive rim;
    glare is intentionally stronger on the lit side and weaker opposite it.
- **Refraction**: changes the refractive index used by the edge lens.
- **Depth**: changes the thickness of the curved refractive region.
- **Dispersion**: separates red and blue sampling at the rim.
- **Frost**: changes only the clean background blur radius; it is independent
  of opacity, tint, and Effect Scale. The normal 0–100% range maps to the
  reference 0–200 px Gaussian radius. Larger typed values remain valid and
  use the CPU renderer.
- **Adjustments**
  - **Magnify**: magnifies around the exact center of the pane bounds.
  - **Effect Scale**: scales the optical thickness and distortion.
  - **Rim Scale**: scales the Fresnel/glare rim width.

The displayed slider ranges cover the useful everyday range, but every numeric
slider accepts typed values up to `1,000,000`; values are no longer rejected at
the visible slider endpoint. Image-sized operations such as Frost stop
allocating beyond the frame dimension because additional samples cannot
resolve more source detail.

The optical model follows the active shader pipeline in
[liquid-glass-studio](https://github.com/iyinchao/liquid-glass-studio):
the carrier's rendered alpha and render-safe fallback mask paths feed SDFs,
SDF gradients provide surface normals, Snell-style nonlinear refraction drives
per-channel dispersion, Fresnel and angular glare use the reference fifth-power
falloff, SDF normal magnitude and LCH color space, and the shape boundary
receives the reference anti-aliasing blend. Frost uses a separately masked
Gaussian backdrop. Magnify, Effect Scale and Rim Scale are AE-specific
convenience controls rather than uniforms copied from the reference application.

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

Copy the `.aex` to an After Effects plug-in directory only when ready to
install. The build scripts themselves do not write outside this repository.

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

The Windows CUDA build advertises After Effects GPU rendering for float GPU
worlds. It implements the reference refraction, RGB dispersion, Fresnel, LCH
glare, Gaussian frost, anti-aliasing, and alpha-derived geometry. Real kernels
are exercised by the CUDA test on the development RTX 3090. Frost values above
the reference 200-pixel GPU kernel range use the CPU path.
Metal currently falls back to the CPU renderer.

## Source layout

```text
src/BetterAEGlass.cpp              SmartFX lifecycle and CPU renderer
src/BetterAEGlassCore.h            portable color/sampling primitives
src/BetterAEGlassPiPL.r            After Effects PiPL metadata
src/gpu/                           CUDA renderer and GPU host bridge
tests/                             portable tests and static checks
```

## Performance notes

Frost uses the reference implementation's normalized, separable Gaussian
kernel with `sigma = radius / 3`. It blurs RGB without whitening, fading,
blooming, or changing alpha. The matte and backdrop checkouts cover the
complete frame because distance fields and
centroid-based magnification are not tile-local. Large frames,
Frost, Refraction, and Effect Scale therefore cost more memory
and render time.

Raster-alpha normals use a 3×3 Sobel SDF gradient with a 1.5-pixel footprint.
This suppresses stair-step normal changes before refraction and dispersion
amplify them, without blurring or expanding the alpha boundary itself.

## Licensing

No license has been selected for Better AE Glass itself yet. Add a project
license before publishing it as open source. The upstream optical reference is
MIT-licensed; its required attribution is included in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
