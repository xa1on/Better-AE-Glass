# Better AE Glass

Native After Effects SmartFX effect for an Apple-style liquid-glass material.

![example rendering](assets/example.png)

## Using the effect

1. Apply **Better AE Glass** to any adjustment layer or layer above your background footage.
2. In the Effect Controls panel, select your target layer in the **Glass Shape Layer** dropdown (or leave it set to current layer / None to use the layer's own masks/bounds).
3. Ensure the source menu next to the layer dropdown is set to **Effects & Masks** if your shape layer uses effects or vector masks.
4. Adjust **Refraction**, **Depth**, **Light**, **Frost**, and **Dispersion** to achieve the desired liquid glass look.

## Controls

- **Render Mode**: choose between **Auto** (prefers CUDA when the frame is within the GPU renderer's supported limits and otherwise uses CPU), **GPU (Hardware)**, or **CPU (Software)**. CUDA runtime failures are reported rather than retrying against GPU-owned buffers as if they were CPU memory.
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

## Source layout

```text
src/BetterAEGlass.cpp              SmartFX lifecycle and CPU renderer
src/BetterAEGlassCore.h            portable color/sampling primitives
src/BetterAEGlassPiPL.r            After Effects PiPL metadata
src/gpu/                           CUDA renderer and GPU host bridge
tests/                             portable tests and static checks
```

## Licensing

No license has been selected for Better AE Glass itself yet. Add a project
license before publishing it as open source. The upstream optical reference is
MIT-licensed; its required attribution is included in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
