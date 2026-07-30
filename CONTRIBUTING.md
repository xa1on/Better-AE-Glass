# Contributing

Thanks for helping improve Better AE Glass.

## Before opening a pull request

1. Keep the CPU renderer as the visual reference implementation.
2. Do not commit the Adobe After Effects SDK, CUDA Toolkit, build output, or
   locally installed plug-ins.
3. Preserve the stable effect match name: `com.betterae.glass`.
4. Balance every After Effects checkout with its matching check-in.
5. Keep render-time project access limited to render-safe PF suites.
6. Add or update portable tests for changes to optical math.

## SDK-independent checks

These checks do not require After Effects:

```powershell
cmake -S . -B build-core `
  -DBETTER_GLASS_BUILD_PLUGIN=OFF `
  -DBUILD_TESTING=ON
cmake --build build-core --config Release --parallel
ctest --test-dir build-core -C Release --output-on-failure
.\tests\StaticChecks.ps1
```

## Native plug-in build

Extract the After Effects SDK beneath `third_party`, then run:

```powershell
.\build.ps1 -Configuration Release
```

The SDK is distributed by Adobe and must not be added to this repository.

## GPU contributions

CUDA or Metal changes must produce the same image as the CPU path for:

- refraction and centered magnification;
- RGB dispersion;
- Gaussian Frost blur;
- Fresnel reflection and directional glare;
- mask geometry, Splay merging, and anti-aliasing;
- SmartFX tiles, origins, and requested regions.

GPU capability flags must remain disabled until parity and host smoke tests
pass. See [docs/CUDA.md](docs/CUDA.md).
