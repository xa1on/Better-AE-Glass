# Changelog

All notable changes to this project will be documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Added

- Native After Effects SmartFX renderer for 8/16/32-bpc projects.
- Refraction, dispersion, Fresnel reflection, directional glare, Frost blur,
  magnification, superellipse/ellipse masks, and Splay merging.
- Multi-Frame Rendering support with CPU fallback.
- SDK-independent core tests and GitHub Actions workflow.
- CUDA 13.3 development setup documentation.

### Security and stability

- Removed render-time AEGP project/stream access from the active renderer.
- Balanced PF parameter and path checkout lifetimes.
- Quarantined non-parity CUDA and Metal prototypes.

### Known limitations

- GPU rendering is not enabled.
- Supported geometry is restricted to untransformed, composition-size masked
  solids; arbitrary Bezier contours use analytic bounds.
