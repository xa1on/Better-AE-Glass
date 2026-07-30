# CUDA development setup

The current Windows development target is **CUDA Toolkit 13.3 Update 1**.
NVIDIA lists Windows 10/11 and Visual Studio 2026 18.x (MSVC 195x) as
supported host configurations.

## Download

Use NVIDIA's official selector:

<https://developer.nvidia.com/cuda-downloads?target_arch=x86_64&target_os=Windows&target_type=exe_local&target_version=11>

Choose:

- Operating System: Windows
- Architecture: x86_64
- Version: the installed Windows version
- Installer: `exe (local)` for a complete offline installer, or
  `exe (network)` for a smaller bootstrapper

The local installer is the least ambiguous option for native CMake/MSVC work.
Install the CUDA compiler, runtime, development headers/libraries, and Visual
Studio integration. Nsight tools are optional.

## Verify

Open a new terminal after installation:

```powershell
nvcc -V
nvidia-smi
```

For a complete toolchain check, build and run NVIDIA's `deviceQuery` sample:

<https://github.com/NVIDIA/cuda-samples/tree/master/Samples/1_Utilities/deviceQuery>

The current development GPU is an NVIDIA GeForce RTX 3090 with compute
capability 8.6.

## Project status

Installing the toolkit does not automatically enable GPU rendering. The
existing files under `src/gpu` are quarantined prototypes for a retired visual
pipeline. CUDA capability must stay disabled until the current CPU renderer is
ported and passes CPU/GPU image-parity, ROI, tile, and After Effects host tests.

Official references:

- <https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/>
- <https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/>
