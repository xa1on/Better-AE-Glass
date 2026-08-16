param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",

    [switch]$Cuda,

    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$buildDirectory = Join-Path $projectRoot "build"

if ($Clean -and (Test-Path -LiteralPath $buildDirectory)) {
    $resolvedProject = [System.IO.Path]::GetFullPath($projectRoot)
    $resolvedBuild = [System.IO.Path]::GetFullPath($buildDirectory)
    if (-not $resolvedBuild.StartsWith($resolvedProject, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to clean a build directory outside the project."
    }
    Remove-Item -LiteralPath $resolvedBuild -Recurse -Force
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw "Visual Studio Build Tools 2022 or newer with Desktop development with C++ is required."
}

$installationPath = & $vswhere -latest -products * `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationPath
if (-not $installationPath) {
    throw "The MSVC x64 toolchain was not found. Add Desktop development with C++ in Visual Studio Installer."
}

$installationVersion = & $vswhere -latest -products * `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationVersion
$visualStudioMajor = [int]($installationVersion.Split(".")[0])
$generator = switch ($visualStudioMajor) {
    17 { "Visual Studio 17 2022" }
    18 { "Visual Studio 18 2026" }
    default {
        throw "Unsupported Visual Studio major version: $visualStudioMajor"
    }
}

$developerShell = Join-Path $installationPath "Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Import-Module $developerShell
Enter-VsDevShell -VsInstallPath $installationPath -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64"

$cudaEnabled = if ($Cuda) { "ON" } else { "OFF" }
$configureArguments = @(
    "-S", $projectRoot,
    "-B", $buildDirectory,
    "-G", $generator,
    "-A", "x64",
    "-DBETTER_GLASS_ENABLE_CUDA=$cudaEnabled"
)

if ($Cuda) {
    $cudaParent = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA"
    $cudaCandidates = @(
        Get-ChildItem -LiteralPath $cudaParent -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^v\d+\.\d+$' } |
            Sort-Object { [version]$_.Name.Substring(1) } -Descending
    )
    if ($cudaCandidates.Count -eq 0) {
        throw "CUDA Toolkit was not found under $cudaParent."
    }
    $cudaRoot = $cudaCandidates[0].FullName
    $cudaVersion = $cudaCandidates[0].Name.Substring(1).Replace(".", "_")
    $nvcc = Join-Path $cudaRoot "bin\nvcc.exe"
    if (-not (Test-Path -LiteralPath $nvcc)) {
        throw "nvcc.exe was not found in $cudaRoot."
    }
    $env:CUDA_PATH = $cudaRoot
    Set-Item -LiteralPath "Env:CUDA_PATH_V$cudaVersion" -Value $cudaRoot
    $env:Path = "$(Join-Path $cudaRoot 'bin');$env:Path"
    $configureArguments += "-DCUDAToolkit_ROOT=$cudaRoot"
    $configureArguments += "-DCMAKE_CUDA_COMPILER=$nvcc"
    Write-Host "CUDA Toolkit: $cudaRoot"
}

cmake @configureArguments
if ($LASTEXITCODE -ne 0) {
    throw "CMake configuration failed."
}

cmake --build $buildDirectory --config $Configuration --parallel
if ($LASTEXITCODE -ne 0) {
    throw "Build failed."
}

ctest --test-dir $buildDirectory -C $Configuration --output-on-failure
if ($LASTEXITCODE -ne 0) {
    throw "Tests failed."
}

Write-Host "Built: $(Join-Path $projectRoot 'dist\BetterAEGlass.aex')"
