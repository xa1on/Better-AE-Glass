$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$requiredFiles = @(
    "CMakeLists.txt",
    "src\BetterAEGlass.h",
    "src\BetterAEGlass.cpp",
    "src\BetterAEGlassCore.h",
    "src\BetterAEGlassPiPL.r",
    "src\gpu\BetterAEGlassCuda.cu",
    "src\gpu\BetterAEGlassMetal.mm",
    "src\gpu\BetterAEGlassMetalKernel.h",
    "tests\BetterAEGlassCoreTests.cpp",
    "tests\BetterAEGlassCudaTests.cpp"
)

foreach ($relativePath in $requiredFiles) {
    $path = Join-Path $projectRoot $relativePath
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required file is missing: $relativePath"
    }
}

$header = Get-Content -Raw -LiteralPath (Join-Path $projectRoot "src\BetterAEGlass.h")
$implementation = Get-Content -Raw -LiteralPath (Join-Path $projectRoot "src\BetterAEGlass.cpp")
$core = Get-Content -Raw -LiteralPath (Join-Path $projectRoot "src\BetterAEGlassCore.h")
$gpuHost = Get-Content -Raw -LiteralPath (Join-Path $projectRoot "src\gpu\BetterAEGlassGpu.cpp")
$cuda = Get-Content -Raw -LiteralPath (Join-Path $projectRoot "src\gpu\BetterAEGlassCuda.cu")
$activeImplementation = [regex]::Replace(
    $implementation,
    '(?s)#if 0.*?#endif',
    '')
$pipl = Get-Content -Raw -LiteralPath (Join-Path $projectRoot "src\BetterAEGlassPiPL.r")

$matchName = [regex]::Match($header, '#define GLASS_MATCH_NAME "([^"]+)"').Groups[1].Value
if (-not $matchName) {
    throw "GLASS_MATCH_NAME was not found."
}
if ($pipl -notmatch [regex]::Escape($matchName)) {
    throw "PiPL and runtime match names differ."
}
$buildVersion = [regex]::Match(
    $header,
    '#define GLASS_BUILD_VERSION (\d+)').Groups[1].Value
if (-not $buildVersion -or
    $pipl -notmatch [regex]::Escape(
        "PF_VERSION(1, 0, 0, PF_Stage_DEVELOP, $buildVersion)")) {
    throw "PiPL and runtime effect versions differ."
}

$requiredCommands = @(
    "PF_Cmd_GLOBAL_SETUP",
    "PF_Cmd_PARAMS_SETUP",
    "PF_Cmd_SMART_PRE_RENDER",
    "PF_Cmd_SMART_RENDER"
)
foreach ($command in $requiredCommands) {
    if ($implementation -notmatch [regex]::Escape($command)) {
        throw "Missing effect command handler: $command"
    }
}

$pixelFormats = @(
    "PF_PixelFormat_ARGB32",
    "PF_PixelFormat_ARGB64",
    "PF_PixelFormat_ARGB128"
)
foreach ($format in $pixelFormats) {
    if ($implementation -notmatch [regex]::Escape($format)) {
        throw "Missing CPU pixel format: $format"
    }
}

if ($implementation -notmatch 'AEGP_LayerFlag_ADJUSTMENT_LAYER') {
    throw "Automatic adjustment-layer activation is missing."
}
if ($activeImplementation -notmatch 'PF_LayerDefault_MYSELF' -or
    $activeImplementation -notmatch 'GLASS_MATTE_SOURCE' -or
    $activeImplementation -notmatch 'GLASS_MATTE_ACTIVE') {
    throw "The glass shape layer dependency is missing."
}
if ($activeImplementation -match 'AEGP_DuplicateLayer' -or
    $activeImplementation -match 'AEGP_DeleteLayer' -or
    $activeImplementation -match 'AEGP_SetLayerName' -or
    $activeImplementation -match 'AEGP_RenderAndCheckoutLayerFrame') {
    throw "The active render path must not mutate or retain project layers."
}
if ($activeImplementation -notmatch 'PF_NumPaths' -or
    $activeImplementation -notmatch 'PF_CheckoutPath' -or
    $activeImplementation -notmatch 'PF_CheckinPath' -or
    $activeImplementation -notmatch 'if \(!path\)' -or
    $activeImplementation -notmatch 'PF_OutFlag2_DEPENDS_ON_UNREFERENCED_MASKS' -or
    $activeImplementation -notmatch 'signed_distance' -or
    $activeImplementation -notmatch 'liquidGlassEdgeFactor' -or
    $core -notmatch 'theta_i' -or
    $core -notmatch 'theta_t') {
    throw "The read-only analytic edge field is incomplete."
}
if ($activeImplementation -notmatch '0\.05f \*.*canvas_height' -or
    $activeImplementation -notmatch 'red_ray_scale' -or
    $activeImplementation -notmatch 'blue_ray_scale') {
    throw "Reference-scale refraction and RGB ray dispersion are incomplete."
}
if ($activeImplementation -notmatch 'buildCleanGaussianBlur' -or
    $activeImplementation -notmatch 'sigma' -or
    $activeImplementation -notmatch 'weight_sum') {
    throw "Frost must use the normalized separable Gaussian blur path."
}
if ($activeImplementation -match 'frost_whitening' -or
    $activeImplementation -match 'frostSample') {
    throw "Frost must not use whitening, bloom, or the retired per-pixel sampler."
}
if ($activeImplementation -notmatch 'srgbToLch' -or
    $activeImplementation -notmatch 'lchToSrgb' -or
    $activeImplementation -notmatch 'glare_farside' -or
    $activeImplementation -notmatch 'normal_response' -or
    $activeImplementation -notmatch 'antialias_width') {
    throw "Reference LCH glare or SDF anti-aliasing is incomplete."
}
if ($activeImplementation -notmatch 'normal_step = 1\.5f' -or
    $activeImplementation -notmatch 'sobel_scale' -or
    $cuda -notmatch 'normal_step = 1\.5f' -or
    $cuda -notmatch 'sobel_scale') {
    throw "CPU/CUDA raster-normal smoothing is incomplete."
}
if (($activeImplementation |
        Select-String -AllMatches -Pattern '1000000').Matches.Count -lt 8) {
    throw "One or more numeric controls still use a restrictive valid maximum."
}
if ($activeImplementation -notmatch 'collectMaskShapeDescriptors' -or
    $activeImplementation -notmatch 'PF_MaskMode_ADD') {
    throw "Render-safe mask SDF collection is incomplete."
}
if ($activeImplementation -notmatch 'buildAlphaDistanceField' -or
    $activeImplementation -notmatch 'buildSignedDistance' -or
    $activeImplementation -notmatch 'PF_OutFlag2_REVEALS_ZERO_ALPHA' -or
    $activeImplementation -notmatch 'value > 0\.0f' -or
    $core -notmatch 'distanceTransform1D') {
    throw "Arbitrary post-effect alpha geometry is incomplete."
}
$requiredControls = @(
    '"Light Angle"',
    '"Light Intensity"',
    '"Refraction"',
    '"Depth"',
    '"Dispersion"',
    '"Frost"',
    '"Magnify"',
    '"Effect Scale"',
    '"Rim Scale"'
)
foreach ($control in $requiredControls) {
    if ($activeImplementation -notmatch [regex]::Escape($control)) {
        throw "Missing simplified control: $control"
    }
}
$retiredControls = @(
    '"Edge Light"',
    '"Edge Softness"',
    '"Frost Radius"',
    '"Frost Tint"',
    '"Saturation"',
    '"Mix"',
    '"Opacity"',
    '"Roundness"',
    '"Splay"'
)
foreach ($control in $retiredControls) {
    if ($activeImplementation -match [regex]::Escape($control)) {
        throw "Retired control is still exposed: $control"
    }
}
if ($implementation -notmatch 'world_->origin_x' -or
    $implementation -notmatch 'world_->origin_y') {
    throw "SmartFX buffer origins must come from PF_EffectWorld."
}
if ($implementation -notmatch 'intersectRect\(backdrop_result\.result_rect,\s*extra->input->output_request\.rect\)' -or
    $implementation -match 'intersectRect\(backdrop_result\.max_result_rect,\s*extra->input->output_request\.rect\)' -or
    $implementation -notmatch 'matte_request\.rect') {
    throw "SmartFX result/max extents or full-frame matte checkout are incorrect."
}
if ($implementation -match 'mix\s*\(\s*source_color') {
    throw "Source RGB must not be mixed into the glass output."
}
if ($implementation -notmatch 'compositeGlassMatte') {
    throw "CPU renderer is missing alpha-only glass compositing."
}
if ($activeImplementation -notmatch 'PF_CHECKIN_PARAM') {
    throw "Parameter checkouts must be balanced by PF_CHECKIN_PARAM."
}
if ($activeImplementation -notmatch 'PF_OutFlag_PIX_INDEPENDENT') {
    throw "Smart rendering must advertise pixel independence for GPU dispatch."
}
if ($activeImplementation -notmatch 'PF_OutFlag2_SUPPORTS_THREADED_RENDERING') {
    throw "The PF-suite-only render path must advertise Multi-Frame Rendering."
}
if ($activeImplementation -match 'AEGP_GetLayerMaskedBounds' -or
    $activeImplementation -match 'AEGP_GetNewStreamRef' -or
    $activeImplementation -match 'AEGP_GetNewStreamValue') {
    throw "Smart rendering must not query non-thread-safe AEGP layer or stream state."
}
if ($activeImplementation -notmatch 'max_normal_response' -or
    $activeImplementation -notmatch 'max_ray_scale \*\s*max_normal_response') {
    throw "SmartFX refraction halo must include the preserved SDF normal magnitude."
}
if ($activeImplementation -notmatch '#if defined\(BETTER_GLASS_ENABLE_CUDA\)' -or
    $activeImplementation -notmatch 'PF_Cmd_SMART_RENDER_GPU' -or
    $activeImplementation -notmatch 'PF_OutFlag2_SUPPORTS_GPU_RENDER_F32' -or
    $pipl -notmatch 'BETTER_GLASS_ENABLE_GPU') {
    throw "Conditional CUDA lifecycle and PiPL capability metadata are incomplete."
}
if ($gpuHost -match 'kSourceCheckoutId' -or
    $cuda -match 'frostSample' -or
    $cuda -match 'frost_whitening' -or
    $cuda -match 'sourceAlpha') {
    throw "The retired alpha-derived or stochastic CUDA renderer is still present."
}
$requiredCudaParityFeatures = @(
    "analyticSceneSdf",
    "alphaSceneSdf",
    "seedAlphaDistanceKernel",
    "jumpFloodKernel",
    "liquidGlassEdgeFactor",
    "liquidGlassNormalResponse",
    "centeredMagnifyCoordinate",
    "gaussianHorizontalKernel",
    "gaussianVerticalKernel",
    "srgbToLch",
    "lchToSrgb",
    "glare_farside",
    "antialias_width"
)
foreach ($feature in $requiredCudaParityFeatures) {
    if ($cuda -notmatch [regex]::Escape($feature)) {
        throw "CUDA parity feature is missing: $feature"
    }
}
if ($cuda -notmatch 'alpha > 0\.0f' -or
    $cuda -notmatch 'coverage_state != 3u' -or
    $cuda -notmatch '\(\*alpha_state & 3u\) == 2u' -or
    $cuda -notmatch 'effectiveAlphaAtLocal' -or
    $cuda -notmatch 'invert_matte \? 1u : 2u' -or
    $activeImplementation -notmatch 'value > 0\.0f' -or
    $activeImplementation -notmatch 'buildSignedDistanceWithExterior') {
    throw "CUDA low-coverage or analytic fallback handling is incomplete."
}
if ($gpuHost -notmatch 'kBackdropCheckoutId = 1' -or
    $gpuHost -notmatch 'kMatteCheckoutId = 2' -or
    $gpuHost -notmatch 'LaunchBetterAEGlassAlphaDistanceCuda' -or
    $gpuHost -notmatch 'distance_memory_a') {
    throw "CUDA SmartFX lifecycle or alpha distance geometry is incomplete."
}
if ($gpuHost -notmatch 'AllocateDeviceMemory' -or
    $gpuHost -notmatch 'FreeDeviceMemory' -or
    $gpuHost -match 'cudaMalloc\s*\(' -or
    $gpuHost -match 'cudaSetDevice\s*\(') {
    throw "CUDA scratch memory/context handling must follow the AE GPU suite contract."
}
if ($activeImplementation -notmatch 'scaledCanvasDimension' -or
    $activeImplementation -notmatch 'requested_gpu_blur_radius' -or
    $cuda -notmatch '0\.75f \* res_scale') {
    throw "Preview-resolution scaling or oversized-frost GPU fallback is incomplete."
}
if ((Get-Content -Raw -LiteralPath (
        Join-Path $projectRoot "src\gpu\BetterAEGlassGpuShared.h")) -notmatch
        'kGlassGpuMaxBlurRadius = 512') {
    throw "CUDA frost radius does not match the 512-pixel range."
}

Write-Host "Static checks passed."
