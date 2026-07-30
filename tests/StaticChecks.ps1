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
    "scripts\CreateBetterAEGlass.jsx",
    "tests\BetterAEGlassCoreTests.cpp"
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
if ($implementation -match 'PF_ADD_LAYER') {
    throw "The effect must not expose or retain a layer-selector parameter."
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
    $core -notmatch 'theta_t' -or
    $activeImplementation -notmatch 'params\.splay') {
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
if ($activeImplementation -notmatch 'collectMaskShapeDescriptors' -or
    $activeImplementation -notmatch 'PF_MaskMode_ADD' -or
    $activeImplementation -notmatch 'smoothMin') {
    throw "Render-safe mask SDF collection or blob merging is incomplete."
}
$requiredControls = @(
    '"Light Angle"',
    '"Light Intensity"',
    '"Refraction"',
    '"Depth"',
    '"Dispersion"',
    '"Frost"',
    '"Splay"',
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
    '"Roundness"'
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
    $implementation -notmatch 'intersectRect\(backdrop_result\.max_result_rect,\s*extra->input->output_request\.rect\)') {
    throw "Expanded input checkouts must be clipped to the requested output extent."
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
if ($activeImplementation -match 'PF_OutFlag_PIX_INDEPENDENT') {
    throw "Neighbor-dependent rendering must not advertise pixel independence."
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
if ($activeImplementation -match 'PF_Cmd_SMART_RENDER_GPU' -or
    $activeImplementation -match 'PF_OutFlag2_SUPPORTS_GPU_RENDER_F32' -or
    $pipl -match 'BETTER_GLASS_ENABLE_GPU') {
    throw "The quarantined legacy GPU renderer must not be advertised by the active plug-in."
}

Write-Host "Static checks passed."
