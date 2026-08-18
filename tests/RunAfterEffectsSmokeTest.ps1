param(
    [string]$PluginPath = "",
    [string]$AfterEffectsRoot = "",
    [string]$MediaCoreRoot = "C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore",
    [int]$TimeoutSeconds = 120
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $PluginPath) {
    $PluginPath = Join-Path $projectRoot "dist\BetterAEGlass.aex"
}
$PluginPath = [System.IO.Path]::GetFullPath($PluginPath)
if (-not (Test-Path -LiteralPath $PluginPath)) {
    throw "Plug-in does not exist: $PluginPath"
}

if (-not $AfterEffectsRoot) {
    $afterEffectsInstall = Get-ChildItem `
        -LiteralPath "C:\Program Files\Adobe" `
        -Directory `
        -Filter "Adobe After Effects *" `
        -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending |
        Select-Object -First 1
    if ($afterEffectsInstall) {
        $AfterEffectsRoot = Join-Path $afterEffectsInstall.FullName "Support Files"
    }
}
if (-not $AfterEffectsRoot) {
    throw "After Effects was not found. Pass -AfterEffectsRoot explicitly."
}
$afterFxConsole = Join-Path $AfterEffectsRoot "AfterFX.com"
$testScript = Join-Path $projectRoot "tests\AfterEffectsSmokeTest.jsx"
$outputFolder = Join-Path $projectRoot "test-output"
$resultFile = Join-Path $outputFolder "smoke-result.txt"
$pendingResultFile = Join-Path $outputFolder "smoke-result.pending"
$imageFile = Join-Path $outputFolder "better-ae-glass-smoke.png"
$quarterImageFile = Join-Path $outputFolder "better-ae-glass-smoke-quarter.png"
$cpuImageFile = Join-Path $outputFolder "better-ae-glass-smoke-cpu.png"
$stressImageFile = Join-Path $outputFolder "better-ae-glass-smoke-gpu-stress.png"
$textBaselineImageFile = Join-Path $outputFolder "better-ae-glass-text-baseline.png"
$textGpuImageFile = Join-Path $outputFolder "better-ae-glass-text-gpu.png"
$textCpuImageFile = Join-Path $outputFolder "better-ae-glass-text-cpu.png"
$pluginHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $PluginPath).Hash.Substring(0, 12)
$installDirectory = Join-Path $MediaCoreRoot "BetterAEGlassDev-$pluginHash"
$installedPlugin = Join-Path $installDirectory "BetterAEGlass.aex"

if (-not (Test-Path -LiteralPath $afterFxConsole)) {
    throw "AfterFX.com was not found: $afterFxConsole"
}
if (Get-Process -Name AfterFX -ErrorAction SilentlyContinue) {
    throw "Close After Effects before running the smoke test."
}
$copyPlugin = $true
if (Test-Path -LiteralPath $installedPlugin) {
    $installedHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $installedPlugin).Hash
    $sourceHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $PluginPath).Hash
    if ($installedHash -ne $sourceHash) {
        throw "Refusing to overwrite a different development plug-in: $installedPlugin"
    }
    $copyPlugin = $false
}

New-Item -ItemType Directory -Force -Path $outputFolder | Out-Null
Remove-Item -LiteralPath $resultFile -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $pendingResultFile -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $imageFile -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $quarterImageFile -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $cpuImageFile -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $stressImageFile -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $textBaselineImageFile -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $textGpuImageFile -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $textCpuImageFile -Force -ErrorAction SilentlyContinue

try {
    New-Item -ItemType Directory -Force -Path $installDirectory | Out-Null
    if ($copyPlugin) {
        Copy-Item -LiteralPath $PluginPath -Destination $installedPlugin
    }

    Start-Process `
        -FilePath $afterFxConsole `
        -ArgumentList @("-r", "`"$testScript`"") `
        -WindowStyle Hidden | Out-Null

    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ((-not (Test-Path -LiteralPath $resultFile)) -or
           (Get-Item -LiteralPath $resultFile).Length -eq 0) {
        if ([DateTime]::UtcNow -ge $deadline) {
            throw "After Effects smoke test timed out after $TimeoutSeconds seconds."
        }
        Start-Sleep -Milliseconds 500
    }

    [string]$result = Get-Content -Raw -LiteralPath $resultFile
    Write-Host $result
    if ([string]::IsNullOrWhiteSpace($result) -or -not $result.StartsWith("PASS")) {
        throw "After Effects reported a smoke-test failure."
    }
    if (-not (Test-Path -LiteralPath $imageFile)) {
        throw "After Effects did not produce the expected PNG."
    }
    if (-not (Test-Path -LiteralPath $quarterImageFile)) {
        throw "After Effects did not produce the quarter-resolution PNG."
    }
    if (-not (Test-Path -LiteralPath $cpuImageFile)) {
        throw "After Effects did not produce the CPU reference PNG."
    }
    if (-not (Test-Path -LiteralPath $stressImageFile)) {
        throw "After Effects did not produce the GPU stress PNG."
    }
    if (-not (Test-Path -LiteralPath $textBaselineImageFile) -or
        -not (Test-Path -LiteralPath $textGpuImageFile) -or
        -not (Test-Path -LiteralPath $textCpuImageFile)) {
        throw "After Effects did not produce the cropped-text regression PNGs."
    }

    Add-Type -AssemblyName System.Drawing
    $fullBitmap = [System.Drawing.Bitmap]::new($imageFile)
    $quarterBitmap = [System.Drawing.Bitmap]::new($quarterImageFile)
    $cpuBitmap = [System.Drawing.Bitmap]::new($cpuImageFile)
    $stressBitmap = [System.Drawing.Bitmap]::new($stressImageFile)
    $textBaselineBitmap = [System.Drawing.Bitmap]::new($textBaselineImageFile)
    $textGpuBitmap = [System.Drawing.Bitmap]::new($textGpuImageFile)
    $textCpuBitmap = [System.Drawing.Bitmap]::new($textCpuImageFile)
    $resizedBitmap = $null
    try {
        if ($fullBitmap.Width -ne 1920 -or $fullBitmap.Height -ne 1080 -or
            $quarterBitmap.Width -ne 480 -or $quarterBitmap.Height -ne 270 -or
            $cpuBitmap.Width -ne 1920 -or $cpuBitmap.Height -ne 1080 -or
            $stressBitmap.Width -ne 1920 -or $stressBitmap.Height -ne 1080 -or
            $textBaselineBitmap.Width -ne 960 -or $textBaselineBitmap.Height -ne 540 -or
            $textGpuBitmap.Width -ne 960 -or $textGpuBitmap.Height -ne 540 -or
            $textCpuBitmap.Width -ne 960 -or $textCpuBitmap.Height -ne 540) {
            throw "After Effects returned unexpected full/quarter frame dimensions."
        }
        $resizedBitmap = [System.Drawing.Bitmap]::new(
            $fullBitmap.Width,
            $fullBitmap.Height,
            [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
        $graphics = [System.Drawing.Graphics]::FromImage($resizedBitmap)
        try {
            $graphics.InterpolationMode =
                [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
            $graphics.PixelOffsetMode =
                [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
            $graphics.DrawImage(
                $quarterBitmap,
                0,
                0,
                $fullBitmap.Width,
                $fullBitmap.Height)
        }
        finally {
            $graphics.Dispose()
        }

        [double]$absoluteDifference = 0.0
        [int]$sampleCount = 0
        for ($y = 2; $y -lt $fullBitmap.Height - 2; $y += 4) {
            for ($x = 2; $x -lt $fullBitmap.Width - 2; $x += 4) {
                $fullPixel = $fullBitmap.GetPixel($x, $y)
                $quarterPixel = $resizedBitmap.GetPixel($x, $y)
                $absoluteDifference += [Math]::Abs($fullPixel.R - $quarterPixel.R)
                $absoluteDifference += [Math]::Abs($fullPixel.G - $quarterPixel.G)
                $absoluteDifference += [Math]::Abs($fullPixel.B - $quarterPixel.B)
                $sampleCount += 3
            }
        }
        $meanDifference = $absoluteDifference / (255.0 * $sampleCount)
        Write-Host ("Full/quarter mean RGB difference: {0:N4}" -f $meanDifference)
        if ($meanDifference -gt 0.04) {
            throw ("Resolution parity exceeded the 0.04 mean RGB tolerance: {0:N4}" -f $meanDifference)
        }

        $absoluteDifference = 0.0
        $sampleCount = 0
        for ($y = 2; $y -lt $fullBitmap.Height - 2; $y += 4) {
            for ($x = 2; $x -lt $fullBitmap.Width - 2; $x += 4) {
                $gpuPixel = $fullBitmap.GetPixel($x, $y)
                $cpuPixel = $cpuBitmap.GetPixel($x, $y)
                $absoluteDifference += [Math]::Abs($gpuPixel.R - $cpuPixel.R)
                $absoluteDifference += [Math]::Abs($gpuPixel.G - $cpuPixel.G)
                $absoluteDifference += [Math]::Abs($gpuPixel.B - $cpuPixel.B)
                $sampleCount += 3
            }
        }
        $cpuGpuDifference = $absoluteDifference / (255.0 * $sampleCount)
        Write-Host ("CPU/GPU mean RGB difference: {0:N4}" -f $cpuGpuDifference)
        if ($cpuGpuDifference -gt 0.04) {
            throw ("CPU/GPU parity exceeded the 0.04 mean RGB tolerance: {0:N4}" -f $cpuGpuDifference)
        }

        # The text baseline is near y=225. Differences in this lower band can
        # only come from an invalid extension of the tightly cropped matte.
        foreach ($textRender in @(
            @{ Name = "GPU"; Bitmap = $textGpuBitmap },
            @{ Name = "CPU"; Bitmap = $textCpuBitmap })) {
            [double]$textExteriorDifference = 0.0
            [int]$textExteriorSamples = 0
            for ($y = 390; $y -lt 530; $y += 2) {
                for ($x = 10; $x -lt 950; $x += 2) {
                    $baselinePixel = $textBaselineBitmap.GetPixel($x, $y)
                    $renderedPixel = $textRender.Bitmap.GetPixel($x, $y)
                    $textExteriorDifference += [Math]::Abs($baselinePixel.R - $renderedPixel.R)
                    $textExteriorDifference += [Math]::Abs($baselinePixel.G - $renderedPixel.G)
                    $textExteriorDifference += [Math]::Abs($baselinePixel.B - $renderedPixel.B)
                    $textExteriorSamples += 3
                }
            }
            $textExteriorMean =
                $textExteriorDifference / (255.0 * $textExteriorSamples)
            Write-Host ("Cropped-text {0} exterior mean RGB difference: {1:N5}" -f
                $textRender.Name, $textExteriorMean)
            if ($textExteriorMean -gt 0.002) {
                throw ("Cropped-text {0} matte leaked beyond its bounds: {1:N5}" -f
                    $textRender.Name, $textExteriorMean)
            }
        }
    }
    finally {
        if ($resizedBitmap) {
            $resizedBitmap.Dispose()
        }
        $textCpuBitmap.Dispose()
        $textGpuBitmap.Dispose()
        $textBaselineBitmap.Dispose()
        $stressBitmap.Dispose()
        $cpuBitmap.Dispose()
        $quarterBitmap.Dispose()
        $fullBitmap.Dispose()
    }
}
finally {
    $quitDeadline = [DateTime]::UtcNow.AddSeconds(30)
    while ((Get-Process -Name AfterFX -ErrorAction SilentlyContinue) -and
           [DateTime]::UtcNow -lt $quitDeadline) {
        Start-Sleep -Milliseconds 250
    }

    if (-not (Get-Process -Name AfterFX -ErrorAction SilentlyContinue)) {
        Remove-Item -LiteralPath $installedPlugin -Force -ErrorAction SilentlyContinue
        if ((Test-Path -LiteralPath $installDirectory) -and
            -not (Get-ChildItem -LiteralPath $installDirectory -Force)) {
            Remove-Item -LiteralPath $installDirectory -Force -ErrorAction SilentlyContinue
        }
    } else {
        Write-Warning "After Effects is still running; the temporary test plug-in was left in place."
    }
}
