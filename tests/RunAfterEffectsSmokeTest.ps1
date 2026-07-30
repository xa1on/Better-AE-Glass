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
