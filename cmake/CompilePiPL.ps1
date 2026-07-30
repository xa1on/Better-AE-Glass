param(
    [Parameter(Mandatory = $true)]
    [string]$SdkRoot,

    [Parameter(Mandatory = $true)]
    [string]$InputFile,

    [Parameter(Mandatory = $true)]
    [string]$OutputFile,

    [int]$EnableGpu = 0
)

$ErrorActionPreference = "Stop"

$compiler = Get-Command cl.exe -ErrorAction SilentlyContinue
if (-not $compiler) {
    throw "cl.exe was not found. Run the build from a Visual Studio Developer PowerShell."
}

$headers = Join-Path $SdkRoot "Examples\Headers"
$piplTool = Join-Path $SdkRoot "Examples\Resources\PiPLTool.exe"
$outputDirectory = Split-Path -Parent $OutputFile
$baseName = [System.IO.Path]::GetFileNameWithoutExtension($InputFile)
$temporaryRoot = [System.IO.Path]::GetTempPath()
$temporaryDirectory = Join-Path $temporaryRoot "better-ae-glass-pipl-$PID"
$preprocessedResource = Join-Path $temporaryDirectory "$baseName.rr"
$compiledResource = Join-Path $temporaryDirectory "$baseName.rrc"

New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
New-Item -ItemType Directory -Force -Path $temporaryDirectory | Out-Null

$gpuDefinition = if ($EnableGpu) { "/DBETTER_GLASS_ENABLE_GPU" } else { $null }
$firstPass = @(
    "/nologo",
    "/I$headers",
    "/EP",
    $gpuDefinition,
    $InputFile
) | Where-Object { $_ }

try {
    & $compiler.Source @firstPass |
        Set-Content -LiteralPath $preprocessedResource -Encoding Ascii
    if ($LASTEXITCODE -ne 0) {
        throw "PiPL preprocessing failed with exit code $LASTEXITCODE."
    }

    & $piplTool $preprocessedResource $compiledResource
    if ($LASTEXITCODE -ne 0) {
        throw "PiPLTool failed with exit code $LASTEXITCODE."
    }

    & $compiler.Source /nologo /DMSWindows /EP $compiledResource |
        Set-Content -LiteralPath $OutputFile -Encoding Ascii
    if ($LASTEXITCODE -ne 0) {
        throw "PiPL resource generation failed with exit code $LASTEXITCODE."
    }
}
finally {
    $resolvedTemporaryRoot = [System.IO.Path]::GetFullPath($temporaryRoot)
    $resolvedTemporaryDirectory = [System.IO.Path]::GetFullPath($temporaryDirectory)
    if ($resolvedTemporaryDirectory.StartsWith(
        $resolvedTemporaryRoot + [System.IO.Path]::DirectorySeparatorChar,
        [System.StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $resolvedTemporaryDirectory -Recurse -Force -ErrorAction SilentlyContinue
    }
}
