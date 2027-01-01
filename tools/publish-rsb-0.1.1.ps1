#Requires -Version 7.1
param([switch]$DryRun)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$dist = Join-Path $PSScriptRoot '../dist'
$wheels = @(
    '0.1.1/rife_superboost_ort-0.1.1-py3-none-any.whl'
    '0.1.0/rife_superboost_model_4_25_lite-0.1.0-py3-none-any.whl'
    '0.1.0/rife_superboost_model_4_26-0.1.0-py3-none-any.whl'
    '0.1.0/rife_superboost_model_4_26_scale8-0.1.0-py3-none-any.whl'
    '0.1.0/rsb_tensorrt_cu13-0.1.0-py3-none-win_amd64.whl'
    '0.1.1/rsb-0.1.1-py3-none-any.whl'
)

# Check the entire batch before publishing the first file.
$paths = foreach ($wheel in $wheels) {
    $file = Get-Item -LiteralPath (Join-Path $dist $wheel)
    $manifest = Get-Content -LiteralPath (Join-Path $file.DirectoryName 'SHA256SUMS.txt')
    $hash = (Get-FileHash -LiteralPath $file.FullName).Hash
    if ($manifest -notcontains "$hash  $($file.Name)") {
        throw "SHA256 mismatch: $wheel"
    }
    $file.FullName
}

$options = @('--no-config', '--publish-url', 'https://upload.pypi.org/legacy/',
             '--check-url', 'https://pypi.org/simple/')
if ($DryRun) { $options += '--dry-run' }
$prompted = -not $DryRun -and -not $env:UV_PUBLISH_TOKEN
try {
    if ($prompted) {
        $env:UV_PUBLISH_TOKEN = Read-Host 'PyPI account API token' -MaskInput
        if (-not $env:UV_PUBLISH_TOKEN) { throw 'No token provided.' }
    }
    foreach ($path in $paths) {
        $limited = $false
        uv publish @options $path 2>&1 | ForEach-Object {
            if ("$_" -match '429|Too many new projects created') { $limited = $true }
            Write-Host $_
        }
        if ($LASTEXITCODE -ne 0) {
            if ($limited) {
                Write-Warning 'PyPI rate limit reached. Retry after the limit resets; matching uploads are skipped.'
                exit 2
            }
            throw "uv publish failed for $path ($LASTEXITCODE)."
        }
    }
} finally {
    if ($prompted) { Remove-Item Env:UV_PUBLISH_TOKEN -ErrorAction SilentlyContinue }
}
