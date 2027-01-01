# SPDX-License-Identifier: MIT
param(
    [string]$VSInclude = "$PSScriptRoot/../../.venv/Lib/site-packages/vapoursynth/include",
    [string]$VulkanInclude = "$env:VULKAN_SDK/Include",
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$OutputDir = "$PSScriptRoot/../../build/ort/m7-vs"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not $CudaRoot) { throw 'Provide -CudaRoot or set CUDA_PATH.' }
if (-not (Test-Path "$VSInclude/VSVulkan4.h")) { throw 'Provide -VSInclude for the VapourSynth R83 headers.' }
if (-not (Test-Path "$VulkanInclude/vulkan/vulkan_core.h")) { throw 'Provide -VulkanInclude for Vulkan 1.4 headers.' }
$headers = (Resolve-Path -LiteralPath $VSInclude).Path
$vulkan = (Resolve-Path -LiteralPath $VulkanInclude).Path
$cuda = (Resolve-Path -LiteralPath $CudaRoot).Path
$build = (New-Item -ItemType Directory -Force -Path $OutputDir).FullName
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64 build tools are required.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=amd64 -host_arch=amd64' | Out-Null
Push-Location -LiteralPath $build
try {
    & cl.exe /nologo /std:c++17 /utf-8 /EHsc /O2 /MT /LD /W4 /external:W0 `
        "/external:I$headers" "/external:I$vulkan" "/external:I$cuda/include" `
        "$PSScriptRoot/../../native/ort_vs_gpu/bridge.cpp" "$cuda/lib/x64/cuda.lib" /Fe:rsb_vs_gpu.dll /link /Brepro
    if ($LASTEXITCODE) { throw 'R83 CUDA bridge build failed.' }
} finally {
    Pop-Location
}
