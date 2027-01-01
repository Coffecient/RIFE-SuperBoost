# SPDX-License-Identifier: MIT
# Optional TensorRT 10 adapter. Use the same --planar AOT build as the ORT CUDA op.
param(
    [string]$TensorRTRoot = $env:TENSORRT_ROOT,
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$OutputDir,
    [switch]$Fusion,
    [string]$BuildRoot = (Join-Path $PSScriptRoot '../../build/triton-warp')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not $CudaRoot) { throw 'Provide -CudaRoot or set CUDA_PATH.' }
if (-not $TensorRTRoot) { $TensorRTRoot = Join-Path $PSScriptRoot '../../.dep/tensorrt/cu13/TensorRT-10.16.1.11' }
$sdk = (Resolve-Path -LiteralPath $TensorRTRoot).Path
$cuda = (Resolve-Path -LiteralPath $CudaRoot).Path
$build = (Resolve-Path -LiteralPath $BuildRoot).Path
foreach ($file in 'kernel_info.h', 'kernel_data.h') {
    if (-not (Test-Path -LiteralPath (Join-Path $build $file))) { throw 'Run compile_aot.py --planar first.' }
}
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64 build tools are required.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=amd64 -host_arch=amd64' | Out-Null
$defines = @()
if ($Fusion) {
    $extra = Join-Path $build 'm4'
    foreach ($file in 'fusion_info.h', 'fusion_data.h') {
        if (-not (Test-Path -LiteralPath (Join-Path $extra $file))) { throw 'Run compile_aot.py --fusion first.' }
    }
    $defines += '/DRSB_FULL_FUSION', "/I$extra"
    if (-not $OutputDir) { $OutputDir = $extra }
}
if (-not $OutputDir) { $OutputDir = $build }
$outputPath = (New-Item -ItemType Directory -Force -Path $OutputDir).FullName
Push-Location -LiteralPath $outputPath
try {
    & cl.exe /nologo /std:c++17 /utf-8 /EHsc /O2 /MT /LD /W4 @defines "/I$build" /external:W0 `
        "/external:I$sdk/include" "/external:I$cuda/include" "$PSScriptRoot/../../native/trt_warp/trt_warp.cpp" `
        "$sdk/lib/nvinfer_10.lib" "$cuda/lib/x64/cuda.lib" /Fe:rsb_trt_warp.dll /link /Brepro
    if ($LASTEXITCODE) { throw 'TensorRT warp plugin build failed.' }
} finally {
    Pop-Location
}
