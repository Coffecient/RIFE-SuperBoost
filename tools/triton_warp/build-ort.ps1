# SPDX-License-Identifier: MIT
# Build the ORT CUDA custom operator from the embedded --planar AOT kernels.
param(
    [Parameter(Mandatory)][string]$OrtInclude,
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$BuildRoot = (Join-Path $PSScriptRoot '../../build/triton-warp')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not $CudaRoot) { throw 'Provide -CudaRoot or set CUDA_PATH.' }
$cuda = (Resolve-Path -LiteralPath $CudaRoot).Path
$include = (Resolve-Path -LiteralPath $OrtInclude).Path
$build = (Resolve-Path -LiteralPath $BuildRoot).Path
foreach ($file in 'kernel_info.h', 'kernel_data.h') {
    if (-not (Test-Path -LiteralPath (Join-Path $build $file))) { throw 'Run compile_aot.py --planar first.' }
}
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64 build tools are required.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=amd64 -host_arch=amd64' | Out-Null
Push-Location -LiteralPath $build
try {
    & cl.exe /nologo /std:c++17 /utf-8 /EHsc /O2 /MT /LD /I. "/I$include" "/I$cuda/include" `
        "$PSScriptRoot/../../native/ort_warp/ort_warp.cpp" "$cuda/lib/x64/cuda.lib" /Fe:rsb_ort_warp.dll
    if ($LASTEXITCODE) { throw 'ORT custom operator build failed.' }
} finally {
    Pop-Location
}
