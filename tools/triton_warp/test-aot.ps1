# SPDX-License-Identifier: MIT
# Standalone driver-API test after running compile_aot.py. No TensorRT linkage.
param([string]$CudaRoot = $env:CUDA_PATH, [switch]$Planar, [string]$OrtInclude,
      [string]$BuildRoot = (Join-Path $PSScriptRoot '../../build/triton-warp'))

$ErrorActionPreference = 'Stop'
if (-not $CudaRoot) { throw 'Provide -CudaRoot or set CUDA_PATH.' }
$nvcc = Join-Path $CudaRoot 'bin/nvcc.exe'
$build = (Resolve-Path -LiteralPath $BuildRoot).Path
$defines = @()
if ($Planar -or $OrtInclude) {
    $defines += '-DRSB_CHECK_PLANAR'
    if (-not (Test-Path -LiteralPath (Join-Path $build 'kernel_data.h'))) { throw 'Compile with --planar first.' }
}
if ($OrtInclude) { $OrtInclude = (Resolve-Path -LiteralPath $OrtInclude).Path }
foreach ($file in 'dense1.cubin', 'dense2.cubin', 'kernel_info.h') {
    if (-not (Test-Path -LiteralPath (Join-Path $build $file))) { throw 'Run compile_aot.py first.' }
}
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64 build tools are required.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=amd64 -host_arch=amd64' | Out-Null
Push-Location -LiteralPath $build
try {
    & $nvcc -O3 -arch=native -std=c++17 -DNOMINMAX @defines '-Xcompiler=/MT,/utf-8' '-I.' `
        "$PSScriptRoot/test_aot.cu" "$PSScriptRoot/reference/fusion.cu" -lcuda -o test_aot.exe
    if ($LASTEXITCODE) { throw 'AOT test compilation failed.' }
    & ./test_aot.exe
    if ($LASTEXITCODE) { throw 'AOT test failed.' }
    if ($OrtInclude) {
        & cl.exe /nologo /std:c++17 /utf-8 /EHsc /O2 /MT /LD /I. "/I$OrtInclude" "/I$CudaRoot/include" `
            "$PSScriptRoot/ort_warp.cpp" "$CudaRoot/lib/x64/cuda.lib" /Fe:rsb_ort_warp.dll
        if ($LASTEXITCODE) { throw 'ORT custom operator build failed.' }
    }
} finally {
    Pop-Location
}
