# SPDX-License-Identifier: MIT
# Standalone driver-API test after running compile_aot.py. No TensorRT linkage.
param([string]$CudaRoot = $env:CUDA_PATH)

$ErrorActionPreference = 'Stop'
if (-not $CudaRoot) { throw 'Provide -CudaRoot or set CUDA_PATH.' }
$nvcc = Join-Path $CudaRoot 'bin/nvcc.exe'
$build = Join-Path $PSScriptRoot '../../build/triton-warp'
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
    & $nvcc -O3 -arch=native -std=c++17 -DNOMINMAX '-Xcompiler=/MT,/utf-8' '-I.' `
        "$PSScriptRoot/test_aot.cu" "$PSScriptRoot/../../native/fusion.cu" -lcuda -o test_aot.exe
    if ($LASTEXITCODE) { throw 'AOT test compilation failed.' }
    & ./test_aot.exe
    if ($LASTEXITCODE) { throw 'AOT test failed.' }
} finally {
    Pop-Location
}
