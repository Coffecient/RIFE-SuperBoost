# SPDX-License-Identifier: MIT
# Standalone regression test; only MSVC, CUDA and a local NVIDIA GPU are needed.
param([string]$CudaRoot = $env:CUDA_PATH)

$ErrorActionPreference = 'Stop'
if (-not $CudaRoot) { throw 'Provide -CudaRoot or set CUDA_PATH.' }
$nvcc = Join-Path $CudaRoot 'bin/nvcc.exe'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64 build tools are required.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=amd64 -host_arch=amd64' | Out-Null

$build = Join-Path $PSScriptRoot '../build/test-fusion'
New-Item -ItemType Directory -Path $build -Force | Out-Null
Push-Location -LiteralPath $build
try {
    & $nvcc -O3 -arch=native -std=c++17 -DNOMINMAX '-Xcompiler=/MT,/utf-8' "$PSScriptRoot/test_fusion.cu" -o test_fusion.exe
    if ($LASTEXITCODE) { throw 'CUDA fusion test compilation failed.' }
    & ./test_fusion.exe
    if ($LASTEXITCODE) { throw 'CUDA fusion regression failed.' }
} finally {
    Pop-Location
}
