# SPDX-License-Identifier: MIT
# Compare the M4 CUBINs against reference/fusion.cu without ORT or TensorRT.
param([string]$CudaRoot = $env:CUDA_PATH,
      [string]$BuildRoot = (Join-Path $PSScriptRoot '../../build/triton-warp'))

$ErrorActionPreference = 'Stop'
if (-not $CudaRoot) { throw 'Provide -CudaRoot or set CUDA_PATH.' }
$nvcc = Join-Path $CudaRoot 'bin/nvcc.exe'
$build = (Resolve-Path -LiteralPath (Join-Path $BuildRoot 'm4')).Path
foreach ($file in 'fusion_info.h', 'stage8.cubin', 'flow8.cubin', 'flow4.cubin', 'coarse8.cubin', 'coarse4.cubin',
                  'blend1.cubin', 'stage16.cubin', 'stage32.cubin', 'flow16first.cubin', 'flow16next.cubin',
                  'flow32first.cubin', 'coarse16to8.cubin', 'coarse32to16.cubin', 'dense8to4.cubin', 'dense4to1.cubin') {
    if (-not (Test-Path -LiteralPath (Join-Path $build $file))) { throw "Missing M4 AOT output: $file" }
}
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64 build tools are required.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=amd64 -host_arch=amd64' | Out-Null
Push-Location -LiteralPath $build
try {
    & $nvcc -O3 -arch=native -std=c++17 -DNOMINMAX '-Xcompiler=/MT,/utf-8' '-I.' `
        "$PSScriptRoot/test_fusion.cu" "$PSScriptRoot/reference/fusion.cu" -lcuda -o test_fusion.exe
    if ($LASTEXITCODE) { throw 'M4 fusion test compilation failed.' }
    & ./test_fusion.exe
    if ($LASTEXITCODE) { throw 'M4 fusion test failed.' }
} finally {
    Pop-Location
}
