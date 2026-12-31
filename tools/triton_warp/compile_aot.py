# SPDX-License-Identifier: MIT
"""Compile RGBH warp kernels offline. Requires Triton only on the build host."""

import argparse
import os
from pathlib import Path

BUILD = Path(__file__).resolve().parents[2] / "build" / "triton-warp"
DENSE_TYPES = ["*fp16"] * 4 + ["*fp32"] * 3 + ["*fp16", "*fp32"]


def configure_compiler():
    # Importing the JIT kernels can initialize Triton's cache paths.
    os.environ.setdefault("TRITON_HOME", str(BUILD / "home"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(BUILD / "cache"))


def compile_kernel(directory, sm, kernel, types, constants, name, binaries):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    types = types + ["i32", "i32"] + ["constexpr"] * len(constants)
    signature = dict(zip(kernel.arg_names, types, strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i, dtype in enumerate(types) if dtype.startswith("*")}
    options = {"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False, "sched4reg": True}
    src = ASTSource(kernel, signature=signature, attrs=attrs, constexprs=constants)
    compiled = triton.compile(src, target=GPUTarget("cuda", sm, 32), options=options)
    meta = compiled.metadata
    if meta.name != kernel.__name__ or meta.global_scratch_size or meta.profile_scratch_size:
        raise RuntimeError("Unexpected kernel symbol or scratch requirement; check the Triton launcher ABI.")
    path = directory / f"{name}.cubin"
    data = compiled.asm["cubin"]
    path.write_bytes(data)
    path.with_suffix(".ptx").write_text(compiled.asm["ptx"], encoding="utf-8")
    if binaries is not None:
        binaries.append(f"alignas(16) constexpr unsigned char {name}[] = {{")
        for offset in range(0, len(data), 32):
            binaries.append(",".join(map(str, data[offset:offset + 32])) + ",")
        binaries.append("};")
    print(f"Triton {triton.__version__} sm_{sm}: {path}")
    return meta.shared


def compile_aot(sm: int, planar: bool = False) -> None:
    configure_compiler()
    BUILD.mkdir(parents=True, exist_ok=True)
    from dense import dense

    block = 128
    header = [f"constexpr int targetSM = {sm}, tile = {block}, threads = 128;"]
    binaries = []
    for layout in (("dense", "planar") if planar else ("dense",)):
        shared = [0]
        for scale in (1, 2):
            constants = {"PREV": 2 * scale, "S": scale, "BLOCK": block, "PLANAR": layout == "planar"}
            shared.append(compile_kernel(BUILD, sm, dense, DENSE_TYPES, constants, f"{layout}{scale}",
                                         binaries if planar else None))
        name = "planarSharedBytes" if layout == "planar" else "sharedBytes"
        header.append(f"constexpr unsigned {name}[] = {{{', '.join(map(str, shared))}}};")
    if planar:
        (BUILD / "kernel_data.h").write_text("\n".join(binaries) + "\n", encoding="utf-8")
    (BUILD / "kernel_info.h").write_text("\n".join(header) + "\n", encoding="utf-8")


def compile_fusion(sm):
    configure_compiler()
    from coarse import coarse, update_flow
    from dense import dense
    from ends import blend, stage

    directory = BUILD / "m4"
    directory.mkdir(parents=True, exist_ok=True)
    block = 128
    header = [f"constexpr int fusionSM = {sm}, fusionTile = {block}, fusionThreads = 128;"]
    binaries = []
    rgb = ["*fp16", "*fp16"]

    def emit(kernel, name, types, **constants):
        constants["BLOCK"] = block
        shared = compile_kernel(directory, sm, kernel, types, constants, name, binaries)
        header.append(f"constexpr unsigned {name}Shared = {shared};")

    # A full flow is independent of the following downsample. Reuse flow4
    # for both FP32 and HWC8 packing, and the 16->8 pack after either update.
    for name, prev, first in (("flow8", 8, True), ("flow4", 8, False), ("flow16first", 16, True),
                              ("flow16next", 16, False), ("flow32first", 32, True)):
        emit(update_flow, name, ["*fp32"] * 3, PREV=prev, FIRST=first)
    for name, prev, scale in (("coarse8", 8, 8), ("coarse4", 8, 4),
                              ("coarse16to8", 16, 8), ("coarse32to16", 32, 16)):
        emit(coarse, name, rgb + ["*fp32"] * 6, PREV=prev, S=scale)
    for prev, scale in ((8, 4), (4, 1)):
        emit(dense, f"dense{prev}to{scale}", DENSE_TYPES, PREV=prev, S=scale, PLANAR=False)
    for scale in (8, 16, 32):
        emit(stage, f"stage{scale}", rgb + ["*fp32"] * 4, S=scale)
    emit(blend, "blend1", rgb + ["*fp32", "*fp32", "*fp16"])
    (directory / "fusion_info.h").write_text("\n".join(header) + "\n", encoding="utf-8")
    (directory / "fusion_data.h").write_text("\n".join(binaries) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sm", type=int, default=89, help="CUDA compute capability, e.g. 89 for Ada.")
    parser.add_argument("--output-root", type=Path, default=BUILD, help="AOT headers, kernels and cache directory.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--planar", action="store_true", help="Also compile NCHW and embed both layouts for ORT.")
    mode.add_argument("--fusion", action="store_true", help="Build only the additional coarse012 kernels in m4/.")
    args = parser.parse_args()
    BUILD = args.output_root.resolve()
    if args.fusion:
        compile_fusion(args.sm)
    else:
        compile_aot(args.sm, args.planar)
