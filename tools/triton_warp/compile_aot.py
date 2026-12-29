# SPDX-License-Identifier: MIT
"""Compile both dense warp scales offline. Requires Triton only on the build host."""

import argparse
import os
from pathlib import Path

BUILD = Path(__file__).resolve().parents[2] / "build" / "triton-warp"


def compile_aot(sm: int) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_HOME", str(BUILD / "home"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(BUILD / "cache"))
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from dense import dense

    block, warps = 128, 4
    # Seven inputs, two outputs, runtime height/width and two compile-time parameters.
    types = ["*fp16"] * 4 + ["*fp32"] * 3 + ["*fp16", "*fp32", "i32", "i32", "constexpr", "constexpr"]
    signature = dict(zip(dense.arg_names, types, strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(9)}
    options = {"num_warps": warps, "num_stages": 1, "enable_fp_fusion": False, "sched4reg": True}
    header = [f"constexpr int targetSM = {sm}, tile = {block}, threads = {32 * warps};",
              "constexpr unsigned sharedBytes[] = {0,"]
    for scale in (1, 2):
        src = ASTSource(dense, signature=signature, attrs=attrs, constexprs={"S": scale, "BLOCK": block})
        compiled = triton.compile(src, target=GPUTarget("cuda", sm, 32), options=options)
        meta = compiled.metadata
        if meta.name != "dense" or meta.global_scratch_size or meta.profile_scratch_size:
            raise RuntimeError("Unexpected kernel symbol or scratch requirement; check the Triton launcher ABI.")
        path = BUILD / f"dense{scale}.cubin"
        path.write_bytes(compiled.asm["cubin"])
        path.with_suffix(".ptx").write_text(compiled.asm["ptx"], encoding="utf-8")
        header.append(f"    {meta.shared},")
        print(f"Triton {triton.__version__} sm_{sm}: {path}")
    header.append("};")
    (BUILD / "kernel_info.h").write_text("\n".join(header) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sm", type=int, default=89, help="CUDA compute capability, e.g. 89 for Ada.")
    compile_aot(parser.parse_args().sm)
