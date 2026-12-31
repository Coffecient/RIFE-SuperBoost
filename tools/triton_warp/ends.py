# SPDX-License-Identifier: MIT
"""First-stage input packing and final RGBH warp/blend for coarse012."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from dense import position, sample, shift


@triton.jit
def stage(a, b, fa, fb, time, packed, h, w, S: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(S == 8 or S == 16 or S == 32)
    x0 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.program_id(1)
    active = x0 < w // S
    x = tl.minimum(x0, w // S - 1)
    p, n, out_n = y * (w // S) + x, h * w, (h // S) * (w // S)
    # Half-pixel Resize only uses the central 2x2 pixels of each even tile.
    pos = position(x * S + (S - 1) * 0.5, y * S + (S - 1) * 0.5, h, w)
    for frame in tl.static_range(2):
        rgb = a if frame == 0 else b
        features = fa if frame == 0 else fb
        for c in tl.static_range(3):
            tl.store(packed + (3 * frame + c) * out_n + p, sample(rgb + c * n, pos), active)
        for c in tl.static_range(4):
            tl.store(packed + (6 + 4 * frame + c) * out_n + p, sample(features + c * n, pos), active)
    tl.store(packed + 14 * out_n + p, tl.load(time), active)


@triton.jit
def blend(a, b, flow, raw, output, h, w, BLOCK: tl.constexpr):
    x0 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.program_id(1)
    active = x0 < w
    x = tl.minimum(x0, w - 1)
    p, n = y * w + x, h * w
    positions = ()
    for frame in tl.static_range(2):
        q = (2 * frame) * n + p
        fx = tl.load(flow + q) + tl.load(raw + q)
        fy = tl.load(flow + n + q) + tl.load(raw + n + q)
        positions += (position(shift(x, fx, w), shift(y, fy, h), h, w),)
    # Match native expf and rounded division, keeping both products in FP32.
    logit = tl.load(raw + 4 * n + p)
    mask = tl.div_rn(tl.full((BLOCK,), 1.0, tl.float32), 1.0 + libdevice.exp(-logit))
    for c in tl.static_range(3):
        left = sample(a + c * n, positions[0])
        right = sample(b + c * n, positions[1])
        value = left * mask + right * (1.0 - mask)
        tl.store(output + c * n + p, value.to(tl.float16), active)
