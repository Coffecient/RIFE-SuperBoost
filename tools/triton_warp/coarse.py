# SPDX-License-Identifier: MIT
"""Full-resolution flow, sparse warp and FP32 NCHW packing for coarse012."""

import triton
import triton.language as tl

from dense import position, sample, shift


@triton.jit
def update_flow(incoming, raw, flow, h, w, PREV: tl.constexpr, FIRST: tl.constexpr, BLOCK: tl.constexpr):
    # The next stage needs all pixels, not just the four used by each sparse warp.
    x0 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.program_id(1)
    active = x0 < w
    x = tl.minimum(x0, w - 1)
    p, n = y * w + x, h * w
    rh, rw = h // PREV, w // PREV
    zero = tl.full((BLOCK,), 0.0, tl.float32)
    motion = position((x + 0.5) * (1.0 / PREV) - 0.5,
                      (y + 0.5) * (1.0 / PREV) - 0.5 + zero, rh, rw)
    for c in tl.static_range(4):
        value = sample(raw + c * (rh * rw), motion) * PREV
        if not FIRST:
            value = tl.load(incoming + c * n + p) + value
        tl.store(flow + c * n + p, value, active)


@triton.jit
def coarse(a, b, fa, fb, flow, raw, time, packed, h, w,
           PREV: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert((PREV == 8 and S == 8) or PREV == 2 * S)
    x0 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.program_id(1)
    active = x0 < w // S
    x = tl.minimum(x0, w // S - 1)
    n, out_n = h * w, (h // S) * (w // S)
    dst = packed + y * (w // S) + x
    # Half-pixel downsampling picks the middle 2x2 of each S x S patch.
    left, top = x * S + S // 2 - 1, y * S + S // 2 - 1
    zero = tl.full((BLOCK,), 0.0, tl.float32)
    for frame in tl.static_range(2):
        rgb = a if frame == 0 else b
        features = fa if frame == 0 else fb
        chans = (zero, zero, zero, zero, zero, zero, zero)
        sumx, sumy = zero, zero
        for k in tl.range(0, 4, num_stages=1, loop_unroll_factor=1):
            sx, sy = left + k % 2, top + k // 2
            q = sy * w + sx
            fx = tl.load(flow + (2 * frame) * n + q)
            fy = tl.load(flow + (2 * frame + 1) * n + q)
            sumx = tl.fma(fx, 0.25, sumx)
            sumy = tl.fma(fy, 0.25, sumy)
            pos = position(shift(sx, fx, w), shift(sy, fy, h), h, w)
            updated = ()
            for c in tl.static_range(7):
                value = sample(rgb + c * n, pos) if c < 3 else sample(features + (c - 3) * n, pos)
                updated += (chans[c] + value,)
            chans = updated
        for c in tl.static_range(3):
            tl.store(dst + (3 * frame + c) * out_n, chans[c] * 0.25, active)
        for c in tl.static_range(4):
            tl.store(dst + (6 + 4 * frame + c) * out_n, chans[3 + c] * 0.25, active)
        tl.store(dst + (24 + 2 * frame) * out_n, sumx * (1.0 / S), active)
        tl.store(dst + (25 + 2 * frame) * out_n, sumy * (1.0 / S), active)
    tl.store(dst + 14 * out_n, tl.load(time) + zero, active)

    rh, rw = h // PREV, w // PREV
    rn = rh * rw
    if PREV == S:
        # Resize x8 then /8 is NOT identity. Sample the four full-resolution
        # centers from the low-resolution state before averaging them.
        state = (zero, zero, zero, zero, zero, zero, zero, zero, zero)
        for k in tl.range(0, 4, num_stages=1, loop_unroll_factor=1):
            sx, sy = left + k % 2, top + k // 2
            pos = position((sx + 0.5) * 0.125 - 0.5, (sy + 0.5) * 0.125 - 0.5 + zero, rh, rw)
            values = ()
            for c in tl.static_range(9):
                values += (tl.fma(sample(raw + (4 + c) * rn, pos), 0.25, state[c]),)
            state = values
        for c in tl.static_range(9):
            tl.store(dst + (15 + c) * out_n, state[c], active)
    else:
        pos = position((x + 0.5) * 0.5 - 0.5, (y + 0.5) * 0.5 - 0.5 + zero, rh, rw)
        for c in tl.static_range(9):
            tl.store(dst + (15 + c) * out_n, sample(raw + (4 + c) * rn, pos), active)
