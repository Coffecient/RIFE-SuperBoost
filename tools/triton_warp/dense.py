# SPDX-License-Identifier: MIT
"""RGBH refinement stages, four features per frame, FP16 convolution inputs."""

import triton
import triton.language as tl


@triton.jit
def position(x, y, h, w):
    x = tl.minimum(tl.maximum(x, 0.0), (w - 1).to(tl.float32))
    y = tl.minimum(tl.maximum(y, 0.0), (h - 1).to(tl.float32))
    ix, iy = x.to(tl.int32), y.to(tl.int32)
    jx, jy = tl.minimum(ix + 1, w - 1), tl.minimum(iy + 1, h - 1)
    dx, dy = x - ix, y - iy
    return (iy * w + ix, iy * w + jx, jy * w + ix, jy * w + jx,
            (1.0 - dx) * (1.0 - dy), dx * (1.0 - dy), (1.0 - dx) * dy, dx * dy)


@triton.jit
def sample(src, pos):
    a, b, c, d, wa, wb, wc, wd = pos
    result = tl.load(src + a).to(tl.float32) * wa
    result = tl.fma(tl.load(src + b).to(tl.float32), wb, result)
    result = tl.fma(tl.load(src + c).to(tl.float32), wc, result)
    return tl.fma(tl.load(src + d).to(tl.float32), wd, result)


@triton.jit
def shift(idx, delta, size):
    # Keep the original normalized grid and round-to-nearest division; not idx + delta.
    last = (size - 1).to(tl.float32)
    g = -1.0 + idx * tl.div_rn(tl.full((), 2.0, tl.float32), last)
    g = g + tl.div_rn(delta, last * 0.5)
    return ((g + 1.0) * 0.5) * last


@triton.jit
def group4(a, b, c, d):
    return tl.join(tl.join(a, c), tl.join(b, d))


@triton.jit
def store8(out, p, active, v, BLOCK: tl.constexpr):
    # Interleave even/odd columns in registers before the HWC8 vector store.
    even = group4(v[0], v[2], v[4], v[6])
    odd = group4(v[1], v[3], v[5], v[7])
    values = tl.reshape(tl.join(even, odd), (BLOCK, 8))
    tl.store(out + p[:, None] * 32 + tl.arange(0, 8)[None, :], values, active[:, None])


@triton.jit
def dense(a, b, fa, fb, incoming, raw, time, packed, flow, h, w,
          PREV: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr, PLANAR: tl.constexpr = False):
    tl.static_assert((S == 1 and (PREV == 2 or PREV == 4)) or
                     (S == 2 and PREV == 4) or (S == 4 and PREV == 8))
    N: tl.constexpr = 1 if S == 1 else 4
    OFFSET: tl.constexpr = 1 if S == 4 else 0
    x0 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y = tl.program_id(1)
    active = x0 < w // S
    # Clamp inactive lanes for every load; mask both outputs on the partial tile.
    x = tl.minimum(x0, w // S - 1)
    p, n = y * (w // S) + x, h * w
    rh, rw = h // PREV, w // PREV
    rn = rh * rw
    zero = tl.full((BLOCK,), 0.0, tl.float32)
    values = ()
    for frame in tl.static_range(2):
        rgb = a if frame == 0 else b
        features = fa if frame == 0 else fb
        chans = (zero, zero, zero, zero, zero, zero, zero)
        sumx, sumy = zero, zero
        # Keep the four Warp 3 corners in a loop to bound register pressure.
        for k in tl.range(0, N, num_stages=1, loop_unroll_factor=1):
            sx, sy = x * S + OFFSET + k % 2, y * S + OFFSET + k // 2
            q = sy * w + sx
            if S == 4:
                # The four centers do not cover the whole tile. Read the
                # complete flow already produced by update_flow on this stream.
                fx = tl.load(flow + (2 * frame) * n + q)
                fy = tl.load(flow + (2 * frame + 1) * n + q)
            else:
                motion = position((sx + 0.5) * (1.0 / PREV) - 0.5,
                                  (sy + 0.5) * (1.0 / PREV) - 0.5 + zero, rh, rw)
                fx = tl.load(incoming + (2 * frame) * n + q) + sample(raw + (2 * frame) * rn, motion) * PREV
                fy = tl.load(incoming + (2 * frame + 1) * n + q) + sample(raw + (2 * frame + 1) * rn, motion) * PREV
                tl.store(flow + (2 * frame) * n + q, fx, active)
                tl.store(flow + (2 * frame + 1) * n + q, fy, active)
            sumx = tl.fma(fx, 1.0 / N, sumx)
            sumy = tl.fma(fy, 1.0 / N, sumy)
            pos = position(shift(sx, fx, w), shift(sy, fy, h), h, w)
            updated = ()
            for c in tl.static_range(7):
                val = sample(rgb + c * n, pos) if c < 3 else sample(features + (c - 3) * n, pos)
                updated += (chans[c] + val,)
            chans = updated
        for c in tl.static_range(7):
            values += (chans[c] * (1.0 / N),)
        values += (sumx * (1.0 / S), sumy * (1.0 / S))

    # Each frame contributed [RGB, four features, x/y flow]. Reorder into the
    # model's [RGB pair, feature pair, t, mask + state, scaled flow, padding].
    state = position((x + 0.5) * (S / PREV) - 0.5, (y + 0.5) * (S / PREV) - 0.5 + zero, rh, rw)
    inputs = (values[0], values[1], values[2], values[9], values[10], values[11],
              values[3], values[4], values[5], values[6],
              values[12], values[13], values[14], values[15], tl.load(time) + zero)
    for c in tl.static_range(9):
        inputs += (sample(raw + (4 + c) * rn, state),)
    inputs += (values[7], values[8], values[16], values[17], zero, zero, zero, zero)
    if PLANAR:
        # ORT's ordinary Conv input has no implicit vector padding.
        for c in tl.static_range(28):
            tl.store(packed + c * (n // (S * S)) + p, inputs[c].to(tl.float16), active)
    else:
        for group in tl.static_range(4):
            half = ()
            for c in tl.static_range(8):
                half += (inputs[8 * group + c].to(tl.float16),)
            store8(packed + 8 * group, p, active, half, BLOCK)
