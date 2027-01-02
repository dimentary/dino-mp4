"""Minimal Annex B writer for progressive Main profile 8-bit 4:2:0, CAVLC.
Inputs use PCM macroblocks. Compute pictures use weighted prediction only.
All data is generated locally. Integer-pixel motion, no residuals or deblocking.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np


class Bits:
    def __init__(self):
        self.p = ""
        self.data = bytearray()

    def put(self, n, k=1):
        assert 0 <= n < (1 << k)
        self.p += format(n, f"0{k}b")

    def ue(self, n):
        assert n >= 0
        v = bin(n + 1)[2:]
        self.p += "0" * (len(v) - 1) + v

    def se(self, n):
        self.ue(-2 * n if n <= 0 else 2 * n - 1)

    def align(self):
        self.p += "0" * (-len(self.p) % 8)
        if self.p:
            self.data.extend(int(self.p, 2).to_bytes(len(self.p) // 8, "big"))
        self.p = ""

    def nal(self, header):
        self.put(1)
        self.align()
        # Escape RBSP byte sequences in Annex B.
        out = bytearray([0, 0, 0, 1, header])
        zeros = 0
        for b in self.data:
            if zeros >= 2 and b <= 3:
                out.append(3)
                zeros = 0
            out.append(b)
            zeros = zeros + 1 if b == 0 else 0
        return bytes(out)


def headers(W, H, fps=12, refs=8, crop=None, variable=False):
    assert W % 16 == H % 16 == 0 and W * H * refs <= 110400 * 256 and refs <= 16
    b = Bits()
    b.put(77, 8)
    b.put(0, 8)
    b.put(52 if fps * (W * H // 256) > 589824 else 50, 8)
    b.ue(0)
    b.ue(12)
    b.ue(2)
    b.ue(refs)
    b.put(0)
    b.ue(W // 16 - 1)
    b.ue(H // 16 - 1)
    b.put(1)
    b.put(1)
    b.put(int(crop is not None))
    if crop:
        left, top, w, h = crop
        for val in [left, W - w - left, top, H - h - top]:
            assert val >= 0 and val % 2 == 0
            b.ue(val // 2)
    b.put(1)  # VUI
    b.put(0)
    b.put(0)
    b.put(1)
    b.put(5, 3)
    b.put(1)
    b.put(0)
    b.put(0)
    b.put(1)
    b.put(1, 32)
    b.put(fps * 2, 32)
    b.put(int(not variable))
    b.put(0)
    b.put(0)
    b.put(0)
    b.put(1)
    b.put(1)
    b.ue(0)
    b.ue(0)
    b.ue(14)
    b.ue(14)
    b.ue(0)
    b.ue(refs)
    sps = b.nal(0x67)
    p = Bits()
    p.ue(0)
    p.ue(0)
    p.put(0)
    p.put(0)
    p.ue(0)
    p.ue(0)
    p.ue(0)
    p.put(1)
    p.put(1, 2)
    p.se(0)
    p.se(0)
    p.se(0)
    p.put(1)
    p.put(0)
    p.put(0)
    return sps + p.nal(0x68)


_base_mb = ContextVar("base_mb", default=0)


@contextmanager
def origin(macroblock):
    """Relocate slices as a group. Prediction still uses relative addresses."""
    token = _base_mb.set(macroblock)
    try:
        yield
    finally:
        _base_mb.reset(token)


def start(idx, kind, mb=0):
    b = Bits()
    b.ue(mb + _base_mb.get())
    b.ue(kind)
    b.ue(0)
    b.put(idx % 65536, 16)
    if idx == 0:
        b.ue(0)
    return b


def finish_header(b, idx, victim=None):
    if idx == 0:
        b.put(0)
        b.put(0)
    elif victim is None:
        b.put(0)
    elif victim == "reset":
        # MMCO 5 clears the older references. This very picture then
        # becomes picture zero, so the next iteration can reuse the code.
        b.put(1)
        b.ue(5)
        b.ue(0)
    else:
        b.put(1)
        b.ue(1)
        b.ue(idx - victim - 1)
        b.ue(0)
    b.se(0)
    b.ue(1)


def pcm(idx, Y, U=None, V=None, victim=None, positions=None, active=None, first=0):
    H, W = Y.shape
    assert Y.dtype == np.uint8 and H % 16 == W % 16 == 0
    b = start(idx, 2, first)
    finish_header(b, idx, victim)
    for y in range(0, H, 16):
        for x in range(0, W, 16):
            if active is not None and (y // 16, x // 16) not in active:
                # I16x16 DC with no coefficients for unaddressed storage.
                # Both immediate neighbours, if available, are either PCM
                # (16) or DC with zero AC coefficients. The predicted nC is
                # consequently 0, 8 or 16 for the DC coefficient token.
                b.ue(3)
                b.ue(0)
                b.se(0)
                if (y // 16 - 1, x // 16) in active or (y // 16, x // 16 - 1) in active:
                    b.put(3, 6)
                else:
                    b.put(1)
                continue
            b.ue(25)
            b.align()
            if positions is not None:
                positions[(y // 16) * (W // 16) + x // 16] = len(b.data)
            b.data.extend(Y[y : y + 16, x : x + 16].tobytes())
            if U is None:
                b.data.extend(b"\x80" * 128)
            else:
                for A in U, V:
                    b.data.extend(A[y // 2 : y // 2 + 8, x // 2 : x // 2 + 8].tobytes())
    return b.nal(0x65 if idx == 0 else 0x41)


from functools import lru_cache

IDENTITY = (1, 1, 0, 2)
# Opt-in when compiling a hardware-decoder-safe photo program.
HARDWARE_SAFE = False


def triplet(coeff):
    if isinstance(coeff[0], int):
        return (coeff,) * 3
    return coeff


def fixscale(coef):
    a, b, bias, s = coef
    if s == 1:
        a *= 2
        b *= 2
        s = 2
    assert 2 <= s <= 256 and s & (s - 1) == 0
    assert -128 <= bias <= 127 and -128 <= a <= 127 and -128 <= b <= 127 and -128 <= a + b <= 127, (
        coef,
        a,
        b,
    )
    return a, b, bias, s.bit_length() - 2


@lru_cache(maxsize=32768)
def signed(value):
    n = 2 * abs(value) + (1 if value <= 0 else 0)
    h = bin(n)[2:]
    return "0" * (len(h) - 1) + h


@lru_cache(maxsize=256)
def split_bias(t):
    # BP adds (offset0 + offset1 + 1) >> 1. Select the shortest signed
    # Exp-Golomb pair. Both terms must remain valid 8-bit signed values.
    return min(
        (
            (n, z - n)
            for z in (2 * t - 1, 2 * t)
            for n in range(max(-128, z - 127), min(127, z + 128) + 1)
        ),
        key=lambda v: len(signed(v[0])) + len(signed(v[1])),
    )


@lru_cache(maxsize=32768)
def weights(coef, extra=False):
    y, u, v = [fixscale(k) for k in triplet(coef)]
    assert u[3] == v[3]
    b = Bits()
    b.ue(y[3])
    b.ue(u[3])
    for k in range(2):
        if extra:
            b.put(0, 2)
        for channels in ((y,), (u, v)):
            if all(c[k] == (1 << c[3]) and split_bias(c[2])[k] == 0 for c in channels):
                b.put(0)
            else:
                b.put(1)
                for c in channels:
                    b.p += signed(c[k]) + signed(split_bias(c[2])[k])
    return b.p


@lru_cache(maxsize=32768)
def mbs(l, dx, dy, ex, ey):
    # ue(0),ue(3) B_Bi_16x16, 4 signed MV differences, ue(0) residual.
    return (
        "100100" + "".join(signed(i * 4) for i in (dx, dy, ex, ey)) + "1" + "10010011111" * (l - 1)
    )


def bslice(idx, first, runs, victim=None):
    # runs is a list of (macroblock count, (ref,dx,dy), (ref,dx,dy), coef)
    n, r, s, c = runs[0]
    b = start(idx, 1, first)
    b.put(1)
    b.put(0)
    for ref in r[0], s[0]:
        assert idx - 65535 <= ref < idx
        b.put(1)
        b.ue(0)
        b.ue(idx - ref - 1)
        b.ue(3)
    b.p += weights(c)
    finish_header(b, idx, victim)
    if len(runs) == 1 and not any(r[1:] + s[1:]):
        b.ue(n)
    else:
        px = py = qx = qy = 0
        for n, (_, x, y), (_, u, v), _ in runs:
            b.p += mbs(n, x - px, y - py, u - qx, v - qy)
            px = x
            py = y
            qx = u
            qy = v
    return b.nal(0x41)


def spatial_run(idx, first, runs, victim=None, recent=None, trace=None):
    """Use the spatial direct predictor as run-length compression.

    Every run is horizontal and the first block of a run is explicit.
    Put both operands at list index 1. This avoids the special colocated
    zero-motion rule for index 0. Subsequent B-skip blocks then inherit
    the exact left vectors and indices, independent of the actual pixels.
    Reference zero and the previous picture must both still be resident.
    """
    n, r, s, c = runs[0]
    if idx < 2 or len(runs) == 1 and not any(r[1:] + s[1:]):
        return bslice(idx, first, runs, victim)
    if HARDWARE_SAFE:
        if trace is not None:
            raise ValueError("Hardware-safe mode does not support traced spatial slices")
        # The ordinary B syntax supplies each macroblock's motion explicitly.
        # Preserve the existing simpler zero-motion shortcut above.
        return bslice(idx, first, runs, victim)
    b = start(idx, 1, first)
    b.put(1)
    b.put(1)
    b.ue(1)
    b.ue(1)
    for j, ref in enumerate((r[0], s[0])):
        if recent and len(recent) > 1:
            # All the pictures in this network are before the current one
            # in display order. L0 starts at the latest short-term reference.
            # L1 starts the same, then the specification swaps its first two.
            # To use index 1, at most one insertion is needed for either of
            # the two most recent pictures.
            a, d = recent[j], recent[1 - j]
            assert ref in recent
            if ref == d:
                b.put(0)
            elif ref == a:
                b.put(1)
                b.ue(0)
                b.ue(idx - d - 1)
                b.ue(3)
            else:
                # Choose a short displacement dummy that remains in the DPB.
                dummy = recent[0]
                b.put(1)
                b.ue(0)
                b.ue(idx - dummy - 1)
                b.ue(0)
                b.ue(dummy - ref - 1)
                b.ue(3)
            continue
        dummy = (
            idx - 1 if ref != idx - 1 else (s[0] if s[0] != ref else (r[0] if r[0] != ref else 0))
        )
        assert 0 <= ref < idx and ref != dummy
        b.put(1)
        b.ue(0)
        b.ue(idx - dummy - 1)
        b.ue(int(ref > dummy))
        b.ue(abs(dummy - ref) - 1)
        b.ue(3)
    b.p += weights(c, True)
    finish_header(b, idx, victim)
    px = py = qx = qy = skip = 0
    for n, (_, x, y), (_, u, v), _ in runs:
        b.ue(skip)
        b.ue(3)
        b.put(0, 2)
        if trace is not None:
            assert len(runs) == 1
            prefix = b.p
        for z in (x - px, y - py, u - qx, v - qy):
            b.p += signed(z * 4)
        if trace is not None:
            tail_at = len(b.p)
        b.ue(0)
        px = x
        py = y
        qx = u
        qy = v
        skip = n - 1
    if skip:
        b.ue(skip)
    if trace is not None:
        trace.append((prefix, b.p[tail_at:]))
    return b.nal(0x41)


def picture(idx, runs, victim=None):
    # Coalesce only zero motion across row boundaries. Nonzero runs must
    # remain on one row because the left MB predicts the next motion.
    parts = []
    first = 0
    prev = None
    cnt = 0
    for n, a, b, c in runs:
        if a[1:] == b[1:] == (0, 0):
            key = (a, b, c)
            if key == prev:
                cnt += n
                continue
            if prev is not None:
                parts.append(bslice(idx, first, [(cnt, *prev)], victim))
                first += cnt
            prev = key
            cnt = n
        else:
            if prev is not None:
                parts.append(bslice(idx, first, [(cnt, *prev)], victim))
                first += cnt
                prev = None
            parts.append(bslice(idx, first, [(n, a, b, c)], victim))
            first += n
    if prev is not None:
        parts.append(bslice(idx, first, [(cnt, *prev)], victim))
    return b"".join(parts)


def constants(idx, W, H, tiles, victim=None, positions=None):
    """P picture, replacing constant macroblocks by PCM and skipping all others."""
    b = start(idx, 0)
    b.put(0)
    b.put(0)
    b.ue(0)
    b.ue(0)
    b.put(0)
    b.put(0)
    finish_header(b, idx, victim)
    prev = -1
    for m, data in sorted(tiles.items()):
        assert len(data) == 384
        b.ue(m - prev - 1)
        b.ue(30)
        b.align()
        if positions is not None:
            positions[m] = len(b.data)
        b.data.extend(data)
        prev = m
    if prev < W * H // 256 - 1:
        b.ue(W * H // 256 - 1 - prev)
    return b.nal(0x41)
