"""Emit a complete first-frame learner and recurrent tracker in H.264.
The Python code runs at compile time. The bytes in all computed pictures are
independent of the clip and mask. Only the input samples and container offsets vary.
"""

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import avc
import numpy as np
from build import STRIDE, Circuit, attach, here, native
from circuit import OX, OY, wts
from container_mp4 import TS
from native import CH, CW, XMB, Alloc, tile_grid
from packing import DT, HZ, header, put, sample

W = 448

H = 224

N = 4096

ONE = (1, 0, 0, 1)

MEAN = (1, 1, 0, 2)

ZERO = (0, 0, 0, 1)

ADD = (1, 1, 0, 1)

SUB = (1, -1, 0, 1)

STATE = (1760, 288)

PATH = (8, 6, 4, 2, 1, 2, 4, 2, 1)

CUT = 15

WH = (2048, 512)

GEOMETRY = ((2048, 512), (0, 0, 448, 224))

A = 224

B = 112

MARGIN = 12

GAP = 8

DELTA = 464

MEMORY = 3072
SZ = 4096


def sha(x):
    return hashlib.sha256(x).hexdigest()


def p(ref, x=0, y=0):
    return (int(ref), int(x), int(y))


class Read:
    """Lay out horizontal prediction strips and keep the preview untouched."""

    def __init__(self, i, v):
        self.i = i
        self.v = v
        self.at = 0
        self.nals = []

    def run(self, stop, l=None, r=None, w=ONE, items=None, trace=None):
        n = stop - self.at
        if not n:
            return
        assert n > 0 and stop <= SZ, (self.at, stop)
        if items is None:
            if l is None:
                l = p(0)
                w = ZERO
            if r is None:
                r = l
            items = [(n, l, r, w)]
        assert sum(t[0] for t in items) == n
        self.nals.append(avc.spatial_run(self.i, self.at, items, self.v, trace=trace))
        self.at = stop

    def finish(self):
        if self.at < SZ:
            self.run(SZ)
        assert len(self.nals) <= 576, len(self.nals)
        return b"".join(self.nals)

    def cut(self, y, ref=0):
        if y < 7:
            self.run(y * XMB + 14, p(ref))


class Canvas:
    def __init__(self, start, resident):
        self.start = start
        self.slots = set(resident)
        self.ops = []
        self.marks = {}

    def append(self, refs, draw, duration=DT, mark=None):
        i = self.start + len(self.ops)
        self.ops.append((set(refs) | {i - 1, 0}, draw, duration))
        if mark:
            self.marks[mark] = i
        return i

    def mix(self, a, b, w=MEAN, offset=(0, 0), second=(0, 0), mark=None):
        def draw(i, v):
            return avc.spatial_run(i, 0, [(N, (a, *offset), (b, *second), w)], v)

        return self.append([a, b], draw, mark=mark)

    def linear(self, a, m=1, c=0, d=1, offset=(0, 0)):
        return self.mix(a, a, (m, 0, c, d), offset)

    def clamp(self, x, lo, hi):
        assert 1 <= lo < hi <= 255

        def shift(z, bias):
            while bias:
                b = min(127, max(-128, bias))
                z = self.linear(z, 1, b)
                bias -= b
            return z

        return shift(shift(shift(shift(x, -lo), lo), 255 - hi), hi - 255)

    def binary(self, value, threshold):
        if threshold > 128:
            value = self.linear(value, 1, -128)
            threshold -= 128
        raw = self.linear(self.linear(self.linear(value, 1, -threshold), 63), 5)
        # Make an actual binary mask with neutral chroma.
        p = self.mix(raw, raw, (ONE, (0, 0, 64, 1), (0, 0, 64, 1)))
        return self.mix(p, p, (ONE, (2, 0, 0, 1), (2, 0, 0, 1)))


class Reel(Canvas):
    def __init__(self, g, pool):
        self.g = g
        self.extra = {}
        self.coded = len(g.frames)
        super().__init__(self.coded, pool.slots)

        def reserve(i, v):
            self.reader = (i, v)
            return None

        self.images = self.append([], reserve)
        self.slots32 = (g.out["semantic"] % STRIDE).tolist()
        self.tokens = self.coded - 1
        self.trace = []

    def finish_reel(self, keep):
        # Produce a raw suffix once. Reuse that suffix after every MMCO-5 reset.
        pool = Alloc()
        pool.slots = set(self.slots)
        last = np.arange(self.start + len(self.ops))
        for j, (deps, _, _) in enumerate(self.ops):
            for d in deps:
                last[d] = self.start + j
        for d in keep:
            last[d] = len(last)
        code = []
        times = []
        for j, (deps, render, duration) in enumerate(self.ops):
            i = self.start + j
            try:
                v = pool.step(i, last, deps)
            except Exception:
                print("DPB", i, sorted(deps), {a: int(last[a]) for a in sorted(pool.slots)})
                raise
            b = render(i, v)
            if j == 0:
                assert b is None
            else:
                code.append(sample(b))
                times.append(duration)
        self.at = len(last)
        self.victim = min(k for k in pool.slots if k not in keep and k != self.at - 1)
        self.tail = code
        self.ticks = times
        return self

    def compile_reel(self, keep):
        return remember(self, keep)


def raw_four(rgb):
    planes, active = put(np.stack([*rgb, rgb[0], rgb[1]]))
    return planes, active


def rgb_key(batch, idx=0, victim=None, positions=None):
    a = [rgb[0] for rgb in batch]
    planes, active = raw_four([a[i % len(a)] for i in range(4)])
    return sample(avc.pcm(idx, *planes, victim=victim, active=active, positions=positions))


@lru_cache(maxsize=1)
def stencil_bank():
    yy, xx = np.indices((16, 16))
    bank = {("blank",): np.zeros_like(xx)}
    for axis, g in enumerate([xx, yy]):
        for stride in (8, 4, 2, 1):
            for inv in (0, 1):
                bank["bit", axis, stride, inv] = 255 * ((g & stride > 0) ^ bool(inv))
        for sign in (-1, 1):
            for w in (2, 4, 6):
                bank["rim", axis, sign, w] = 255 * ((g if sign < 0 else 15 - g) < w)
    bank["left",] = 255 * (xx != 15)
    return bank


def patch_slot(*key):
    return 16 * list(stencil_bank()).index(tuple(key)), 448


def luminance(x):
    return ((x.astype("i") @ np.int32([77, 150, 29]) + 128) >> 8).astype("B")


@lru_cache(maxsize=1)
def blue_slots():
    # The guide stores Y on rows 0..223. Small luma guides and the three
    # annotation tiles start at row 256, phase masks at row 448.
    slots = [
        (j, i)
        for j in range(14, 32)
        for i in range(128)
        if not (16 <= j < 23 and i < 98) and not (j == 28 and i < len(stencil_bank()))
    ]
    assert len(slots) >= 1568
    return np.array(slots[:1568]).reshape(4, 14, 28, 2)


def guides(batch, seed, idx, victim, positions=None):
    planes = native.canvas()
    Y = planes[0]
    active = set()

    def put(x, y, v):
        h, w = v.shape
        Y[y : y + h, x : x + w] = v
        active.update(
            (j, i) for j in range(y // 16, (y + h) // 16) for i in range(x // 16, (x + w) // 16)
        )

    for j, (lo, hi) in enumerate(batch):
        put(j * DELTA, 0, luminance(hi))
        put(j * 224, 256, luminance(lo))
    if seed is not None:
        put(896, 256, np.uint8([0, 255, 0, 128])[seed])
        put(1120, 256, 255 * (seed != 1))
        put(1344, 256, 255 * (seed != 2))
    for key, block in stencil_bank().items():
        put(*patch_slot(*key), block)
    for j, (lo, hi) in enumerate(batch):
        for r, row in enumerate(blue_slots()[j]):
            for k, (y, x) in enumerate(row):
                assert (y, x) not in active
                put(x * 16, y * 16, hi[r * 16 : r * 16 + 16, k * 16 : k * 16 + 16, 2])
    return sample(avc.pcm(idx, *planes, victim=victim, active=active, positions=positions))


def cell(k):
    return (A * (k % 8), B * (k // 8))


def side(k):
    return (16 + 256 * k, 272)


def shifted(spec, x, y):
    i, a, b = spec
    return (int(i), int(a - x), int(b - y))


def spray(plan, triples):
    """Blit up to 32 different pairs of maps through one decoder picture."""
    assert 0 < len(triples) <= 32
    deps = {op[0] for u, v, w in triples for op in (u, v)}
    copies = []
    for k, (a, b, c) in enumerate(triples):
        x, y = cell(k)
        copies.append((14, shifted(a, x, y), shifted(b, x, y), tuple(map(int, c))))

    def draw(i, v):
        z = Read(i, v)
        for j in range(0, len(copies), 8):
            row = copies[j : j + 8]
            slabs = []
            # A slice can share a weight and reference pair across eight MVs.
            for n in row:
                tag = (n[1][0], n[2][0], n[3])
                if not slabs or slabs[-1][0] != tag:
                    slabs.append((tag, []))
                slabs[-1][1].append(n)
            for y in range(j // 8 * 7, j // 8 * 7 + 7):
                z.run(y * XMB)
                for _, items in slabs:
                    z.run(z.at + 14 * len(items), items=items)
        return z.finish()

    return plan.append(deps, draw)


def scatter(plan, lane):
    """A single MV per 16x16 block addresses four by four of the chosen sites."""
    bank = plan.tokens

    def draw(i, v):
        z = Read(i, v)
        for j in range(28):
            page, y = divmod(j, 7)
            line = []
            for col in range(8):
                px, py = tile_grid(plan.slots32[page * 8 + col])
                for x in range(14):
                    q = p(
                        bank,
                        px + 2 * OX + 8 * x + lane % 2 - 16 * (14 * col + x),
                        py + 2 * OY + 8 * y + lane // 2 - 16 * j,
                    )
                    line.append((1, q, q, ONE))
            z.run(j * XMB)
            z.run(j * XMB + 14 * 8, items=line)
        return z.finish()

    return plan.append([bank], draw)


def stencilled(plan, src, axis, bit, invert, off, nx=112, ny=28):
    block = patch_slot("bit", axis, bit, invert)

    def draw(i, v):
        z = Read(i, v)
        for y in range(ny):
            z.run(y * XMB)
            row = [
                (1, p(src, *off), p(plan.images, block[0] - 16 * x, block[1] - 16 * y), SUB)
                for x in range(nx)
            ]
            z.run(y * XMB + nx, items=row)
        return z.finish()

    return plan.append([src, plan.images], draw)


def spread(plan, src):
    # Select source 0,2,4,6 within a 16-sample block, and make four copies.
    # Two-axis expansion never crosses the parity of the selected lane.
    for axis in (0, 1):
        for bit, step in [(8, 4), (4, 2), (2, 2), (1, 1)]:
            a = stencilled(plan, src, axis, bit, 0, (0, 0))
            b = stencilled(plan, src, axis, bit, 1, (0, -step) if axis else (-step, 0))
            src = plan.mix(a, b, ADD)
    return src


def wall(plan, axis, sign, width):
    """One hard border at each independent cell boundary, even in the interior."""
    block = patch_slot("rim", axis, sign, width)
    silent = patch_slot("blank")

    def draw(i, v):
        z = Read(i, v)
        for y in range(28):
            if axis and y % 7 != (0 if sign < 0 else 6):
                z.run(y * XMB)
                z.run(y * XMB + 112, p(0), p(0), ZERO)
                continue
            line = []
            for x in range(112):
                mb = block if axis or x % 14 == (0 if sign < 0 else 13) else silent
                a = p(plan.images, mb[0] - 16 * x, mb[1] - 16 * y)
                line.append((1, a, a, ONE))
            z.run(y * XMB)
            z.run(y * XMB + 112, items=line)
        return z.finish()

    return plan.append([plan.images], draw)


def features(plan, lane):
    photo = plan.images
    debug = {}
    z = spread(plan, scatter(plan, lane))
    debug["expanded"] = z
    light = spray(plan, [(p(photo, A * lane, 256), p(0), ONE)] * 32)
    c = plan.linear(0, 0, 64)

    def step(src, d, axis, guide):
        values = []
        for sign in (-1, 1):
            off = (0, sign * d) if axis else (sign * d, 0)
            veto = wall(plan, axis, sign, max(d, 2))
            if guide:
                a = plan.mix(light, light, SUB, offset=off)
                b = plan.mix(light, light, SUB, second=off)
                diff = plan.mix(a, b, (1, 1, -12, 1))
                t = plan.linear(diff, 63)
                veto = plan.mix(veto, t, (1, 5, 0, 1))
            good = plan.mix(c, veto, (2, -1, 127, 1))
            take = plan.mix(src, veto, SUB, offset=off)
            keep = plan.mix(src, good, SUB)
            values.append(plan.mix(take, keep, ADD))
        return plan.mix(src, plan.mix(*values))

    for d, guide in [(2, False), (6, True), (4, True), (2, True), (1, True)]:
        for axis in range(2):
            z = step(z, d, axis, guide)
        debug["guide" + str(d) if guide else "smoothed"] = z
    plan.trace.append(debug)
    return z


def field(t, lane):
    bank = t.tokens

    def draw(i, v):
        z = Read(i, v)
        px, py = tile_grid(t.slots32[32])
        for j in range(7):
            line = []
            for x in range(14):
                q = p(bank, px + 2 * OX - 8 * x + lane % 2, py + 2 * OY - 8 * j + lane // 2)
                line.append((1, q, q, ONE))
            z.run(j * XMB)
            z.run(j * XMB + 14, items=line)
        return z.finish()

    src = t.append([bank], draw)
    for axis in (0, 1):
        for bit, step in [(8, 4), (4, 2), (2, 2), (1, 1)]:
            a = stencilled(t, src, axis, bit, 0, (0, 0), 14, 7)
            b = stencilled(t, src, axis, bit, 1, (0, -step) if axis else (-step, 0), 14, 7)
            src = t.mix(a, b, ADD)
    return src


def scales(plan, cfg, previous=0):
    x, y = STATE
    prev = plan.linear(previous, offset=STATE)
    maps = [prev]
    for a in cfg["span"]:
        lr = plan.mix(previous, previous, MEAN, (x - a, y), (x + a, y))
        ud = plan.mix(previous, previous, MEAN, (x, y - a), (x, y + a))
        maps.append(plan.mix(lr, ud))
    return maps


def parts(q):
    q = int(q)
    while q:
        a = min(63, max(-63, q))
        yield a
        q -= a


def network(plan, inputs, h, r, debug):
    """An integer dot product per unit. Hidden units share a tiled accumulator."""
    assert h.shape[1] == len(inputs) + 1
    # Neutral 128 and unit biases, with no input-dependent constants.
    base = plan.linear(0, 0, 64)
    out = spray(plan, [(p(base), p(base), (1, 0, int(64 + b), 1)) for b in h[:, -1]])
    for col, a in enumerate(inputs):
        qs = [list(parts(q)) for q in h[:, col]]
        for j in range(max(map(len, qs))):
            steps = [q[j] if len(q) > j else 0 for q in qs]
            out = spray(
                plan, [(p(out, *cell(k)), p(a), (64, q, -2 * q, 64)) for k, q in enumerate(steps)]
            )
    for _ in range(2):
        out = plan.linear(out, 2, -128)
    debug["hidden"] = out
    s = plan.linear(plan.linear(0, 0, 64), 1, int(64 + r[-1]))
    for k, w in enumerate(r[:-1]):
        for q in parts(w):
            s = plan.mix(s, out, (64, q, -2 * q, 64), second=cell(k))
    return s


def quant(doc):
    p = doc["algorithm"]
    state = doc["state"]
    a, b, e, f = [
        np.array(state[k]) for k in ["first.weight", "first.bias", "last.weight", "last.bias"]
    ]
    scl = np.array([16.0, 16.0] + [64.0] * (a.shape[-1] - 2))
    h = np.c_[a * 64.0 * 16 / scl, b * 16].round().astype("i")
    r = np.r_[e.flatten(), f] * p["gain"]
    r = r.round().astype("i")
    if "integer" in doc:
        h, r = [np.array(w, "i") for w in doc["integer"]]
    return h, r


def prefix():
    g = Circuit.load(here / "backbone.npz")
    g.spatial = {len(g.frames) - 1}
    scores = attach(g, "sal")["scores"]
    while len(scores) > 1:
        scores = g.op("pool", scores[::2], scores[1::2], wts(1, 1, 0, 2))
    u = g.op("gain", scores, scores, wts(1, 0, 64, 2))
    both = np.r_[g.out["semantic"], u]
    g.out["semantic"] = g.op("pack", both, both, wts(1, 0, 0, 1))
    parts, pool = native.program(g)
    return g, list(map(sample, parts)), pool


def apply_weights(t, x, w):
    """Dynamic 5-bit convolution. All 32 output products share the same pixels."""

    def weights(i, v):
        z = Read(i, v)
        for row in range(28):
            z.run(row * XMB)
            line = []
            for a in range(8):
                k = row // 7 * 8 + a
                for j in range(14):
                    pos = p(w, 16 * (1 + k - 14 * a - j), 16 * (24 - row))
                    line.append((1, pos, pos, ONE))
            z.run(row * XMB + 112, items=line)
        return z.finish()

    c = t.append([w], weights)
    terms = None
    for j in range(32):
        left = t.linear(c, 4, -4 * j)
        right = t.linear(c, -4, 4 * j)
        gap = t.mix(left, right, (31, 31, 0, 1))
        # Evaluate only the selected 5-bit weight. Other branches saturate.
        r = j - 15
        v = t.mix(x, gap, (r, -96, 48 - r, 128))
        terms = v if terms is None else t.mix(terms, v, ADD)
    total = t.linear(0, 0, 127)
    for k in range(32):
        total = t.mix(total, terms, (1, 1, -48, 1), second=cell(k))
    return total


def expose(t, w):
    """Bring the 32 learned bytes into the cropped display area for WebCodecs.

    The classifier itself stays at row 384. These four diagnostic pictures
    have no paths back into the tracking computations.
    """

    def draw(i, v):
        z = Read(i, v)
        for row in range(4):
            z.run(row * XMB)
            ref = p(w, 16 * (1 + row * 8), 384 - row * 16)
            z.run(z.at + 8, ref)
        return z.finish()

    return t.append([w], draw)


def fit(t, x):
    """One encoded trimap, one feature map, four real hinge-loss updates."""
    w = t.linear(0, 0, 15)
    pos = t.linear(x, 1, -128)
    base = t.linear(0, 0, 64)
    neg = t.mix(base, x, (1, -1, 64, 1))

    def fold(z):
        for axis, width in enumerate((32, 16)):

            def f(l, r, j, cf=MEAN):
                return t.mix(l, r, cf, second=(0, j) if axis else (j, 0))

            d = 1
            while d < width:
                z = f(z, z, d)
                d *= 2
            two = f(z, z, width)
            four = f(two, two, width * 2)
            three = f(two, z, width * 2, (43, 21, 0, 64))
            z = f(four, three, 4 * width, (37, 27, 0, 64))
        return z

    def step(w0, which):
        raw = t.linear(0, 0, 127) if which == 0 else apply_weights(t, x, w0)

        def over(k):
            return t.linear(t.linear(t.linear(t.linear(raw, 1, -127), 1, -k), 63), 5)

        high = over(MARGIN + GAP)
        inverse = t.mix(base, over(MARGIN - GAP), (2, -1, 127, 1))
        plus = spray(t, [(p(t.images, 1120, 256), p(high), ADD)] * 32)
        minus = spray(t, [(p(t.images, 1344, 256), p(inverse), ADD)] * 32)

        def take(a, b):
            votes = t.mix(t.mix(a, plus, SUB), t.mix(b, minus, SUB), (9, 1, 0, 1))
            return fold(votes)

        fg = take(pos, neg)
        bg = take(neg, pos)

        def contribution(i, v):
            z = Read(i, v)
            z.run(MEMORY + 1)
            cells = []
            for k in range(32):
                a, b = cell(k)
                off = (a - 16 * (k + 1), b - 384)
                cells.append((1, p(fg, *off), p(bg, *off), (1, -1, 127, 1)))
            z.run(MEMORY + 33, items=cells)
            return z.finish()

        inc = t.append([fg, bg], contribution)
        nxt = t.mix(w0, inc, (1, 1, -127, 1))
        inv = t.linear(nxt, -1, 31)

        def stencil(i, v):
            return avc.constants(i, CW, CH, {MEMORY: bytes([0]) + bytes([255]) * 383}, v)

        spot = t.append([inv], stencil)

        def corner(i, v):
            z = Read(i, v)
            z.run(MEMORY + 1)
            z.run(
                MEMORY + 33,
                items=[(1, p(inv), p(spot, -16 * (k + 1), 0), (-1, -1, 31, 1)) for k in range(32)],
            )
            return z.finish()

        reg = t.append([inv, spot], corner)
        for axis in (0, 1):
            for d in [1, 2, 4, 8]:
                reg = t.mix(reg, reg, ADD, second=(0, -d) if axis else (-d, 0))
        return reg

    t.updates = []
    for j in range(4):
        w = step(w, j)
        t.updates.append(w)
        t.marks.setdefault("weights", []).append(expose(t, w))
    return w


def carry(t, x, q, w, doc, seed=False):
    def draw(i, v):
        z = Read(i, v)
        items = []

        def reg(dest, src, cols, rows):
            a, b = dest
            for j in range(rows):
                items.append(((b // 16 + j) * XMB + a // 16, cols, shifted(src, a, b)))

        for j, k in enumerate(doc["algorithm"]["channels"]):
            reg(side(j), p(x, *cell(k)), 14, 7)
        reg(STATE, p(t.images, 896, 256) if seed else p(q), 14, 7)
        reg((16, 384), p(w, 16, 384), 32, 1)
        for begin, n, r in sorted(items):
            z.run(begin)
            z.run(begin + n, r)
        return z.finish()

    return t.append([x, w, t.images if seed else q], draw)


def pool(plan, z, high):
    # Parallel binary tournament across 8 columns, then across 4 rows.
    for offset in [(A, 0), (2 * A, 0), (4 * A, 0), (0, B), (0, 2 * B)]:
        if high:
            gap = plan.mix(z, z, SUB, offset=offset)
            z = plan.mix(z, gap, ADD)
        else:
            gap = plan.mix(z, z, SUB, second=offset)
            z = plan.mix(z, gap, SUB)
    return z


def matches(plan, x, cfg, debug, previous=0, loc=cell):
    positions = cfg["positions"]
    cost = None
    for k, c in enumerate(cfg["channels"]):
        a, b = side(k)
        now = p(x, *loc(c))
        fwd = spray(plan, [(now, p(previous, a + r, b + s), SUB) for r, s, _ in positions])
        rev = spray(plan, [(p(previous, a + r, b + s), now, SUB) for r, s, _ in positions])
        diff = plan.mix(fwd, rev, ADD)
        cost = diff if cost is None else plan.mix(cost, diff, ADD)
    dist = spray(
        plan,
        [
            (p(cost, *cell(k)), p(0), (cfg["distance"], 0, pen, 1))
            for k, (_, _, pen) in enumerate(positions)
        ],
    )
    xx, yy = STATE

    def score(sign):
        return spray(
            plan,
            [
                (p(previous, xx + r, yy + s), p(dist, *cell(k)), sign)
                for k, (r, s, _) in enumerate(positions)
            ],
        )

    fg = pool(plan, score(SUB), True)
    bg = pool(plan, score(ADD), False)
    near = pool(plan, dist, False)
    debug["cost"] = dist
    return [fg, bg, near]


def one(t, x, old, doc):
    assert doc["mix"] == 4
    lane = len(t.trace) - 1
    dbg = {}
    cfg = doc["algorithm"]
    z = apply_weights(t, x, old)
    z = t.mix(z, z, MEAN, second=(-1, 0))
    replay = t.mix(z, z, MEAN, second=(0, -1))
    sal = field(t, lane)
    frozen = sal
    near = matches(t, x, cfg, dbg, old, cell)
    maps = [frozen, replay, *scales(t, cfg, old), *near]
    dbg.update({"input" + str(i): u for i, u in enumerate(maps)})
    score = network(t, maps, *quant(doc), dbg)
    dbg.update(score=score)
    t.trace[-1].update(dbg)
    return score, carry(t, x, score, old, doc)


def quad_expand(t, scores):
    # Four independent 448-wide lanes, one vacant MB between them. Gather
    # the upper 8x8 from every 16x16 input block and duplicate it in place.
    def scatter(i, v):
        z = Read(i, v)
        for j in range(14):
            z.run(j * XMB)
            for k in range(4):
                z.run(j * XMB + 29 * k)
                line = []
                for a in range(28):
                    ref = p(scores, 224 * k + 8 * a - 16 * (a + 29 * k), -8 * j)
                    line.append((1, ref, ref, ONE))
                z.run(j * XMB + 29 * k + 28, items=line)
        return z.finish()

    s = t.append([scores], scatter)
    for axis in (0, 1):
        for bit, step in [(8, 4), (4, 2), (2, 1), (1, 1)]:
            a = stencilled(t, s, axis, bit, 0, (0, 0), 116, 14)
            b = stencilled(t, s, axis, bit, 1, (0, -step) if axis else (-step, 0), 116, 14)
            s = t.mix(a, b, ADD)
    return s


def halo(t, src):
    # The scalar decoder clamps every left-going sample at the physical
    # left edge. Replicate that edge into three interior guard strips.
    def capture(i, v):
        spot = patch_slot("left")
        z = Read(i, v)
        for j in range(14):
            for c in (28, 57, 86):
                z.run(j * XMB + c)
                z.run(z.at + 1, p(src, 1, 0), p(t.images, spot[0] - c * 16, spot[1] - j * 16), SUB)
        return z.finish()

    l = t.append([t.images, src], capture)
    for d in (1, 2, 4):
        l = t.mix(l, l, ADD, second=(d, 0))

    def paste(i, v):
        z = Read(i, v)
        for j in range(14):
            for c in (28, 57, 86):
                z.run(j * XMB + c, p(src))
                z.run(z.at + 1, p(l))
        z.run(N, p(src))
        return z.finish()

    return t.append([l, src], paste)


def barriers(i, v):
    z = Read(i, v)
    white = (0, 0, 127, 1)
    z.run(XMB, p(0), p(0), white)
    for y in range(1, 15):
        for x in range(4):
            z.run(y * XMB + x * 29 + 28)
            z.run(z.at + 1, p(0), p(0), white)
        z.run((y + 1) * XMB, p(0), p(0), white)
    z.run(N, p(0), p(0), white)
    return z.finish()


def base_refine(t, scores):
    z = quad_expand(t, scores)
    t.marks["nearest"] = z
    wall = t.append([], barriers)
    y = halo(t, t.images)
    c = t.linear(0, 0, 64)
    z = t.clamp(z, 29, 228)

    def tap(src, dx, dy):
        off = dx, dy
        a = t.mix(y, y, SUB, second=off)
        b = t.mix(y, y, SUB, offset=off)
        gap = t.linear(t.mix(a, b, (1, 1, -CUT, 1)), 63)
        deny = t.linear(gap, 5) if dx < 0 else t.mix(gap, wall, (5, 3, 0, 1), second=(dx, dy + 16))
        yes = t.mix(c, deny, (2, -1, 127, 1))
        return t.mix(t.mix(src, deny, SUB, offset=off), t.mix(src, yes, SUB), ADD)

    for r in PATH:
        for a, b in ((r, 0), (0, r)):
            if a:
                z = halo(t, z)
            u = t.mix(tap(z, a, b), tap(z, -a, -b))
            z = t.mix(u, t.linear(z, 1, -1))
    t.marks["guided"] = z
    mask = t.binary(z, 128)
    t.marks["mask"] = mask
    return mask


def blue(t):
    def draw(i, v):
        z = Read(i, v)
        for y in range(14):
            for lane in range(4):
                z.run(y * XMB + lane * 29)
                row = []
                for c, (r, k) in enumerate(blue_slots()[lane, y]):
                    ref = p(t.images, (k - lane * 29 - c) * 16, (r - y) * 16)
                    row.append((1, ref, ref, ONE))
                z.run(z.at + 28, items=row)
        return z.finish()

    return t.append([t.images], draw)


def average(t, z):
    for axis, box in ((0, 64), (1, 32)):

        def f(l, r, shift, w=MEAN):
            return t.mix(l, r, w, second=(0, shift) if axis else (shift, 0))

        d = 1
        while d < box:
            z = f(z, z, d)
            d *= 2
        pair = f(z, z, box)
        four = f(pair, pair, box * 2)
        three = f(pair, z, box * 2, (43, 21, 0, 64))
        z = f(four, three, box * 4, (37, 27, 0, 64))
    return z


def inv(t, z):
    return t.mix(t.linear(0, 0, 64), z, (2, -1, 127, 1))


def hard(t, z):
    return t.linear(t.linear(z, 63), 5)


def candidate(t, y, b, k):
    if k == 1:
        return t.mix(b, y, (6, -5, 0, 1))
    if k == 2:
        return t.mix(y, b, (6, -5, 0, 1))
    if k == 3:
        return y
    return inv(t, y)


def select(t, y, b, seed):
    # Choose the least first-frame disagreement. Code 0 retains the regular output.
    area = average(t, seed)
    area = t.mix(area, t.mix(area, inv(t, area), SUB), SUB)
    best = None
    for k in range(1, 5):
        q = candidate(t, y, b, k)
        mask = hard(t, t.linear(q, -1, 112))
        err = t.mix(t.mix(mask, seed, SUB), t.mix(seed, mask, SUB), ADD)
        loss = average(t, err)
        t.marks["err" + str(k)] = loss
        if best is None:
            best = loss
            label = t.linear(0, 0, k)
        else:
            delta = t.mix(best, loss, SUB)
            change = hard(t, delta)
            best = t.mix(best, delta, SUB)
            label = t.mix(
                t.mix(label, change, SUB), t.linear(t.linear(change, 1, -127), 1, k - 128), ADD
            )
    bad = t.mix(area, best, (-1, 3, 3, 1))
    bad = t.mix(bad, t.linear(best, 1, -20), ADD)
    return t.mix(label, hard(t, bad), SUB)


def spread_code(t, saved, initial):
    def draw(i, v):
        z = Read(i, v)
        for row in range(14):
            items = []
            for x in range(128):
                # A negative MV reads the top-left sample by normative border extension.
                ref = p(
                    saved, -x * 16 - (15 if initial else 0), -row * 16 + (-15 if initial else 384)
                )
                items.append((1, ref, ref, ONE))
            z.run(z.at + 128, items=items)
        return z.finish()

    return t.append([saved], draw)


def remember(t, keep):
    old = t.state
    src = t.color

    def draw(i, v):
        z = Read(i, v)
        z.run(MEMORY, p(old))
        z.run(MEMORY + 1, p(src, 0, -384))
        z.run(N, p(old))
        return z.finish()

    t.state = t.append([old, src], draw)
    return t.finish_reel([t.state if h == old else h for h in keep])


def pad(t, a, expanded=False):
    # Two guard macroblocks at every edge. Copy the last full block twice.
    def draw(i, v):
        z = Read(i, v)
        for row in range(18):
            r = max(0, min(row - 2, 13))
            if expanded:
                r += 2
            steps = []
            for lane in range(4):
                x = lane * 32
                off = 32 * lane + 2 if expanded else 29 * lane
                for left, width, k in [(0, 1, 0), (1, 1, 0), (2, 28, 0), (30, 1, 27), (31, 1, 27)]:
                    ref = p(a, (off + k - x - left) * 16, (r - row) * 16)
                    steps.append((width, ref, ref, ONE))
            z.run(z.at + 128, items=steps)
        return z.finish()

    return t.append([a], draw)


def unpad(t, a):
    def draw(i, v):
        z = Read(i, v)
        for r in range(14):
            for lane in range(4):
                z.run(r * XMB + lane * 29)
                z.run(z.at + 28, p(a, 16 * (3 * lane + 2), 32))
        return z.finish()

    return t.append([a], draw)


def blur(t, z, path):
    for d in path:
        for x, y in [(d, 0), (0, d)]:
            taps = t.mix(z, z, MEAN, (-x, -y), (x, y))
            z = t.mix(z, taps, MEAN)
    return z


def morph(t, m):
    # Suppress small islands and pits without replacing fur boundaries by rectangles.
    def either(a, d):
        a = t.mix(a, a, ADD, second=(d, 0))
        return t.mix(a, a, ADD, second=(0, d))

    def restore(z):
        q = inv(t, z)
        for d in (1, -1, 3, -3):
            q = either(q, d)
        q = inv(t, q)
        ng = inv(t, z)
        for j in range(8):
            q = t.mix(either(either(q, 1), -1), ng, SUB)
        return q

    return restore(inv(t, restore(inv(t, m))))


def refine(t, scores):
    old = base_refine(t, scores)
    s = t.marks["nearest"]
    b = blue(t)
    y = t.images
    if t.initial:
        sel = select(t, y, b, s)
        chosen = spread_code(t, sel, True)
    else:
        chosen = spread_code(t, 0, False)
    t.color = chosen
    t.marks["chosen"] = chosen
    guide = None
    for k in range(1, 5):
        # Select with two saturated subtractions. An unresolved clip is ignored below.
        a = t.linear(chosen, 1, -k)
        c = t.linear(chosen, -1, k)
        delta = hard(t, t.mix(a, c, ADD))
        val = t.mix(candidate(t, y, b, k), delta, SUB)
        guide = val if guide is None else t.mix(guide, val, ADD)
    key = blur(t, pad(t, guide), [1])
    evidence = t.mix(t.linear(0, 0, 106), key, (3, -3, 127, 1))
    conf = pad(t, t.clamp(s, 29, 228))
    prior = t.mix(blur(t, conf, [3, 2, 1]), blur(t, conf, [6, 4, 2, 1]))
    z = blur(t, t.mix(prior, evidence), [3, 2, 1])
    m = t.binary(z, 144)
    m = unpad(t, morph(t, pad(t, m, True)))
    use = hard(t, chosen)
    answer = t.mix(t.mix(m, inv(t, use), SUB), t.mix(old, use, SUB), ADD)
    chroma = (0, 0, 64, 1)
    f = t.mix(answer, answer, (ONE, chroma, chroma))
    c = (2, 0, 0, 1)
    t.marks["mask"] = t.mix(f, f, (ONE, c, c))
    return t.marks["mask"]


def make(g, pool, doc, initial, lanes=4):
    t = Reel(g, pool)
    t.initial = initial
    t.updates = []
    old = 0
    scores = None
    for lane in range(lanes):
        x = features(t, lane)
        if initial and lane == 0:
            weights = fit(t, x)
            old = carry(t, x, None, weights, doc, True)
            score = t.linear(t.images, offset=(896, 256))
        else:
            score, old = one(t, x, old, doc)
        t.trace[-1].update(saved=old)
        if scores is None:
            scores = score
        else:
            scores = spray(
                t, [(p(scores, *cell(k)), p(0), ONE) for k in range(lane)] + [(p(score), p(0), ONE)]
            )
    t.state = old
    t.marks["scores"] = scores
    masks = refine(t, scores)
    t.marks["views"] = []
    for j in range(int(initial), lanes):
        s = t.linear(masks, offset=(DELTA * j, 0))
        t.marks["views"].append(s)
    return t.compile_reel([0, old, masks])


def reset(part):
    i = part.at
    z = Read(i + 1, "reset")
    z.run(16 * XMB, p(i))
    z.run(N, p(part.state))
    return sample(z.finish())


class Compiler:
    def __init__(self, doc=None, batch=4):
        assert batch == 4
        if doc is None:
            doc = json.loads((here.parent / "Results/tracker.json").read_text())
        doc["algorithm"]["positions"] = doc["offsets"] + [[0, 0, 0]]
        self.width = batch
        self.doc = doc
        g, self.trunk, pool = prefix()
        self.g = g
        self.pool = pool
        self.cache = {}
        self.sha = sha(b"".join(self.trunk))

    def get(self, initial):
        if initial not in self.cache:
            t = make(self.g, self.pool, self.doc, initial, self.width)
            self.cache[initial] = t
            print(
                "Compiled", t.at, "pictures for", "learning" if initial else "tracking", flush=True
            )
        return self.cache[initial]

    def movie(self, shots, seed, path):
        assert len(shots) >= self.width and len(shots) % self.width == 0
        start = time.monotonic()
        blob = {}
        sizes = []
        times = []
        offsets = []
        counts = []
        loc = {}
        end = 0
        marks = []

        def add(name, chunks, ticks=None):
            nonlocal end
            if name not in blob:
                loc[name] = end
                blob[name] = b"".join(chunks)
                end += len(blob[name])
            offsets.append(loc[name])
            counts.append(len(chunks))
            sizes.extend(map(len, chunks))
            times.extend(ticks or [DT] * len(chunks))

        prior = None
        for j in range(0, len(shots), self.width):
            part = self.get(j == 0)
            args = [prior.at, prior.victim] if prior else []
            now = shots[j : j + self.width]
            add("input" + str(j), [rgb_key(now, *args)])
            if prior:
                add("reset" + str(prior.initial), [reset(prior)])
            off = len(sizes) - 1
            add("trunk", self.trunk)
            add("guide" + str(j), [guides(now, seed if j == 0 else None, *part.reader)])
            add("calibrate" if j == 0 else "track", part.tail)
            marks.append(
                dict(
                    offset=off,
                    labels=part.reader[0],
                    views=part.marks["views"],
                    trace=part.trace,
                    updates=part.updates,
                    weights=part.marks.get("weights", []),
                    mask=part.marks["mask"],
                    scores=part.marks["scores"],
                    nearest=part.marks["nearest"],
                )
            )
            prior = part
        hdr = header(sizes, times, [0], counts, offsets, end, clock=HZ, geometry=GEOMETRY)
        pack = b"".join([hdr, *blob.values()])
        path = Path(path)
        path.write_bytes(pack)
        meta = dict(
            marks=marks,
            sha256=sha(pack),
            frames=len(shots),
            pictures=len(sizes),
            bytes=len(pack),
            seconds=sum(times) / TS,
            network_sha256=self.sha,
            network_bytes=len(blob["trunk"]),
            network_offset=len(hdr) + loc["trunk"],
            query_pictures=prior.at + 1,
        )
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        print(
            "assembled",
            path.name,
            len(shots),
            len(pack),
            len(sizes),
            round(time.monotonic() - start, 2),
            flush=True,
        )
        return meta
