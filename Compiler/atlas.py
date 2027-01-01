"""Mixed 2-D and linear storage for virtual image registers.

Most reductions can use the upper and lower strips consecutively on one
macroblock row and share a single prediction-weight table. Shifted stencils
need continuous vertical neighborhoods and are allocated as 2-D registers.
"""

from functools import lru_cache

import avc
import numpy as np
from circuit import NTX, NTY, PH, PW, SLOTS, STRIDE

RUN = PW // 8
STRIPS = PH // 8
ROW = NTX * RUN
COUNT = ROW * NTY * STRIPS
FLAT_N = NTX // STRIPS
LINEARS = tuple(
    i for i in range(NTX * NTY) if i // FLAT_N >= 8 or i % FLAT_N >= max(1, 16 // (RUN * STRIPS))
)
assert len(LINEARS) == len(SLOTS) and NTX % STRIPS == 0


@lru_cache(maxsize=4)
def positions(flat):
    if flat:
        return tuple(
            ((i % FLAT_N) * (PW * 2 * STRIPS), (i // FLAT_N) * 16, PW * 2, 0) for i in LINEARS
        )
    return tuple((i % NTX * PW * 2, i // NTX * PH * 2, 0, 16) for i in SLOTS)


def layout(g):
    spatial = {0, 1} | getattr(g, "spatial", set())
    for a in g.frames[2:]:
        for j in (0, 3):
            for n in np.unique(a[a[:, j + 2] != 0, j] // STRIDE):
                spatial.add(int(n))
    for o in g.readout():
        spatial.update((o // STRIDE).tolist())
    return [i not in spatial for i in range(len(g.frames))]


def pack(frame, table, victim, flat, recent=None):
    out = flat[frame]
    loc = positions(out)
    zero = (frame - 1, 0, 0)
    # Each flat register occupies a single contiguous run of eight MBs.
    # Vertical registers occupy two rows, each a contiguous run of four MBs.
    spans = []
    for j, (k, dx, dy, l, ex, ey, a, b, c, s) in enumerate(table.tolist()):
        x, y, xx, yy = loc[j]

        def arg(ch, u, v):
            q = ch // STRIDE
            ax, ay, bx, by = positions(flat[q])[ch % STRIDE]
            assert not v or not flat[q]
            return q, ax + u * 2 - x, ay + v * 2 - y, bx - xx, by - yy

        p, u, v, t, w = arg(k, dx, dy)
        q, h, i, g, r = arg(l, ex, ey)
        cf = a, b, c, s
        address = (y // 16) * ROW + (x // 16)
        for strip in range(STRIPS):
            run = (RUN, (p, u + t * strip, v + w * strip), (q, h + g * strip, i + r * strip), cf)
            spans.append((address + strip * (RUN if out else ROW), [run]))
    if not out:
        spans.sort(key=lambda t: t[0])
    parts = []
    addr = 0

    def remaining(to):
        if to > addr:
            parts.append(avc.bslice(frame, addr, [(to - addr, zero, zero, avc.IDENTITY)], victim))

    # Adjacent repeated tables may use a single B slice. Cross-row zero
    # displacement is also safe, with the two reference lists explicitly set.
    todo = []
    key = None
    start = None

    def flush():
        if not todo:
            return
        parts.append(avc.spatial_run(frame, start, todo, victim, recent))
        todo.clear()

    for at, runs in spans:
        assert addr <= at
        _, l, r, c = runs[0]
        ident = (l[0], r[0], c, at // ROW)
        if at != addr or ident != key:
            flush()
            remaining(at)
            addr = at
            key = ident
            start = at
        for n, p, q, co in runs:
            if todo and todo[-1][1:] == (p, q, co):
                todo[-1] = (todo[-1][0] + n, p, q, co)
            else:
                todo.append((n, p, q, co))
            addr += n
    flush()
    remaining(COUNT)
    return b"".join(parts)
