"""Compile and execute the tile graph. Input packing has no learned steps."""

import atlas
import avc
import numpy as np
from circuit import HEIGHT, NTX, NTY, PH, PW, SLOTS, WIDTH

CW, CH = NTX * PW * 2, NTY * PH * 2
FPS = 60
XMB, YMB = CW // 16, CH // 16
FRAME = (0, 0, WIDTH, HEIGHT)
MAXREF = 16


def tile_grid(j):
    idx = SLOTS[j]
    return idx % NTX * PW * 2, idx // NTX * PH * 2


BASE = np.array([tile_grid(i) for i in range(len(SLOTS))], int)


def canvas():
    return [np.full((CH // s, CW // s), 128, np.uint8) for s in (1, 2, 2)]


def cblocks(xs):
    # Each element is a logical 8x8 tile. Replicate on luma and each chroma plane.
    return xs.repeat(2, axis=0).repeat(2, axis=1).tobytes() + xs.tobytes() * 2


def constant_blocks(parts, start=0):
    result = {}
    for j, plane in enumerate(parts, start):
        x, y = tile_grid(j)
        for dy in range(0, PH, 8):
            for dx in range(0, PW, 8):
                address = (y // 16 + dy // 8) * XMB + x // 16 + dx // 8
                result[address] = cblocks(plane[dy : dy + 8, dx : dx + 8])
    return result


class Alloc:
    def __init__(self, high=MAXREF):
        self.high = high
        self.slots = set()

    def step(self, index, last, sources):
        missing = sources - self.slots
        if missing:
            raise ValueError(f"At picture {index}, absent {missing}")
        dispose = None
        if len(self.slots) >= self.high:
            frees = [s for s in self.slots if last[s] <= index and s != index - 1]
            if not frees:
                frees = [s for s in self.slots if last[s] <= index]
            if not frees:
                raise ValueError(
                    f"Out of pictures at {index}, next free picture {min(last[k] for k in self.slots)}"
                )
            dispose = min(frees)
            self.slots.remove(dispose)
        self.slots.add(index)
        return dispose


def program(g):
    last, _ = g.life(g.readout())
    # The raw input is an additional long-lived register for the renderer.
    last[0] = last[1] = len(last) + 1
    pool = Alloc()
    for j in range(2):
        pool.step(j, last, set())
    flat = atlas.layout(g)
    parts = [avc.constants(1, CW, CH, constant_blocks(g.consts))]
    for n, k in enumerate(g.frames[2:], 2):
        victim = pool.step(n, last, g.sources(n))
        parts.append(atlas.pack(n, k, victim, flat))
    return parts, pool
