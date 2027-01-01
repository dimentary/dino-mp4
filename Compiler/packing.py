"""Address six input tensors and mux the shared sequence into an MP4."""

import avc
import numpy as np
from circuit import PH, PW, init
from container_mp4 import TS, header, sample
from native import CH, CW, canvas, tile_grid

HZ = 300
DT = TS // HZ


def put(six):
    assert six.shape == (6, 112, 224, 3) and six.dtype == np.uint8
    a = np.stack([init(x) for x in six])
    y, u, v = canvas()
    active = set()
    for k in range(48):
        i, j = tile_grid(k)
        for n in range(4):
            y[j + n // 2 : j + 2 * PH : 2, i + n % 2 : i + 2 * PW : 2] = a[n, k]
        for idx, d in enumerate((u, v), 4):
            d[j // 2 : j // 2 + PH, i // 2 : i // 2 + PW] = a[idx, k]
        for row in range(j // 16, j // 16 + PH // 8):
            for col in range(i // 16, i // 16 + PW // 8):
                active.add((row, col))
    return (y, u, v), active


def photo(six, positions=None):
    planes, active = put(six)
    return sample(avc.pcm(0, *planes, active=active, positions=positions))


def mux(parts, photos, path):
    # Each independent batch is an IDR followed by shared H.264 instructions.
    lengths = list(map(len, parts))
    sizes = []
    dt = []
    offsets = []
    counts = []
    key = []
    body = b"".join(parts)
    content = [body]
    offset = len(body)
    for pic in photos:
        key.append(len(sizes))
        content.append(pic)
        sizes.extend([len(pic), *lengths])
        dt.extend([DT] * (len(parts) + 1))
        offsets.extend([offset, 0])
        counts.extend([1, len(parts)])
        offset += len(pic)
    head = header(
        sizes, dt, key, counts, offsets, offset, clock=HZ, geometry=((CW, CH), (0, 0, CW, CH))
    )
    path.write_bytes(b"".join([head, *content]))
