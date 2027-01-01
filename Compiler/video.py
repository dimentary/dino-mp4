"""Compile a motion-sensitive five-frame depth filter into the same H.264 stream.

Process six contiguous strips of the timeline in parallel. A two-frame halo at
both ends makes the answer independent of the boundaries between strips.
See docs/codec.md for the arithmetic and the memory layout.
"""

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import atlas
import avc
import numpy as np
from build import STRIDE, Circuit, attach, here, native
from circuit import wts
from packing import CH, CW, DT, HZ, header, photo, put, sample, tile_grid


def shutter(g, now):
    # Four maps kept across iterations, at their original 4x4 subpixel phases.
    a, b, c, d = np.arange(48, 112).reshape(4, 16)
    neighbors = np.array([a, b, d, now])
    center = np.broadcast_to(c, neighbors.shape)

    def sub(x, y):
        return g.op("positive difference", x, y, wts(1, -1))

    def add(x, y):
        return g.op("sum", x, y, wts(1, 1))

    def mean(x, y):
        return g.op("average", x, y, wts(1, 1, 0, 2))

    rise = sub(neighbors, center)
    fall = sub(center, neighbors)
    level = add(rise, fall)
    limits = np.array([54, 72, 72, 54])[:, None]
    room = g.op("reject different surfaces", level, level, wts(-1, 0, limits))
    up = sub(rise, sub(rise, room))
    down = sub(fall, sub(fall, room))
    near = add(sub(center, down), up)
    outer, inner = mean(near[:2], near[3:1:-1])
    middle = g.op("center and distant taps", c, outer, wts(3, 1, 0, 4))
    return mean(inner, middle)


def bridge(index, current):
    # Copy the next input and slide the depth window forward by one.
    # MMCO 5 makes this composite the next frame zero. The network's
    # instructions can therefore be addressed again without rewriting them.
    ref = index - 1
    spans = []
    for slot in range(112):
        x, y = tile_grid(slot)
        if slot < 48:
            pic, source = ref, slot
        elif slot < 96:
            pic, source = 0, slot + 16
        else:
            pic, source = current, slot - 96
        sx, sy = tile_grid(source)
        a = (pic, sx - x, sy - y)
        for dy in range(0, 64, 16):
            spans.append(((y + dy) // 16 * (CW // 16) + x // 16, (8, a, a, avc.IDENTITY)))
    todo = []
    at = 0
    same = (ref, 0, 0)
    for start, op in sorted(spans):
        assert at <= start
        if start > at:
            todo.append((start - at, same, same, avc.IDENTITY))
        todo.append(op)
        at = start + 8
    if at < CW * CH // 256:
        todo.append((CW * CH // 256 - at, same, same, avc.IDENTITY))
    return sample(avc.picture(index, todo, "reset"))


def make(model):
    """Reuse the frozen photo program through its close-up head."""
    model = Path(model)
    f = (model / "Photos.mp4").read_bytes()
    if hashlib.sha256(f).hexdigest() != json.loads((model / "Input.json").read_text())["sha256"]:
        raise ValueError("The program and input index do not match.")
    meta = json.loads((model / "Photos.json").read_text())
    g = Circuit.load(here / "backbone.npz")
    g.spatial = set()
    for k in ("scene", "indoor", "outdoor", "sal", "macro"):
        h = attach(g, k)
        now = h["out"]
        if int(now[0] // STRIDE) != meta[k]["frame"]:
            raise ValueError("Compile the default photo heads first.")
    start = len(g.frames)
    current = start - 1
    assert np.array_equal(now, current * STRIDE + np.arange(16))
    g.spatial.add(current)
    out = shutter(g, now)
    end = len(g.frames)
    assert np.array_equal(out, (end - 1) * STRIDE + np.arange(16))
    g.spatial.add(end - 1)
    last, _ = g.life(g.readout())
    last[0] = last[1] = last[current] = end + 2
    pool = native.Alloc()
    flat = atlas.layout(g)
    for i in range(start):
        pool.step(i, last, g.sources(i) if i >= 2 else set())
    tail = []
    for i in range(start, end):
        victim = pool.step(i, last, g.sources(i))
        tail.append(sample(atlas.pack(i, g.frames[i], victim, flat)))
    victim = min(q for q in pool.slots if q not in [0, 1, current, end - 1])
    n = f.index(b"stsz") + 16
    sizes = list(struct.unpack_from(">" + str(current) + "I", f, n + 4))
    base = f.index(b"mdat") + 4
    head = f[base : base + sum(sizes)]
    cross = bridge(end + 1, current)
    return dict(
        code=head + b"".join(tail),
        suffix=b"".join(tail),
        sizes=sizes + list(map(len, tail)),
        join=cross,
        number=end,
        victim=int(victim),
        raw=current,
        steady=end - 1,
        features=meta["z"]["frame"],
        scene=meta["scene"]["frame"],
        indoor=meta["indoor"]["frame"],
        outdoor=meta["outdoor"]["frame"],
        sal=meta["sal"]["frame"],
    )


def indices(count):
    if count < 1:
        raise ValueError("At least one frame is required.")
    width = (count + 5) // 6
    return np.clip(np.arange(-2, width + 2)[:, None] + width * np.arange(6), 0, count - 1)


def timeline(core, n, append):
    """Describe each chunk with offsets into one shared instruction buffer."""
    recorded = []
    for j, ids in enumerate(indices(n)):
        append("input", j, ids)
        if j:
            append("reset", j, None)
        here = append("program", j, None) - 1
        recorded.append(here)
    return recorded


def encode(core, frames, path):
    sizes = []
    counts = []
    offsets = []
    blob = [core["code"], core["join"]]
    start = sum(map(len, blob))

    def chunk(k, j, ids):
        nonlocal start
        idx = len(sizes)
        if k == "input":
            if j:
                planes, active = put(frames[ids])
                p = sample(avc.pcm(core["number"], *planes, victim=core["victim"], active=active))
            else:
                p = photo(frames[ids])
            offsets.append(start)
            blob.append(p)
            start += len(p)
            lengths = [len(p)]
        elif k == "reset":
            offsets.append(len(core["code"]))
            lengths = [len(core["join"])]
        else:
            offsets.append(0)
            lengths = core["sizes"]
        sizes.extend(lengths)
        counts.append(len(lengths))
        return idx

    offsets0 = timeline(core, len(frames), chunk)
    h = header(
        sizes,
        [DT] * len(sizes),
        [0],
        counts,
        offsets,
        start,
        clock=HZ,
        geometry=((CW, CH), (0, 0, CW, CH)),
    )
    with Path(path).open("wb") as out:
        out.write(h)
        for piece in blob:
            out.write(piece)
    picks = {
        name: [base + core[name] for base in offsets0[2:-2]]
        for name in ["features", "scene", "indoor", "outdoor", "sal", "raw"]
    }
    picks["steady"] = [base + core["steady"] for base in offsets0[4:]]
    return dict(frames=len(frames), pictures=len(sizes), pick=picks)


def read_frames(src, start, rate, count):
    if count < 1 or rate <= 0 or start < 0:
        raise ValueError("Check the start time, frame rate and frame count.")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(start),
        "-i",
        str(Path(src).resolve()),
        "-vf",
        f"fps={rate},scale=224:112:force_original_aspect_ratio=increase,crop=224:112",
        "-frames:v",
        str(count),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    return np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(-1, 112, 224, 3)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("clip")
    cli.add_argument("--start", type=float, default=0)
    cli.add_argument("--count", type=int, default=24)
    cli.add_argument("--fps", type=float, default=10)
    cli.add_argument("--model", type=Path, default=here.parent / "Demo")
    cli.add_argument("--out", type=Path, required=True, help="New folder")
    args = cli.parse_args()
    frames = read_frames(args.clip, args.start, args.fps, args.count)
    core = make(args.model)
    args.out.mkdir(parents=True)
    plan = encode(core, frames, args.out / "Video.mp4")
    (args.out / "Video.json").write_text(json.dumps(plan, indent=2))
    print(len(frames), "input frames,", plan["pictures"], "coded pictures")
    print("Raw intermediate pictures flash. Use extract.py to read the output maps.")
