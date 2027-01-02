"""Recompile the low-level network graph to H.264 from scratch. Only NumPy is required."""

import argparse
import hashlib
import json
from pathlib import Path

import avc
import native
import numpy as np
from circuit import STRIDE, Circuit
from packing import CH, CW, mux, photo, sample, tile_grid

here = Path(__file__).resolve().parent
results = here.parent / "Results"
all_heads = ["scene", "indoor", "outdoor", "sal", "macro"]


def attach(graph, which):
    """Link the head's local registers to the final features and RGB input."""
    if which == "sal":
        path = here / "sal.npz"
    else:
        path = (
            results / json.loads((results / "selected.json").read_text())[which] / (which + ".npz")
        )
    h = Circuit.load(path)
    dst = np.zeros(len(h.frames) * STRIDE, np.int32)
    dst[:32] = graph.out["semantic"]
    if which != "sal":
        dst[32:80] = np.arange(48)
    for i, constant in enumerate(h.consts):
        dst[STRIDE + i] = graph.constant(constant)
    for i, table in enumerate(h.frames[2:], 2):
        ops = table.copy()
        ops[:, [0, 3]] = dst[table[:, [0, 3]]]
        dst[i * STRIDE : i * STRIDE + len(ops)] = graph.instructions(h.labels[i], ops)
    return {name: dst[v] for name, v in h.out.items()}


def compile_model(output, heads, hardware_safe=False):
    if len(set(heads)) != len(heads):
        raise ValueError("Select each head at most once.")
    if output.exists():
        raise FileExistsError(f"Choose a new folder. {output} exists.")
    g = Circuit.load(here / "backbone.npz")
    marks = {"z": g.out["semantic"]}
    for task in heads:
        h = attach(g, task)
        marks[task] = h["out"]
        if task == "scene":
            marks["logits"] = h["scores"]
    g.spatial = set()
    meta = {}
    for key, ids in marks.items():
        picture = np.unique(ids // STRIDE)
        assert len(picture) == 1
        number = int(picture[0])
        g.spatial.add(number)
        slots = (ids % STRIDE).tolist()
        meta[key] = dict(
            frame=number, slots=slots, locations=[list(map(int, tile_grid(j))) for j in slots]
        )
    print("Emitting", len(g.frames), "pictures for", ", ".join(marks), flush=True)
    previous = avc.HARDWARE_SAFE
    avc.HARDWARE_SAFE = hardware_safe
    try:
        raw, _ = native.program(g)
    finally:
        avc.HARDWARE_SAFE = previous
    commands = list(map(sample, raw))
    rgb = np.load(here / "inputs.npz", allow_pickle=False)["x"]
    index = [0] * (CW * CH // 256)
    pic = photo(rgb, positions=index)
    output.mkdir(parents=True)
    target = output / "Photos.mp4"
    mux(commands, [pic], target)
    f = target.read_bytes()
    selectors = dict(
        sha256=hashlib.sha256(f).hexdigest(),
        address=f.index(b"stco") + 12,
        size=f.index(b"stsz") + 16,
        tiles=[list(map(int, tile_grid(j))) for j in range(48)],
        indices=index,
    )
    if hardware_safe:
        selectors["hardware_safe"] = True
        selectors["program_sha256"] = hashlib.sha256(b"".join(commands)).hexdigest()
    (output / "Photos.json").write_text(json.dumps(meta, indent=2))
    (output / "Input.json").write_text(json.dumps(selectors, separators=(",", ":")))
    print(len(f), "bytes", selectors["sha256"])
    if heads == all_heads and not hardware_safe:
        expected = json.loads((results / "verify-photo.json").read_text())["sha256"]
        if selectors["sha256"] != expected:
            raise RuntimeError("The MP4 differs from the release.")
        print("Byte-for-byte match with the full release.")
    if hardware_safe:
        print("Hardware-safe explicit motion: release bitstream hash intentionally changes.")
    print("Raw intermediate pictures flash. Use run.py or extract.py to inspect the outputs.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path, help="Fresh destination folder")
    cli.add_argument(
        "--heads",
        default=all_heads,
        nargs="*",
        choices=all_heads,
        help="Default is all five heads. Use --heads alone for features only.",
    )
    cli.add_argument("--hardware-safe", action="store_true", help="Replace spatial-direct B-skip compression with equivalent explicit motion.")
    args = cli.parse_args()
    compile_model(args.out, args.heads, args.hardware_safe)
