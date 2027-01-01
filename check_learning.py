"""Same four RGB frames, same H.264 instructions, opposite first-frame labels."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from extract import extract

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "Compiler"))
from tracker import Compiler


def packets(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_packets",
        "-show_data_hash",
        "sha256",
        "-show_entries",
        "packet=data_hash",
        "-of",
        "json",
        str(path),
    ]
    return [p["data_hash"] for p in json.loads(subprocess.check_output(cmd))["packets"]]


def run():
    with np.load(root / "Examples/wolf.npz") as example:
        inputs = list(zip(example["lo"][:4], example["hi"][:4]))
        labels = example["seed"]
    compiler = Compiler()
    hashes = []
    values = []
    with tempfile.TemporaryDirectory() as d:
        for j, seed in enumerate([labels, 3 - labels]):
            path = Path(d) / f"{j}.mp4"
            record = compiler.movie(inputs, seed, path)
            hashes.append(packets(path))
            _, _, _, maps = next(extract(path, ["weights"]))
            values.append(np.array([list(m) for m in maps], int) - 15)
    # The first guide immediately follows the RGB picture and frozen backbone.
    guide = 1 + len(compiler.trunk)
    different = [i for i, (x, y) in enumerate(zip(*hashes)) if x != y]
    if len(hashes[0]) != len(hashes[1]) or different != [guide]:
        raise RuntimeError("More than the first guide sample changed.")
    reference = json.loads((root / "Results/public-track12.json").read_text())
    np.testing.assert_array_equal(values[0], reference["values"])
    changed = np.count_nonzero(values[0] != values[1], axis=1)
    if not changed[-1]:
        raise RuntimeError("Classifier did not respond to the annotation.")
    return dict(
        pictures=len(hashes[0]),
        only_changed_input_picture=guide,
        weight_pictures=record["marks"][0]["weights"],
        changed_coefficients=changed.tolist(),
        original=values[0].tolist(),
        swapped=values[1].tolist(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    result = json.dumps(run(), indent=2)
    print(result)
    if args.save:
        with args.save.open("x") as f:
            f.write(result + "\n")
