"""Compile and check an example against the published reference hashes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from extract import save_outputs
from preview import contact_sheet

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base / "Compiler"))
import video
from build import all_heads, compile_model
from tracker import Compiler


def check(a, b, name):
    if a != b:
        raise RuntimeError(f"{name} differs from the reference. Got {a}, expected {b}.")
    print(name, "verified", flush=True)


def load_result(name):
    return json.loads((base / "Results" / name).read_text())


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("subject", choices=["wolf", "photos", "scenes", "bird"])
    cmd.add_argument("--out", type=Path, required=True, help="New folder")
    cmd.add_argument("--full", action="store_true", help="Use the full clip instead of 12 frames.")
    cmd.add_argument("--model", type=Path, help="Reuse a full photo build for the bird or photos.")
    args = cmd.parse_args()
    directory = args.out
    directory.mkdir(parents=True)
    print("Raw H.264 pictures flash. Open preview.png after extraction.", flush=True)
    maps = directory / "maps"
    if args.subject == "wolf":
        n = 160 if args.full else 12
        with np.load(base / "Examples/wolf.npz") as f:
            lo, hi, ann = f["lo"][:n], f["hi"][:n], f["seed"]
        ref = load_result(f"public-track{n}.json")
        path = directory / "Track.mp4"
        record = Compiler().movie(list(zip(lo, hi)), ann, path)
        check(record["sha256"], ref["sha256"], "Wolf program")
        check(record["pictures"], ref["pictures"], "Picture count")
        result = save_outputs(path, maps)
        check(result["track"], ref["mask_sha256"], "Masks")
        check(json.loads((maps / "weights.json").read_text()), ref["values"], "Four weight updates")
        inputs = hi
    else:
        model = args.model or directory / "model"
        if not args.model:
            compile_model(model, all_heads)
        if args.subject == "scenes":
            from run import Program

            inputs = np.load(base / "Examples/scenes.npz")["x"]
            path = directory / "Scenes.mp4"
            Program(model).write([x.tobytes() for x in inputs], path)
            ref = load_result("scenes.json")
            result = save_outputs(path, maps, ["scene", "outdoor"], model)
            for key in result:
                check(result[key], ref[key], key)
        elif args.subject == "photos":
            inputs = np.load(base / "Compiler/inputs.npz")["x"]
            ref = load_result("verify-photo.json")
            path = model / "Photos.mp4"
            check(hashlib.sha256(path.read_bytes()).hexdigest(), ref["sha256"], "Photos program")
            result = save_outputs(path, maps, ["all"], model)
            for k in result:
                check(result[k], ref[k]["sha256"], k)
        else:
            inputs = np.load(base / "Examples/bird.npz")["x"]
            if not args.full:
                inputs = inputs[60:72]
            path = directory / "Video.mp4"
            plan = video.encode(video.make(model), inputs, path)
            path.with_suffix(".json").write_text(json.dumps(plan, indent=2) + "\n")
            ref = load_result("bird8.json")
            if args.full:
                check(hashlib.sha256(path.read_bytes()).hexdigest(), ref["video"], "Bird program")
            result = save_outputs(path, maps, ["macro", "steady"], model)
            if args.full:
                check(result["macro"], ref["raw"]["digest"], "Single-frame depth")
                check(result["steady"], ref["steady"]["digest"], "Filtered depth")
            else:
                small = load_result("bird12.json")
                for key in result:
                    check(result[key], small[key], key)
    contact_sheet(args.subject, inputs, maps, directory / "preview.png")
    print("Open", directory / "preview.png")


if __name__ == "__main__":
    main()
