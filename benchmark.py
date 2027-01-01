"""Time six-lane CPU inference on the bundled RGB frames, with byte checks."""

import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

from run import Program, tasks

base = Path(__file__).resolve().parent


def benchmark(model, rounds=6, threads=8):
    program = Program(model)
    inp = [r.tobytes() for r in np.load(base / "Compiler/inputs.npz")["x"]]
    ref = json.loads((base / "Results/verify-photo.json").read_text())
    order = ["features", "scene", "outdoor", "all"]
    timing = {k: [] for k in order}
    rng = random.Random(42)
    # One warmup per mode. Rotate the six distinct images across the six positions.
    for i in range(-1, rounds):
        j = i % 6
        rng.shuffle(order)
        for key in order:
            start = time.perf_counter()
            result = program.predict(inp[j:] + inp[:j], key, threads)
            elapsed = time.perf_counter() - start
            if i >= 0:
                timing[key].append(elapsed)
            for k, rows in result.items():
                if (
                    hashlib.sha256(b"".join(rows[-j:] + rows[:-j])).hexdigest()
                    != ref[tasks[k]]["sha256"]
                ):
                    raise ValueError(f"Wrong {k} values after rotation {j}")
            print(i, key, round(elapsed, 4), flush=True)
    summary = dict(
        ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        os=platform.system(),
        cpu=platform.machine(),
        threads=threads,
        batches=rounds,
        images=6 * rounds,
        method="Stock FFmpeg, six RGB inputs in memory. Includes packing, temporary MP4, process launch, decode and map extraction. Excludes loading input files and saving results. One warmup per task. Six fixed photographs rotated across lanes. Output hashes checked outside timed region.",
        program=ref["sha256"],
    )
    if platform.system() == "Darwin":
        info = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        if info.returncode == 0:
            summary["chip"] = info.stdout.strip()
    for key, values in timing.items():
        summary[key] = dict(
            seconds=values,
            median_seconds=statistics.median(values),
            images_per_second=6 * rounds / sum(values),
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=base / "Demo")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.rounds) <= 0:
        parser.error("Expected positive counts.")
    s = json.dumps(benchmark(args.model, args.rounds, args.threads), indent=2)
    print(s)
    if args.save:
        with args.save.open("x") as stream:
            stream.write(s + "\n")
