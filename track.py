"""Compile independent video and mask inputs into an H.264 tracker and read it with FFmpeg."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from extract import save_outputs
from preview import contact_sheet

sys.path.insert(0, str(Path(__file__).resolve().parent / "Compiler"))
from tracker import Compiler


def read(path, w, h, count=1, mask=False):
    vf = f"scale={w}:{h}:flags={'neighbor' if mask else 'area'}:force_original_aspect_ratio=increase,crop={w}:{h}"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path.resolve()),
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-frames:v",
        str(count),
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "gray" if mask else "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    data = np.frombuffer(subprocess.check_output(cmd), "B")
    if not data.size:
        raise ValueError("Missing input image or video.")
    return data.reshape(h, w) if mask else data.reshape(-1, h, w, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument(
        "mask", type=Path, help="White foreground on black, aligned with the first video frame."
    )
    parser.add_argument("--frames", type=int, default=12, help="Number of frames, a multiple of 4.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 4 or args.frames % 4:
        parser.error("Choose a positive multiple of four frames.")
    lo = read(args.clip, 224, 112, args.frames)
    hi = read(args.clip, 448, 224, args.frames)
    if len(lo) != args.frames or len(hi) != args.frames:
        parser.error("Clip too short. Try a smaller --frames value.")
    active = read(args.mask, 224, 112, mask=True) >= 128
    if active.all() or not active.any():
        parser.error("Include both foreground and background in your first-frame mask.")
    seed = np.where(active, 1, 2).astype("B")
    args.out.mkdir(parents=True)
    program = args.out / "Track.mp4"
    print("Avoid direct playback of the raw MP4. Open preview.png when ready.", flush=True)
    Compiler().movie(list(zip(lo, hi)), seed, program)
    save_outputs(program, args.out / "maps")
    contact_sheet("wolf", hi, args.out / "maps", args.out / "preview.png")


if __name__ == "__main__":
    main()
