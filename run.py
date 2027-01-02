"""Run DINO.mp4 on local photos or a video using Python 3.10+ and stock FFmpeg.
No Python packages are needed. Uses Photos.mp4 and its two JSON indexes from the compiled model directory.
"""

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from extract import extract, png

base = Path(__file__).resolve().parent / "Demo"
frame_size = 224 * 112 * 3
tasks = {
    "features": "z",
    "scene": "scene",
    "indoor": "indoor",
    "outdoor": "outdoor",
    "sal": "sal",
    "macro": "macro",
}
shapes = {
    "z": (28, 56, 32),
    "scene": (112, 224),
    "indoor": (112, 224),
    "outdoor": (112, 224),
    "sal": (112, 224),
    "macro": (112, 224),
}


def save_array(path, rows, shape):
    """Store raw outputs as ordinary unsigned-byte NumPy arrays in C order."""
    desc = repr(dict(descr="|u1", fortran_order=False, shape=(len(rows), *shape))).encode()
    desc += b" " * ((53 - len(desc)) % 64) + b"\n"
    with path.open("xb") as stream:
        stream.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(desc)) + desc)
        for a in rows:
            assert len(a) == math.prod(shape)
            stream.write(a)


class Program:
    """Scatter six RGB rasters into one input picture. The entire program tail stays identical."""

    def __init__(self, model=base):
        self.folder = base = Path(model)
        self.available = json.loads((base / "Photos.json").read_text())
        raw = (base / "Photos.mp4").read_bytes()
        m = json.loads((base / "Input.json").read_text())
        if hashlib.sha256(raw).hexdigest() != m["sha256"]:
            raise ValueError("The MP4 and input index belong to different releases.")
        self.addr = m["address"]
        self.size = m["size"]
        p, h = struct.unpack_from(">II", raw, self.addr)
        self.head = raw[:h]
        self.code = raw[h:p]
        self.kind = raw[p + 4 : p + 5]
        self.template = raw[p + 5 :].replace(b"\0\0\3", b"\0\0")
        # Destinations within H.264 PCM macroblocks. RGB channels and 4x4 spatial phases
        # occupy separate tiles. Four lanes use luma and two use the chroma planes.
        index = [None] * frame_size
        for ch, (tx, ty) in enumerate(m["tiles"]):
            for y in range(28):
                py = ty + 2 * (y + 2)
                i = 3 * ((4 * y + ch // 4 % 4) * 224 + ch % 4) + ch // 16
                for x in range(56):
                    px = tx + 2 * (x + 4)
                    offset = m["indices"][(py // 16) * 128 + px // 16]
                    a = offset + (py % 16) * 16 + px % 16
                    b = offset + 256 + (py % 16 // 2) * 8 + px % 16 // 2
                    index[i] = (a, b)
                    i += 12
        self.index = index

    def write(self, rows, path):
        if not 1 <= len(rows) <= 6 or any(len(x) != frame_size for x in rows):
            raise ValueError("Expected one to six RGB24 images measuring 224 by 112.")
        a, b, c, d, e, f = list(rows) + [rows[-1]] * (6 - len(rows))
        buf = bytearray(self.template)
        for (u, v), j, k, l, m, n, o in zip(self.index, a, b, c, d, e, f):
            buf[u] = j
            buf[u + 1] = k
            buf[u + 16] = l
            buf[u + 17] = m
            buf[v] = n
            buf[v + 64] = o
        coded = self.kind + re.sub(b"\x00\x00(?=[\x00-\x03])", b"\0\0\3", buf)
        size = 4 + len(coded)
        head = bytearray(self.head)
        struct.pack_into(">II", head, self.addr, len(head), len(head) + size)
        struct.pack_into(">I", head, self.size, size)
        struct.pack_into(">I", head, len(head) - 8, 8 + size + len(self.code))
        with path.open("xb") as dst:
            dst.write(head)
            dst.write(struct.pack(">I", len(coded)))
            dst.write(coded)
            dst.write(self.code)

    def predict(self, rows, task="all", threads=8, export=None, vaapi_device=None, qsv=False, nvdec_device=None):
        """One pass. Return a dictionary of lists of bytes. Rows are RGB24, centered in advance."""
        keys = (
            [v for v in tasks.values() if v in self.available] if task == "all" else [tasks[task]]
        )
        if set(keys) - self.available.keys():
            raise ValueError("Requested task is absent from this build.")
        with tempfile.TemporaryDirectory() as tmp:
            movie = Path(export) if export else Path(tmp) / "batch.mp4"
            self.write(rows, movie)
            return {
                ("features" if key == "z" else key): arrays[: len(rows)]
                for key, w, h, arrays in extract(
                    movie, keys, threads=threads, known_input=True,
                    model=self.folder, vaapi_device=vaapi_device, qsv=qsv, nvdec_device=nvdec_device
                )
            }


def inputs(args):
    for path in args.input:
        if not path.is_file():
            raise FileNotFoundError(path)
        command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4"]
        if args.start:
            command += ["-ss", str(args.start)]
        vf = "scale=224:112:force_original_aspect_ratio=increase:flags=area,crop=224:112,format=rgb24"
        if args.fps:
            vf = "fps=" + str(args.fps) + "," + vf
        command += [
            "-i",
            str(path.resolve()),
            "-map",
            "0:v:0",
            "-an",
            "-frames:v",
            str(args.frames),
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
        with subprocess.Popen(command, stdout=subprocess.PIPE) as p:
            count = 0
            while data := p.stdout.read(frame_size):
                if len(data) != frame_size:
                    raise ValueError("Incomplete source frame")
                count += 1
                yield data
            if p.wait() != 0 or not count:
                raise ValueError("No readable frames from " + str(path))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "input", type=Path, nargs="+", help="Local photographs or video files in order"
    )
    cli.add_argument("--out", type=Path, required=True, help="New output directory")
    cli.add_argument("--task", choices=["all", *tasks], default="all")
    cli.add_argument("--frames", type=int, default=1, help="Maximum frames per file, default 1")
    cli.add_argument(
        "--fps", type=float, help="Sample videos at this rate. Default uses consecutive frames."
    )
    cli.add_argument(
        "--start", type=float, default=0, help="Seek to this many seconds into each video"
    )
    cli.add_argument(
        "--model", type=Path, default=base, help="Compiled program folder, default Demo"
    )
    cli.add_argument("--threads", type=int, default=8)
    hardware = cli.add_mutually_exclusive_group()
    hardware.add_argument("--nvdec-device", type=int, help="NVIDIA NVDEC CUDA device index for a --hardware-safe photo model (e.g. 0)")
    hardware.add_argument("--qsv", action="store_true", help="Intel Quick Sync H.264 decoder for a --hardware-safe photo model")
    hardware.add_argument("--vaapi-device", type=Path, help="VA-API render device for a --hardware-safe photo model")
    cli.add_argument(
        "--export",
        action="store_true",
        help="Save the raw computation MP4 with inputs. Avoid direct playback.",
    )
    cli.add_argument(
        "--png",
        action="store_true",
        help="Also save raw eight-bit grayscale maps. Labels are IDs 0 through 7.",
    )
    a = cli.parse_args()
    if a.frames < 1 or a.threads < 1 or a.start < 0 or (a.fps is not None and a.fps <= 0):
        cli.error("Invalid frame count, threads, start or rate.")
    for f in a.input:
        if not f.is_file():
            cli.error("No such file " + str(f))
    if a.out.exists():
        cli.error(f"Choose a new output directory. {a.out} is already present.")
    if not (a.model / "Photos.mp4").is_file():
        cli.error("Choose a compiled model folder with --model. See Compiler/README.md.")
    tic = time.monotonic()
    prog = Program(a.model)
    if a.task != "all" and tasks[a.task] not in prog.available:
        cli.error("The selected model has no " + a.task + " output.")
    a.out.mkdir(parents=True, exist_ok=False)
    import itertools

    stream = inputs(a)
    j = 0
    outputs = {}
    batch = 0
    while rows := list(itertools.islice(stream, 6)):
        batch += 1
        q = prog.predict(
            rows, a.task, a.threads,
            a.out / f"batch-{batch:03}.mp4" if a.export else None,
            a.vaapi_device, a.qsv, a.nvdec_device
        )
        for key, items in q.items():
            outputs.setdefault(key, []).extend(items)
            if a.png and key != "features":
                for i, arr in enumerate(items, j + 1):
                    (a.out / f"{key}-{i:04}.png").write_bytes(png(arr, 224, 112))
        j += len(rows)
        print(j, "frames processed", flush=True)
    for k, items in outputs.items():
        save_array(a.out / (k + ".npy"), items, shapes[tasks[k]])
    sec = time.monotonic() - tic
    print(f"{j} frames in {sec:.3f} s · {j / sec:.2f} frames/s")


if __name__ == "__main__":
    main()
