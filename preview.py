"""Display-only palettes and contact sheets. No learned inference."""

import json
import subprocess
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
palette = np.array(
    [
        [99, 183, 239],
        [37, 123, 84],
        [113, 107, 136],
        [172, 210, 96],
        [34, 109, 195],
        [227, 116, 78],
        [174, 129, 186],
        [244, 195, 71],
    ],
    np.uint8,
)


def png_pixels(files, shape):
    import struct
    import zlib

    # Read only the fixed grayscale layout written by extract.png.
    arrays = []
    for f in files:
        data = f.read_bytes()
        n = struct.unpack_from(">I", data, 33)[0]
        raw = zlib.decompress(data[41 : 41 + n])
        a = np.frombuffer(raw, np.uint8).reshape(shape[0], shape[1] + 1)
        if a[:, 0].any():
            raise ValueError("Expected filter zero.")
        arrays.append(a[:, 1:])
    return np.stack(arrays)


def project(z):
    matrix, bias = json.loads((here / "Examples/projection.json").read_text())
    rgb = np.clip(z @ np.array(matrix).T + bias, 0, 255).astype("B")
    return rgb.repeat(4, 1).repeat(4, 2)


def depth_colors(a):
    stops = np.array(
        [
            [0, 0, 4],
            [31, 12, 72],
            [85, 15, 109],
            [136, 34, 106],
            [186, 54, 85],
            [227, 89, 51],
            [249, 140, 10],
            [249, 201, 50],
            [252, 255, 164],
        ]
    )
    lo, hi = np.percentile(a, [0.5, 99.5])
    ramp = np.linspace(lo, max(hi, lo + 1), len(stops))
    lut = np.stack([np.interp(np.arange(256), ramp, c) for c in stops.T], axis=1)
    return lut.astype("B")[a]


def contact_sheet(subject, inputs, maps, target):
    if subject == "photos":
        rows = [
            inputs,
            project(np.load(maps / "features.npy")),
        ]
    elif subject == "scenes":
        rows = [
            inputs,
            palette[png_pixels(sorted(maps.glob("scene-*.png")), (112, 224))],
            depth_colors(png_pixels(sorted(maps.glob("outdoor-*.png")), (112, 224))),
        ]
    elif subject == "wolf":
        a = inputs[1:]
        mask = png_pixels(sorted(maps.glob("track-*.png")), (224, 448))
        rows = [a, np.where(mask[:, :, :, None] > 0, a, 255)]
    else:
        a = png_pixels(sorted(maps.glob("steady-*.png")), (112, 224))
        rows = [inputs, depth_colors(a)]
    idx = np.linspace(0, len(rows[0]) - 1, 6).round().astype(int)

    def strip(k):
        return np.concatenate([np.concatenate([row[i] for i in k], axis=1) for row in rows], axis=0)

    picture = np.concatenate([strip(idx[:3]), strip(idx[3:])], axis=0)
    h, w = picture.shape[:2]
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{w}x{h}",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-update",
            "1",
            str(target.resolve()),
        ],
        input=picture.tobytes(),
        check=True,
    )
