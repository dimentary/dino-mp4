"""One MP4 track. For multiple batches
the sample-to-chunk and chunk-offset tables can address one shared program.
"""

import struct
from itertools import groupby

import avc
from native import CH, CW, FRAME, HEIGHT, MAXREF, WIDTH

START = b"\0\0\0\1"
TS = 60000
CLOCK = 480


def u32(*a):
    return struct.pack(">" + str(len(a)) + "I", *a)


def u16(*a):
    return struct.pack(">" + str(len(a)) + "H", *a)


def box(typ, *a):
    data = b"".join(a)
    return u32(len(data) + 8) + typ.encode("ascii") + data


def full(typ, *a, flags=0):
    return box(typ, u32(flags), *a)


def split(b):
    assert b.startswith(START)
    return b.split(START)[1:]


def sample(nals):
    return b"".join(u32(len(u)) + u for u in split(nals))


def table(n, entries):
    entries = list(entries)
    return full(n, u32(len(entries)), *(u32(*a) for a in entries))


MATRIX = u32(65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
FTYP = box("ftyp", b"isom", u32(512), b"isomiso2avc1mp41")


def description(clock, coded=(CW, CH), crop=FRAME):
    sps, pps = split(avc.headers(*coded, clock, MAXREF, crop, variable=True))
    config = box(
        "avcC", bytes([1]) + sps[1:4] + b"\xff\xe1", u16(len(sps)), sps, b"\1", u16(len(pps)), pps
    )
    name = b"Darkroom"
    avc1 = box(
        "avc1",
        bytes(6),
        u16(1),
        bytes(16),
        u16(*crop[2:]),
        u32(72 << 16, 72 << 16, 0),
        u16(1),
        bytes([len(name)]) + name.ljust(31, b"\0"),
        u16(24, 65535),
        config,
    )
    return full("stsd", u32(1), avc1)


def header(sizes, durations, keys, chunk_counts, offsets, bytesize, clock=CLOCK, geometry=None):
    assert len(sizes) == len(durations) == sum(chunk_counts)
    assert len(chunk_counts) == len(offsets)
    assert min(durations) > 0
    total = sum(durations)
    mvhd = full("mvhd", u32(0, 0, TS, total, 65536), u16(256), bytes(10), MATRIX, bytes(24), u32(2))
    w, h = (WIDTH, HEIGHT) if geometry is None else geometry[1][2:]
    tkhd = full("tkhd", u32(0, 0, 1, 0, total), bytes(16), MATRIX, u32(w << 16, h << 16), flags=3)
    mdhd = full("mdhd", u32(0, 0, TS, total), u16(0x55C4, 0))
    hdlr = full("hdlr", u32(0), b"vide", bytes(12), b"AVC prediction circuit\0")
    vmhd = full("vmhd", bytes(8), flags=1)
    dinf = box("dinf", full("dref", u32(1), full("url ", flags=1)))
    stts = table("stts", ((len(list(g)), t) for t, g in groupby(durations)))
    stss = table("stss", ((k + 1,) for k in keys))
    stsc = table(
        "stsc",
        ((i + 1, n, 1) for i, n in enumerate(chunk_counts) if not i or n != chunk_counts[i - 1]),
    )
    stsz = full("stsz", u32(0, len(sizes), *sizes))

    def build(delta):
        stco = table("stco", ((o + delta,) for o in offsets))
        stbl = box("stbl", description(clock, *(geometry or ())), stts, stss, stsc, stsz, stco)
        minf = box("minf", vmhd, dinf, stbl)
        mdia = box("mdia", mdhd, hdlr, minf)
        return FTYP + box("moov", mvhd, box("trak", tkhd, mdia)) + u32(bytesize + 8) + b"mdat"

    return build(len(build(0)))
