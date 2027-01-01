"""The common register program, tensor geometry.
One virtual register stores a 64x32 feature map. Coordinates include a zero halo.
"""

import numpy as np

HEIGHT, WIDTH = 112, 224
H, W = 28, 56
PH, PW = 32, 64
OX, OY = 4, 2
NTX, NTY = 16, 8
# Keep the corner available for an unpacked display raster.
SLOTS = tuple(i for i in range(NTX * NTY) if i // NTX >= 2 or i % NTX >= 2)[:120]
CAP = len(SLOTS)
STRIDE = 512


def pad(a, v=0):
    return np.pad(a, [(0, 0)] * (a.ndim - 2) + [(OY, OY), (OX, OX)], constant_values=v)


def valid(x):
    return x[..., OY:-OY, OX:-OX]


def init(rgb):
    assert rgb.dtype == np.uint8 and rgb.shape == (HEIGHT, WIDTH, 3)
    # Pure permutation of every RGB byte. No arithmetic or learned features.
    return pad(rgb.reshape(H, 4, W, 4, 3).transpose(4, 1, 3, 0, 2).reshape(48, H, W))


def wts(a, b, c=0, s=1):
    return np.stack(np.broadcast_arrays(a, b, c, s), -1).astype(np.int32)


def const(x):
    return np.broadcast_to(np.asarray(x).astype(np.uint8), (PH, PW)).copy()


class Circuit:
    def __init__(self):
        self.consts = []
        self.frames = [None, None]
        self.labels = ["RGB", "constants"]
        self.out = {}

    def constant(self, x):
        u = const(x)
        for i, old in enumerate(self.consts):
            if np.array_equal(old, u):
                return STRIDE + i
        self.consts.append(u)
        assert len(self.consts) <= CAP
        return STRIDE + len(self.consts) - 1

    def op(self, name, a, b, coef, left=(0, 0), right=(0, 0)):
        """Broadcast affine coefficients and operands across output channels."""
        a, b = np.broadcast_arrays(a, b)
        shape = a.shape
        a = a.reshape(-1)
        b = b.reshape(-1)
        coeff = np.broadcast_to(coef, shape + (4,)).reshape(-1, 4)
        cols = np.empty((len(a), 10), np.int32)
        cols[:, 0], cols[:, 3] = a, b
        for j, shift in [(1, left), (4, right)]:
            cols[:, j : j + 2] = np.broadcast_to(shift, shape + (2,)).reshape(-1, 2)
        cols[:, 6:] = coeff
        return self.instructions(name, cols).reshape(shape)

    def instructions(self, name, cols):
        result = []
        for i in range(0, len(cols), CAP):
            chunk = cols[i : i + CAP]
            dest = len(self.frames)
            assert np.all(chunk[:, [0, 3]] // STRIDE < dest)
            self.frames.append(chunk)
            self.labels.append(name)
            result.append(STRIDE * dest + np.arange(len(chunk)))
        return np.concatenate(result)

    def diag(self, name, x):
        self.out[name] = np.asarray(x).ravel().astype(int)

    def sources(self, frame):
        if frame < 2:
            return set()
        return set(np.unique(self.frames[frame][:, [0, 3]] // STRIDE).tolist())

    def life(self, outputs=None):
        end = len(self.frames)
        last = np.arange(end)
        for i in range(2, end):
            for n in self.sources(i):
                last[n] = i
        for a in self.out.values() if outputs is None else outputs:
            last[np.asarray(a) // STRIDE] = end
        lives = np.array([(last[:i] >= i).sum() for i in range(end + 1)])
        return last, lives

    def readout(self):
        return [v for key, v in self.out.items() if key in ["depth", "mask", "semantic", "memory"]]

    def save(self, p):
        data = dict(
            labels=np.array(self.labels),
            constants=np.stack(self.consts),
            sizes=np.array([len(k) for k in self.frames[2:]]),
            instructions=np.concatenate(self.frames[2:]),
            names=np.array(list(self.out)),
        )
        data.update({"out_" + n: v for n, v in self.out.items()})
        np.savez_compressed(p, **data)

    @classmethod
    def load(cls, p):
        z = np.load(p, allow_pickle=False)
        g = cls()
        g.consts = list(z["constants"])
        g.labels = list(z["labels"])
        g.frames = [None, None] + list(np.split(z["instructions"], np.cumsum(z["sizes"])[:-1]))
        g.out = {k: z["out_" + k] for k in z["names"]}
        return g

    def count(self):
        return sum(map(len, self.frames[2:]))
