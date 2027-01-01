"""Recompute the comparison table using the per-image confusion matrices."""

from pathlib import Path
import json
import numpy as np

base = Path(__file__).resolve().parent / "Results"


def read(k):
    return json.loads((base / (k + ".json")).read_text())


def iou(a):
    mat = a.astype(float).sum(0)
    hit = np.diag(mat)
    return 100 * np.mean(hit / np.maximum(1, mat.sum(0) + mat.sum(1) - hit))


def main():
    ref = read("transfer5")
    for split in ["stanford", "ade"]:
        print(split, "/ mIoU (%)")
        support = None
        scores = {}
        for k, run in ref[split].items():
            a = np.load(base / "Probes" / (k + ".npz"))[split]
            if support is None:
                support = a.sum(-1)
            np.testing.assert_array_equal(a.sum(-1), support)
            np.testing.assert_equal(len(a), run["test_images"])
            scores[k] = iou(a)
            np.testing.assert_allclose(scores[k], run["miou"])
        table = ref["protocol"]
        print(f"{'Model':<24s} {'Fixed':>9s} {'Selected':>9s}")
        for k, short in table["same_image"].items():
            print(f"{k:<24s} {scores[short]:9.2f} {scores[table['dev_selected'][k]]:9.2f}")
    tr = read("track6-validation")
    clips = list(tr["perclip"].values())
    np.testing.assert_equal(sum(c["frames"] for c in clips), tr["total_frames"])
    np.testing.assert_allclose(np.mean([c["IoU"] for c in clips]), tr["iou"])
    print(
        f"{len(clips)} tracking clips, {tr['total_frames']} masks, {tr['iou'] * 100:.2f}% mean IoU"
    )


if __name__ == "__main__":
    main()
