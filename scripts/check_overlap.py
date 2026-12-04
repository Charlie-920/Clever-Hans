"""Run from the repo root with python -m scripts.check_overlap."""

import csv
from pathlib import Path

import numpy as np
from torchvision.datasets import FashionMNIST

from fashion_data import PATCH_POSITIONS, PATCH_SIZE


def main():
    train = FashionMNIST("data", train=True, download=False)
    images = train.data.numpy()
    labels = train.targets.numpy()
    totals = np.bincount(labels)
    last = images.shape[-1] - PATCH_SIZE
    edge = {(r, c) for i in range(last + 1)
            for r, c in [(0, i), (last, i), (i, 0), (i, last)]}
    candidates = sorted((r, c) for r, c in edge
                        if all((r - p)**2 + (c - q)**2 >= 36 for p, q in PATCH_POSITIONS))
    with Path("docs/patch-overlap.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["position", "row", "column", "true_class", "images", "overlaps"])
        for idx, (r, c) in enumerate([*PATCH_POSITIONS, *candidates]):
            region = images[:, r:r + PATCH_SIZE, c:c + PATCH_SIZE]
            hits = region.max(axis=(1, 2)) > 0.1 * 255
            counts = np.bincount(labels[hits], minlength=len(totals))
            for label, total in enumerate(totals):
                writer.writerow([idx if idx < 10 else "candidate", r, c, label, total, counts[label]])


if __name__ == "__main__":
    main()
