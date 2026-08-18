"""
Renders a side-by-side reference/search contact sheet for one dataset
sample, with a cross marker at the ground-truth location, for quick
visual sanity-checking.
"""

import argparse
from pathlib import Path

import cv2
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--results", default="results")
    ap.add_argument("--sample", type=int, default=1)
    ap.add_argument("--out", default="results/example.png")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset)
    metadata = pd.read_csv(dataset_dir / "metadata.csv")
    row = metadata.loc[metadata.sample_id == args.sample].iloc[0]

    reference = cv2.imread(str(dataset_dir / row.reference_image), 0)
    search = cv2.imread(str(dataset_dir / row.search_image), 0)

    # Downscale both to 500x500 and place side by side: reference on the
    # left, search on the right.
    reference = cv2.resize(reference, (500, 500))
    search = cv2.resize(search, (500, 500))
    canvas = cv2.hconcat([reference, search])

    # Ground truth is in full 1000px search-image coordinates; halve it to
    # match the 500px resize, then offset by 500 to land in the search
    # half of the concatenated canvas.
    marker_x = int(row.center_x / 2) + 500
    marker_y = int(row.center_y / 2)
    cv2.drawMarker(canvas, (marker_x, marker_y), (255,), cv2.MARKER_CROSS, 30, 2)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, canvas)
    print(args.out)


if __name__ == "__main__":
    main()
