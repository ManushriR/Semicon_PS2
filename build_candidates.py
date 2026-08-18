"""
Builds a labeled training set for the experimental candidate-reranking
model (train.py). For every dataset sample, proposes candidate locations
via candidate_utils.candidates() and labels each one 1 (positive) if it's
within 8px of the true ground truth, 0 (negative) otherwise.

NOT part of the classical baseline reported in the README -- this is a
separate, still-experimental path (see hybrid.py's docstring for its
current limitations).
"""

import os
import argparse
import cv2
import pandas as pd

from candidate_utils import candidates, crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='dataset')
    ap.add_argument('--topk', type=int, default=30)
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.dataset, 'metadata.csv'))
    os.makedirs('candidate_data/patches', exist_ok=True)
    rows = []

    for n, (_, r) in enumerate(df.iterrows(), 1):
        reference_path = os.path.join(args.dataset, r.reference_image)
        search_path = os.path.join(args.dataset, r.search_image)

        for j, c in enumerate(candidates(reference_path, search_path, args.topk)):
            distance = ((c['x'] - r.center_x) ** 2 + (c['y'] - r.center_y) ** 2) ** .5
            label = int(distance <= 8)

            # Keep every positive, but only the top-15 negatives per sample
            # (by candidate rank) to avoid drowning the dataset in
            # near-identical negative periodic tiles.
            if label or j < 15:
                patch_filename = f"{int(r.sample_id):05d}_{j:02d}.png"
                patch_path = os.path.join('candidate_data/patches', patch_filename)
                cv2.imwrite(patch_path, crop(search_path, c['x'], c['y']))

                rows.append(dict(
                    sample_id=int(r.sample_id),
                    reference=reference_path,
                    candidate=patch_path,
                    candidate_x=c['x'],
                    candidate_y=c['y'],
                    ncc=c['ncc'],
                    edge_ncc=c['edge_ncc'],
                    distance=distance,
                    label=label,
                ))

        if n % 25 == 0:
            print('processed', n)

    out = pd.DataFrame(rows)
    pos = out[out.label == 1]
    neg = out[out.label == 0]

    # Cap the negative:positive ratio at 5:1 so training isn't overwhelmed
    # by negatives.
    if len(neg) > max(1, len(pos)) * 5:
        neg = neg.sample(len(pos) * 5, random_state=2026)

    pd.concat([pos, neg]).sample(frac=1, random_state=2026).to_csv(
        'candidate_data/candidates.csv', index=False
    )
    print('positive/negative', len(pos), len(neg))


if __name__ == "__main__":
    main()
