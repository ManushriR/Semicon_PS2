"""
Trains the experimental candidate-reranking classifier (models.py) on the
labeled patches produced by build_candidates.py.

KNOWN LIMITATION: the loss below only supervises the match/no-match
logit. Each model's `ref` head (meant to predict a sub-pixel (dx, dy)
offset -- see hybrid.py) has no ground-truth offset to train against in
this dataset format, so it is never supervised here and its output stays
at its random initialization. hybrid.py still reads it as if it were a
real refinement; treat any (dx, dy) it produces as noise, not signal,
until this is fixed with real offset labels.

NOT part of the classical baseline reported in the README, and not
wired into evaluate.py -- this trains a model that nothing currently
scores results with.
"""

import argparse
import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from models import make

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class DS(Dataset):
    """Loads (reference, candidate) patch pairs with light random augmentation."""

    def __init__(self, df):
        self.d = df.reset_index(drop=True)

    def __len__(self):
        return len(self.d)

    def __getitem__(self, i):
        r = self.d.iloc[i]
        a = cv2.resize(cv2.imread(r.reference, 0), (100, 100)).astype('float32') / 255
        b = cv2.resize(cv2.imread(r.candidate, 0), (100, 100)).astype('float32') / 255

        if np.random.rand() < .5:
            a = np.clip(a * np.random.uniform(.9, 1.1) + np.random.uniform(-.03, .03), 0, 1)
        if np.random.rand() < .5:
            b = np.clip(b * np.random.uniform(.85, 1.15) + np.random.uniform(-.05, .05), 0, 1)

        # The 4th element is a placeholder -- there is no real (dx, dy)
        # ground truth in candidates.csv, so the offset head can't be
        # supervised (see module docstring).
        return torch.tensor(a).unsqueeze(0), torch.tensor(b).unsqueeze(0), torch.tensor(float(r.label)), torch.zeros(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['cnn', 'mobilenet', 'attention'], default='mobilenet')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch', type=int, default=64)
    args = p.parse_args()

    df = pd.read_csv('candidate_data/candidates.csv')

    # Split by sample_id (not by row) so patches from the same image pair
    # never appear in both train and val -- avoids leakage.
    ids = np.array(df.sample_id.unique())
    np.random.default_rng(2026).shuffle(ids)
    cut = int(.8 * len(ids))
    train_df = df[df.sample_id.isin(ids[:cut])]

    loader = DataLoader(DS(train_df), batch_size=args.batch, shuffle=True)
    model = make(args.model).to(DEVICE)

    # Positive candidates (near ground truth) are far rarer than negatives,
    # so weight the loss to compensate.
    pos = max(1, (train_df.label == 1).sum())
    neg = max(1, (train_df.label == 0).sum())
    lossfn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=DEVICE))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3 if args.model == 'cnn' else 2e-4,
        weight_decay=1e-4,
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    print('device', DEVICE, 'model', args.model, 'train', len(train_df))

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0

        for x, y, label, _unused_offset in loader:
            x = x.float().to(DEVICE)
            y = y.float().to(DEVICE)
            label = label.float().to(DEVICE)

            opt.zero_grad()
            match_logit, _offset = model(x, y)  # offset head output is discarded: untrained
            loss = lossfn(match_logit, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()

            total_loss += loss.item()

        sch.step()
        print(f'epoch {epoch + 1}/{args.epochs} loss={total_loss / len(loader):.5f}')

    os.makedirs('models', exist_ok=True)
    torch.save({'model': model.state_dict(), 'architecture': args.model}, 'models/model.pth')
    print('saved models/model.pth')


if __name__ == "__main__":
    main()
