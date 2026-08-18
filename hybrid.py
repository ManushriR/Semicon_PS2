"""
Combines the trained candidate-reranking model (models.py, train.py) with
classical signals (template correlation, periodicity, distance-to-center)
into a single localization score.

NOT wired into the reported pipeline: nothing in main.py or evaluate.py
calls localize() below. The classical baseline's reported metrics come
entirely from inference.py's match(), independent of this file.

KNOWN LIMITATION: `dx`/`dy` here come from the model's offset-refinement
head, which train.py never actually supervises (see train.py's
docstring) -- so `x_refined`/`y_refined` below are the candidate's raw
position plus noise from an untrained head, not a real sub-pixel
correction. Treat this file as a scaffold for a future learned reranker,
not a working alternative to inference.py yet.
"""

import numpy as np
import torch

from models import make
from candidate_utils import read, candidates, crop, periodicity

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load(path):
    checkpoint = torch.load(path, map_location=DEVICE)
    model = make(checkpoint['architecture']).to(DEVICE)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model


def localize(reference_path, search_path, model_path, topk=30):
    reference = read(reference_path)
    model = load(model_path)
    scored = []

    for c in candidates(reference_path, search_path, topk):
        patch = crop(search_path, c['x'], c['y']).astype('float32') / 255

        a = torch.tensor(reference).unsqueeze(0).unsqueeze(0).to(DEVICE)
        b = torch.tensor(patch).unsqueeze(0).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            match_logit, offset = model(a, b)
            prob = torch.sigmoid(match_logit).item()
            offset = offset.cpu().numpy()[0]

        # Blend learned match probability with classical signals: raw
        # intensity/edge correlation, spectral periodicity similarity, and
        # a mild bias toward the search-image center (the classical
        # baseline's periodic tie-break heuristic, reused here as one
        # weighted input rather than a hard override).
        spectral_similarity = periodicity(reference, patch)
        dist_from_center = np.hypot(c['x'] - 499.5, c['y'] - 499.5)
        center_bias = 1 / (1 + dist_from_center / 500)

        final_score = (
            .50 * prob
            + .20 * max(0, c['ncc'])
            + .12 * max(0, c['edge_ncc'])
            + .13 * np.tanh(spectral_similarity)
            + .05 * center_bias
        )

        scored.append({
            **c,
            'dl_score': prob,
            'periodicity': spectral_similarity,
            # Clipped to a small range since the offset head is untrained
            # (see module docstring) -- this bounds how much damage its
            # noise can do rather than fixing the underlying issue.
            'dx': float(np.clip(offset[0], -8, 8)),
            'dy': float(np.clip(offset[1], -8, 8)),
            'final_score': final_score,
        })

    scored.sort(key=lambda q: q['final_score'], reverse=True)
    best = scored[0]
    best['x_refined'] = best['x'] + best['dx']
    best['y_refined'] = best['y'] + best['dy']
    best['confidence'] = best['final_score'] - (scored[1]['final_score'] if len(scored) > 1 else 0)
    return best
