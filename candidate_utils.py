"""
Shared image utilities for the experimental candidate-reranking path
(build_candidates.py -> train.py -> hybrid.py). NOT used by the classical
baseline in inference.py/evaluate.py -- those implement their own matching
independently.
"""

import cv2
import numpy as np
from scipy.ndimage import maximum_filter


def read(p):
    """Load a grayscale image as a float32 array in [0, 1]."""
    x = cv2.imread(p, 0)
    if x is None:
        raise FileNotFoundError(p)
    return x.astype(np.float32) / 255


def edge(x):
    """Sobel gradient magnitude, normalized to [0, 1]."""
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, 3)
    return cv2.normalize(cv2.magnitude(gx, gy), None, 0, 1, cv2.NORM_MINMAX)


def candidates(rp, sp, topk=30):
    """
    Multi-scale template matching to propose up to `topk` candidate
    locations for the reference `rp` within the search image `sp`.

    Unlike inference.py's classical matcher, this does not search over
    rotation, only scale, and does not know about the dataset's fiducial
    marker -- it is a simpler, generic candidate generator meant to feed
    training data into a learned reranker.
    """
    r = read(rp)
    s = read(sp)
    re = edge(r)
    se = edge(s)
    out = []

    for sc in np.linspace(.88, 1.12, 13):
        w = h = max(20, int(100 * sc))
        rr = cv2.resize(r, (w, h))
        ee = cv2.resize(re, (w, h))

        a = cv2.matchTemplate(s, rr, cv2.TM_CCOEFF_NORMED)   # intensity score
        b = cv2.matchTemplate(se, ee, cv2.TM_CCOEFF_NORMED)  # edge score
        f = .65 * a + .35 * b

        # Keep only strong, locally-maximal points (top 0.7% of scores).
        mx = maximum_filter(f, 17)
        th = np.percentile(f, 99.3)
        ys, xs = np.where((f == mx) & (f >= th))

        for x, y in zip(xs, ys):
            out.append(dict(
                x=x + w / 2, y=y + h / 2, w=w, h=h,
                ncc=float(a[y, x]), edge_ncc=float(b[y, x]), base=float(f[y, x])
            ))

    # Greedy non-max suppression across all scales: keep the strongest
    # points that are at least 20px apart from every point already kept.
    out.sort(key=lambda z: z['base'], reverse=True)
    sel = []
    for c in out:
        if all(np.hypot(c['x'] - q['x'], c['y'] - q['y']) >= 20 for q in sel):
            sel.append(c)
        if len(sel) >= topk:
            break
    return sel


def crop(path, x, y, size=100):
    """Crop a size x size patch centered at (x, y), clamped to image bounds, resized to 100x100."""
    im = cv2.imread(path, 0)
    H, W = im.shape
    x0 = max(0, min(int(x - size / 2), W - size))
    y0 = max(0, min(int(y - size / 2), H - size))
    return cv2.resize(im[y0:y0 + size, x0:x0 + size], (100, 100))


def periodicity(a, b):
    """
    Rough similarity of two patches' spatial-frequency content (log-magnitude
    FFT spectra, normalized). Used by hybrid.py as one signal among several
    for scoring candidates -- higher means the two patches share similar
    periodic structure (pitch/orientation), not that they're the same
    physical location.
    """
    def f(x):
        x = (x - x.mean()) / (x.std() + 1e-6)
        z = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x))))
        return z / (np.linalg.norm(z) + 1e-6)
    return float(np.sum(f(a) * f(b)))
