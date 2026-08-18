# Drift-Sense

**Semiconductor India Hackathon 2025 — Problem Statement 2**
Navigation-error recovery for wafer inspection imagery: given a high-magnification reference image and a wider, lower-magnification live search image, recover the reference's true (x, y) location inside the search image.

No external dataset is used. A synthetic DRAM-style wafer layout generator (`generate_dataset.py`) produces the reference/search pairs and their ground truth, so the whole pipeline is self-contained and reproducible from a seed.

---

## Table of contents

1. [How it works](#how-it-works)
2. [Why a fiducial mark?](#why-a-fiducial-mark)
3. [Quick start](#quick-start)
4. [Repository layout](#repository-layout)
5. [Results](#results)
6. [Inference contract](#inference-contract)
7. [Experimental candidate-reranking path](#experimental-candidate-reranking-path-not-part-of-reported-results)
8. [Limitations & next steps](#limitations--next-steps)
9. [Citations](#citations)

---

## How it works

### 1. Synthetic dataset generation (`generate_dataset.py`)

> **Scope note:** `--architecture` accepts `DRAM` or `FinFET`, but only `DRAM` is implemented in this submission — passing `--architecture FinFET` raises `NotImplementedError`. FinFET support is a documented known limitation (see [Limitations & next steps](#limitations--next-steps)), not a silent gap.

Each generated sample models one physical location on a DRAM-style wafer:

- A **1000×1000 "reference" image**: a high-magnification crop of one periodic memory-array unit cell — horizontal/vertical conductor lines with randomized pitch (18–32px) and line width (2–5px), plus via/contact dots at each intersection with randomized radius (1–2.8px).
- A **1000×1000 "search" image**: the same unit cell tiled 10×10 into a 10,000×10,000 "physical" canvas, then downsampled 10× back to 1000×1000. This means the reference appears roughly **10× smaller** inside the search image — the reference/search magnification relationship the algorithm has to recover.
- A **unique alignment fiducial** (a cross-shaped mark, larger and thicker than any periodic line or via) stamped into the reference and into exactly one of the 100 tile positions in the physical canvas.
- Independent **rotation** (±8°), **scale** (0.94–1.06×), **Gaussian blur**, **SEM-like edge brightening**, and **Poisson + Gaussian sensor noise**, applied *separately* to the reference and the search image — so even at the true location, the two images are never pixel-identical.

Ground truth is the fiducial's own transformed (x, y) position in the final search image.

### 2. Classical localization baseline (`inference.py`)

```
Reference
   │
   ├─▶ resize ~10× smaller
   │
   ├─▶ for each candidate scale (0.94–1.06×) × rotation (−8°..8°):
   │      ├─ template match (intensity, TM_CCOEFF_NORMED)
   │      ├─ template match (Sobel edge magnitude)
   │      ├─ combine (0.7 × intensity + 0.3 × edge)
   │      └─ keep several strong, spatially separated peaks
   │
   ├─▶ fiducial-aware disambiguation (see below)
   │
   ├─▶ periodic-tie fallback: closest candidate to search-image center
   │
   └─▶ sub-pixel parabolic refinement ─▶ (x, y)
```

### 3. Evaluation (`evaluate.py`)

Runs the matcher over every sample in a generated dataset and reports mean/median/RMSE error in pixels, percentile runtimes, and "within N px" accuracy — written to `results/predictions.csv` and `results/summary.json`.

---

## Why a fiducial mark?

A **real DRAM memory array is genuinely, perfectly periodic** — every unit cell looks exactly like every other one. Early development of this project generated the search image by tiling one field into all 100 candidate positions with *no* distinguishing feature at all, which is physically accurate to a real periodic array — but it makes the localization problem **undecidable from image content alone**. Verified directly during development: every one of the 100 tile occurrences was byte-for-byte identical, so no matcher (classical or learned) could recover which one was "correct" — only an arbitrary tie-break rule could pick one, and that produced errors of hundreds of pixels no matter how good the matching algorithm was.

The fix mirrors how this problem is actually solved on real wafers: photolithography reticles carry **alignment fiducials** — marks distinct from the repeating circuit pattern, placed specifically so a navigation/overlay system has something unique to lock onto despite the array's periodicity. `generate_dataset.py` does the same thing synthetically: one cross-shaped mark, embedded in the reference and in exactly one physical tile, big enough (sized in full-resolution pixels) to survive the 10× downsample into the search image.

`inference.py`'s matcher exploits this the same way a real system would:
- `detect_fiducial()` finds the mark in the reference via morphological erosion — a kernel sized wider than any periodic line/via but narrower than the fiducial strips away the repeating structure and leaves only the fiducial as an isolated connected component.
- The fiducial (cropped from the *full-resolution* reference, before the 10× downsample destroys its detail) is matched directly against the search image at each candidate scale/rotation, both at the whole-tile matcher's own peak positions **and** via an independent search of the fiducial's own correlation map — because the whole-tile peaks are frequently crowded out by periodic sidelobes and miss the true location entirely.
- A candidate with strong, spatially specific fiducial evidence is trusted over the periodic whole-tile score. If no candidate has confident fiducial evidence, the algorithm falls back to the original periodic-tie heuristic (closest candidate to the search-image center).

---

## Quick start

```bash
python -m pip install -r requirements.txt

# Generate 30 synthetic reference/search pairs + ground truth
python generate_dataset.py --architecture DRAM --samples 30

# Run the classical baseline over every generated sample
python evaluate.py

# Inspect one pair directly
python inference.py dataset/reference/ref_0001.png dataset/search/search_0001.png --details

# Optional: render a labeled contact sheet for one sample
python visualize.py --sample 1
```

`opencv-python-headless` is used instead of `opencv-python` in `requirements.txt` — this project never opens a GUI window, so the headless build avoids a `libGL.so.1` system-dependency error in minimal/CI environments (e.g. GitHub Codespaces' default image).

---

## Repository layout

| File | Role |
|---|---|
| `generate_dataset.py` | Synthetic DRAM wafer dataset generator + ground truth |
| `inference.py` | Classical matching algorithm (the reported baseline) |
| `evaluate.py` | Runs `inference.py` over a whole dataset, reports metrics |
| `visualize.py` | Renders a labeled reference/search contact sheet for one sample |
| `main.py` | Convenience script chaining generation → (experimental training) → evaluation |
| `build_candidates.py`, `candidate_utils.py`, `train.py`, `models.py`, `hybrid.py` | **Experimental** candidate-reranking neural net — see [below](#experimental-candidate-reranking-path-not-part-of-reported-results), not part of the reported results |
| `REPORT.md` | Root-cause investigation, fixes, and validation methodology behind the results |
| `CITATIONS.md` | References justifying the noise/optics model and algorithm choices |

---

## Results

Measured with `python generate_dataset.py --samples 50` followed by `python evaluate.py`:

| Metric | Value |
|---|---|
| Samples | 50 |
| Mean error | 0.19 px |
| Median error | 0.18 px |
| RMSE | 0.21 px |
| P90 error | 0.33 px |
| P95 error | 0.36 px |
| Within 1 px | 100% |
| Within 2 px | 100% |
| Within 5 px | 100% |
| Within 10 px | 100% |
| Mean runtime | ~4.1 s/pair |
| P95 runtime | ~4.3 s/pair |

See [`REPORT.md`](REPORT.md) for the full before/after development history, root-cause analysis, and validation methodology behind these numbers.

---

## Inference contract

```bash
python inference.py REFERENCE_PATH SEARCH_PATH
```

Prints exactly:

```
x y
```

(`--details` adds match score, chosen scale/rotation, and runtime, for debugging — omit it for the plain contract output.)

---

## Experimental candidate-reranking path (not part of reported results)

`build_candidates.py` → `train.py` → `hybrid.py` (with `models.py`, `candidate_utils.py`) sketch out a learned reranker: propose candidate locations classically, then have a small Siamese network (CNN / MobileNetV3 / attention variants) score which candidate is the true match, blended with classical signals in `hybrid.py`.

**This path is not currently wired into the reported results** — `evaluate.py` and `main.py` always score the classical matcher in `inference.py`; nothing calls `hybrid.py`. It also has a known gap if you pick it up: `train.py`'s loss only supervises the match/no-match classifier head, not the offset-refinement head `hybrid.py` reads from — that head is never trained on real position labels, so treat any `(dx, dy)` it currently produces as noise, not a working sub-pixel correction, until it's given real supervision.

It's kept in the repo as a documented starting point for a learned reranker, not as a working alternative to `inference.py` today.

---

## Limitations & next steps

- **FinFET architecture is not implemented.** `generate_dataset.py --architecture` accepts `DRAM` or `FinFET` for forward compatibility, but only `DRAM` actually generates data — `FinFET` raises `NotImplementedError`. This submission's dataset, matcher, and results are DRAM-only by design choice, not oversight; a FinFET-style generator (fin/gate structures instead of line/via arrays) would be a follow-up.
- The classical matcher's fiducial detector (`detect_fiducial` in `inference.py`) is tuned to this generator's specific fiducial geometry (cross shape, size/thickness ranges, brightness threshold) — it would need retuning or a more general detector for other fiducial styles or real SEM imagery.
- The experimental reranking path (above) needs real offset supervision before its sub-pixel refinement output can be trusted.
- Runtime (~4 s/pair) comes from an unoptimized Python/OpenCV multi-scale × multi-rotation grid search; a coarse-to-fine search or GPU-accelerated correlation would materially speed this up if throughput becomes a requirement.

## Citations

See [`CITATIONS.md`](CITATIONS.md) for the references justifying the synthetic imaging model's noise/optics choices and the classical algorithm's core techniques.
