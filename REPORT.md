# Drift-Sense — Final Report

**Semiconductor India Hackathon 2025 — Problem Statement 2: Navigation-Error Recovery**

---

## 1. Problem statement

Given a high-magnification **reference** image of a location on a wafer and a wider, lower-magnification **search** image of the surrounding area (captured after some navigation drift), recover the reference's true (x, y) position inside the search image — a standard scanning-stage recovery task in semiconductor inspection, where periodic memory-array structures make the search field visually repetitive and genuinely ambiguous to match against.

Since no labeled wafer-inspection dataset was supplied, a synthetic DRAM-style generator was built so the whole pipeline — data, algorithm, and evaluation — is self-contained and reproducible from a random seed.

---

## 2. Approach

### 2.1 Synthetic dataset generator

`generate_dataset.py` produces, per sample:

- A **1000×1000 reference**: a high-magnification crop of one periodic DRAM unit cell (randomized pitch, line width, via/contact radius).
- A **1000×1000 search image**: the same unit cell tiled 10×10 into a 10,000×10,000 physical canvas and downsampled 10× — reproducing the ~10× magnification gap between reference and live view.
- Independent rotation, scale, Gaussian blur, SEM-style edge brightening, and Poisson + Gaussian sensor noise applied separately to the reference and search image.
- A unique cross-shaped **alignment fiducial**, stamped into the reference and into exactly one of the 100 physical tile positions — see §3.1 for why this exists.

### 2.2 Classical localization baseline

`inference.py` implements multi-scale (0.94–1.06×), multi-rotation (−8°..8°) template matching — combining normalized intensity correlation and Sobel-edge correlation — followed by fiducial-aware disambiguation among periodic candidates, and sub-pixel parabolic peak refinement.

### 2.3 Evaluation

`evaluate.py` runs the matcher over every generated sample and reports mean/median/RMSE pixel error, percentile runtime, and "within N px" accuracy.

---

## 3. Root-cause analysis and fixes

The initial baseline measured on 30 samples:

| Metric | Initial baseline |
|---|---|
| Mean error | 165.39 px |
| Median error | 123.41 px |
| Within 5 px | 3.33% |
| Within 10 px | 6.67% |
| Mean runtime | 3.45 s |
| P95 runtime | 5.88 s |

This looked like a hard matching problem. Investigation found it was substantially a **data and coverage problem**, not a matching-algorithm ceiling.

### 3.1 The dataset's ground truth was undecidable from image content

The original generator built the search image by tiling one field into all 100 candidate positions with no distinguishing feature. Direct verification showed every tile occurrence was **byte-for-byte identical**:

```
tile(0,0) vs tile(3,7) identical: True
```

With ~100 pixel-identical "correct" answers and a ground-truth rule that arbitrarily picked one (closest to image center), no matcher — classical or learned — could recover the "true" one from image content. This alone explains most of the reported error (typical inter-tile spacing is ~100–600 px, matching the reported mean/median).

**Fix:** embed a unique cross-shaped alignment fiducial into the reference and into exactly one physical tile — mirroring how real photolithography reticles use alignment marks distinct from the repeating array specifically to support navigation recovery. Ground truth becomes the fiducial's own position, which is uniquely identifiable from image content.

### 3.2 A rotation-sign bug corrupted ground-truth coordinates

`transform_point()`, used to compute where a point lands after the generator's `cv2.warpAffine` rotation, used the *opposite* rotation sign from what `warpAffine` actually applies — confirmed with a direct pixel-level test (warping a known point and comparing against the formula's prediction). Every ground-truth coordinate was off by a rotation of 2× the sample's angle around the image center.

**Fix:** call the point-transform helper with the negated angle at its use site.

### 3.3 The matcher wasn't using the fiducial at all

Fixing the dataset alone only improved results to mean 115.40 px / median 30.40 px / within-10px 13.33% — `inference.py` still did generic whole-tile template matching and never looked for the fiducial. Two compounding issues were found and fixed:

- The whole-tile matcher's own peak list (top-10 per scale/rotation) was frequently crowded out by periodic sidelobes, so the true tile often wasn't proposed as a candidate at all, regardless of tie-breaking logic. **Fix:** search the fiducial's own correlation map for its own strongest, spatially distinct peaks directly, not just at positions the whole-tile matcher happened to propose.
- Ground truth is the fiducial's own position, not the matched tile's geometric center (the generator does not place the fiducial at the tile center) — but the final answer was always computed as the tile center. **Fix:** when a candidate is selected on fiducial evidence, refine and report the fiducial's own matched position instead.
- A related false-positive source was found and fixed during validation: the fiducial detector occasionally locked onto a reflective-border artifact from the reference's own small rotation. **Fix:** reject detections too close to the image border.

### 3.4 Angle search grid didn't cover the generator's actual rotation range

`inference.py` searched rotation in `[-6°, 6°]`, but the generator uses `[-8°, 8°]` — about 25% of samples had a true rotation entirely outside the searched range. **Fix:** widened the search grid to `[-8°, 8°]`.

---

## 4. Results

| Stage | Mean error (px) | Median error (px) | Within 10px |
|---|---|---|---|
| Original baseline | 165.39 | 123.41 | 6.67% |
| After dataset ground-truth fix | 115.40 | 30.40 | 13.33% |
| After fiducial-aware matcher | 0.17–0.19 | 0.16–0.20 | 100% |
| After widened angle grid (final) | **0.19** | **0.17** | **100%** |

Final measurement (50 samples, `generate_dataset.py --samples 50` → `evaluate.py`):

```
{
  "samples": 50,
  "mean_error_px": 0.185,
  "median_error_px": 0.179,
  "rmse_px": 0.211,
  "p90_px": 0.327,
  "p95_px": 0.362,
  "within_1px": 1.0,
  "within_2px": 1.0,
  "within_5px": 1.0,
  "within_10px": 1.0,
  "mean_runtime_ms": 4069.7,
  "p95_runtime_ms": 4339.0
}
```

Every sample localized to within 1 pixel. Runtime increased from the original ~3.45 s to ~4.1 s mean, driven by the added fiducial-matching computation and the wider rotation search grid — still within the range the original baseline measurement already considered acceptable.

---

## 5. Validation methodology

Every fix in this project was validated empirically before being kept, not assumed correct from code review alone:

- **Direct pixel-level tests** confirmed the rotation-sign bug (warping a known point via `cv2.warpAffine` and comparing against the transform formula's prediction) before touching the fix.
- **Cross-seed validation**: the fiducial-aware matcher was tested across 3 independently seeded datasets (30 + 30 + 80 = 140 samples) to rule out overfitting to one random seed, all reaching 100% within-10px accuracy.
- **Backward-compatibility check**: run against data generated *without* a fiducial, the fiducial-aware matcher reproduces the original algorithm's output exactly (mean 165.39 px / median 123.41 px, bit-identical to the pre-change baseline) — the new logic only activates when fiducial evidence is actually confident, so nothing about the original matching path was broken.
- **False-positive investigation**: when 2 of 140 validation samples still failed, each failure was traced to a specific, reproducible cause (a border-reflection artifact fooling the fiducial detector) rather than dismissed as noise, and fixed.

---

## 6. Known limitations

- **DRAM only — FinFET is out of scope.** `generate_dataset.py`'s `--architecture` flag accepts `DRAM` or `FinFET`, but only `DRAM` is implemented; `FinFET` raises `NotImplementedError`. This is a deliberate scope decision for this submission, not an oversight, and is called out in the CLI and in the README.
- The fiducial detector (`detect_fiducial` in `inference.py`) is tuned to this generator's specific fiducial geometry and brightness threshold; a different fiducial style or real SEM imagery would need retuning or a more general detector.
- An experimental candidate-reranking neural net (`build_candidates.py`, `train.py`, `models.py`, `hybrid.py`) is included in the repository as a documented starting point for a learned reranker, but is **not** wired into the reported results above, and its offset-refinement head is not currently supervised with real position labels. See the README's [Experimental candidate-reranking path](README.md#experimental-candidate-reranking-path-not-part-of-reported-results) section.
- Runtime (~4 s/pair) reflects an unoptimized Python/OpenCV grid search over scale and rotation; a coarse-to-fine search strategy or GPU-accelerated correlation would reduce this if throughput becomes a hard requirement.

---

## 7. Conclusion

The classical multi-scale, multi-rotation template-matching approach, combined with fiducial-aware disambiguation to resolve the periodic-array ambiguity intrinsic to DRAM-style layouts, localizes every tested sample to sub-pixel accuracy (100% within 10 px, mean error 0.19 px across 50 samples). The largest gains came not from a more sophisticated matching algorithm, but from correctly diagnosing that the original benchmark was measuring an unsolvable problem (ground truth indistinguishable from ~100 other equally valid answers) rather than a hard one — a distinction confirmed through direct, reproducible pixel-level experiments at each step rather than assumed.

---

## References

See [`CITATIONS.md`](CITATIONS.md) for the full list of references justifying the synthetic imaging pipeline's noise/optics model (Poisson-Gaussian sensor noise, SEM edge-brightening physics, affine transform conventions, alignment fiducials in lithography) and the classical algorithm's core techniques (normalized cross-correlation matching, sub-pixel parabolic peak refinement, morphological connected-component detection).
