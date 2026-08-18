# Citations & Supporting References

This document lists the standard references that justify the modeling and algorithmic choices made in `generate_dataset.py` and `inference.py` — the synthetic imaging pipeline's noise/optics model, and the classical matching algorithm's core techniques.

---

## Synthetic imaging pipeline (`generate_dataset.py`)

**Poisson–Gaussian sensor noise model** (`sensor_noise()`)
The generator models sensor noise as Poisson-distributed shot noise (photon-limited signal, scaled by a random "shot count" per sample) plus additive Gaussian read noise, applied independently to the reference and search images.

> A. Foi, M. Trimeche, V. Katkovnik, and K. Egiazarian, "Practical Poissonian-Gaussian Noise Modeling and Fitting for Single-Image Raw-Data," *IEEE Transactions on Image Processing*, vol. 17, no. 10, pp. 1737–1754, 2008.

This is the standard model for signal-dependent noise in photon-counting imaging systems (including electron/photon detectors used in SEM and optical wafer inspection), and is why shot noise is applied multiplicatively to intensity while read noise is applied additively and independent of signal level.

**SEM-like edge brightening** (`edge_bright()`)
The generator brightens pixels near strong intensity gradients (Sobel edge magnitude), mimicking the "edge effect" characteristic of secondary-electron imaging, where edges and topographic steps yield disproportionately more secondary electrons than flat regions.

> L. Reimer, *Scanning Electron Microscopy: Physics of Image Formation and Microanalysis*, 2nd ed., Springer Series in Optical Sciences, Springer-Verlag, 1998.

**Affine geometric transforms** (`transform()`, rotation/scale jitter)
Rotation and scale variation between the reference and search image are applied via standard 2D affine transforms (OpenCV's `getRotationMatrix2D` / `warpAffine`), modeling stage rotation drift and magnification/calibration variance between imaging passes.

> R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004. (Chapter 2, planar transformations.)

**Alignment fiducials for periodic-pattern disambiguation**
The dataset embeds a unique alignment mark distinct from the repeating memory-array pattern so that ground truth is recoverable from image content — this directly mirrors standard photolithography practice, where reticles and wafers carry dedicated alignment/overlay marks separate from the device pattern specifically because periodic circuit structures are not self-distinguishing.

> R. Doering and Y. Nishi (eds.), *Handbook of Semiconductor Manufacturing Technology*, 2nd ed., CRC Press, 2007. (Chapters on lithography and overlay metrology.)

---

## Classical localization algorithm (`inference.py`)

**Normalized cross-correlation template matching**
The intensity- and edge-channel matching (`cv2.matchTemplate(..., cv2.TM_CCOEFF_NORMED)`) is a normalized cross-correlation, standard for template-based localization/registration and robust to affine brightness/contrast differences between reference and search images.

> J. P. Lewis, "Fast Normalized Cross-Correlation," in *Vision Interface*, 1995, pp. 120–123.

**Sub-pixel peak refinement via parabolic interpolation**
`subpixel_peak()` fits a parabola through the correlation score at the integer peak and its immediate neighbors to estimate a sub-pixel offset — a standard technique for refining discrete correlation-surface peaks in image registration and particle image velocimetry (PIV).

> C. E. Willert and M. Gharib, "Digital Particle Image Velocimetry," *Experiments in Fluids*, vol. 10, no. 4, pp. 181–193, 1991.

**Morphological erosion & connected-component analysis** (`detect_fiducial()`)
The fiducial detector separates the alignment mark from the periodic background by eroding a brightness mask with a structuring element sized between the periodic features and the fiducial, then finds the surviving fiducial as a connected component.

> R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018. (Chapters 9 and 10, morphological image processing and image segmentation.)

---

## Experimental candidate-reranking path (`models.py`, `train.py`, `hybrid.py`)

These references apply to the experimental, not-currently-wired-in learned reranker described in the README (`models.py`, `train.py`, `hybrid.py`), not to the reported classical baseline above.

**Siamese network architecture** (shared-weight twin encoders comparing a reference/candidate pair)

> J. Bromley, I. Guyon, Y. LeCun, E. Säckinger, and R. Shah, "Signature Verification using a 'Siamese' Time Delay Neural Network," in *Advances in Neural Information Processing Systems (NeurIPS)*, 1993.

**MobileNetV3 backbone** (`MobileNetSiamese`)

> A. Howard et al., "Searching for MobileNetV3," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2019, pp. 1314–1324.

**Multi-head attention** (`AttentionModel`)

> A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
