"""
metric_eval
===========

Controlled ground-truth perturbation experiments for validating depth
evaluation metrics (Section 3.3 of the paper).

Five perturbations are applied to ground-truth depth maps.  All operate only
on valid pixels (gt > 0); the valid pixel set is never altered.

Perturbations
-------------
1. **Baseline miscalibration**   global depth scale from wrong baseline estimate
2. **Additive Gaussian noise**   i.i.d. noise on all valid pixels
3. **Facial region bias**        constant offset on face, background unchanged
4. **Spatially varying noise**   amplitude ∝ 1/gradient (textureless→more noise)
5. **Landmark localization noise** perturb landmark coords before L3DE
"""

from metric_eval.perturbations import (
    apply_baseline_miscal,
    apply_gaussian_noise,
    apply_face_bias,
    apply_spatially_varying_noise,
    apply_landmark_noise,
)

__all__ = [
    "apply_baseline_miscal",
    "apply_gaussian_noise",
    "apply_face_bias",
    "apply_spatially_varying_noise",
    "apply_landmark_noise",
]
