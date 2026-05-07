"""
metric_eval/perturbations.py

Five controlled perturbations applied to ground-truth depth maps, matching
the paper's Section 3.3 (Metric Sensitivity Analysis).

All depth perturbations accept a ``valid`` boolean mask (gt > 0) and only
modify valid pixels.  Depths are in centimetres.

Perturbations
-------------
1. baseline_miscal    — global depth scale (simulates wrong stereo baseline)
2. gaussian_noise     — i.i.d. additive Gaussian noise on all valid pixels
3. face_bias          — constant depth offset on the face region only
4. spatially_varying  — noise whose amplitude is inversely proportional to
                        local image gradient magnitude (textureless→more noise)
5. landmark_noise     — perturb landmark pixel coords before L3DE (no depth change)
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. Baseline miscalibration  (global scale)
# ---------------------------------------------------------------------------

def apply_baseline_miscal(
    gt: np.ndarray,
    valid: np.ndarray,
    scale: float,
) -> np.ndarray:
    """
    Multiply all valid depths by *scale*.

    Simulates the global depth shift that arises when the stereo baseline
    is estimated with a relative error of (scale − 1).

    Parameters
    ----------
    scale : float
        Multiplicative factor, e.g. 1.05 = 5 % baseline over-estimate.
        Paper sweep (x-axis): baseline error % = {0, 1, 2, 5, 10, 20}.
        Convert: scale = 1 + error_pct / 100.
    """
    out = gt.copy().astype(np.float64)
    out[valid] = scale * gt[valid].astype(np.float64)
    return out.astype(gt.dtype)


# ---------------------------------------------------------------------------
# 2. Additive Gaussian noise  (uniform over all valid pixels)
# ---------------------------------------------------------------------------

def apply_gaussian_noise(
    gt: np.ndarray,
    valid: np.ndarray,
    sigma_cm: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Add i.i.d. zero-mean Gaussian noise to all valid pixels.

    Parameters
    ----------
    sigma_cm : float
        Noise standard deviation in cm.
        Paper sweep (x-axis): σ in mm = {0, 0.5, 1, 2, 5, 10}.
        Convert: sigma_cm = sigma_mm / 10.
    """
    if rng is None:
        rng = np.random.default_rng()
    out = gt.copy().astype(np.float64)
    noise = rng.normal(0.0, sigma_cm, size=gt.shape)
    out[valid] = np.maximum(gt[valid].astype(np.float64) + noise[valid], 1e-4)
    return out.astype(gt.dtype)


# ---------------------------------------------------------------------------
# 3. Facial region bias  (systematic offset on face, background unchanged)
# ---------------------------------------------------------------------------

def apply_face_bias(
    gt: np.ndarray,
    valid: np.ndarray,
    bias_cm: float,
    face_mask: Optional[np.ndarray],
) -> np.ndarray:
    """
    Add a constant *bias_cm* to all valid pixels inside *face_mask*, leaving
    background pixels at GT.

    Parameters
    ----------
    bias_cm : float
        Signed depth offset in cm applied to the face region.
        Paper sweep (x-axis): β in mm = {0, 1, 2, 5, 10, 20}.
        Convert: bias_cm = beta_mm / 10.
    face_mask : (H, W) bool array or None
        Face / humanoid foreground mask.  When None the perturbation is
        applied to ALL valid pixels (graceful degradation).
    """
    out = gt.copy().astype(np.float64)
    region = valid.copy()
    if face_mask is not None:
        region = valid & np.asarray(face_mask, dtype=bool)
    out[region] = np.maximum(gt[region].astype(np.float64) + bias_cm, 1e-4)
    return out.astype(gt.dtype)


# ---------------------------------------------------------------------------
# 4. Spatially varying noise  (amplitude ∝ 1 / local gradient magnitude)
# ---------------------------------------------------------------------------

def apply_spatially_varying_noise(
    gt: np.ndarray,
    valid: np.ndarray,
    image_gray: np.ndarray,
    sigma_base_cm: float,
    rng: Optional[np.random.Generator] = None,
    eps: float = 1.0,
) -> np.ndarray:
    """
    Add noise whose standard deviation is higher on smooth, textureless regions.

    The per-pixel noise std is:
        σ(x,y) = sigma_base_cm / (gradient_magnitude(x,y) / median_gradient + ε)

    so pixels with below-median gradient amplitude receive more noise than
    textured regions, mimicking the degraded matching on smooth skin.

    Parameters
    ----------
    image_gray : (H, W) uint8
        Grayscale left image used to compute gradient magnitude.
    sigma_base_cm : float
        Base noise amplitude in cm (scales the overall noise level).
        Paper sweep (x-axis): σ_i in mm = {0, 0.5, 1, 2, 5, 10}.
        Convert: sigma_base_cm = sigma_mm / 10.
    eps : float
        Regularisation added to gradient magnitude ratio to prevent division
        by zero (default 1.0 keeps the maximum σ ≤ sigma_base_cm / ε).
    """
    if rng is None:
        rng = np.random.default_rng()

    # gradient magnitude from the image
    img = image_gray.astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)

    # normalise so median gradient = 1
    med = float(np.median(grad[valid])) if valid.any() else 1.0
    if med < 1e-6:
        med = 1.0
    grad_norm = grad / med  # (H, W) float32

    # per-pixel std: high on smooth (low grad) pixels
    sigma_map = sigma_base_cm / (grad_norm + eps)  # (H, W)

    noise = rng.standard_normal(size=gt.shape).astype(np.float64) * sigma_map
    out = gt.copy().astype(np.float64)
    out[valid] = np.maximum(gt[valid].astype(np.float64) + noise[valid], 1e-4)
    return out.astype(gt.dtype)


# ---------------------------------------------------------------------------
# 5. Landmark localization noise  (perturb coords, depth map unchanged)
# ---------------------------------------------------------------------------

def apply_landmark_noise(
    lm_coords: np.ndarray,
    sigma_px: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Add i.i.d. Gaussian noise to landmark pixel coordinates.

    The depth map is NOT modified; only the (col, row) coordinates used in
    L3DE computation are perturbed.  Other metrics (RMSE, MAE, δ₁, IR) that
    do not use landmark positions are unaffected.

    Parameters
    ----------
    lm_coords : (N, 2) float array
        Original landmark pixel coordinates (col, row).
    sigma_px : float
        Noise std in pixels.
        Paper sweep (x-axis): σ_l in px = {0, 0.5, 1, 2, 5, 10}.

    Returns
    -------
    (N, 2) float array  Perturbed landmark coordinates.
    """
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.normal(0.0, sigma_px, size=lm_coords.shape)
    return lm_coords.astype(np.float64) + noise
