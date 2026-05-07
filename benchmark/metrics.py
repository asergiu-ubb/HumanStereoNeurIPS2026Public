"""
metrics.py

Depth estimation evaluation metrics.

All functions accept numpy arrays of arbitrary shape and an optional boolean
mask that selects valid pixels (True = evaluate, False = ignore).
Predicted and ground-truth depth values must be in the same unit and > 0
for all valid pixels.


"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# MediaPipe Face Mesh landmark index pairs for anatomically meaningful
# 3-D distance measurements.  Pass any subset of these (or your own pairs)
# to landmark_3d_distance_error().
#
# Index reference: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
# ---------------------------------------------------------------------------

#: Inter-ocular distance (inner eye corners)
PAIR_INTEROCULAR       = (133, 362)
#: Left eye width (outer–inner corners)
PAIR_LEFT_EYE_WIDTH    = (33, 133)
#: Right eye width (inner–outer corners)
PAIR_RIGHT_EYE_WIDTH   = (362, 263)
#: Nose tip to chin
PAIR_NOSE_CHIN         = (4, 152)
#: Mouth width (lip corners)
PAIR_MOUTH_WIDTH       = (61, 291)
#: Bizygomatic width (cheekbone to cheekbone)
PAIR_FACE_WIDTH        = (234, 454)
#: Nose tip to left eye inner corner
PAIR_NOSE_LEFT_EYE     = (4, 133)
#: Nose tip to right eye inner corner
PAIR_NOSE_RIGHT_EYE    = (4, 362)

#: Convenient collection of all predefined pairs, keyed by name.
FACE_LANDMARK_PAIRS: Dict[str, Tuple[int, int]] = {
    "interocular":     PAIR_INTEROCULAR,
    "left_eye_width":  PAIR_LEFT_EYE_WIDTH,
    "right_eye_width": PAIR_RIGHT_EYE_WIDTH,
    "nose_chin":       PAIR_NOSE_CHIN,
    "mouth_width":     PAIR_MOUTH_WIDTH,
    "face_width":      PAIR_FACE_WIDTH,
    "nose_left_eye":   PAIR_NOSE_LEFT_EYE,
    "nose_right_eye":  PAIR_NOSE_RIGHT_EYE,
}


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------

def delta_accuracy(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Threshold accuracy (δ < t).

    Fraction of valid pixels where max(pred/gt, gt/pred) < threshold.

    Parameters
    ----------
    pred, gt:
        Depth arrays of the same shape.  Values must be > 0 for valid pixels.
    threshold:
        Threshold value, e.g. 1.25, 1.10, or 1.05.
    mask:
        Boolean array selecting valid pixels.  If None, all pixels are used.

    Returns
    -------
    float in [0, 1].
    """
    pred, gt = _apply_mask(pred, gt, mask)
    ratio = np.maximum(pred / gt, gt / pred)
    return float(np.mean(ratio < threshold))


def rmse(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Root Mean Squared Error.

        RMSE = sqrt( mean( (pred - gt)^2 ) )
    """
    pred, gt = _apply_mask(pred, gt, mask)
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


def mae(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Mean Absolute Error.

        MAE = mean( |pred - gt| )
    """
    pred, gt = _apply_mask(pred, gt, mask)
    return float(np.mean(np.abs(pred - gt)))


def relative_mae(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Mean Absolute Relative Error (AbsRel).

        RelMAE = mean( |pred - gt| / gt )
    """
    pred, gt = _apply_mask(pred, gt, mask)
    return float(np.mean(np.abs(pred - gt) / gt))


def inlier_ratio(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Percentage of valid pixels whose absolute error is below a threshold.

        inlier_ratio(t) = mean( |pred - gt| < t )

    The threshold must be expressed in the same unit as ``pred`` and ``gt``.
    For ``depth_map_phys`` (stored in centimetres) pass the threshold in cm;
    to threshold at N mm divide by 10 (e.g. ``threshold=5/10`` for 5 mm).

    Parameters
    ----------
    pred, gt:
        Depth arrays of the same shape.
    threshold:
        Maximum allowed absolute error (same unit as depth values).
    mask:
        Boolean array selecting valid pixels.

    Returns
    -------
    float in [0, 1].
    """
    pred, gt = _apply_mask(pred, gt, mask)
    return float(np.mean(np.abs(pred - gt) < threshold))


def log_rmse(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Root Mean Squared Error in log space.

        LogRMSE = sqrt( mean( (log(pred) - log(gt))^2 ) )
    """
    pred, gt = _apply_mask(pred, gt, mask)
    return float(np.sqrt(np.mean((np.log(pred) - np.log(gt)) ** 2)))


# ---------------------------------------------------------------------------
# Face-specific metrics
# ---------------------------------------------------------------------------

def landmark_3d_distance_error(
    pred: np.ndarray,
    gt: np.ndarray,
    landmarks_xy: np.ndarray,
    pairs: Sequence[Tuple[int, int]],
    fx: float,
    fy: float,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
) -> Dict[str, float]:
    """
    Landmark 3-D Distance Error (L3DE).

    For each specified pair of landmark indices (i, j), backprojects both
    landmarks into 3-D camera space using the predicted and ground-truth depth
    maps, computes the Euclidean distance between the two 3-D points, and
    reports the absolute error between the predicted and GT distances.

    This captures whether the model preserves real-world metric distances
    between facial features — something pixel-wise metrics cannot measure.

    Parameters
    ----------
    pred, gt:
        Depth maps of shape (H, W) in the same metric unit (e.g. centimetres
        for ``depth_map_phys``).
    landmarks_xy:
        (N, 2) float array of landmark pixel coordinates (col, row), as
        returned by ``session.load_landmarks(camera)``.
    pairs:
        Sequence of ``(i, j)`` tuples referencing indices into ``landmarks_xy``.
        Use the predefined constants in this module (e.g. ``PAIR_INTEROCULAR``,
        ``FACE_LANDMARK_PAIRS``) or supply your own.
    fx, fy:
        Focal lengths in pixels (from ``calibration["M1"]``).
    cx, cy:
        Principal point in pixels.  Defaults to the image centre.

    Returns
    -------
    dict with keys:
        ``pair_(i,j)``    – absolute distance error for each pair (same unit as depth)
        ``mean``          – mean absolute distance error over all valid pairs
        ``num_valid``     – number of pairs where both landmarks had valid depth (> 0)

    Pairs where either landmark has depth <= 0 are skipped and not included in
    ``mean``.  If no valid pairs exist, ``mean`` is ``nan``.
    """
    H, W = gt.shape
    if cx is None:
        cx = (W - 1) / 2.0
    if cy is None:
        cy = (H - 1) / 2.0

    lm = np.round(landmarks_xy).astype(int)  # (N, 2) — col, row
    cols = np.clip(lm[:, 0], 0, W - 1)
    rows = np.clip(lm[:, 1], 0, H - 1)

    def backproject(depth_map: np.ndarray, idx: int) -> np.ndarray:
        """Return (3,) 3-D point for landmark idx, or None if depth <= 0."""
        c, r = cols[idx], rows[idx]
        d = float(depth_map[r, c])
        if d <= 0:
            return None
        x = (c - cx) * d / fx
        y = (r - cy) * d / fy
        return np.array([x, y, d], dtype=np.float64)

    results: Dict[str, float] = {}
    errors: List[float] = []

    for i, j in pairs:
        key = f"pair_({i},{j})"
        p_pred_i = backproject(pred, i)
        p_pred_j = backproject(pred, j)
        p_gt_i   = backproject(gt,   i)
        p_gt_j   = backproject(gt,   j)

        if any(p is None for p in (p_pred_i, p_pred_j, p_gt_i, p_gt_j)):
            results[key] = float("nan")
            continue

        dist_pred = float(np.linalg.norm(p_pred_i - p_pred_j))
        dist_gt   = float(np.linalg.norm(p_gt_i   - p_gt_j))
        err = abs(dist_pred - dist_gt)
        results[key] = err
        errors.append(err)

    results["mean"]      = float(np.mean(errors)) if errors else float("nan")
    results["num_valid"] = len(errors)
    return results


def landmark_depth_rank_accuracy(
    pred: np.ndarray,
    gt: np.ndarray,
    landmarks_xy: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Landmark Depth Rank Accuracy (LDRA).

    For every pair of MediaPipe landmarks (i, j), checks whether the predicted
    depth map preserves the correct relative depth ordering (which point is
    closer to the camera).  Captures ordinal shape correctness and is robust
    to global scale and offset errors.

        LDRA = mean over valid pairs [ sign(pred_i − pred_j) == sign(gt_i − gt_j) ]

    Pairs where gt_i == gt_j (co-planar in GT) are excluded as ties.
    Pairs where either landmark falls on an invalid pixel (gt <= 0, or
    outside the optional mask) are also excluded.

    Parameters
    ----------
    pred, gt:
        Depth maps of shape (H, W).
    landmarks_xy:
        (N, 2) array of landmark positions in **pixel coordinates** (col, row).
        Fractional coordinates are rounded to the nearest pixel.
        Typically obtained via ``session.load_landmarks(camera)``.
    mask:
        Optional boolean array of shape (H, W) marking valid pixels.

    Returns
    -------
    float in [0, 1], or nan if no valid pairs exist.
    """
    H, W = gt.shape
    lm = np.round(landmarks_xy).astype(int)  # (N, 2)

    # Build per-landmark validity: inside image, gt > 0, and inside mask
    in_bounds = (lm[:, 0] >= 0) & (lm[:, 0] < W) & (lm[:, 1] >= 0) & (lm[:, 1] < H)
    cols = np.clip(lm[:, 0], 0, W - 1)
    rows = np.clip(lm[:, 1], 0, H - 1)

    gt_depths   = gt[rows, cols].astype(np.float64)
    pred_depths = pred[rows, cols].astype(np.float64)

    valid_lm = in_bounds & (gt_depths > 0)
    if mask is not None:
        valid_lm = valid_lm & mask[rows, cols].astype(bool)

    # All pairs (i, j) with i < j where both landmarks are valid
    idx = np.where(valid_lm)[0]
    if idx.size < 2:
        return float("nan")

    i_idx, j_idx = np.triu_indices(idx.size, k=1)
    gt_diff   = gt_depths[idx[i_idx]]   - gt_depths[idx[j_idx]]
    pred_diff = pred_depths[idx[i_idx]] - pred_depths[idx[j_idx]]

    # Exclude ties in GT
    non_tie = gt_diff != 0
    if non_tie.sum() == 0:
        return float("nan")

    concordant = np.sign(pred_diff[non_tie]) == np.sign(gt_diff[non_tie])
    return float(concordant.mean())


# ---------------------------------------------------------------------------
# Convenience: evaluate all metrics at once
# ---------------------------------------------------------------------------

_DEFAULT_DELTA_THRESHOLDS: List[float] = [
    1.05, 1.05 ** 2, 1.05 ** 3,
    1.10, 1.10 ** 2, 1.10 ** 3,
    1.25, 1.25 ** 2, 1.25 ** 3,
]

# Default inlier thresholds in centimetres: 1 mm, 2 mm, 5 mm, 10 mm, 20 mm
_DEFAULT_INLIER_THRESHOLDS_CM: List[float] = [0.1, 0.2, 0.5, 1.0, 2.0]


def evaluate_depth(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
    delta_thresholds: Optional[Sequence[float]] = None,
    inlier_thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """
    Compute all standard depth estimation metrics and return them as a flat dict.

    For the face-specific LDRA metric call :func:`landmark_depth_rank_accuracy` directly.

    Parameters
    ----------
    pred:
        Predicted depth map, shape (H, W).
    gt:
        Ground-truth depth map, shape (H, W).
    mask:
        Boolean array of the same shape as ``pred``/``gt``.
        Only pixels where ``mask=True`` are evaluated.
        Pixels with ``gt <= 0`` are always excluded regardless of the mask.
    delta_thresholds:
        Threshold ratios for the δ metric.
        Defaults to [1.05, 1.05², 1.05³, 1.10, 1.10², 1.10³, 1.25, 1.25², 1.25³].
    inlier_thresholds:
        Absolute-error thresholds for the inlier-ratio metric, expressed in
        the same unit as ``pred``/``gt``.  For ``depth_map_phys`` (cm) the
        defaults correspond to 1, 2, 5, 10, 20 mm.

    Returns
    -------
    dict with keys:
        ``delta_<t>``    – threshold accuracy for each ratio t
        ``inlier_<t>``   – inlier ratio for each absolute threshold t
        ``rmse``         – RMSE
        ``mae``              – mean absolute error
        ``mae_median``       – median absolute error (robust to outliers)
        ``ae_p90``           – 90th-percentile absolute error (captures tail)
        ``non_outlier_rate`` – fraction of pixels with |error| <= Q3 + 1.5·IQR
        ``rel_mae``          – relative MAE (AbsRel)
        ``log_rmse``         – log-space RMSE
        ``num_valid``        – number of valid pixels evaluated
    """
    if delta_thresholds is None:
        delta_thresholds = _DEFAULT_DELTA_THRESHOLDS
    if inlier_thresholds is None:
        inlier_thresholds = _DEFAULT_INLIER_THRESHOLDS_CM

    pred_f = np.asarray(pred, dtype=np.float64).ravel()
    gt_f   = np.asarray(gt,   dtype=np.float64).ravel()

    # num_valid: gt > 0 intersected with user mask (pred validity not required)
    gt_pos = gt_f > 0
    if mask is not None:
        gt_pos = gt_pos & np.asarray(mask, dtype=bool).ravel()
    num_valid = int(gt_pos.sum())

    # metric pixels: both must be positive
    metric_valid = gt_pos & (pred_f > 0)
    if not metric_valid.any():
        raise ValueError("No valid pixels to evaluate (mask selects zero pixels).")

    pred_v = pred_f[metric_valid]
    gt_v   = gt_f[metric_valid]

    # precompute reused intermediates once
    diff     = pred_v - gt_v
    abs_diff = np.abs(diff)
    ratio    = np.maximum(pred_v / gt_v, gt_v / pred_v)
    log_diff = np.log(pred_v) - np.log(gt_v)

    results: Dict[str, float] = {"num_valid": num_valid}

    for t in delta_thresholds:
        results[f"delta_{t:.3f}"] = float(np.mean(ratio < t))
    for t in inlier_thresholds:
        results[f"inlier_{t}"] = float(np.mean(abs_diff < t))

    results["rmse"]       = float(np.sqrt(np.mean(diff ** 2)))
    results["mae"]        = float(np.mean(abs_diff))
    results["mae_median"] = float(np.median(abs_diff))
    results["ae_p90"]     = float(np.percentile(abs_diff, 90))
    results["rel_mae"]    = float(np.mean(abs_diff / gt_v))
    results["log_rmse"]   = float(np.sqrt(np.mean(log_diff ** 2)))

    # Fraction of pixels whose absolute error is NOT a statistical outlier,
    # defined by Tukey's fence: |error| <= Q3 + 1.5 * IQR.
    # Data-adaptive: automatically scales with the error distribution of
    # each region, so face/eye and full-scene results are comparable.
    q1, q3 = np.percentile(abs_diff, [25, 75])
    tukey_fence = q3 + 1.5 * (q3 - q1)
    results["non_outlier_rate"] = float(np.mean(abs_diff <= tukey_fence))

    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _apply_mask(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten and apply mask, returning 1-D float64 arrays.

    Pixels with gt <= 0 or pred <= 0 are always excluded.
    """
    pred = np.asarray(pred, dtype=np.float64).ravel()
    gt = np.asarray(gt, dtype=np.float64).ravel()
    valid = (gt > 0) & (pred > 0)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool).ravel()
    pred, gt = pred[valid], gt[valid]
    if pred.size == 0:
        raise ValueError("No valid pixels to evaluate (mask selects zero pixels).")
    return pred, gt


import numpy as np


def _compute_normal_map(
    depth_map: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    orient_towards_camera: bool = True,
) -> np.ndarray:
    """
    Compute a camera-space normal map from a metric depth map.

    The depth map is assumed to represent Z depth in the OpenCV camera coordinate
    system:
        - +X: right
        - +Y: down
        - +Z: forward

    For each pixel, the method reconstructs the corresponding 3D camera-space
    point, estimates two local tangent vectors using finite differences along
    the image X and Y directions, and then computes the surface normal as their
    cross product.

    Parameters
    ----------
    depth_map : np.ndarray
        Input depth map of shape (H, W). Each value is the depth Z of the point
        seen at that pixel, expressed in the same units throughout the image
        (for example meters or millimeters).

    fx : float
        Focal length along the image X axis, in pixels.

    fy : float
        Focal length along the image Y axis, in pixels.

    cx : float
        Principal point X coordinate, in pixels.

    cy : float
        Principal point Y coordinate, in pixels.

    orient_towards_camera : bool, optional
        If True, normals are flipped when needed so that they point toward the
        camera center. Default is True.

    Returns
    -------
    np.ndarray
        Normal map of shape (H, W, 3), dtype float16.
        Invalid normals are set to NaN.

    Notes
    -----
    - The computation is performed in float32 for stability.
    - The returned normals are unit length where valid.
    - Border pixels use forward/backward finite differences.
    - This method assumes the input depth is already in the desired camera frame
      and is not handling distortion or rectification.
    """

    depth_map = np.asarray(depth_map, dtype=np.float32)

    if depth_map.ndim != 2:
        raise ValueError(f"Expected depth_map with shape (H, W), got {depth_map.shape}")

    image_height, image_width = depth_map.shape

    # Build the pixel coordinate grid.
    pixel_x, pixel_y = np.meshgrid(
        np.arange(image_width, dtype=np.float32),
        np.arange(image_height, dtype=np.float32),
    )

    # Reconstruct 3D camera-space points from depth:
    #   X = (u - cx) * Z / fx
    #   Y = (v - cy) * Z / fy
    #   Z = depth
    point_z = depth_map
    point_x = (pixel_x - cx) * point_z / fx
    point_y = (pixel_y - cy) * point_z / fy

    camera_points = np.stack((point_x, point_y, point_z), axis=-1)

    # Tangent along image columns (horizontal direction).
    tangent_x = np.empty_like(camera_points)
    tangent_x[:, 1:-1] = camera_points[:, 2:] - camera_points[:, :-2]
    tangent_x[:, 0] = camera_points[:, 1] - camera_points[:, 0]
    tangent_x[:, -1] = camera_points[:, -1] - camera_points[:, -2]

    # Tangent along image rows (vertical direction).
    tangent_y = np.empty_like(camera_points)
    tangent_y[1:-1, :] = camera_points[2:, :] - camera_points[:-2, :]
    tangent_y[0, :] = camera_points[1, :] - camera_points[0, :]
    tangent_y[-1, :] = camera_points[-1, :] - camera_points[-2, :]

    # Surface normal from the two local tangents.
    normal_map = np.cross(tangent_x, tangent_y)

    if orient_towards_camera:
        # In camera coordinates, the camera center is at the origin.
        # For a point P on the surface, the viewing direction from the point
        # toward the camera is approximately -P.
        #
        # If dot(N, P) > 0, the normal points away from the camera, so flip it.
        should_flip = np.sum(normal_map * camera_points, axis=-1) > 0.0
        normal_map[should_flip] *= -1.0

    normal_lengths = np.linalg.norm(normal_map, axis=-1, keepdims=True)

    valid_normals = (
        np.isfinite(normal_map).all(axis=-1)
        & np.isfinite(camera_points).all(axis=-1)
        & (normal_lengths[..., 0] > 1e-8)
    )

    # Normalize safely.
    normal_map = normal_map / np.maximum(normal_lengths, 1e-8)

    # Mark invalid normals explicitly.
    normal_map[~valid_normals] = np.nan

    return normal_map
