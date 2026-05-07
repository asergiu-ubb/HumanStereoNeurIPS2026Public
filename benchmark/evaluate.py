"""
benchmark/evaluate.py

Unified evaluation script for all stereo depth models in the HumanStereo
benchmark.  Computes a fixed set of metrics on all evaluation regions for
every (session × model) pair and writes one CSV per (model × region).

# ===========================================================================
# CSV FORMAT
# ===========================================================================
#
# Every row describes results for one (session × model × region) triple.
#
#   session_id           <location>_<subject>_<setup:03d>_<session>
#   model                model identifier (e.g. BM, SGBM, RAFT, …)
#   region               full | humanoid | face | left_eye | right_eye | mouth
#   num_valid            valid pixels evaluated (gt > 0 ∩ region mask)
#   rmse                 Root Mean Squared Error (cm)
#   mae                  Mean Absolute Error (cm)
#   rel_mae              Mean Absolute Relative Error (AbsRel)
#   log_rmse             RMSE in log space
#   deviation_angle_deg  Mean surface-normal angular deviation (degrees)
#                        between GT and predicted depth maps; NaN when
#                        intrinsics are unavailable or no valid pixels exist.
#   delta_1.050          δ < 1.05    accuracy  [0, 1]
#   delta_1.103          δ < 1.05²   accuracy
#   delta_1.158          δ < 1.05³   accuracy
#   delta_1.100          δ < 1.10    accuracy
#   delta_1.210          δ < 1.10²   accuracy
#   delta_1.331          δ < 1.10³   accuracy
#   delta_1.250          δ < 1.25    accuracy
#   delta_1.562          δ < 1.25²   accuracy
#   delta_1.953          δ < 1.25³   accuracy
#   inlier_0.1           |err| < 1 mm  fraction  [0, 1]
#   inlier_0.2           |err| < 2 mm  fraction
#   inlier_0.5           |err| < 5 mm  fraction
#   inlier_1.0           |err| < 10 mm fraction
#   inlier_2.0           |err| < 20 mm fraction
#   ldra                 Landmark Depth Rank Accuracy  [0, 1]; NaN if no face
#   l3de_interocular     L3DE interocular pair (cm); face region only
#   l3de_left_eye_width  L3DE left eye width (cm)
#   l3de_right_eye_width L3DE right eye width (cm)
#   l3de_nose_chin       L3DE nose-tip to chin (cm)
#   l3de_mouth_width     L3DE mouth width (cm)
#   l3de_face_width      L3DE bizygomatic width (cm)
#   l3de_nose_left_eye   L3DE nose to left inner eye corner (cm)
#   l3de_nose_right_eye  L3DE nose to right inner eye corner (cm)
#   l3de_mean            mean L3DE over valid pairs (cm)
#   l3de_num_valid       pairs where both landmarks had valid depth
# ===========================================================================

Usage
-----
  python benchmark/evaluate.py <root> [options]

  --models MODEL [MODEL …]    models to run (default: all registered)
  --regions REGION [REGION …] evaluation regions (default: all regions)
                              choices: full humanoid
                                       face face_bbox
                                       left_eye left_eye_bbox
                                       right_eye right_eye_bbox
                                       mouth mouth_bbox
  --output-dir DIR            output directory (default: <root>/results)
  --split CSV                 restrict to sessions listed in a split CSV
  --visualize                 show each result interactively with cv2.imshow
  --save                      save --top_n randomly selected visualisations
  --top_n N                   number of sessions to save (default: 10)
  --seed INT                  random seed for --save sampling (default: 0)
  --max-sessions N            stop after N sessions (debugging)
  --median-filter N           median filter kernel size for outlier removal
                              (default 5; 0 = disabled).  When enabled, each
                              model produces an extra row with model name
                              ``<model>_MF`` holding the filtered metrics.

Outputs
-------
  result_<model>_<region>.csv          one file per (model × region)
  results_<model>_<region>_stats.txt   mean / min / max per metric

Adding a new model
------------------
1. Implement ``benchmark.model.StereoModel`` in its own module.
2. Instantiate it and add it to ``REGISTRY`` below.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import re
import sys
import random
import threading
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from scipy.ndimage import median_filter as _scipy_median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from humanstereo import Dataset
from humanstereo.session import Session
from benchmark.metrics import (
    FACE_LANDMARK_PAIRS,
    evaluate_depth,
    landmark_3d_distance_error,
    landmark_depth_rank_accuracy, _compute_normal_map,
)
from benchmark.model import StereoModel

# ---------------------------------------------------------------------------
# Model registry — add new models here
#
# Values are zero-argument factory functions.  Both the import of the model
# module and the instantiation of the model class are deferred until the
# factory is called, which only happens for the models selected at runtime.
# This means a missing third-party dependency (e.g. FoundationStereo's
# 'core' package) does not crash the script when that model is not selected.
# ---------------------------------------------------------------------------

def _make_foundation_stereo(path=None):
    from benchmark.foundation_stereo.foundation_stereo_model import FoundationStereoModel
    return FoundationStereoModel(ckpt_path=path or "../pretrained_models/foundation_stereo/23-51-11/model_best_bp2.pth")

def _make_mast3r(path=None):
    from benchmark.mast3r.mast3r_model import MASt3RModel
    return MASt3RModel(weights_path=path or "../pretrained_models/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")

def _make_igev(path=None):
    from benchmark.igev.igev_model import IGEVModel
    return IGEVModel(ckpt_path=path or "../pretrained_models/igev_plusplus/sceneflow.pth")

def _make_raft_stereo(path=None):
    from benchmark.raft_stereo.raft_stereo_model import RAFTStereoModel
    return RAFTStereoModel(ckpt_path=path or "../pretrained_models/raft_stereo/raftstereo-middlebury.pth")

def _make_context_stereo(path=None):
    from benchmark.context_stereo.context_stereo_model import ContextStereoModel
    return ContextStereoModel(ckpt_path=path or "../../pretrained_models/context_stereo/mobilenetv2_100_ra-b33bc2c4.pth")


REGISTRY: Dict[str, object] = {
    "FoundationStereo": _make_foundation_stereo,
    "MASt3R":           _make_mast3r,
    "IGEV++":           _make_igev,
    "RAFT-Stereo":      _make_raft_stereo,
    "ContextStereo":    _make_context_stereo,
}


# ---------------------------------------------------------------------------
# Landmark index groups (MediaPipe 478-point model with iris refinement)
# ---------------------------------------------------------------------------

_LEFT_EYE_IDX  = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
_RIGHT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
_MOUTH_IDX     = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]

# ---------------------------------------------------------------------------
# Region catalogue
# ---------------------------------------------------------------------------
# Each entry: (landmark_indices_or_None, mask_type)
#   landmark_indices  None  → use all landmarks; list → use that subset
#   mask_type         "full"     → no mask (all pixels)
#                     "humanoid" → avatar foreground mask from inputs
#                     "hull"     → convex hull of the landmark subset
#                     "bbox"     → axis-aligned bounding box of the subset

_REGION_DEFS: Dict[str, tuple] = {
    "full":            (None,            "full"),
    "humanoid":        (None,            "humanoid"),
    "face":            (None,            "hull"),
    "face_bbox":       (None,            "bbox"),
    "left_eye":        (_LEFT_EYE_IDX,   "hull"),
    "left_eye_bbox":   (_LEFT_EYE_IDX,   "bbox"),
    "right_eye":       (_RIGHT_EYE_IDX,  "hull"),
    "right_eye_bbox":  (_RIGHT_EYE_IDX,  "bbox"),
    "mouth":           (_MOUTH_IDX,      "hull"),
    "mouth_bbox":      (_MOUTH_IDX,      "bbox"),
}

_ALL_REGIONS: List[str] = list(_REGION_DEFS)

# Regions for which face-specific metrics (DNCE) are computed
_FACE_METRIC_REGIONS: set = {"face", "face_bbox"}


# ---------------------------------------------------------------------------
# CSV schema
# ---------------------------------------------------------------------------

_L3DE_PAIR_COLS = [f"l3de_{name}" for name in FACE_LANDMARK_PAIRS]

_CSV_FIELDS: List[str] = [
    "session_id", "model", "region",
    "num_valid",
    "rmse", "mae", "mae_median", "ae_p90", "non_outlier_rate", "rel_mae", "log_rmse",
    "deviation_angle_deg",
    "delta_1.050", "delta_1.103", "delta_1.158",
    "delta_1.100", "delta_1.210", "delta_1.331",
    "delta_1.250", "delta_1.562", "delta_1.953",
    "inlier_0.1", "inlier_0.2", "inlier_0.5", "inlier_1.0", "inlier_2.0",
    "ldra",
    *_L3DE_PAIR_COLS,
    "l3de_mean", "l3de_num_valid",
]


# ---------------------------------------------------------------------------
# Median-filter post-processing
# ---------------------------------------------------------------------------

def _apply_median_filter(depth: np.ndarray, ksize: int) -> np.ndarray:
    """Return a copy of *depth* with a (ksize × ksize) median filter applied.

    Invalid pixels (depth ≤ 0) are restored to 0 after filtering so the
    valid-pixel mask is not altered.  The filter uses all pixels including
    zeros during computation — this slightly shifts values near the edges of
    valid regions, but is fast and sufficient for removing isolated outliers.
    """
    filtered = _scipy_median_filter(depth.astype(np.float32), size=ksize)
    filtered[depth <= 0] = 0.0
    return filtered.astype(depth.dtype)


# ---------------------------------------------------------------------------
# Region mask helpers
# ---------------------------------------------------------------------------

def _hull_mask(pts: np.ndarray, img_shape: Tuple[int, int]) -> np.ndarray:
    """Boolean mask filled inside the convex hull of (col, row) points."""
    H, W = img_shape
    mask = np.zeros((H, W), dtype=np.uint8)
    ipts = np.round(pts).astype(np.int32)
    in_bounds = (ipts[:, 0] >= 0) & (ipts[:, 0] < W) & (ipts[:, 1] >= 0) & (ipts[:, 1] < H)
    ipts = ipts[in_bounds]
    if len(ipts) < 3:
        return mask.astype(bool)
    cv2.fillConvexPoly(mask, cv2.convexHull(ipts), 1)
    return mask.astype(bool)


def _bbox_mask(pts: np.ndarray, img_shape: Tuple[int, int]) -> np.ndarray:
    """Boolean mask filled inside the axis-aligned bounding box of (col, row) points."""
    H, W = img_shape
    mask = np.zeros((H, W), dtype=bool)
    ipts = np.round(pts).astype(np.int32)
    col_min = int(np.clip(ipts[:, 0].min(), 0, W - 1))
    col_max = int(np.clip(ipts[:, 0].max(), 0, W - 1))
    row_min = int(np.clip(ipts[:, 1].min(), 0, H - 1))
    row_max = int(np.clip(ipts[:, 1].max(), 0, H - 1))
    if col_max > col_min and row_max > row_min:
        mask[row_min:row_max + 1, col_min:col_max + 1] = True
    return mask


def _build_region_masks(
    img_shape: Tuple[int, int],
    humanoid_mask: Optional[np.ndarray],
    lm_coords: Optional[np.ndarray],
    requested: List[str],
) -> Dict[str, Optional[np.ndarray]]:
    """
    Build only the requested evaluation region masks.

    Parameters
    ----------
    img_shape:      (H, W)
    humanoid_mask:  precomputed foreground mask, or None
    lm_coords:      (N, 2) landmark pixel coords (col, row), or None
    requested:      list of region names from ``_ALL_REGIONS``

    Returns
    -------
    Dict mapping region name → bool mask (H, W), or None meaning "all pixels".
    Landmark-dependent regions that cannot be built (no landmarks, or landmark
    index out of range) are mapped to None.
    """
    out: Dict[str, Optional[np.ndarray]] = {}

    for region in requested:
        idx_list, mask_type = _REGION_DEFS[region]

        if mask_type == "full":
            out[region] = None
            continue

        if mask_type == "humanoid":
            out[region] = humanoid_mask  # may be None
            continue

        # hull or bbox — require landmarks.
        # Return an all-False empty mask (not None) when landmarks are unavailable
        # so the caller's `region_mask.sum() == 0` check correctly skips the session.
        # (None would mean "no mask = all pixels", silently computing face metrics
        # over the entire image.)
        _empty = np.zeros(img_shape, dtype=bool)

        if lm_coords is None or len(lm_coords) == 0:
            out[region] = _empty
            print('Warning!!! No landmarks found')
            continue

        # Bounds-check before fancy-indexing to avoid IndexError if the landmark
        # model returned fewer points than expected.
        if idx_list is not None and max(idx_list) >= len(lm_coords):
            out[region] = _empty
            continue

        pts = lm_coords if idx_list is None else lm_coords[idx_list]

        if len(pts) == 0:
            out[region] = _empty
            continue

        if mask_type == "hull":
            m = _hull_mask(pts, img_shape)
        else:  # bbox
            m = _bbox_mask(pts, img_shape)

        # Intersect with the humanoid foreground mask so that background pixels
        # inside the convex hull (e.g. wall visible through hair, or behind an
        # ear) don't contaminate face/eye region metrics with large depth errors.
        if humanoid_mask is not None:
            m = m & humanoid_mask

        out[region] = m

    return out


# ---------------------------------------------------------------------------
# Per-region metric evaluation
# ---------------------------------------------------------------------------

def _eval_region(
    region: str,
    depth_pred: np.ndarray,
    depth_gt: np.ndarray,
    inputs: dict,
    region_mask: Optional[np.ndarray],
) -> Dict[str, float]:
    """
    Compute all metrics for one (model, region) pair.

    ``inputs`` is the dict returned by model.preprocess; optional keys
    ``calib``, ``lm_coords``, and ``normal_gt`` are used for face metrics.
    """
    nan = float("nan")

    # ---- standard depth metrics ----
    try:
        result: Dict[str, float] = dict(evaluate_depth(depth_pred, depth_gt, mask=region_mask))
    except ValueError:
        result = {k: nan for k in _CSV_FIELDS if k not in ("session_id", "model", "region")}
        result["num_valid"] = 0
        return result

    calib     = inputs.get("calib")
    lm_coords = inputs.get("lm_coords")

    # Intrinsics for 3-D backprojection must match the coordinate frame of
    # depth_pred.  Rectified models store depth in the rectified frame → use
    # P1.  Non-rectified models (MASt3R) store depth in the original left-
    # camera frame → use M1.  Models set "depth_K" in their preprocess output
    # to express this; fall back to P1 for backward compatibility.
    have_intrinsics = False
    fx = fy = cx = cy = nan
    depth_K = inputs.get("depth_K")
    if depth_K is not None:
        fx, fy = float(depth_K[0, 0]), float(depth_K[1, 1])
        cx, cy = float(depth_K[0, 2]), float(depth_K[1, 2])
        have_intrinsics = True
    elif calib is not None:
        P1 = calib["P1"]
        fx, fy = float(P1[0, 0]), float(P1[1, 1])
        cx, cy = float(P1[0, 2]), float(P1[1, 2])
        have_intrinsics = True

    # ---- Surface normal deviation ----
    # Requires intrinsics; restricted to pixels valid in both GT and pred maps.
    deviation_angle_deg = nan
    if have_intrinsics and False:
        try:
            normal_gt   = _compute_normal_map(depth_gt,   fx, fy, cx, cy)
            normal_pred = _compute_normal_map(depth_pred, fx, fy, cx, cy)
            # Only evaluate where both depth maps are valid
            normal_valid = (depth_gt > 0) & (depth_pred > 0)
            if region_mask is not None:
                normal_valid = normal_valid & region_mask
            if normal_valid.any():
                dot = np.clip(np.sum(normal_gt * normal_pred, axis=2), -1.0, 1.0)
                deviation_angle_deg = float(
                    np.mean(np.degrees(np.arccos(dot))[normal_valid])
                )
        except Exception:
            pass
    result["deviation_angle_deg"] = deviation_angle_deg

    # ---- LDRA ----
    ldra_val = nan
    if lm_coords is not None:
        try:
            ldra_val = landmark_depth_rank_accuracy(
                depth_pred, depth_gt, lm_coords, mask=region_mask
            )
        except Exception:
            pass
    result["ldra"] = ldra_val

    # ---- L3DE (face region only) ----
    l3de_vals = {col: nan for col in _L3DE_PAIR_COLS}
    l3de_vals["l3de_mean"]      = nan
    l3de_vals["l3de_num_valid"] = nan

    if region in _FACE_METRIC_REGIONS and lm_coords is not None and have_intrinsics:
        try:
            pairs = list(FACE_LANDMARK_PAIRS.values())
            l3de_out = landmark_3d_distance_error(
                depth_pred, depth_gt, lm_coords, pairs, fx, fy, cx, cy
            )
            for pair_name, pair in FACE_LANDMARK_PAIRS.items():
                key = f"pair_({pair[0]},{pair[1]})"
                l3de_vals[f"l3de_{pair_name}"] = l3de_out.get(key, nan)
            l3de_vals["l3de_mean"]      = l3de_out.get("mean", nan)
            l3de_vals["l3de_num_valid"] = float(l3de_out.get("num_valid", 0))
        except Exception:
            pass

    result.update(l3de_vals)
    return result


# ---------------------------------------------------------------------------
# Prediction saving
# ---------------------------------------------------------------------------

def _save_prediction(
    depth_pred: np.ndarray,
    humanoid_mask: Optional[np.ndarray],
    session: Session,
    model_name: str,
    data_root: Path,
    pred_dir: Path,
) -> None:
    """Save *depth_pred* (float32, cm) as a compressed .npz under *pred_dir*.

    Layout:  pred_dir / <model_name> / depth_pred_<model>_<session_id>.npz

    All sessions for a given model are stored flat in a single sub-directory
    named after the model.  This layout is expected by --load-predictions.
    """
    depth_save = depth_pred.astype(np.float32).copy()

    safe_model = _safe_name(model_name)
    out_dir = pred_dir / session.human_subject_name
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"depth_pred_{safe_model}_{session._stem_suffix}.npz"
    np.savez_compressed(str(out_path), depth=depth_save)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def _colorize_depth(depth: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    valid = depth > 0
    vis = np.zeros_like(depth, dtype=np.uint8)
    if valid.any():
        vis[valid] = np.clip(
            (depth[valid] - vmin) / max(vmax - vmin, 1e-6) * 255, 0, 255
        ).astype(np.uint8)
    return cv2.applyColorMap(vis, cv2.COLORMAP_JET)


def _render_result(
    sid: str,
    model_name: str,
    left_image: np.ndarray,
    depth_pred: np.ndarray,
    depth_gt: np.ndarray,
    humanoid_mask: Optional[np.ndarray],
    visualize: bool,
    save_path: Optional[Path],
) -> None:
    """Compose a four-panel visualisation and optionally display / save it."""
    gt_valid = depth_gt > 0
    vmin = float(depth_gt[gt_valid].min()) if gt_valid.any() else 50.0
    vmax = float(depth_gt[gt_valid].max()) if gt_valid.any() else 400.0

    col_gt   = _colorize_depth(depth_gt,   vmin, vmax)
    col_pred = _colorize_depth(depth_pred, vmin, vmax)

    err = np.zeros_like(depth_gt)
    valid_both = gt_valid & (depth_pred > 0)
    err[valid_both] = np.abs(depth_pred[valid_both] - depth_gt[valid_both])
    col_err = _colorize_depth(err, 0.0, float(err[valid_both].max()) if valid_both.any() else 10.0)

    img_vis = left_image.copy()
    if humanoid_mask is not None:
        img_vis = np.where(humanoid_mask[:, :, None], img_vis, (img_vis * 0.3).astype(np.uint8))

    W = left_image.shape[1]
    title_strip = np.zeros((30, W * 4, 3), dtype=np.uint8)
    for i, txt in enumerate(["Input (left)", "GT depth", f"Pred ({model_name})", "Abs error"]):
        cv2.putText(title_strip, txt, (i * W + 4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    composite = np.vstack([title_strip, np.hstack([img_vis, col_gt, col_pred, col_err])])

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), composite)
        print(f"  Saved: {save_path}")

    if visualize:
        win = f"{sid} | {model_name}"
        cv2.imshow(win, composite)
        cv2.waitKey(0)
        cv2.destroyWindow(win)


# ---------------------------------------------------------------------------
# Session evaluation
# ---------------------------------------------------------------------------

def _evaluate_session(
    session: Session,
    models: List[StereoModel],
    regions: List[str],
    save_ids: Set[str],
    save_dir: Optional[Path],
    visualize: bool,
    median_filter_size: int = 0,
    save_prediction: bool = False,
    prediction_dir: Optional[Path] = None,
    data_root: Optional[Path] = None,
    load_predictions_dir: Optional[Path] = None,
) -> List[Dict]:
    """
    Run all models on one session and return CSV row dicts.

    One row per (model × region) combination.  When *median_filter_size* > 0 a
    second set of rows is emitted with model name ``<name>_MF`` corresponding to
    the median-filtered prediction.

    When *save_prediction* is True each evaluated depth map (raw and optionally
    MF) is saved as a compressed .npz under *prediction_dir*, mirroring the
    dataset directory tree.
    """
    rows: List[Dict] = []
    sid = session._stem_suffix

    for model in models:
        # ---- preprocess ----
        try:
            inputs = model.preprocess(session)
        except Exception as e:
            print(f"  [SKIP] {sid}/{model.name}: preprocess: {e}", file=sys.stderr)
            continue

        # ---- predict (run model) or load cached prediction from disk ----
        if load_predictions_dir is not None:
            safe_model = _safe_name(model.name)
            npz_path = (
                load_predictions_dir / session.human_subject_name
                / f"depth_pred_{safe_model}_{sid}.npz"
            )
            if not npz_path.is_file():
                print(
                    f"  [SKIP] {sid}/{model.name}: prediction not found at {npz_path}",
                    file=sys.stderr,
                )
                continue
            try:
                depth_pred = np.load(str(npz_path))["depth"].astype(np.float64)

            except Exception as e:
                print(f"  [WARN] {sid}/{model.name}: load prediction: {e}", file=sys.stderr)
                continue
        else:
            # ---- predict ----
            try:
                raw = model.predict(inputs)
            except Exception as e:
                print(f"  [WARN] {sid}/{model.name}: predict: {e}", file=sys.stderr)
                continue

            # ---- postprocess ----
            try:
                depth_pred = model.postprocess(session, raw)
            except Exception as e:
                print(f"  [WARN] {sid}/{model.name}: postprocess: {e}", file=sys.stderr)
                continue

        depth_gt      = inputs["depth_gt"]
        left_image    = inputs["left_image"]
        humanoid_mask = inputs.get("humanoid_mask")

        # ---- visualise / save ----
        if visualize or sid in save_ids:
            _render_result(
                sid, model.name,
                left_image, depth_pred, depth_gt, humanoid_mask,
                visualize=visualize,
                save_path=(
                    save_dir / f"{sid}_{model.name}.png"
                    if save_dir and sid in save_ids else None
                ),
            )

        # ---- build region masks (shared across raw / filtered) ----
        H, W = depth_pred.shape[:2]
        region_masks = _build_region_masks(
            (H, W), humanoid_mask, inputs.get("lm_coords"), regions
        )

        # ---- predictions to evaluate: raw + optionally median-filtered ----
        preds: List[Tuple[str, np.ndarray]] = [(model.name, depth_pred)]
        if median_filter_size > 0:
            depth_pred_mf = _apply_median_filter(depth_pred, median_filter_size)
            preds.append((f"{model.name}_MF", depth_pred_mf))

        # ---- save predictions to disk ----
        if save_prediction and prediction_dir is not None and data_root is not None:
            for pred_name, pred in preds:
                try:
                    _save_prediction(
                        pred, humanoid_mask, session,
                        pred_name, data_root, prediction_dir,
                    )
                except Exception as e:
                    print(f"  [WARN] save_prediction {sid}/{pred_name}: {e}", file=sys.stderr)

        # ---- evaluate each (pred_variant × region) ----
        for pred_name, pred in preds:
            for region_name, region_mask in region_masks.items():
                if region_mask is not None and region_mask.sum() == 0:
                    continue
                try:
                    metrics = _eval_region(region_name, pred, depth_gt, inputs, region_mask)
                except Exception as e:
                    print(f"  [WARN] {sid}/{pred_name}/{region_name}: {e}", file=sys.stderr)
                    continue

                row = {"session_id": sid, "model": pred_name, "region": region_name}
                row.update(metrics)
                rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Split CSV helper
# ---------------------------------------------------------------------------

def _load_split_ids(csv_path: Path) -> Set[str]:
    ids: Set[str] = set()
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ids.add(row["session_id"])
    return ids


# ---------------------------------------------------------------------------
# Per-file output helpers  (used by --all)
# ---------------------------------------------------------------------------

def _safe_name(name: str) -> str:
    """Sanitise a model or region name for use in a filename."""
    return re.sub(r"[^\w\-]", "_", name)


def _write_stats(csv_path: Path, stats_path: Path) -> None:
    """
    Read *csv_path* and write per-metric mean / min / max to *stats_path*.

    NaN values (e.g. LDRA / L3DE on non-face regions) are excluded from
    aggregation; columns with no finite values are reported as N/A.
    """
    skip = {"session_id", "model", "region"}
    numeric_cols = [f for f in _CSV_FIELDS if f not in skip]

    data: Dict[str, List[float]] = {col: [] for col in numeric_cols}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for col in numeric_cols:
                raw = row.get(col, "")
                try:
                    v = float(raw)
                    if not np.isnan(v):
                        data[col].append(v)
                except (ValueError, TypeError):
                    pass

    with stats_path.open("w", encoding="utf-8") as fh:
        fh.write(f"Statistics for: {csv_path.name}\n")
        fh.write(f"{'Metric':<30}  {'Mean':>14}  {'Min':>14}  {'Max':>14}  {'N':>8}\n")
        fh.write("-" * 86 + "\n")
        for col in numeric_cols:
            vals = data[col]
            if vals:
                fh.write(
                    f"{col:<30}  {np.mean(vals):>14.6f}  "
                    f"{np.min(vals):>14.6f}  {np.max(vals):>14.6f}  {len(vals):>8}\n"
                )
            else:
                fh.write(
                    f"{col:<30}  {'N/A':>14}  {'N/A':>14}  {'N/A':>14}  {'0':>8}\n"
                )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    all_model_names = list(REGISTRY)

    parser = argparse.ArgumentParser(
        description="Unified stereo depth evaluation for the HumanStereo benchmark."
    )
    parser.add_argument("root", type=Path,
                        help="Root directory of the dataset.")
    parser.add_argument("--models", nargs="+", default=all_model_names,
                        choices=all_model_names, metavar="MODEL",
                        help=f"Models to evaluate (default: all). Registered: {all_model_names}")
    parser.add_argument("--regions", nargs="+", default=_ALL_REGIONS,
                        choices=_ALL_REGIONS, metavar="REGION",
                        help=f"Regions to evaluate (default: all). Available: {_ALL_REGIONS}")
    parser.add_argument("--output-dir", "-o", type=Path, default=None,
                        help="Output directory (default: <root>/results).")
    parser.add_argument("--split", type=Path, default=None,
                        help="Only evaluate sessions listed in this split CSV.")
    parser.add_argument("--visualize", action="store_true",
                        help="Show each result interactively with cv2.imshow.")
    parser.add_argument("--save", action="store_true",
                        help="Save visualisations for --top_n randomly sampled sessions.")
    parser.add_argument("--top_n", type=int, default=10, metavar="N",
                        help="Number of sessions to save when --save is set (default: 10).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for --save sampling (default: 0).")
    parser.add_argument("--max-sessions", type=int, default=None, metavar="N",
                        help="Stop after N sessions (debugging).")
    parser.add_argument("--workers", type=int, default=1, metavar="N",
                        help="Number of parallel session workers (default: 1). "
                             "Uses threads; safe for CPU models. GPU models benefit "
                             "mainly from overlapping I/O with inference.")
    parser.add_argument("--save-prediction", action="store_true",
                        help="Save each model's depth prediction (float32, cm) as a "
                             "compressed .npz under --prediction-dir, mirroring the "
                             "dataset directory tree.  The humanoid mask is applied "
                             "before saving (background → 0); raw model values are "
                             "kept at all humanoid pixels, including specular ones.")
    parser.add_argument("--prediction-dir", type=Path, default=None, metavar="DIR",
                        help="Root directory for saved predictions (required when "
                             "--save-prediction is set).  Sub-directory structure "
                             "mirrors the dataset root.  File name: "
                             "depth_pred_<model>_<session_id>.npz")
    parser.add_argument("--load_predictions", type=Path, default=None, metavar="DIR",
                        help="Root directory  from where to load the preidictions: "
                             "depth_pred_<model>_<session_id>.npz")
    parser.add_argument("--median-filter", type=int, default=5, metavar="N",
                        help="Kernel size for median-filter post-processing "
                             "(default: 5).  Set to 0 to disable.  When enabled, "
                             "metrics are reported for both the raw prediction and "
                             "the filtered prediction (model name suffix '_MF').")
    parser.add_argument("--model-path", action="append", default=[], metavar="MODEL:PATH",
                        help="Override checkpoint path for a model, e.g. MASt3R:/path/to/ckpt.pth. "
                             "Can be repeated for multiple models.")
    parser.add_argument("--eval_normals", action="store_true", help="Also evaluate metrics based on normals")
    parser.add_argument(
        "--load-predictions", type=Path, default=None, metavar="DIR",
        help="Load precomputed predictions from this directory instead of running model "
             "inference.  The directory must mirror the structure written by "
             "--save-prediction (depth_pred_<model>_<session_id>.npz files under "
             "sub-directories that match the dataset layout).  model.preprocess() is "
             "still called to obtain GT depth, masks and landmarks in the correct "
             "coordinate frame; only predict() and postprocess() are skipped."
    )
    args = parser.parse_args()

    model_paths: Dict[str, str] = {}
    for spec in args.model_path:
        if ":" not in spec:
            parser.error(f"--model-path must be MODEL:PATH, got: {spec!r}")
        name, path = spec.split(":", 1)
        if name not in REGISTRY:
            parser.error(f"Unknown model in --model-path: {name!r}. Registered: {all_model_names}")
        model_paths[name] = path

    if not args.root.is_dir():
        print(f"Error: '{args.root}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    # ---- validate prediction-save args ----
    if args.save_prediction and args.prediction_dir is None:
        parser.error("--save-prediction requires --prediction-dir DIR")
    pred_dir: Optional[Path] = None
    if args.save_prediction:
        pred_dir = args.prediction_dir
        pred_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving predictions to: {pred_dir}")

    output_dir = args.output_dir or (args.root / "results")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- discover sessions ----
    print(f"Scanning {args.root} ...")
    ds = Dataset.from_root(args.root)
    sessions = list(ds)

    if not sessions:
        print("No sessions found.", file=sys.stderr)
        sys.exit(1)

    if args.split is not None:
        if not args.split.is_file():
            print(f"Error: split file not found: {args.split}", file=sys.stderr)
            sys.exit(1)
        split_ids = _load_split_ids(args.split)
        sessions = [s for s in sessions if s._stem_suffix in split_ids]
        print(f"Restricted to {len(sessions)} sessions from split '{args.split.name}'.")
    else:
        print(f"Found {len(sessions)} sessions.")

    if args.max_sessions is not None:
        sessions = sessions[:args.max_sessions]
        print(f"Limiting to {len(sessions)} sessions (--max-sessions).")

    # ---- instantiate selected models (lazy: only now are imports + checkpoints loaded) ----
    models: List[StereoModel] = [REGISTRY[n](model_paths.get(n)) for n in args.models]  # type: ignore[operator]
    print(f"Models:  {[m.name for m in models]}")
    print(f"Regions: {args.regions}")

    # ---- sessions to save ----
    rng = random.Random(args.seed)
    save_ids: Set[str] = set()
    save_dir: Optional[Path] = None
    if args.save:
        n_save = min(args.top_n, len(sessions))
        save_ids = {s._stem_suffix for s in rng.sample(sessions, n_save)}
        save_dir = output_dir / "visualizations"

    # ---- open CSV writers: one per (model × region), lazily opened ----
    # Dict key: (model_name, region)  value: (file_handle, DictWriter, Path)
    per_handles: Dict[Tuple[str, str], tuple] = {}
    _write_lock = threading.Lock()

    def _open_per_handle(model_name: str, region_name: str) -> tuple:
        key = (model_name, region_name)
        if key not in per_handles:
            fname       = f"result_{_safe_name(model_name)}_{region_name}.csv"
            p           = output_dir / fname
            need_header = not p.exists()
            opened_fh   = p.open("a", newline="", encoding="utf-8")
            opened_wr   = csv.DictWriter(opened_fh, fieldnames=_CSV_FIELDS, extrasaction="ignore")
            if need_header:
                opened_wr.writeheader()
            per_handles[key] = (opened_fh, opened_wr, p)
        return per_handles[key]

    def write_rows(row_list: List[Dict]) -> None:
        with _write_lock:
            for row in row_list:
                row_fh, row_wr, _ = _open_per_handle(row["model"], row["region"])
                row_wr.writerow(row)
                row_fh.flush()

    # ---- evaluation loop ----
    total_rows = 0
    n_sessions = len(sessions)

    mf_size          = args.median_filter
    save_pred        = args.save_prediction
    data_root_p      = args.root
    load_pred_dir    = args.load_predictions

    def _run_session(args_tuple):
        i, session = args_tuple
        sid = session._stem_suffix
        try:
            rows = _evaluate_session(
                session, models, args.regions, save_ids, save_dir,
                visualize=args.visualize,
                median_filter_size=mf_size,
                save_prediction=save_pred,
                prediction_dir=pred_dir,
                data_root=data_root_p,
                load_predictions_dir=load_pred_dir,
            )
        except Exception as e:
            print(f"\n  [ERROR] {sid}: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            rows = []
        return i, sid, rows

    if args.workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            for i, sid, rows in executor.map(_run_session, enumerate(sessions, 1)):
                if rows:
                    write_rows(rows)
                    total_rows += len(rows)
                    print(f"[{i}/{n_sessions}] {sid}  -> {len(rows)} rows", flush=True)
                else:
                    print(f"[{i}/{n_sessions}] {sid}  -> skipped", flush=True)
    else:
        for i, session in enumerate(sessions, 1):
            sid = session._stem_suffix
            print(f"[{i}/{n_sessions}] {sid}", end="  ", flush=True)
            try:
                rows = _evaluate_session(
                    session, models, args.regions, save_ids, save_dir,
                    visualize=args.visualize,
                    median_filter_size=mf_size,
                    save_prediction=save_pred,
                    prediction_dir=pred_dir,
                    data_root=data_root_p,
                    load_predictions_dir=load_pred_dir,
                )
            except Exception as e:
                print(f"\n  [ERROR] {sid}: {e}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                rows = []

            if rows:
                write_rows(rows)
                total_rows += len(rows)
                print(f"-> {len(rows)} rows")
            else:
                print("-> skipped")

    # ---- close handles and write stats ----
    print(f"\nWrote {total_rows} rows across {len(per_handles)} file(s):")
    for (m_key, r_key), (out_fh, _, csv_p) in sorted(per_handles.items()):
        out_fh.close()
        stats_p = output_dir / f"results_{_safe_name(m_key)}_{r_key}_stats.txt"
        _write_stats(csv_p, stats_p)
        print(f"  {csv_p.name}")
        print(f"  {stats_p.name}")

    if save_dir:
        print(f"Visualisations saved to {save_dir}/")


if __name__ == "__main__":
    main()