"""
benchmark/geometric/matchers.py

Classical OpenCV stereo matchers (BM, SGBM, SGBM3W) implementing the
StereoModel interface.  Two versions are provided for each matcher:

Fixed-parameter variants  (BM, SGBM, SGBM3W)
---------------------------------------------
Standard OpenCV defaults.  Fast to configure, good general-purpose baseline.

Adaptive-parameter variants  (BM_A, SGBM_A, SGBM3W_A)
------------------------------------------------------
Parameters are derived per-session from the calibration geometry and the
known subject distance, so the disparity search window is always centred on
and sized to the actual scene rather than a conservative worst-case range.

Adapted parameters and rationale
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
numDisparities
    Derived from the disparity range that covers depth_near ... depth_far
    (= avatar_distance × [0.4, 2.0]).  Rounded up to the nearest multiple of
    16 as required by OpenCV.  Clamped to [16, 256].

minDisparity
    Set to the disparity at depth_far, floored to an integer (>= 0).  This
    shifts the search window so that no computation is wasted on disparities
    that can never appear in the scene.

blockSize
    For BM: large blocks (>= 21) needed to aggregate weak texture cues on skin.
    For SGBM: moderate blocks (5-7) balance local matching noise against
    the global smoothness term.

P1 / P2  (SGBM only)
    Standard OpenCV formula:
        P1 = 8 × channels × blockSize²
        P2 = 32 × channels × blockSize²
    Avoids over-smoothing fine facial geometry (nose vs cheek transitions).

Left-right consistency check (SGBM only)
    SGBM is post-filtered by a manual LR consistency check that rejects
    pixels whose left- and right-disparity disagree by more than a threshold.
    This puts SGBM on equal footing with BM, which silently rejects
    low-confidence matches via its uniqueness/texture filters.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from humanstereo.session import Session
from benchmark.model import StereoModel


# ---------------------------------------------------------------------------
# Helpers shared by all classical matchers
# ---------------------------------------------------------------------------

def _mat_to_size(sz_mat: np.ndarray) -> Tuple[int, int]:
    flat = sz_mat.ravel()
    return int(flat[0]), int(flat[1])


def _build_rectify_maps(calib: dict, img_size: Tuple[int, int]):
    sz = img_size
    map1x, map1y = cv2.initUndistortRectifyMap(
        calib["M1"], calib["D1"], calib["R1"], calib["P1"], sz, cv2.CV_32FC1
    )
    map2x, map2y = cv2.initUndistortRectifyMap(
        calib["M2"], calib["D2"], calib["R2"], calib["P2"], sz, cv2.CV_32FC1
    )
    return map1x, map1y, map2x, map2y


def _disparity_to_depth(disp16: np.ndarray, Q: np.ndarray, min_disp: int = 0) -> np.ndarray:
    """Convert raw CV_16S disparity to float64 depth in cm.

    Parameters
    ----------
    min_disp:
        The minDisparity value used by the matcher.  OpenCV marks unmatched
        pixels with the sentinel ``(min_disp - 1) * 16`` in the 16-bit map,
        i.e. ``disp_float == min_disp - 1``.  Checking ``disp_float < min_disp``
        catches the sentinel and any sub-minimum value.
    """
    disp_float = disp16.astype(np.float32) / 16.0
    points_3d = cv2.reprojectImageTo3D(
        disp_float, Q.astype(np.float32), handleMissingValues=False
    )
    # Some calibrations store T with the opposite sign convention, causing
    # reprojectImageTo3D to return negative Z for valid positive disparities.
    # Depth is always a positive magnitude, so abs() is correct in both cases.
    depth = np.abs(points_3d[:, :, 2]).astype(np.float64)
    invalid = (disp_float < min_disp) | ~np.isfinite(depth)
    depth[invalid] = 0.0
    return depth


def _lr_consistency_filter(
    disp_left: np.ndarray,
    disp_right: np.ndarray,
    min_disp: int,
    max_diff: float = 1.0,
) -> np.ndarray:
    """Reject pixels where left-right disparities disagree.

    Both inputs are CV_16S disparity maps (OpenCV scaled by 16).  Returns a
    new CV_16S disparity map with inconsistent pixels marked invalid using
    the standard sentinel ``(min_disp - 1) * 16``.

    Parameters
    ----------
    disp_left:
        Disparity computed left-to-right (matches gray_left).
    disp_right:
        Disparity computed right-to-left (matches gray_right).
    min_disp:
        The matcher's minDisparity (used for the invalid sentinel).
    max_diff:
        Maximum allowed |disp_L(x) - disp_R(x - disp_L(x))| in pixels.
    """
    disp_l_f = disp_left.astype(np.float32) / 16.0
    disp_r_f = disp_right.astype(np.float32) / 16.0
    H, W = disp_l_f.shape

    # For each (y, x) in left, look up x' = x - disp_L(y, x) in right disparity.
    cols = np.arange(W)[None, :].repeat(H, axis=0)
    rows = np.arange(H)[:, None].repeat(W, axis=1)
    xr = cols - disp_l_f
    xr_int = np.round(xr).astype(np.int32)

    valid_xr = (xr_int >= 0) & (xr_int < W) & (disp_l_f >= min_disp)
    disp_r_at_l = np.zeros_like(disp_l_f)
    disp_r_at_l[valid_xr] = disp_r_f[rows[valid_xr], xr_int[valid_xr]]

    # Right-matcher disparities are negative-valued in OpenCV's convention,
    # so compare absolute values.
    inconsistent = np.abs(disp_l_f - np.abs(disp_r_at_l)) > max_diff
    rejected = inconsistent | ~valid_xr

    out = disp_left.copy()
    out[rejected] = (min_disp - 1) * 16
    return out


def _landmarks_to_rectified(
    landmarks_xy: np.ndarray,
    M: np.ndarray,
    D: np.ndarray,
    R: np.ndarray,
    P: np.ndarray,
) -> np.ndarray:
    """Map (col, row) landmark coords from the distorted to the rectified frame."""
    pts = landmarks_xy.astype(np.float32).reshape(-1, 1, 2)
    pts_rect = cv2.undistortPoints(pts, M, D, R=R, P=P)
    return pts_rect.reshape(-1, 2)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class _GeometricMatcher(StereoModel):
    """
    Shared preprocess / postprocess for all OpenCV stereo matchers.

    Subclasses set ``_cv_matcher`` and override ``name``.
    """

    _cv_matcher: cv2.StereoMatcher  # set by subclass __init__

    def preprocess(self, session: Session) -> dict:
        # ---- calibration ----
        calib = session.load_calibration()
        sz_mat = calib.get("SZ")

        # ---- images ----
        img_left  = session.load_image("left")
        img_right = session.load_image("right")
        H, W = img_left.shape[:2]
        img_size = _mat_to_size(sz_mat) if sz_mat is not None else (W, H)

        # ---- rectification maps ----
        map1x, map1y, map2x, map2y = _build_rectify_maps(calib, img_size)

        rect_left  = cv2.remap(img_left,  map1x, map1y, cv2.INTER_LINEAR)
        rect_right = cv2.remap(img_right, map2x, map2y, cv2.INTER_LINEAR)

        # ---- GT depth → rectified frame ----
        depth_gt_orig = session.load_depth_phys("left").astype(np.float32)
        depth_gt = cv2.remap(depth_gt_orig, map1x, map1y, cv2.INTER_LINEAR).astype(np.float64)
        depth_gt[depth_gt <= 0] = 0.0

        if depth_gt.max() == 0:
            raise ValueError("GT depth is all zeros after rectification.")

        # ---- humanoid mask (optional) ----
        humanoid_mask: Optional[np.ndarray] = None
        try:
            mask_orig = session.load_mask("left").astype(np.uint8)
            humanoid_mask = cv2.remap(mask_orig, map1x, map1y, cv2.INTER_NEAREST).astype(bool)
        except FileNotFoundError:
            pass

        # ---- landmarks → rectified frame (optional) ----
        lm_coords: Optional[np.ndarray] = None
        try:
            lm_orig = session.load_landmarks("left")
            if lm_orig is not None:
                lm_coords = _landmarks_to_rectified(
                    lm_orig, calib["M1"], calib["D1"], calib["R1"], calib["P1"]
                )
        except FileNotFoundError:
            pass

        gray_left  = cv2.cvtColor(rect_left,  cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)

        # If P2[0,3] > 0 the rectified right image is to the LEFT of the left
        # image, so true disparities (x_L - x_R) are negative.  OpenCV matchers
        # only search non-negative disparities, so swap the pair.  The existing
        # abs() in _disparity_to_depth still produces correct metric depth.
        if float(calib["P2"][0, 3]) > 0:
            gray_left, gray_right = gray_right, gray_left

        return {
            # required by evaluate loop
            "depth_gt":      depth_gt,
            "left_image":    rect_left,
            # optional, for region / face metrics
            "humanoid_mask": humanoid_mask,
            "lm_coords":     lm_coords,
            "calib":         calib,
            # model-specific inputs for predict
            "gray_left":  gray_left,
            "gray_right": gray_right,
            "Q":          calib["Q"],
        }

    def predict(self, inputs: dict) -> dict:
        disp16 = self._cv_matcher.compute(inputs["gray_left"], inputs["gray_right"])
        depth = _disparity_to_depth(disp16, inputs["Q"])
        return {"depth": depth, "disp16": disp16}


# ---------------------------------------------------------------------------
# Concrete fixed-parameter matchers
# ---------------------------------------------------------------------------

class BM(_GeometricMatcher):
    """OpenCV StereoBM — fast block-matching baseline."""

    def __init__(self) -> None:
        # BM has no semi-global regularisation so a wide search range causes
        # many false matches on low-texture skin.  Keep range to 192 px (covers
        # up to ~9 cm baseline at 142 cm depth) and use blockSize=21 which is
        # more robust on skin than the default 15.
        self._cv_matcher = cv2.StereoBM.create(numDisparities=192, blockSize=21)

    @property
    def name(self) -> str:
        return "BM"


class SGBM(_GeometricMatcher):
    """OpenCV StereoSGBM — semi-global block matching."""

    def __init__(self) -> None:
        self._cv_matcher = cv2.StereoSGBM.create(
            minDisparity=0,
            numDisparities=320,
            blockSize=5,
            P1=8  * 1 * 5 ** 2,   # grayscale input → 1 channel
            P2=32 * 1 * 5 ** 2,
            disp12MaxDiff=1,
            preFilterCap=63,
            uniquenessRatio=10,
            speckleWindowSize=150,
            speckleRange=3,
            mode=cv2.StereoSGBM_MODE_SGBM,
        )

    @property
    def name(self) -> str:
        return "SGBM"


class SGBM3W(_GeometricMatcher):
    """OpenCV StereoSGBM in 3-way mode."""

    def __init__(self) -> None:
        self._cv_matcher = cv2.StereoSGBM.create(
            minDisparity=0,
            numDisparities=320,
            blockSize=5,
            P1=8  * 1 * 5 ** 2,   # grayscale input → 1 channel
            P2=32 * 1 * 5 ** 2,
            disp12MaxDiff=1,
            preFilterCap=63,
            uniquenessRatio=10,
            speckleWindowSize=150,
            speckleRange=3,
            mode=cv2.StereoSGBM_MODE_SGBM_3WAY,
        )

    @property
    def name(self) -> str:
        return "SGBM3W"


# ---------------------------------------------------------------------------
# Adaptive parameter computation
# ---------------------------------------------------------------------------

def _compute_adaptive_params(
    calib: dict,
    avatar_distance: float,
    image_width: int = 512,
    yaw_angle_deg: float = 0.0,
    matcher_type: str = "sgbm",
) -> dict:
    """
    Derive stereo matcher parameters from the session's calibration geometry
    and known subject distance.

    Parameters
    ----------
    calib:
        Calibration dict as returned by ``session.load_calibration()``.
        Must contain ``P1``, ``P2``.
    avatar_distance:
        Subject distance from the rig in centimetres
        (``metadata["slider_avatar_distance"]``).
    image_width:
        Width of the rectified images in pixels.
    yaw_angle_deg:
        Absolute camera rotation yaw in degrees
        (``abs(metadata["slider_camera_rotation_yaw"])``).  Used to tune
        uniquenessRatio: converged cameras produce more ambiguous matches
        on skin, so the consistency thresholds are relaxed when |yaw| > 5°.
    matcher_type:
        One of ``"bm"``, ``"sgbm"``, ``"sgbm3w"``.  Controls block-size
        selection: BM needs large blocks to aggregate weak texture cues,
        whereas SGBM uses moderate blocks because the smoothness term
        already provides regularisation.

    Returns
    -------
    dict with keys:
        ``min_disparity``, ``num_disparities``, ``block_size``,
        ``uniqueness_ratio``, ``speckle_window``, ``speckle_range``,
        ``disp12_max_diff``, ``lr_consistency_diff``, ``yaw_angle_deg``.
    """
    fx = float(calib["P1"][0, 0])
    baseline = abs(float(calib["P2"][0, 3])) / abs(fx)  # cm

    if baseline < 1e-3 or avatar_distance < 1e-3:
        return {
            "min_disparity":        0,
            "num_disparities":      128,
            "block_size":           5 if matcher_type != "bm" else 21,
            "uniqueness_ratio":     10,
            "speckle_window":       150,
            "speckle_range":        2,
            "disp12_max_diff":      1,
            "lr_consistency_diff":  1.0,
            "yaw_angle_deg":        yaw_angle_deg,
        }

    # Depth range to cover: 0.4× … 2.0× subject distance.
    depth_near = avatar_distance * 0.4
    depth_far  = avatar_distance * 2.0

    # stereoRectify is called with CALIB_ZERO_DISPARITY, so cx1 == cx2 and
    # the disparity formula simplifies to: disp = fx * baseline / depth.
    disp_near = fx * baseline / depth_near   # largest disparity
    disp_far  = fx * baseline / depth_far    # smallest disparity

    min_disp = max(0, int(np.floor(disp_far)))

    disp_range = disp_near - min_disp
    num_disp = int(np.ceil(max(disp_range, 16) / 16)) * 16
    num_disp = min(num_disp, 256)

    # Block size depends on matcher type.
    if matcher_type == "bm":
        # BM needs a large block to aggregate weak skin texture; the
        # block must be odd.  Scale gently with image size.
        block_size = max(21, (image_width // 24) | 1)
    else:
        # SGBM: moderate block (5 for 512 px, 7 for 1024 px).  The
        # smoothness term already regularises low-texture regions, so
        # large blocks would over-smooth nose/eye geometry.
        block_size = max(5, (image_width // 100) | 1)
        block_size = min(block_size, 9)  # cap at 9 to preserve fine geometry

    converged = yaw_angle_deg > 5.0

    if converged:
        # Converged rigs have rectification distortion and partial occlusions.
        # Slightly looser checks keep more valid pixels without too many
        # spurious matches.
        uniqueness_ratio    = 8
        disp12_max_diff     = 2
        lr_consistency_diff = 1.5
        speckle_window      = 200
        speckle_range       = max(2, num_disp // 40)
    else:
        # Frontal rigs: tighter checks to reject ambiguous skin matches.
        uniqueness_ratio    = 12
        disp12_max_diff     = 1
        lr_consistency_diff = 1.0
        speckle_window      = 150
        speckle_range       = max(1, num_disp // 50)

    return {
        "min_disparity":        min_disp,
        "num_disparities":      num_disp,
        "block_size":           block_size,
        "uniqueness_ratio":     uniqueness_ratio,
        "speckle_window":       speckle_window,
        "speckle_range":        speckle_range,
        "disp12_max_diff":      disp12_max_diff,
        "lr_consistency_diff":  lr_consistency_diff,
        "yaw_angle_deg":        yaw_angle_deg,
    }


# ---------------------------------------------------------------------------
# Adaptive base class
# ---------------------------------------------------------------------------

class _AdaptiveGeometricMatcher(_GeometricMatcher):
    """
    Extends ``_GeometricMatcher`` to compute per-session matcher parameters.

    ``preprocess`` loads metadata and stores computed parameters in the
    ``inputs`` dict under the key ``"matcher_params"``.  ``predict``
    instantiates a fresh matcher for each session rather than reusing a
    fixed one.
    """

    # Subclasses set this to cv2.StereoSGBM_MODE_SGBM etc., or None for BM.
    _sgbm_mode: Optional[int] = None
    # String identifier used by _compute_adaptive_params to choose block size.
    _matcher_type: str = "sgbm"

    def preprocess(self, session: Session) -> dict:
        inputs = super().preprocess(session)

        # Fallback chosen as the mid-range of the dataset (142–446 cm).
        avatar_distance = 300.0
        yaw_angle_deg   = 0.0
        try:
            meta = session.load_metadata()
            avatar_distance = float(meta["slider_avatar_distance"])
            yaw_angle_deg   = abs(float(meta.get("slider_camera_rotation_yaw", 0.0)))

            # Cross-check metadata baseline vs calibration baseline.
            meta_baseline = float(meta.get("slider_camera_distance", 0))
            if meta_baseline > 0:
                calib = inputs["calib"]
                calib_baseline = abs(float(calib["P2"][0, 3])) / abs(float(calib["P1"][0, 0]))
                divergence = abs(calib_baseline - meta_baseline) / meta_baseline
                if divergence > 0.05:
                    logging.warning(
                        f"{session}: baseline mismatch — "
                        f"calibration={calib_baseline:.2f} cm, "
                        f"metadata={meta_baseline:.2f} cm "
                        f"({divergence:.1%} divergence)"
                    )
        except Exception:
            pass

        _h, image_width = inputs["gray_left"].shape[:2]
        inputs["matcher_params"] = _compute_adaptive_params(
            inputs["calib"], avatar_distance,
            image_width=image_width,
            yaw_angle_deg=yaw_angle_deg,
            matcher_type=self._matcher_type,
        )
        return inputs

    def predict(self, inputs: dict) -> dict:
        if self._sgbm_mode is None:
            return self._predict_bm(inputs)
        else:
            return self._predict_sgbm(inputs)

    # -----------------------------------------------------------------------
    # BM predict path
    # -----------------------------------------------------------------------
    def _predict_bm(self, inputs: dict) -> dict:
        p = inputs["matcher_params"]
        min_disp = p["min_disparity"]
        # BM requires minDisparity to be representable; OpenCV's StereoBM
        # API only exposes numDisparities and blockSize, so the disparity
        # search effectively starts at 0.  We still record min_disp for
        # the sentinel handling in _disparity_to_depth.
        num_disp = min(p["num_disparities"], 192)
        block_size = p["block_size"] if p["block_size"] % 2 == 1 else p["block_size"] + 1
        block_size = max(21, block_size)
        converged = p["yaw_angle_deg"] > 5.0

        matcher = cv2.StereoBM.create(numDisparities=num_disp, blockSize=block_size)
        if converged:
            matcher.setPreFilterType(cv2.StereoBM_PREFILTER_NORMALIZED_RESPONSE)
            matcher.setPreFilterCap(31)
            matcher.setTextureThreshold(10)
        else:
            matcher.setPreFilterCap(31)
            matcher.setTextureThreshold(10)

        # BM's minDisparity API: setMinDisparity exists, use it so the
        # search range matches what _compute_adaptive_params intended.
        matcher.setMinDisparity(min_disp)
        matcher.setUniquenessRatio(p["uniqueness_ratio"])
        matcher.setSpeckleWindowSize(p["speckle_window"])
        matcher.setSpeckleRange(p["speckle_range"])
        matcher.setDisp12MaxDiff(p["disp12_max_diff"])

        disp16 = matcher.compute(inputs["gray_left"], inputs["gray_right"])
        depth = _disparity_to_depth(disp16, inputs["Q"], min_disp=min_disp)
        return {"depth": depth, "disp16": disp16}

    # -----------------------------------------------------------------------
    # SGBM / SGBM3W predict path
    # -----------------------------------------------------------------------
    def _predict_sgbm(self, inputs: dict) -> dict:
        p = inputs["matcher_params"]
        min_disp        = p["min_disparity"]
        num_disp        = p["num_disparities"]
        block_size      = p["block_size"]
        uniqueness      = p["uniqueness_ratio"]
        speckle_window  = p["speckle_window"]
        speckle_range   = p["speckle_range"]
        disp12_max_diff = p["disp12_max_diff"]
        lr_diff         = p["lr_consistency_diff"]

        # ---- Standard P1/P2 (no extra multipliers) ----
        # Over-aggressive smoothness flattens fine facial geometry such as
        # nose-to-cheek depth transitions, so we use the canonical formula.
        P1 = 8  * 1 * block_size ** 2
        P2 = 32 * 1 * block_size ** 2

        gray_left  = inputs["gray_left"]
        gray_right = inputs["gray_right"]

        left_matcher = cv2.StereoSGBM.create(
            minDisparity     = min_disp,
            numDisparities   = num_disp,
            blockSize        = block_size,
            P1               = P1,
            P2               = P2,
            disp12MaxDiff    = disp12_max_diff,
            preFilterCap     = 63,
            uniquenessRatio  = uniqueness,
            speckleWindowSize= speckle_window,
            speckleRange     = speckle_range,
            mode             = self._sgbm_mode,
        )

        # ---- Left-right consistency check ----
        # Compute right-to-left disparity with a mirrored matcher.  This
        # gives SGBM the same selectivity as BM: pixels where left and
        # right matchers disagree are flagged invalid rather than
        # confidently wrong.
        try:
            right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)
            disp_left  = left_matcher.compute(gray_left, gray_right)
            disp_right = right_matcher.compute(gray_right, gray_left)
            disp16 = _lr_consistency_filter(
                disp_left, disp_right, min_disp=min_disp, max_diff=lr_diff,
            )
        except AttributeError:
            # opencv-contrib not available — fall back to OpenCV's built-in
            # disp12MaxDiff check (set above on left_matcher).
            logging.warning(
                "cv2.ximgproc not available — falling back to disp12MaxDiff. "
                "Install opencv-contrib-python for stricter LR consistency."
            )
            disp16 = left_matcher.compute(gray_left, gray_right)

        depth = _disparity_to_depth(disp16, inputs["Q"], min_disp=min_disp)
        return {"depth": depth, "disp16": disp16}


# ---------------------------------------------------------------------------
# Concrete adaptive matchers
# ---------------------------------------------------------------------------

class BM_A(_AdaptiveGeometricMatcher):
    """StereoBM with per-session disparity range and block size."""

    _sgbm_mode = None  # signals BM path in predict
    _matcher_type = "bm"

    # _cv_matcher is never used in adaptive predict, but the ABC requires
    # it to exist as an attribute; set a dummy value.
    def __init__(self) -> None:
        self._cv_matcher = cv2.StereoBM.create()  # placeholder

    @property
    def name(self) -> str:
        return "BM_A"


class SGBM_A(_AdaptiveGeometricMatcher):
    """StereoSGBM with per-session disparity range, block size, and LR check."""

    _sgbm_mode = cv2.StereoSGBM_MODE_SGBM
    _matcher_type = "sgbm"

    def __init__(self) -> None:
        self._cv_matcher = cv2.StereoSGBM.create()  # placeholder

    @property
    def name(self) -> str:
        return "SGBM_A"


class SGBM3W_A(_AdaptiveGeometricMatcher):
    """StereoSGBM 3-way mode with per-session params and LR check."""

    _sgbm_mode = cv2.StereoSGBM_MODE_SGBM_3WAY
    _matcher_type = "sgbm3w"

    def __init__(self) -> None:
        self._cv_matcher = cv2.StereoSGBM.create()  # placeholder

    @property
    def name(self) -> str:
        return "SGBM3W_A"