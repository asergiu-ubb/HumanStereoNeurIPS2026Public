"""
benchmark/igev/igev_model.py

StereoModel wrapper for IGEV++ (gangweix/IGEV-plusplus).

Submodule location: third_party/IGEV-plusplus
Paper: https://arxiv.org/abs/2307.12361

IGEV++ is a recurrent iterative stereo matcher that operates on rectified
stereo pairs and predicts disparity directly.  The model applies its own
[-1, 1] normalization internally, so images are passed as float32 tensors
in the [0, 255] range.

Usage
-----
Register the model in benchmark/evaluate.py:

    from benchmark.igev.igev_model import IGEVModel
    REGISTRY["IGEV++"] = IGEVModel(
        ckpt_path="pretrained_models/igev_plusplus/sceneflow.pth"
    )
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# sys.path — IGEV++ uses `sys.path.append('core')` style imports.
# ---------------------------------------------------------------------------
_IGEV_ROOT = Path(__file__).resolve().parent.parent.parent / "third_party" / "IGEV-plusplus"
for _p in [str(_IGEV_ROOT), str(_IGEV_ROOT / "core")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from humanstereo.session import Session
from benchmark.model import StereoModel
from benchmark.geometric.matchers import (
    _build_rectify_maps,
    _landmarks_to_rectified,
    _mat_to_size,
)


def _default_args() -> argparse.Namespace:
    """Return the default model architecture arguments (matching demo_imgs.py)."""
    return argparse.Namespace(
        hidden_dims=[128, 128, 128],
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        n_gru_layers=3,
        max_disp=768,
        s_disp_range=48,
        m_disp_range=96,
        l_disp_range=192,
        s_disp_interval=1,
        m_disp_interval=2,
        l_disp_interval=4,
        mixed_precision=False,
        precision_dtype="float32",
    )


class IGEVModel(StereoModel):
    """
    IGEV++ stereo depth model.

    Parameters
    ----------
    ckpt_path:
        Path to the pretrained checkpoint (.pth).
    valid_iters:
        Number of GRU refinement iterations (default 16).
        Higher values (32) improve quality at the cost of speed.
    device:
        Torch device string (default ``"cuda"``).
    """

    def __init__(
        self,
        ckpt_path: str | Path,
        valid_iters: int = 16,
        device: str = "cuda",
    ) -> None:
        import torch
        from igev_stereo import IGEVStereo
        from utils.utils import InputPadder

        self._torch = torch
        self._device = device
        self._valid_iters = valid_iters
        self._InputPadder = InputPadder

        args = _default_args()
        model = torch.nn.DataParallel(IGEVStereo(args), device_ids=[0])
        model.load_state_dict(torch.load(str(ckpt_path), map_location=device))
        self._model = model.module
        self._model.to(device).eval()

    @property
    def name(self) -> str:
        return "IGEV++"

    # ------------------------------------------------------------------
    # StereoModel interface
    # ------------------------------------------------------------------

    def preprocess(self, session: Session) -> dict:
        """
        Rectify the stereo pair and GT data into a common coordinate frame.

        IGEV++ is a classical rectified stereo matcher, so rectification is
        required (same as FoundationStereo / geometric matchers).
        """
        calib = session.load_calibration()
        sz_mat = calib.get("SZ")

        img_left  = session.load_image("left")
        img_right = session.load_image("right")
        H, W = img_left.shape[:2]
        img_size = _mat_to_size(sz_mat) if sz_mat is not None else (W, H)

        map1x, map1y, map2x, map2y = _build_rectify_maps(calib, img_size)

        rect_left  = cv2.remap(img_left,  map1x, map1y, cv2.INTER_LINEAR)
        rect_right = cv2.remap(img_right, map2x, map2y, cv2.INTER_LINEAR)

        # GT depth in rectified frame
        depth_gt_orig = session.load_depth_phys("left").astype(np.float32)
        depth_gt = cv2.remap(depth_gt_orig, map1x, map1y, cv2.INTER_LINEAR).astype(np.float64)
        depth_gt[depth_gt <= 0] = 0.0
        if depth_gt.max() == 0:
            raise ValueError("GT depth is all zeros after rectification.")

        # Humanoid mask (optional)
        humanoid_mask: Optional[np.ndarray] = None
        try:
            mask_orig = session.load_mask("left").astype(np.uint8)
            humanoid_mask = cv2.remap(mask_orig, map1x, map1y, cv2.INTER_NEAREST).astype(bool)
        except FileNotFoundError:
            pass

        # Landmarks → rectified frame (optional)
        lm_coords: Optional[np.ndarray] = None
        try:
            lm_orig = session.load_landmarks("left")
            if lm_orig is not None:
                lm_coords = _landmarks_to_rectified(
                    lm_orig, calib["M1"], calib["D1"], calib["R1"], calib["P1"]
                )
        except FileNotFoundError:
            pass

        fx       = abs(float(calib["P1"][0, 0]))
        baseline = abs(-float(calib["P2"][0, 3]) / fx)  # cm

        return {
            # required by evaluate loop
            "depth_gt":      depth_gt,
            "left_image":    rect_left,
            # optional
            "humanoid_mask": humanoid_mask,
            "lm_coords":     lm_coords,
            "calib":         calib,
            # model-specific
            "rect_left":     rect_left,
            "rect_right":    rect_right,
            "fx":            fx,
            "baseline_cm":   baseline,
        }

    def predict(self, inputs: dict) -> dict:
        torch = self._torch
        rect_left  = inputs["rect_left"]
        rect_right = inputs["rect_right"]
        fx         = inputs["fx"]
        baseline   = inputs["baseline_cm"]

        # BGR → RGB, HWC uint8 → BCHW float [0, 255]
        def to_tensor(bgr: np.ndarray):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return torch.from_numpy(rgb).permute(2, 0, 1).float()[None].to(self._device)

        t_left  = to_tensor(rect_left)
        t_right = to_tensor(rect_right)

        padder = self._InputPadder(t_left.shape, divis_by=32)
        t_left, t_right = padder.pad(t_left, t_right)

        with torch.no_grad():
            disp = self._model(t_left, t_right, iters=self._valid_iters, test_mode=True)

        disp_np = padder.unpad(disp).cpu().numpy().squeeze()  # (H, W)

        depth = np.zeros_like(disp_np, dtype=np.float64)
        valid = disp_np > 0
        depth[valid] = fx * baseline / disp_np[valid]
        # cap at 10 m: tiny background disparities produce astronomical depth values
        # that corrupt RMSE; valid face-capture depth is well below this
        depth[depth > 1000.0] = 0.0

        return {"depth": depth, "disp": disp_np}
