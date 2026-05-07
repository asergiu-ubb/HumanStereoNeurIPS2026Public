"""
benchmark/raft_stereo/raft_stereo_model.py

StereoModel wrapper for RAFT-Stereo (princeton-vl/RAFT-Stereo).

Submodule location: third_party/RAFT-Stereo
Paper: https://arxiv.org/abs/2109.07547

RAFT-Stereo is a recurrent iterative stereo matcher operating on rectified
pairs.  The model applies its own normalization internally; images are
passed as float32 tensors in [0, 255].  The forward pass returns a tuple
(flow_list, flow_up) where flow_up is the disparity map as a negative
optical-flow field — disparity = -flow_up.

Usage
-----
Register the model in benchmark/evaluate.py:

    from benchmark.raft_stereo.raft_stereo_model import RAFTStereoModel
    REGISTRY["RAFT-Stereo"] = RAFTStereoModel(
        ckpt_path="pretrained_models/raft_stereo/raftstereo-middlebury.pth"
    )
"""

from __future__ import annotations
import cv2
import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from benchmark.evaluate import _colorize_depth

# ---------------------------------------------------------------------------
# sys.path — RAFT-Stereo uses bare imports like `from raft_stereo import ...`
# ---------------------------------------------------------------------------
_RAFT_ROOT = Path(__file__).resolve().parent.parent.parent / "third_party" / "RAFT-Stereo"
for _p in [str(_RAFT_ROOT), str(_RAFT_ROOT / "core")]:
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
    """Return the default model architecture arguments (matching demo.py)."""
    return argparse.Namespace(
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=4,
        corr_radius=4,
        n_downsample=2,
        context_norm="batch",
        slow_fast_gru=False,
        n_gru_layers=3,
        mixed_precision=False,
    )


class RAFTStereoModel(StereoModel):
    """
    RAFT-Stereo depth model.

    Parameters
    ----------
    ckpt_path:
        Path to the pretrained checkpoint (.pth).
        Example: raftstereo-middlebury.pth, raftstereo-eth3d.pth,
                 raftstereo-realworld.pth
    valid_iters:
        Number of GRU refinement iterations (default 32).
    device:
        Torch device string (default ``"cuda"``).
    """

    def __init__(
        self,
        ckpt_path: str | Path,
        valid_iters: int = 32,
        device: str = "cuda",
    ) -> None:
        import torch
        from raft_stereo import RAFTStereo
        from utils.utils import InputPadder

        self._torch = torch
        self._device = device
        self._valid_iters = valid_iters
        self._InputPadder = InputPadder

        args = _default_args()
        model = torch.nn.DataParallel(RAFTStereo(args), device_ids=[0])
        model.load_state_dict(torch.load(str(ckpt_path), map_location=device))
        self._model = model.module
        self._model.to(device).eval()

    @property
    def name(self) -> str:
        return "RAFT-Stereo"

    # ------------------------------------------------------------------
    # StereoModel interface
    # ------------------------------------------------------------------

    def preprocess(self, session: Session) -> dict:
        """
        Rectify the stereo pair and GT data into a common coordinate frame.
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

        depth_gt_orig = session.load_depth_phys("left").astype(np.float32)
        depth_gt = cv2.remap(depth_gt_orig, map1x, map1y, cv2.INTER_LINEAR).astype(np.float64)
        depth_gt[depth_gt <= 0] = 0.0
        if depth_gt.max() == 0:
            raise ValueError("GT depth is all zeros after rectification.")

        humanoid_mask: Optional[np.ndarray] = None
        try:
            mask_orig = session.load_mask("left").astype(np.uint8)
            humanoid_mask = cv2.remap(mask_orig, map1x, map1y, cv2.INTER_NEAREST).astype(bool)
        except FileNotFoundError:
            pass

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
            _, flow_up = self._model(t_left, t_right, iters=self._valid_iters, test_mode=True)

        # flow_up is negative optical flow; negate to get positive disparity
        disp_np = -padder.unpad(flow_up).cpu().numpy().squeeze()  # (H, W)

        depth = np.zeros_like(disp_np, dtype=np.float64)
        valid = disp_np > 0
      
        depth[valid] = fx * baseline / (disp_np[valid] )

        return {"depth": depth, "disp": disp_np}
