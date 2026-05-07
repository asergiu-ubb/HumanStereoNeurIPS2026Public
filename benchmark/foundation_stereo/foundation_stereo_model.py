"""
benchmark/foundation_stereo/foundation_stereo_model.py

StereoModel wrapper for FoundationStereo (NVlabs, CVPR 2025).

Submodule location: third_party/FoundationStereo
Paper: https://nvlabs.github.io/FoundationStereo/

Usage
-----
Register the model in benchmark/evaluate.py:

    from benchmark.foundation_stereo.model import FoundationStereoModel
    REGISTRY["FoundationStereo"] = FoundationStereoModel(
        ckpt_path="pretrained_models/23-51-11/model_best_bp2.pth"
    )

The checkpoint directory must contain a cfg.yaml alongside the .pth file
(this is the layout produced by the official training code).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Extend sys.path so FoundationStereo's internal imports resolve correctly.
# ---------------------------------------------------------------------------
_FS_ROOT = Path(__file__).resolve().parent.parent.parent / "third_party" / "FoundationStereo"
if str(_FS_ROOT) not in sys.path:
    sys.path.insert(0, str(_FS_ROOT))

from humanstereo.session import Session
from benchmark.model import StereoModel
from benchmark.geometric.matchers import (
    _build_rectify_maps,
    _landmarks_to_rectified,
    _mat_to_size,
)


class FoundationStereoModel(StereoModel):
    """
    FoundationStereo stereo depth model.

    Parameters
    ----------
    ckpt_path:
        Path to the pretrained ``model_best_bp2.pth`` checkpoint.
        ``cfg.yaml`` must be in the same directory.
    valid_iters:
        Number of recurrent disparity refinement iterations (default 32).
        Reducing to 12–16 speeds up inference with minor quality loss.
    scale:
        Downscale factor applied to both images before inference (≤ 1.0).
        Disparity values are rescaled back to the original resolution
        automatically.  Use values < 1 to reduce GPU memory for large images.
    device:
        Torch device string (default ``"cuda"``).
    """

    def __init__(
        self,
        ckpt_path: str | Path,
        valid_iters: int = 32,
        scale: float = 1.0,
        device: str = "cuda",
    ) -> None:
        import torch
        from omegaconf import OmegaConf
        from core.foundation_stereo import FoundationStereo as _FS
        from core.utils.utils import InputPadder

        ckpt_path = Path(ckpt_path)
        cfg = OmegaConf.load(ckpt_path.parent / "cfg.yaml")
        if "vit_size" not in cfg:
            cfg["vit_size"] = "vitl"

        self._torch = torch
        self._device = device
        self._valid_iters = valid_iters
        self._scale = float(scale)
        self._InputPadder = InputPadder

        self._model = _FS(cfg)
        ckpt = torch.load(str(ckpt_path), map_location=device)
        self._model.load_state_dict(ckpt["model"])
        self._model.to(device).eval()

    @property
    def name(self) -> str:
        return "FoundationStereo"

    # ------------------------------------------------------------------
    # StereoModel interface
    # ------------------------------------------------------------------

    def preprocess(self, session: Session) -> dict:
        """
        Rectify images and auxiliary data into a common coordinate frame,
        then prepare scaled RGB tensors ready for ``predict``.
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

        # Optionally downscale images for inference
        if self._scale != 1.0:
            new_w = max(1, int(W * self._scale))
            new_h = max(1, int(H * self._scale))
            infer_left  = cv2.resize(rect_left,  (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            infer_right = cv2.resize(rect_right, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            infer_left  = rect_left
            infer_right = rect_right

        return {
            # required by evaluate loop
            "depth_gt":      depth_gt,
            "left_image":    rect_left,
            # optional
            "humanoid_mask": humanoid_mask,
            "lm_coords":     lm_coords,
            "calib":         calib,
            # model-specific
            "infer_left":    infer_left,   # BGR uint8, possibly downscaled
            "infer_right":   infer_right,
            "original_hw":   (H, W),
        }

    def predict(self, inputs: dict) -> dict:
        torch = self._torch
        infer_left  = inputs["infer_left"]
        infer_right = inputs["infer_right"]
        H_orig, W_orig = inputs["original_hw"]
        H_inf, W_inf = infer_left.shape[:2]

        # BGR → RGB, HWC → BCHW float tensor in [0, 255]
        def to_tensor(bgr: np.ndarray):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return torch.as_tensor(rgb, dtype=torch.float32).to(self._device)[None].permute(0, 3, 1, 2)

        t_left  = to_tensor(infer_left)
        t_right = to_tensor(infer_right)

        padder = self._InputPadder(t_left.shape, divis_by=32, force_square=False)
        t_left, t_right = padder.pad(t_left, t_right)

        with torch.no_grad(), torch.cuda.amp.autocast(True):
            disp_tensor = self._model.forward(
                t_left, t_right, iters=self._valid_iters, test_mode=True
            )

        disp_np = padder.unpad(disp_tensor.float()).cpu().numpy().reshape(H_inf, W_inf)

        # Rescale disparity back to original resolution if images were downscaled
        if self._scale != 1.0:
            disp_np = cv2.resize(disp_np, (W_orig, H_orig), interpolation=cv2.INTER_LINEAR)
            disp_np /= self._scale  # disparity scales linearly with image size

        # Disparity (pixels) → depth (cm) using rectified intrinsics
        calib = inputs["calib"]
        fx        = abs(float(calib["P1"][0, 0]))
        baseline  = abs(-float(calib["P2"][0, 3]) / fx)  # cm  (P2[0,3] = -fx·baseline)

        depth = np.zeros_like(disp_np, dtype=np.float64)
        valid = disp_np > 0
        depth[valid] = fx * baseline / disp_np[valid]

        return {"depth": depth, "disp": disp_np}