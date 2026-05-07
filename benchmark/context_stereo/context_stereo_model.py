"""
benchmark/context_stereo/context_stereo_model.py

StereoModel wrapper for Context-Stereo (shidifen12/Context-Stereo).

Submodule location: third_party/Context-Stereo/Context-Stereo
Paper: https://arxiv.org/abs/2405.09802

Context-Stereo uses ImageNet normalization (applied externally before passing
to the model).  Images are padded to the next multiple of 32 using PIL crop
with out-of-bounds coordinates (which zero-pads), then the padding is removed
from the output after inference.

The model constructor loads a MobileNetV2 backbone via timm with a local
pretrained weight file (mobilenetv2_100_ra-b33bc2c4.pth) that must sit next
to the checkpoint.  Since the full Context-Stereo checkpoint overwrites all
weights via load_state_dict(..., strict=False), any backbone weights loaded
by timm are discarded anyway.

Usage
-----
Register the model in benchmark/evaluate.py:

    from benchmark.context_stereo.context_stereo_model import ContextStereoModel
    REGISTRY["ContextStereo"] = ContextStereoModel(
        ckpt_path="pretrained_models/context_stereo/checkpoint.tar"
    )

The checkpoint directory should also contain mobilenetv2_100_ra-b33bc2c4.pth
(download from timm model hub or copy from the training setup).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# sys.path — Context-Stereo uses bare package imports (models, datasets, utils)
# ---------------------------------------------------------------------------
_CS_ROOT = Path(__file__).resolve().parent.parent.parent / "third_party" / "Context-Stereo" / "Context-Stereo"
if str(_CS_ROOT) not in sys.path:
    sys.path.insert(0, str(_CS_ROOT))

from humanstereo.session import Session
from benchmark.model import StereoModel
from benchmark.geometric.matchers import (
    _build_rectify_maps,
    _landmarks_to_rectified,
    _mat_to_size,
)

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def _pad_to_multiple(img_np: np.ndarray, div: int = 32):
    """
    Pad a BGR uint8 image to the next multiple of `div` on the right and
    bottom using zero-padding.  Returns (padded_img, pad_h, pad_w).
    """
    h, w = img_np.shape[:2]
    pad_h = (div - h % div) % div
    pad_w = (div - w % div) % div
    if pad_h == 0 and pad_w == 0:
        return img_np, 0, 0
    padded = cv2.copyMakeBorder(img_np, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
    return padded, pad_h, pad_w


def _to_tensor(bgr: np.ndarray, device: str):
    """BGR uint8 HWC → normalized RGB BCHW float32 tensor (ImageNet stats)."""
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    t = TF.to_tensor(pil)                                      # [0, 1]
    t = TF.normalize(t, _IMAGENET_MEAN, _IMAGENET_STD)        # ImageNet
    return t.unsqueeze(0).to(device)                           # (1, 3, H, W)


class ContextStereoModel(StereoModel):
    """
    Context-Stereo depth model.

    Parameters
    ----------
    ckpt_path:
        Path to the pretrained checkpoint (.tar).
        The directory must also contain mobilenetv2_100_ra-b33bc2c4.pth
        (timm backbone weights loaded during model construction).
    maxdisp:
        Maximum disparity range (default 192).
    device:
        Torch device string (default ``"cuda"``).
    """

    def __init__(
        self,
        ckpt_path: str | Path,
        maxdisp: int = 192,
        device: str = "cuda",
    ) -> None:
        import torch

        self._torch = torch
        self._device = device

        ckpt_path = Path(ckpt_path)

        # Change cwd so timm finds mobilenetv2_100_ra-b33bc2c4.pth via its
        # relative path in Feature.__init__.
        _prev_cwd = os.getcwd()
        os.chdir(str(ckpt_path.parent))
        try:
            from models import __models__
            model = __models__["Stereo"](maxdisp)
            state_dict = torch.load(str(ckpt_path), map_location=device)
            model.load_state_dict(state_dict["state_dict"], strict=False)
        finally:
            os.chdir(_prev_cwd)

        self._model = model.to(device).eval()

    @property
    def name(self) -> str:
        return "ContextStereo"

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
        rect_left  = inputs["rect_left"]
        rect_right = inputs["rect_right"]
        fx         = inputs["fx"]
        baseline   = inputs["baseline_cm"]

        # Pad to multiple of 32
        left_pad,  pad_h, pad_w = _pad_to_multiple(rect_left)
        right_pad, _,     _     = _pad_to_multiple(rect_right)

        t_left  = _to_tensor(left_pad,  self._device)
        t_right = _to_tensor(right_pad, self._device)

        with self._torch.no_grad():
            preds = self._model(t_left, t_right)

        disp_padded = preds[-1].squeeze().cpu().numpy()  # (H_pad, W_pad)

        # Remove padding
        H_orig = disp_padded.shape[0] - pad_h
        W_orig = disp_padded.shape[1] - pad_w
        disp_np = disp_padded[:H_orig, :W_orig]

        depth = np.zeros_like(disp_np, dtype=np.float64)
        valid = disp_np > 0
        depth[valid] = fx * baseline / disp_np[valid]

        return {"depth": depth, "disp": disp_np}
