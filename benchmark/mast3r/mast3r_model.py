"""
benchmark/mast3r/mast3r_model.py

StereoModel wrapper for MASt3R (Naver Labs, CVPR 2024).

Submodule location: third_party/mast3r
Paper: https://arxiv.org/abs/2406.09756

Two inference modes are available, controlled by the module-level flag
_USE_SPARSE_GA (default False):

  False — PairViewer (fast)
    Runs a single forward pass and reads depth directly from pred_i['0_1'],
    which is always the Z component of the left image's pts3d in the left
    camera frame.  No optimisation.  Recommended for large-scale evaluation.

  True — SparseGA (accurate)
    Mirrors the official MASt3R demo pipeline: forward pass → dense feature
    matching → triangulation → coarse+fine optimisation (600 iterations).
    Dense depth is extracted via get_dense_pts3d() in the left camera frame.
    ~10–20× slower per session.  Recommended when result quality matters most.

Usage
-----
Register the model in benchmark/evaluate.py:

    from benchmark.mast3r.mast3r_model import MASt3RModel
    REGISTRY["MASt3R"] = MASt3RModel(
        weights_path="pretrained_models/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    )
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# sys.path setup — must happen before any mast3r/dust3r imports.
#
# MASt3R ships a dust3r git submodule at third_party/mast3r/dust3r/ but we
# keep that empty and share the already-initialised third_party/dust3r repo.
# We pre-register mast3r.utils.path_to_dust3r as an empty module so that
# mast3r/model.py's `import mast3r.utils.path_to_dust3r` succeeds without
# trying to locate the empty submodule.
# ---------------------------------------------------------------------------

_REPO_ROOT   = Path(__file__).resolve().parent.parent.parent
_DUST3R_ROOT = _REPO_ROOT / "third_party" / "dust3r"
_MAST3R_ROOT = _REPO_ROOT / "third_party" / "mast3r"

for _p in [str(_DUST3R_ROOT), str(_MAST3R_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Stub out path_to_dust3r before mast3r.model tries to import it.
if "mast3r.utils.path_to_dust3r" not in sys.modules:
    _stub = types.ModuleType("mast3r.utils.path_to_dust3r")
    sys.modules["mast3r.utils.path_to_dust3r"] = _stub

from humanstereo.session import Session
from benchmark.model import StereoModel

# ---------------------------------------------------------------------------
# Inference mode flag.
# False → fast PairViewer (raw model prediction, no optimisation).
# True  → full SparseGA pipeline matching the official MASt3R demo.
#         ~10-20× slower; uses a per-session temp directory for caching.
# ---------------------------------------------------------------------------
_USE_SPARSE_GA: bool = False


def _bgr_to_dust3r_dict(
    bgr: np.ndarray,
    idx: int,
    size: int = 512,
    patch_size: int = 16,
) -> tuple:
    """
    Convert a BGR uint8 numpy image to the dict format expected by DUSt3R/MASt3R.

    Returns
    -------
    img_dict : dict
    model_hw : (H_m, W_m)
        Full model input canvas size.
    face_roi : (face_H, face_W, off_y, off_x)
        Region within the model canvas that contains the actual image content
        (the rest is zero-padding).  For non-square inputs this is the full
        canvas (off_y=off_x=0, face_H=H_m, face_W=W_m).
        Use this to invert the padding when mapping predicted depth back to
        the original image coordinate system.
    """
    import PIL.Image
    import torchvision.transforms as tvf

    ImgNorm = tvf.Compose([
        tvf.ToTensor(),
        tvf.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = PIL.Image.fromarray(rgb)

    # Resize long edge to `size` (preserves aspect ratio)
    W1, H1 = pil.size
    S = max(W1, H1)
    interp = PIL.Image.LANCZOS if S > size else PIL.Image.BICUBIC
    new_size = tuple(int(round(x * size / S)) for x in (W1, H1))
    pil = pil.resize(new_size, interp)

    W, H = pil.size
    off_y = off_x = 0  # padding offsets in the model canvas

    if W == H:
        # Square input: place the face in a landscape canvas by padding rather
        # than squishing.  Squishing distorts fy, misleading MASt3R's focal
        # estimator and position encodings.  Padding keeps the geometry exact:
        # the model sees a correctly proportioned face at 75% of canvas width,
        # centred horizontally, with black columns left/right.
        #
        #   canvas: W × target_H  (e.g. 512×384)
        #   face:   face_side × face_side  (e.g. 384×384, scale = 3/4)
        #   left/right padding: (W - face_side) / 2  each  (e.g. 64 px each)
        target_H = (round(H * 3 / 4) // patch_size) * patch_size  # 384
        face_side = (round(min(W, target_H)) // patch_size) * patch_size  # 384
        pil = pil.resize((face_side, face_side), PIL.Image.LANCZOS)
        off_x = (W - face_side) // 2          # 64
        off_y = (target_H - face_side) // 2   # 0
        canvas = PIL.Image.new("RGB", (W, target_H))  # black fill
        canvas.paste(pil, (off_x, off_y))
        pil = canvas

    # Crop to multiples of patch_size (no-op when already aligned)
    W, H = pil.size
    cx, cy = W // 2, H // 2
    halfw = int(((2 * cx) // patch_size) * patch_size / 2)
    halfh = int(((2 * cy) // patch_size) * patch_size / 2)
    pil = pil.crop((cx - halfw, cy - halfh, cx + halfw, cy + halfh))
    H_m, W_m = pil.size[::-1]

    # Adjust offsets for any patch-size trim (usually a no-op)
    trim_x = cx - halfw   # pixels removed from left
    trim_y = cy - halfh   # pixels removed from top
    off_x = max(0, off_x - trim_x)
    off_y = max(0, off_y - trim_y)

    # Face content region inside the model canvas
    face_H = min(H_m - off_y, H_m - 2 * off_y) if off_y else H_m
    face_W = min(W_m - off_x, W_m - 2 * off_x) if off_x else W_m

    img_dict = dict(
        img=ImgNorm(pil)[None],           # (1, 3, H_m, W_m) float32 in [-1, 1]
        true_shape=np.int32([[H_m, W_m]]),
        idx=idx,
        instance=str(idx),
    )
    return img_dict, (H_m, W_m), (face_H, face_W, off_y, off_x)


class MASt3RModel(StereoModel):
    """
    MASt3R stereo depth model.

    Parameters
    ----------
    weights_path:
        Path to the pretrained MASt3R checkpoint (.pth).
        Recommended: MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
    image_size:
        Long-edge size for model input (default 512, must match checkpoint).
    device:
        Torch device string (default ``"cuda"``).
    """

    def __init__(
        self,
        weights_path: str | Path,
        image_size: int = 512,
        device: str = "cuda",
    ) -> None:
        from mast3r.model import load_model

        self._image_size = image_size
        self._device = device

        import torch
        self._torch = torch
        self._model = load_model(str(weights_path), device=device, verbose=False)
        self._model.eval()

    @property
    def name(self) -> str:
        return "MASt3R"

    # ------------------------------------------------------------------
    # StereoModel interface
    # ------------------------------------------------------------------

    def preprocess(self, session: Session) -> dict:
        """
        Load original (non-rectified) stereo pair and GT depth.

        MASt3R, like DUSt3R, handles arbitrary camera pairs without
        requiring rectification.  GT depth and landmarks remain in the
        original left-camera frame.
        """
        calib = session.load_calibration()

        img_left  = session.load_image("left")   # BGR uint8
        img_right = session.load_image("right")
        H_orig, W_orig = img_left.shape[:2]

        depth_gt = session.load_depth_phys("left").astype(np.float64)
        depth_gt[depth_gt <= 0] = 0.0
        if depth_gt.max() == 0:
            raise ValueError("GT depth is all zeros.")

        humanoid_mask: Optional[np.ndarray] = None
        try:
            humanoid_mask = session.load_mask("left").astype(bool)
        except FileNotFoundError:
            pass

        lm_coords: Optional[np.ndarray] = None
        try:
            # Pass the current image size so landmarks are always denormalised
            # into the 512×512 original frame, regardless of the resolution at
            # which detect_landmarks.py was run.
            lm_coords = session.load_landmarks("left", image_size=(W_orig, H_orig))
        except FileNotFoundError:
            pass

        dict_left,  (H_m, W_m), face_roi = _bgr_to_dust3r_dict(img_left,  idx=0, size=self._image_size)
        dict_right, _,          _        = _bgr_to_dust3r_dict(img_right, idx=1, size=self._image_size)

        # Physical inter-camera distance from the raw stereo calibration vector T.
        # MASt3R works on non-rectified images and its PairViewer estimates the
        # full 3-D inter-camera distance, so we must match it with the physical
        # baseline |T| — NOT the effective rectified baseline |P2[0,3]|/fx, which
        # is smaller for converged cameras (B_eff = B_phys * cos(θ)).
        baseline = float(np.linalg.norm(calib["T"]))  # cm

        return {
            # required by evaluate loop
            "depth_gt":      depth_gt,
            "left_image":    img_left,
            # optional
            "humanoid_mask": humanoid_mask,
            "lm_coords":     lm_coords,
            "calib":         calib,
            # depth_K: 3×3 intrinsics for the frame in which depth_pred lives.
            # MASt3R depth is in the original (non-rectified) left-camera frame,
            # so M1 is correct here — not the rectified P1 used by other models.
            "depth_K":       calib["M1"].astype(np.float64),
            # model-specific
            "mast3r_left":   dict_left,
            "mast3r_right":  dict_right,
            "model_hw":      (H_m, W_m),
            "original_hw":   (H_orig, W_orig),
            "face_roi":      face_roi,   # (face_H, face_W, off_y, off_x) in model space
            "baseline_cm":   baseline,
        }

    def predict(self, inputs: dict) -> dict:
        if _USE_SPARSE_GA:
            return self._predict_sparse_ga(inputs)
        return self._predict_pair_viewer(inputs)

    # ------------------------------------------------------------------
    # Fast path: single forward pass, no optimisation
    # ------------------------------------------------------------------

    def _predict_pair_viewer(self, inputs: dict) -> dict:
        from dust3r.inference import inference
        from dust3r.image_pairs import make_pairs
        from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
        from dust3r.cloud_opt.commons import edge_str

        dict_left      = inputs["mast3r_left"]
        dict_right     = inputs["mast3r_right"]
        H_orig, W_orig = inputs["original_hw"]
        face_roi       = inputs["face_roi"]

        imgs = [dict_left, dict_right]
        pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)

        output = inference(pairs, self._model, self._device, batch_size=1, verbose=False)

        scene = global_aligner(
            output,
            device=self._device,
            mode=GlobalAlignerMode.PairViewer,
            verbose=False,
        )

        # Read depth directly from pred_i['0_1'] — always pts3d of the left
        # image in the left camera frame, regardless of PairViewer's
        # confidence-dependent depth selection.  get_depthmaps()[0] is
        # unreliable: when confs[1] >= confs[0] it uses a PnP transform that
        # silently falls back to Z in the RIGHT camera frame on failure.
        #
        # make_pairs("complete", symmetrize=True) on 2 images yields
        # [(right,left),(left,right)]; edge '0_1' therefore always has
        # view1=left (idx=0), and pred_i['0_1'] = pts3d of left in left frame.
        # Metric checkpoint outputs metres → ×100 for cm.
        depth_pred = (
            scene.pred_i[edge_str(0, 1)][..., 2]
            .detach().cpu().numpy().astype(np.float64)
        )
        return self._finish_depth(depth_pred, face_roi, H_orig, W_orig)

    # ------------------------------------------------------------------
    # Accurate path: full SparseGA pipeline (official MASt3R demo)
    # ------------------------------------------------------------------

    def _predict_sparse_ga(self, inputs: dict) -> dict:
        import tempfile
        from mast3r.cloud_opt.sparse_ga import sparse_global_alignment

        dict_left      = inputs["mast3r_left"]
        dict_right     = inputs["mast3r_right"]
        H_m, W_m       = inputs["model_hw"]
        H_orig, W_orig = inputs["original_hw"]
        face_roi       = inputs["face_roi"]

        # sparse_global_alignment uses 'instance' as cache key (string path).
        # We set them to 'left'/'right' — unique within each per-session
        # temp directory, so no cross-session collisions.
        d_left  = {**dict_left,  "instance": "left"}
        d_right = {**dict_right, "instance": "right"}

        # imgs: list of string identifiers matching the idx fields.
        #   idx=0 → 'left', idx=1 → 'right'
        imgs = ["left", "right"]
        pairs_in = [
            (d_left,  d_right),   # left  → right
            (d_right, d_left),    # right → left  (symmetrize)
        ]

        with tempfile.TemporaryDirectory(prefix="mast3r_eval_") as tmpdir:
            scene = sparse_global_alignment(
                imgs, pairs_in, tmpdir,
                self._model,
                device=self._device,
                # optimisation schedule matching the official demo defaults
                lr1=0.07, niter1=300,
                lr2=0.01, niter2=300,
                opt_depth=True,
            )

            # get_dense_pts3d returns (pts3d_world, depth_cam, confs).
            # depth_cam[0] = Z in left camera frame, shape (H_m*W_m,), metres.
            _, depthmaps_dense, _ = scene.get_dense_pts3d(clean_depth=False)
            depth_pred = (
                depthmaps_dense[0].detach().cpu().numpy()
                .astype(np.float64)
                .reshape(H_m, W_m)
            )
            # temp dir must still be alive here: get_dense_pts3d loads
            # canonical path files from it above.

        return self._finish_depth(depth_pred, face_roi, H_orig, W_orig)

    # ------------------------------------------------------------------
    # Shared post-processing
    # ------------------------------------------------------------------

    def _finish_depth(
        self,
        depth_pred: np.ndarray,
        face_roi: tuple,
        H_orig: int, W_orig: int,
    ) -> dict:
        """
        Scale metres→cm, undo padding, resize to original canvas, clip negatives.

        face_roi = (face_H, face_W, off_y, off_x) as returned by
        _bgr_to_dust3r_dict.  When the input was square-padded, this extracts
        the actual image content before resizing back, so the geometry inverse
        of the padding step is correct.
        """
        depth_cm = depth_pred * 100.0

        face_H, face_W, off_y, off_x = face_roi
        # Crop out the padded border (no-op when off_y=off_x=0)
        depth_face = depth_cm[off_y: off_y + face_H, off_x: off_x + face_W]

        if depth_face.shape != (H_orig, W_orig):
            depth_face = cv2.resize(
                depth_face.astype(np.float32),
                (W_orig, H_orig),
                interpolation=cv2.INTER_LINEAR,
            ).astype(np.float64)

        depth_face[depth_face <= 0] = 0.0
        return {"depth": depth_face}
