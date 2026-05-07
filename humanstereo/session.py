"""
session.py

Dataclass representing a single capture session in the HumanStereo dataset.

Naming scheme:
    {file_type}_{apartment_location}_{human_subject_name}_{stereo_setup_index:03d}_{capture_session_index}.{ext}

Example:
    image_left_1_Kylie_042_3.png
    calibration_1_Kylie_042_3.yml
    metadata_1_Kylie_042_3.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class ApartmentLocation(IntEnum):
    LIVING_ROOM = 1
    BEDROOM = 2
    KITCHEN = 3
    BATHROOM = 4


class Camera(str):
    LEFT = "left"
    MID = "mid"
    RIGHT = "right"


# ---------------------------------------------------------------------------
# Numpy type aliases (documentation only)
# ---------------------------------------------------------------------------
# mask           : np.ndarray  shape (512, 512)       dtype bool
# normal_map     : np.ndarray  shape (512, 512, 3)    dtype float16
# depth_map_norm : np.ndarray  shape (512, 512)       dtype float16  (0..1)
# depth_map_phys : np.ndarray  shape (512, 512)       dtype float16  (cm)
# camera_view    : np.ndarray  shape (4, 4)           dtype float32
# camera_proj    : np.ndarray  shape (4, 4)           dtype float32
# image          : np.ndarray  shape (512, 512, 3)    dtype uint8    (BGR)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FILE_TYPE_EXTENSIONS: Dict[str, str] = {
    # per-camera npz files
    "mask_left": "npz",
    "mask_mid": "npz",
    "mask_right": "npz",
    "normal_map_left": "npz",
    "normal_map_mid": "npz",
    "normal_map_right": "npz",
    "depth_map_norm_left": "npz",
    "depth_map_norm_mid": "npz",
    "depth_map_norm_right": "npz",
    "depth_map_phys_left": "npz",
    "depth_map_phys_mid": "npz",
    "depth_map_phys_right": "npz",
    "camera_view_left": "npz",
    "camera_view_mid": "npz",
    "camera_view_right": "npz",
    "camera_proj_left": "npz",
    "camera_proj_mid": "npz",
    "camera_proj_right": "npz",
    # images
    "image_left": "png",
    "image_mid": "png",
    "image_right": "png",
    # calibration & metadata
    "calibration": "yml",
    "metadata": "json",
}


def _load_npz_array(path: Path) -> np.ndarray:
    """Load the single array stored in a compressed .npz file."""
    archive = np.load(path)
    keys = list(archive.files)
    if len(keys) != 1:
        raise ValueError(f"Expected exactly 1 array in {path}, found: {keys}")
    return archive[keys[0]]


# ---------------------------------------------------------------------------
# Main dataclass
# ---------------------------------------------------------------------------

@dataclass
class Session:
    """
    Represents one capture session in the HumanStereo dataset.

    Parameters
    ----------
    root_dir:
        Directory that contains the session files.
    apartment_location:
        Room identifier (1=living room, 2=bedroom, 3=kitchen, 4=bathroom).
    human_subject_name:
        Name of the 3D avatar, e.g. ``"Kylie"``.
    stereo_setup_index:
        Index of the stereo configuration, 1–109.
    capture_session_index:
        Index of the capture session.  0–9 when vergence angle is 0,
        0–4 otherwise.
    """

    root_dir: Path
    apartment_location: ApartmentLocation | int
    human_subject_name: str
    stereo_setup_index: int   # 1–109
    capture_session_index: int

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @property
    def _stem_suffix(self) -> str:
        """Shared suffix: ``<location>_<subject>_<setup:03d>_<session>``."""
        return (
            f"{int(self.apartment_location)}"
            f"_{self.human_subject_name}"
            f"_{self.stereo_setup_index:03d}"
            f"_{self.capture_session_index}"
        )

    def path(self, file_type: str) -> Path:
        """
        Return the full path for any of the 23 file types.

        Parameters
        ----------
        file_type:
            One of the 23 recognised file-type strings, e.g. ``"image_left"``,
            ``"calibration"``, ``"metadata"``.
        """
        if file_type not in _FILE_TYPE_EXTENSIONS:
            raise KeyError(
                f"Unknown file type '{file_type}'. "
                f"Valid types: {sorted(_FILE_TYPE_EXTENSIONS)}"
            )
        ext = _FILE_TYPE_EXTENSIONS[file_type]
        return self.root_dir / f"{file_type}_{self._stem_suffix}.{ext}"

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_path(cls, any_session_file: Path) -> "Session":
        """
        Reconstruct a Session from any of its files by parsing the filename.

        The file must reside in the directory that contains all session files.
        """
        stem = any_session_file.stem  # e.g. "image_left_1_Kylie_042_3"
        parts = stem.split("_")
        # last token  -> capture_session_index
        # second-last -> stereo_setup_index
        # third-last  -> human_subject_name  (may contain underscores in theory)
        # fourth-last -> apartment_location
        # everything before -> file_type (may contain underscores, e.g. "normal_map_left")
        capture_idx = int(parts[-1])
        setup_idx = int(parts[-2])
        subject = parts[-3]
        location = ApartmentLocation(int(parts[-4]))
        return cls(
            root_dir=any_session_file.parent,
            apartment_location=location,
            human_subject_name=subject,
            stereo_setup_index=setup_idx,
            capture_session_index=capture_idx,
        )

    # ------------------------------------------------------------------
    # Loaders — images
    # ------------------------------------------------------------------

    def landmarks_path(self, camera: str) -> Path:
        """
        Return the path to the MediaPipe landmarks txt file for a given camera.

        The file is produced by ``tools/detect_landmarks.py`` and follows the
        naming convention ``landmarks_<camera>_<stem_suffix>.txt``.
        """
        return self.root_dir / f"landmarks_{camera}_{self._stem_suffix}.txt"

    def load_landmarks(
        self,
        camera: str,
        image_size: "tuple[int, int] | None" = None,
    ) -> "np.ndarray | None":
        """
        Load MediaPipe face-mesh landmark pixel coordinates for a given camera.

        Parses the companion ``landmarks_*.txt`` file generated by
        ``tools/detect_landmarks.py``.

        Parameters
        ----------
        camera:
            One of ``"left"``, ``"mid"``, ``"right"``.
        image_size:
            Optional ``(width, height)`` to use for denormalisation instead of
            the resolution stored in the file.  Pass the current image size to
            get coordinates in that frame regardless of the resolution at which
            landmarks were originally detected.

        Returns
        -------
        ``(N, 2)`` float64 array of (col, row) pixel coordinates,
        or ``None`` if no face was detected in that image.

        Raises
        ------
        FileNotFoundError
            If the landmarks file does not exist (run detect_landmarks.py first).
        """
        p = self.landmarks_path(camera)
        if not p.exists():
            raise FileNotFoundError(
                f"Landmarks file not found: {p}\n"
                "Run tools/detect_landmarks.py to generate it."
            )

        lines = p.read_text(encoding="utf-8").splitlines()
        meta = {parts[0]: parts[1:]
                for line in lines if len(parts := line.split()) >= 2}

        if meta.get("face_detected", ["0"])[0] == "0":
            return None

        if image_size is not None:
            w, h = int(image_size[0]), int(image_size[1])
        else:
            w = int(meta["image_width"][0])
            h = int(meta["image_height"][0])

        coords = [
            [float(parts[2]) * w, float(parts[3]) * h]
            for line in lines
            if (parts := line.split()) and parts[0] == "landmark"
        ]
        return np.array(coords, dtype=np.float64) if coords else None

    def load_image(self, camera: str) -> np.ndarray:
        """Load a captured PNG image as a (512, 512, 3) BGR uint8 array."""
        p = self.path(f"image_{camera}")
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {p}")
        return img

    # ------------------------------------------------------------------
    # Loaders — masks
    # ------------------------------------------------------------------

    def load_mask(self, camera: str) -> np.ndarray:
        """Load a foreground mask as a (512, 512) bool array."""
        return _load_npz_array(self.path(f"mask_{camera}")).astype(bool)

    # ------------------------------------------------------------------
    # Loaders — normal maps
    # ------------------------------------------------------------------

    def load_normal_map(self, camera: str) -> np.ndarray:
        """Load a normal map as a (512, 512, 3) float16 array."""
        return _load_npz_array(self.path(f"normal_map_{camera}"))

    # ------------------------------------------------------------------
    # Loaders — depth maps
    # ------------------------------------------------------------------

    def load_depth_norm(self, camera: str) -> np.ndarray:
        """Load a normalised depth map (0..1) as a (512, 512) float16 array."""
        return _load_npz_array(self.path(f"depth_map_norm_{camera}"))

    def load_depth_phys(self, camera: str) -> np.ndarray:
        """Load a physical depth map (cm) as a (512, 512) float16 array."""
        return _load_npz_array(self.path(f"depth_map_phys_{camera}"))

    def depth_to_disparity(self, depth_cm: np.ndarray) -> np.ndarray:
        """
        Convert a physical depth map (cm) to a disparity map (pixels).

        Uses the rectified focal length from ``P1`` and the stereo baseline
        derived from ``P2`` in the session calibration file.

        Parameters
        ----------
        depth_cm:
            Depth map in centimetres, shape ``(H, W)``, any float dtype.
            Zero or negative values produce ``inf`` (no valid disparity).

        Returns
        -------
        np.ndarray
            Disparity map in pixels, same shape and dtype as *depth_cm*.
        """
        calib = self.load_calibration()
        # P1: [f, 0, cx, 0;  0, f, cy, 0;  0, 0, 1, 0]  (left rectified)
        # P2: [f, 0, cx, -f*B;  ...]  where B is baseline in cm
        focal_px = float(calib["P1"][0, 0])
        # P2[0,3] = ±f*B depending on camera convention; always take abs so disparity > 0
        baseline_cm = abs(float(calib["P2"][0, 3])) / focal_px

        depth = depth_cm.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            disparity = np.where(depth > 0, focal_px * baseline_cm / depth, np.inf)

        return disparity.astype(depth_cm.dtype)

    # ------------------------------------------------------------------
    # Loaders — camera matrices
    # ------------------------------------------------------------------

    def load_camera_view(self, camera: str) -> np.ndarray:
        """Load a camera view matrix as a (4, 4) float32 array."""
        return _load_npz_array(self.path(f"camera_view_{camera}"))

    def load_camera_proj(self, camera: str) -> np.ndarray:
        """Load a camera projection matrix as a (4, 4) float32 array."""
        return _load_npz_array(self.path(f"camera_proj_{camera}"))

    # ------------------------------------------------------------------
    # Loaders — calibration
    # ------------------------------------------------------------------

    def load_calibration(self) -> Dict[str, Any]:
        """
        Load the OpenCV stereo calibration YAML.

        Returns a dict with keys:
            M1, M2          – 3×3 camera matrices (left/right)
            D1, D2          – 5×1 distortion vectors
            R               – 3×3 rotation  (right relative to left)
            T               – 3×1 translation (right relative to left)
            R1, R2          – 3×3 rectification rotations
            P1, P2          – 3×4 rectified projection matrices
            E               – 3×3 essential matrix
            F               – 3×3 fundamental matrix
            Q               – 4×4 disparity-to-depth matrix
            ROI_L, ROI_R    – (x, y, w, h) valid regions after rectification
            SZ              – (width, height) original image size
        """
        p = self.path("calibration")
        fs = cv2.FileStorage(str(p), cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            raise FileNotFoundError(f"Could not open calibration file: {p}")
        keys = ["M1", "M2", "D1", "D2", "R", "T", "R1", "R2",
                "P1", "P2", "E", "F", "Q", "ROI_L", "ROI_R", "SZ"]
        calib = {k: fs.getNode(k).mat() for k in keys}
        fs.release()
        return calib

    # ------------------------------------------------------------------
    # Loaders — metadata
    # ------------------------------------------------------------------

    def load_metadata(self) -> Dict[str, Any]:
        """
        Load the per-session JSON metadata.

        Returns a dict with keys:
            slider_camera_distance     – camera baseline (cm)
            slider_camera_rotation_yaw – vergence angle (degrees)
            camera_fov                 – field of view (degrees)
            slider_avatar_distance     – avatar distance to rig (cm)
        """
        return json.loads(self.path("metadata").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def exists(self) -> bool:
        """Return True if all 23 expected files exist on disk."""
        return all(self.path(ft).exists() for ft in _FILE_TYPE_EXTENSIONS)

    def missing_files(self) -> list[Path]:
        """Return a list of expected file paths that do not exist on disk."""
        return [self.path(ft) for ft in _FILE_TYPE_EXTENSIONS
                if not self.path(ft).exists()]

    def __repr__(self) -> str:
        loc = ApartmentLocation(int(self.apartment_location)).name.replace("_", " ").title()
        return (
            f"Session({loc!r}, subject={self.human_subject_name!r}, "
            f"setup={self.stereo_setup_index:03d}, session={self.capture_session_index})"
        )