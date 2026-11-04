#!/usr/bin/env python3
"""
Detect MediaPipe Face Mesh landmarks for HumanStereo sessions.

The HumanStereo loader (``humanstereo/session.py``) and the L3DE metric
(``benchmark/metrics.py``) expect, next to every ``image_<camera>_*.png``, a
companion text file

    landmarks_<camera>_<location>_<subject>_<setup>_<capture>.txt

with the following whitespace-separated format (parsed by
``Session.load_landmarks``)::

    face_detected 1
    image_width 512
    image_height 512
    num_landmarks 478
    landmark 0 0.512345 0.401234 -0.012345
    landmark 1 ...
    ...

``x``/``y`` are *normalised* image coordinates in [0, 1] (MediaPipe
convention: x = column / width, y = row / height); ``z`` is MediaPipe's
relative depth and is kept for completeness but not used by the metrics.
When no face is found the file contains ``face_detected 0`` and no landmark
lines, and ``Session.load_landmarks`` returns ``None`` for that camera.

The script works with both MediaPipe APIs:

* the legacy ``mediapipe.solutions.face_mesh`` module (mediapipe <= 0.10.1x),
  used with ``refine_landmarks=True`` so that 478 landmarks (468 + 10 iris
  points) are produced, matching the index table used by L3DE; and
* the Tasks API (``mediapipe.tasks.python.vision.FaceLandmarker``), which
  needs the ``face_landmarker.task`` model file.  Pass it with ``--model`` or
  let the script download it once (``--download-model``).

Usage
-----
    # all sessions of one split, both stereo cameras
    python tools/detect_landmarks.py /path/to/humanstereo_dataset --manifest-split test

    # a single session directory (legacy directory layout)
    python tools/detect_landmarks.py /path/to/session_dir --cameras left

    # Tasks API with an explicit model file
    python tools/detect_landmarks.py /path/to/dataset --model models/face_landmarker.task

The script never overwrites an existing landmarks file unless ``--overwrite``
is given, so it can be resumed.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Public URL of the official MediaPipe face landmarker model (Tasks API).
_FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_EXPECTED_NUM_LANDMARKS = 478


# ---------------------------------------------------------------------------
# Detector back-ends
# ---------------------------------------------------------------------------
class _LegacyFaceMesh:
    """Wrapper around ``mediapipe.solutions.face_mesh.FaceMesh``."""

    def __init__(self, max_num_faces: int = 1, min_detection_confidence: float = 0.5) -> None:
        import mediapipe as mp  # local import: optional dependency

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=max_num_faces,
            refine_landmarks=True,  # 468 + 10 iris landmarks = 478
            min_detection_confidence=min_detection_confidence,
        )

    def detect(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        res = self._mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64)

    def close(self) -> None:
        self._mesh.close()


class _TasksFaceLandmarker:
    """Wrapper around the MediaPipe Tasks ``FaceLandmarker``."""

    def __init__(self, model_path: Path, max_num_faces: int = 1, min_detection_confidence: float = 0.5) -> None:
        import mediapipe as mp  # local import: optional dependency
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def detect(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._landmarker.detect(mp_image)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64)

    def close(self) -> None:
        self._landmarker.close()


def _build_detector(model: Optional[Path], download_model: bool, max_num_faces: int, min_conf: float):
    """Pick the legacy API when available, otherwise the Tasks API."""
    try:
        import mediapipe as mp
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("mediapipe is not installed: pip install mediapipe") from exc

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh") and model is None:
        print("[INFO] Using legacy mediapipe.solutions.face_mesh (refine_landmarks=True)")
        return _LegacyFaceMesh(max_num_faces, min_conf)

    model = model or Path(__file__).resolve().parent / "models" / "face_landmarker.task"
    if not model.exists():
        if not download_model:
            raise SystemExit(
                f"Face landmarker model not found at {model}. Download it from\n  {_FACE_LANDMARKER_URL}\n"
                "and pass --model <path>, or re-run with --download-model."
            )
        model.parent.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Downloading {_FACE_LANDMARKER_URL} -> {model}")
        urllib.request.urlretrieve(_FACE_LANDMARKER_URL, model)
    print(f"[INFO] Using MediaPipe Tasks FaceLandmarker ({model})")
    return _TasksFaceLandmarker(model, max_num_faces, min_conf)


# ---------------------------------------------------------------------------
# Output format
# ---------------------------------------------------------------------------
def write_landmarks_file(path: Path, landmarks: Optional[np.ndarray], image_size: Tuple[int, int]) -> None:
    """Write the ``landmarks_*.txt`` file read by ``Session.load_landmarks``."""
    width, height = image_size
    lines: List[str] = [
        f"face_detected {0 if landmarks is None else 1}",
        f"image_width {width}",
        f"image_height {height}",
        f"num_landmarks {0 if landmarks is None else len(landmarks)}",
    ]
    if landmarks is not None:
        for idx, (x, y, z) in enumerate(landmarks):
            lines.append(f"landmark {idx} {x:.6f} {y:.6f} {z:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Session enumeration
# ---------------------------------------------------------------------------
def _iter_images(root: Path, manifest_split: Optional[str], cameras: Sequence[str]) -> Iterator[Tuple[Path, Path]]:
    """
    Yield ``(image_path, landmarks_path)`` pairs.

    Uses the ``humanstereo`` loader when the root is a dataset root (manifest or
    directory layout); otherwise falls back to a plain glob over
    ``image_<camera>_*.png`` files, which also works for a single session folder.
    """
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from humanstereo import Dataset  # type: ignore

        manifest = root / "manifest" / "sessions.csv"
        if manifest.exists():
            ds = Dataset.from_manifest(root=root, manifest_path="manifest/sessions.csv", split=manifest_split)
        else:
            ds = Dataset.from_root(root)
        for session in ds:
            for cam in cameras:
                yield session.path(f"image_{cam}"), session.landmarks_path(cam)
        return
    except Exception as exc:  # noqa: BLE001 - fall back to globbing
        print(f"[WARN] humanstereo loader unavailable ({exc}); falling back to glob")

    for cam in cameras:
        for img in sorted(root.rglob(f"image_{cam}_*.png")):
            stem_suffix = img.stem[len(f"image_{cam}_"):]
            yield img, img.with_name(f"landmarks_{cam}_{stem_suffix}.txt")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="Dataset root (with manifest/sessions.csv) or any folder containing sessions")
    ap.add_argument("--manifest-split", choices=["train", "validation", "test"], default=None,
                    help="Restrict to one split when a manifest is present")
    ap.add_argument("--cameras", nargs="+", default=["left", "right"], choices=["left", "right", "mid"])
    ap.add_argument("--model", type=Path, default=None, help="face_landmarker.task for the MediaPipe Tasks API")
    ap.add_argument("--download-model", action="store_true", help="Download face_landmarker.task if missing")
    ap.add_argument("--min-detection-confidence", type=float, default=0.5)
    ap.add_argument("--overwrite", action="store_true", help="Recompute landmarks files that already exist")
    ap.add_argument("--max-images", type=int, default=None, help="Stop after N images (debugging)")
    args = ap.parse_args(argv)

    detector = _build_detector(args.model, args.download_model, 1, args.min_detection_confidence)
    n_done = n_skipped = n_nofaces = n_badcount = 0
    try:
        for i, (img_path, lm_path) in enumerate(_iter_images(args.root, args.manifest_split, args.cameras)):
            if args.max_images is not None and i >= args.max_images:
                break
            if lm_path.exists() and not args.overwrite:
                n_skipped += 1
                continue
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if image is None:
                print(f"[WARN] cannot read {img_path}")
                continue
            h, w = image.shape[:2]
            landmarks = detector.detect(image)
            if landmarks is None:
                n_nofaces += 1
            elif len(landmarks) != _EXPECTED_NUM_LANDMARKS:
                n_badcount += 1
                print(f"[WARN] {img_path.name}: {len(landmarks)} landmarks (expected {_EXPECTED_NUM_LANDMARKS}); "
                      "L3DE pair indices assume the 478-point refined topology")
            write_landmarks_file(lm_path, landmarks, (w, h))
            n_done += 1
            if n_done % 500 == 0:
                print(f"[INFO] {n_done} images processed")
    finally:
        detector.close()

    print(f"[DONE] written={n_done} skipped(existing)={n_skipped} no_face={n_nofaces} unexpected_count={n_badcount}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
