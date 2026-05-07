"""
benchmark/foundation_stereo_model.py

Abstract base class for all stereo depth models in the HumanStereo benchmark.

Each model must implement three methods that the evaluation pipeline calls in
sequence::

    inputs     = model.preprocess(session)
    raw_output = model.predict(inputs)
    depth_pred = model.postprocess(session, raw_output)

Metrics are then computed between ``depth_pred`` and ``inputs['depth_gt']``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from humanstereo.session import Session


class StereoModel(ABC):
    """
    Interface that every benchmark stereo model must satisfy.

    ``preprocess`` return dict — required keys
    ------------------------------------------
    depth_gt : np.ndarray
        Ground-truth depth map, shape (H, W), dtype float64, in centimetres.
        Pixels with value <= 0 are treated as invalid by all metrics.
        For models that rectify images, this must already be remapped to the
        rectified frame so it aligns with ``depth_pred``.
    left_image : np.ndarray
        Left camera image, shape (H, W, 3), dtype uint8, BGR channel order.
        Used only for visualisation; should match the spatial frame of
        ``depth_pred`` (rectified for classical matchers, original otherwise).

    ``preprocess`` return dict — optional keys
    ------------------------------------------
    humanoid_mask : np.ndarray   (H, W) bool  — avatar foreground (can be humanoid or face region mask) mask
    lm_coords     : np.ndarray   (N, 2) float  — landmark positions (col, row)
                                                  in the same spatial frame as
                                                  depth_pred / depth_gt
    calib         : dict         — calibration dict; ``calib["P1"]`` provides
                                  focal lengths and principal point for face
                                  metrics (L3DE)

    Any additional keys may be included for use inside ``predict``.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Short identifier written to the ``model`` column of the results CSV
        and used in output filenames.  Must be unique across registered models.
        """
        ...

    @abstractmethod
    def preprocess(self, session: Session) -> dict:
        """
        Load and prepare all data needed for one session.

        Must return a dict with at least the required keys documented above.
        May raise ``FileNotFoundError`` or ``ValueError`` when the session
        cannot be processed; the evaluation loop will skip it and log the error.
        """
        ...

    @abstractmethod
    def predict(self, inputs: dict) -> dict:
        """
        Run inference for one session.

        Parameters
        ----------
        inputs:
            The dict returned by ``preprocess``.

        Returns
        -------
        dict that **must** contain at least the key:

        ``depth`` : np.ndarray
            Predicted depth map, shape (H, W), in centimetres.
            Pixels with value <= 0 are treated as invalid.

        Additional keys (e.g. ``disp16``, ``confidence``, etc) may be included
        for use in ``postprocess`` or for downstream analysis.
        """
        ...

    def postprocess(self, session: Session, raw_output: dict) -> np.ndarray:
        """
        Convert the ``predict`` output dict to a final depth map in centimetres.

        The default implementation returns ``raw_output['depth']`` cast to
        float64.  Override only when non-trivial post-processing is needed
        (e.g. scale calibration, outlier filtering, upsampling).

        Parameters
        ----------
        session:
            Original Session object, available if postprocessing needs metadata
            not already forwarded through ``raw_output``.
        raw_output:
            The dict returned by ``predict``.

        Returns
        -------
        (H, W) float64 depth map in centimetres.
        """
        return np.asarray(raw_output["depth"], dtype=np.float64)