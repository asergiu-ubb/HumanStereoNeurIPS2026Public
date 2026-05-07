"""
dataset.py

Dataset class for the HumanStereo dataset.

Discovers all sessions under a root directory and provides filtering and
grouping operations to build subsets for per-condition statistics.

Typical usage
-------------
>>> from humanstereo import Dataset, ApartmentLocation
>>>
>>> ds = Dataset.from_root("/data/humanstereo")
>>> ds = ds.with_pose_index("/data/humanstereo/pose_index.csv")
>>>
>>> # discrete filters
>>> kitchen = ds.filter(location=ApartmentLocation.KITCHEN)
>>> kylie    = ds.filter(subject="Kylie")
>>>
>>> # pose / distance range filters  (require pose index)
>>> frontal  = ds.filter(head_yaw=(-15, 15), head_pitch=(-10, 10))
>>> close_up = ds.filter(avatar_distance=(80, 120))
>>>
>>> # group for per-condition statistics
>>> for loc, group in ds.group_by("location").items():
...     print(loc.name, len(group))
>>>
>>> # binned grouping by continuous variable  (require pose index)
>>> for label, group in ds.group_by_range("head_yaw", bins=[-180,-45,-15,15,45,180]).items():
...     print(label, len(group))
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple, Union

from humanstereo.session import ApartmentLocation, Session

# Type alias for a numeric range (inclusive on both ends)
Range = Tuple[float, float]


class Dataset:
    """
    An immutable, filterable collection of :class:`~humanstereo.session.Session` objects.

    Construct via :meth:`from_root` (auto-discovery) or pass a list of
    sessions directly.  All filter/group operations return new ``Dataset``
    instances, so calls can be chained freely.

    To enable head-pose and avatar-distance filtering, load the CSV index
    produced by ``tools/export_pose_index.py`` via :meth:`with_pose_index`.
    """

    # Pose fields stored in the index CSV
    _POSE_FIELDS = ("head_yaw", "head_pitch", "head_roll", "avatar_distance")

    def __init__(
        self,
        sessions: Iterable[Session],
        pose_index: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        self._sessions: List[Session] = list(sessions)
        # Maps session_id (stem suffix) -> {head_yaw, head_pitch, head_roll, avatar_distance}
        self._pose_index: Dict[str, Dict[str, float]] = pose_index or {}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_root(cls, root: Union[str, Path]) -> "Dataset":
        """
        Discover all sessions under *root* by scanning for ``metadata_*.json``
        files recursively.

        Parameters
        ----------
        root:
            Root directory of the dataset (may contain arbitrary sub-folders).
        """
        root = Path(root)
        if not root.is_dir():
            raise NotADirectoryError(f"Dataset root does not exist: {root}")

        sessions: List[Session] = []
        for meta_file in sorted(root.rglob("metadata_*.json")):
            try:
                sessions.append(Session.from_path(meta_file))
            except (ValueError, IndexError) as exc:
                import warnings
                warnings.warn(f"Skipping {meta_file.name}: {exc}")

        return cls(sessions)

    @classmethod
    def from_sessions(cls, sessions: Iterable[Session]) -> "Dataset":
        """Create a Dataset from an explicit list of Session objects."""
        return cls(sessions)

    def with_pose_index(self, csv_path: Union[str, Path]) -> "Dataset":
        """
        Load a pose index CSV (produced by ``tools/export_pose_index.py``)
        and return a new Dataset with that index attached.

        Required for :meth:`filter` parameters ``head_yaw``, ``head_pitch``,
        ``head_roll``, ``avatar_distance``, and for :meth:`group_by_range`.

        Parameters
        ----------
        csv_path:
            Path to ``pose_index.csv``.
        """
        pose_index: Dict[str, Dict[str, float]] = {}
        with open(csv_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                sid = row["session_id"]
                pose_index[sid] = {
                    field: float(row[field])
                    for field in self._POSE_FIELDS
                    if row.get(field) not in (None, "")
                }
        return Dataset(self._sessions, pose_index=pose_index)

    # ------------------------------------------------------------------
    # Sequence interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._sessions)

    def __iter__(self) -> Iterator[Session]:
        return iter(self._sessions)

    def __getitem__(self, idx) -> Session:
        return self._sessions[idx]

    def __repr__(self) -> str:
        idx = f", pose_index={len(self._pose_index)} entries" if self._pose_index else ""
        return f"Dataset({len(self._sessions)} sessions{idx})"

    # ------------------------------------------------------------------
    # Unique value accessors
    # ------------------------------------------------------------------

    @property
    def subjects(self) -> List[str]:
        """Sorted list of unique human subject names in this dataset."""
        return sorted({s.human_subject_name for s in self._sessions})

    @property
    def locations(self) -> List[ApartmentLocation]:
        """Sorted list of unique apartment locations in this dataset."""
        return sorted({ApartmentLocation(s.apartment_location) for s in self._sessions})

    @property
    def stereo_setups(self) -> List[int]:
        """Sorted list of unique stereo setup indices in this dataset."""
        return sorted({s.stereo_setup_index for s in self._sessions})

    @property
    def capture_sessions(self) -> List[int]:
        """Sorted list of unique capture session indices in this dataset."""
        return sorted({s.capture_session_index for s in self._sessions})

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def filter(
        self,
        *,
        location: Optional[Union[ApartmentLocation, int, Iterable]] = None,
        subject: Optional[Union[str, Iterable[str]]] = None,
        stereo_setup: Optional[Union[int, Iterable[int]]] = None,
        capture_session: Optional[Union[int, Iterable[int]]] = None,
        head_yaw: Optional[Range] = None,
        head_pitch: Optional[Range] = None,
        head_roll: Optional[Range] = None,
        avatar_distance: Optional[Range] = None,
        predicate: Optional[Callable[[Session], bool]] = None,
    ) -> "Dataset":
        """
        Return a new Dataset containing only sessions matching all given criteria.

        All parameters are optional and combined with AND logic.

        Parameters
        ----------
        location:
            Single :class:`ApartmentLocation` / int, or an iterable of them.
        subject:
            Single subject name string, or an iterable of names.
        stereo_setup:
            Single stereo setup index, or an iterable of indices.
        capture_session:
            Single capture session index, or an iterable of indices.
        head_yaw, head_pitch, head_roll:
            ``(min, max)`` range in degrees, inclusive.
            Requires a pose index — call :meth:`with_pose_index` first.
        avatar_distance:
            ``(min, max)`` range in centimetres, inclusive.
            Requires a pose index — call :meth:`with_pose_index` first.
        predicate:
            Arbitrary ``(Session) -> bool`` callable for custom filtering.

        Examples
        --------
        >>> ds.filter(location=ApartmentLocation.KITCHEN)
        >>> ds.filter(subject=["Kylie", "Marcus"])
        >>> ds.filter(head_yaw=(-15, 15), head_pitch=(-10, 10))
        >>> ds.filter(avatar_distance=(80, 150))
        >>> ds.filter(location=1, stereo_setup=range(1, 11))
        """
        pose_ranges = {
            "head_yaw": head_yaw,
            "head_pitch": head_pitch,
            "head_roll": head_roll,
            "avatar_distance": avatar_distance,
        }
        needs_pose = any(v is not None for v in pose_ranges.values())
        if needs_pose and not self._pose_index:
            raise RuntimeError(
                "Pose/distance filtering requires a pose index. "
                "Call dataset.with_pose_index('pose_index.csv') first."
            )

        loc_set   = _to_int_set(location)
        subj_set  = _to_set(subject)
        setup_set = _to_int_set(stereo_setup)
        cap_set   = _to_int_set(capture_session)

        def _keep(s: Session) -> bool:
            if loc_set   is not None and int(s.apartment_location) not in loc_set:
                return False
            if subj_set  is not None and s.human_subject_name not in subj_set:
                return False
            if setup_set is not None and s.stereo_setup_index not in setup_set:
                return False
            if cap_set   is not None and s.capture_session_index not in cap_set:
                return False
            if needs_pose:
                pose = self._pose_index.get(s._stem_suffix, {})
                for field, rng in pose_ranges.items():
                    if rng is None:
                        continue
                    val = pose.get(field)
                    if val is None or not (rng[0] <= val <= rng[1]):
                        return False
            if predicate is not None and not predicate(s):
                return False
            return True

        return Dataset(
            (s for s in self._sessions if _keep(s)),
            pose_index=self._pose_index,
        )

    # ------------------------------------------------------------------
    # Grouping — discrete
    # ------------------------------------------------------------------

    def group_by(self, by: str) -> Dict:
        """
        Partition sessions into a dict of Dataset objects by a discrete field.

        Parameters
        ----------
        by:
            One of ``"location"``, ``"subject"``, ``"stereo_setup"``,
            ``"capture_session"``.

        Returns
        -------
        Ordered dict mapping each unique key value to a Dataset.
        """
        _KEY_FN: Dict[str, Callable[[Session], object]] = {
            "location":        lambda s: ApartmentLocation(s.apartment_location),
            "subject":         lambda s: s.human_subject_name,
            "stereo_setup":    lambda s: s.stereo_setup_index,
            "capture_session": lambda s: s.capture_session_index,
        }
        if by not in _KEY_FN:
            raise ValueError(
                f"Unknown grouping key '{by}'. "
                f"Valid keys: {sorted(_KEY_FN)}. "
                f"For continuous fields use group_by_range()."
            )
        key_fn = _KEY_FN[by]
        buckets: Dict = defaultdict(list)
        for s in self._sessions:
            buckets[key_fn(s)].append(s)
        return {
            k: Dataset(v, pose_index=self._pose_index)
            for k, v in sorted(buckets.items(), key=lambda kv: str(kv[0]))
        }

    # ------------------------------------------------------------------
    # Grouping — continuous / binned
    # ------------------------------------------------------------------

    def group_by_range(
        self,
        by: str,
        bins: List[float],
    ) -> Dict[str, "Dataset"]:
        """
        Partition sessions into labelled bins of a continuous pose/distance field.

        Requires a pose index — call :meth:`with_pose_index` first.

        Parameters
        ----------
        by:
            One of ``"head_yaw"``, ``"head_pitch"``, ``"head_roll"``,
            ``"avatar_distance"``.
        bins:
            Monotonically increasing bin edges.  Sessions with value ``v``
            fall into the bin ``[bins[i], bins[i+1])`` for all but the last
            bin, which is closed: ``[bins[-2], bins[-1]]``.
            Sessions outside the range are collected under ``"<out_of_range>"``.

        Returns
        -------
        Dict mapping label strings like ``"[-45.0, -15.0)"`` to Dataset objects,
        sorted by bin order.  The ``"<out_of_range>"`` key, if non-empty, is
        appended last.

        Examples
        --------
        >>> groups = ds.group_by_range("head_yaw", bins=[-180, -45, -15, 15, 45, 180])
        >>> groups = ds.group_by_range("avatar_distance", bins=[50, 100, 150, 200, 250])
        >>> groups = ds.group_by_range("head_pitch", bins=[-90, -30, -10, 10, 30, 90])
        """
        if by not in self._POSE_FIELDS:
            raise ValueError(
                f"Unknown field '{by}' for group_by_range. "
                f"Choose from: {self._POSE_FIELDS}."
            )
        if not self._pose_index:
            raise RuntimeError(
                "group_by_range requires a pose index. "
                "Call dataset.with_pose_index('pose_index.csv') first."
            )
        if len(bins) < 2:
            raise ValueError("bins must have at least 2 edges.")

        # Build ordered bin labels
        labels = []
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            close = "]" if i == len(bins) - 2 else ")"
            labels.append(f"[{lo}, {hi}{close}")

        buckets: Dict[str, list] = {label: [] for label in labels}
        out_of_range: list = []

        for s in self._sessions:
            pose = self._pose_index.get(s._stem_suffix, {})
            val = pose.get(by)
            if val is None:
                out_of_range.append(s)
                continue
            placed = False
            for i, label in enumerate(labels):
                lo, hi = bins[i], bins[i + 1]
                if i < len(labels) - 1:
                    if lo <= val < hi:
                        buckets[label].append(s)
                        placed = True
                        break
                else:  # last bin is closed on right
                    if lo <= val <= hi:
                        buckets[label].append(s)
                        placed = True
                        break
            if not placed:
                out_of_range.append(s)

        result = {
            label: Dataset(sessions, pose_index=self._pose_index)
            for label, sessions in buckets.items()
            if sessions  # omit empty bins
        }
        if out_of_range:
            result["<out_of_range>"] = Dataset(out_of_range, pose_index=self._pose_index)
        return result

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable summary of the dataset composition."""
        lines = [
            repr(self),
            f"  Subjects         : {len(self.subjects)}  {self.subjects[:5]}{'...' if len(self.subjects) > 5 else ''}",
            f"  Locations        : {[l.name for l in self.locations]}",
            f"  Stereo setups    : {len(self.stereo_setups)}  "
            f"(indices {min(self.stereo_setups)}–{max(self.stereo_setups)})"
            if self.stereo_setups else "  Stereo setups    : 0",
            f"  Capture sessions : {self.capture_sessions}",
        ]
        if self._pose_index:
            yaws      = [v["head_yaw"]        for v in self._pose_index.values() if "head_yaw"        in v]
            pitches   = [v["head_pitch"]       for v in self._pose_index.values() if "head_pitch"      in v]
            rolls     = [v["head_roll"]        for v in self._pose_index.values() if "head_roll"       in v]
            distances = [v["avatar_distance"]  for v in self._pose_index.values() if "avatar_distance" in v]
            def _rng(lst): return f"[{min(lst):.1f}, {max(lst):.1f}]" if lst else "n/a"
            lines += [
                f"  Head yaw range   : {_rng(yaws)} °",
                f"  Head pitch range : {_rng(pitches)} °",
                f"  Head roll range  : {_rng(rolls)} °",
                f"  Avatar distance  : {_rng(distances)} cm",
            ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_set(value) -> Optional[set]:
    """Normalise a single value or iterable to a set, or return None."""
    if value is None:
        return None
    if isinstance(value, str):
        return {value}
    try:
        return set(value)
    except TypeError:
        return {value}


def _to_int_set(value) -> Optional[set]:
    """Like _to_set but coerces every element to int."""
    s = _to_set(value)
    return {int(v) for v in s} if s is not None else None