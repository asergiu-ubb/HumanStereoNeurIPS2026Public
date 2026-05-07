"""
metric_eval/eval_perturbations.py

Metric sensitivity analysis (Section 3.3).

Applies five controlled perturbations to ground-truth depth maps with
increasing magnitude and evaluates all metrics in raw (un-normalised) units.
Produces two figures, each with five panels (one per perturbation):

  Figure 1  — accuracy metrics  :  δ₁, IR@1mm, IR@5mm, IR@10mm  [0–1]
  Figure 2  — error metrics     :  MAE, RMSE, L3DE  [cm]

Usage
-----
  python -m metric_eval.eval_perturbations <root>
      [--split      sessions.csv]
      [--camera     left]
      [--sessions   N]      # cap for quick smoke-tests
      [--seed       INT]
      [--output-csv PATH]
      [--output-fig1 PATH]  # default: results/sensitivity_accuracy.png
      [--output-fig2 PATH]  # default: results/sensitivity_error.png
      [--show]
"""

from __future__ import annotations

import argparse
import csv
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from humanstereo import Dataset
from humanstereo.session import Session
from benchmark.metrics import (
    FACE_LANDMARK_PAIRS,
    delta_accuracy,
    rmse,
    mae,
    inlier_ratio,
    landmark_3d_distance_error,
)
from metric_eval.perturbations import (
    apply_baseline_miscal,
    apply_gaussian_noise,
    apply_face_bias,
    apply_spatially_varying_noise,
    apply_landmark_noise,
)


# ---------------------------------------------------------------------------
# Perturbation sweep configurations
# ---------------------------------------------------------------------------

_PERTURBATIONS = {
    "baseline_miscal": {
        "params":       [0.0, 1.0, 2.0, 5.0, 10.0, 20.0],
        "x_label":      "Baseline error (%)",
        "x_display":    lambda p: p,
        "raw_to_param": lambda p: 1.0 + p / 100.0,
        "needs_image":  False,
        "needs_lm":     False,
        "title":        "Baseline\nmiscalibration",
    },
    "gaussian_noise": {
        "params":       [0.0, 0.5, 1.0, 2.0, 5.0, 10.0],
        "x_label":      "Noise σ (mm)",
        "x_display":    lambda p: p,
        "raw_to_param": lambda p: p / 10.0,
        "needs_image":  False,
        "needs_lm":     False,
        "title":        "Additive\nGaussian noise",
    },
    "face_bias": {
        "params":       [0.0, 1.0, 2.0, 5.0, 10.0, 20.0],
        "x_label":      "Face bias β (mm)",
        "x_display":    lambda p: p,
        "raw_to_param": lambda p: p / 10.0,
        "needs_image":  False,
        "needs_lm":     False,
        "title":        "Facial region\nbias",
    },
    "spatially_varying": {
        "params":       [0.0, 0.5, 1.0, 2.0, 5.0, 10.0],
        "x_label":      "Noise amplitude σᵢ (mm)",
        "x_display":    lambda p: p,
        "raw_to_param": lambda p: p / 10.0,
        "needs_image":  True,
        "needs_lm":     False,
        "title":        "Spatially varying\nnoise",
    },
    "landmark_noise": {
        "params":       [0.0, 0.5, 1.0, 2.0, 5.0, 10.0],
        "x_label":      "Landmark noise σ_l (px)",
        "x_display":    lambda p: p,
        "raw_to_param": lambda p: p,
        "needs_image":  False,
        "needs_lm":     True,
        "title":        "Landmark\nlocalization noise",
    },
}

_PERT_ORDER = list(_PERTURBATIONS.keys())

# ---------------------------------------------------------------------------
# IR thresholds (in cm).  Named as ir_Xmm in CSV / plot labels.
# ---------------------------------------------------------------------------

_IR_THRESHOLDS: List[Tuple[float, str]] = [
    (0.1, "IR@1mm"),
    (0.5, "IR@5mm"),
    (1.0, "IR@10mm"),
]

# ---------------------------------------------------------------------------
# CSV fields
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    "session_id", "perturbation", "param_display",
    "delta1",
    "ir_1mm", "ir_5mm", "ir_10mm",
    "rmse_cm", "mae_cm", "l3de_cm",
]

# ---------------------------------------------------------------------------
# L3DE helper: separate landmark coords for pred vs GT sides
# (needed for landmark_noise where depth map is unchanged)
# ---------------------------------------------------------------------------

def _l3de_separate(
    pred: np.ndarray,
    gt: np.ndarray,
    lm_pred: np.ndarray,
    lm_gt: np.ndarray,
    pairs: list,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> float:
    H, W = gt.shape

    def bp(depth_map, lm, idx):
        c = int(np.clip(round(lm[idx, 0]), 0, W - 1))
        r = int(np.clip(round(lm[idx, 1]), 0, H - 1))
        d = float(depth_map[r, c])
        if d <= 0:
            return None
        return np.array([(c - cx) * d / fx, (r - cy) * d / fy, d])

    errors = []
    for i, j in pairs:
        pp_i = bp(pred, lm_pred, i)
        pp_j = bp(pred, lm_pred, j)
        pg_i = bp(gt,   lm_gt,   i)
        pg_j = bp(gt,   lm_gt,   j)
        if any(p is None for p in (pp_i, pp_j, pg_i, pg_j)):
            continue
        errors.append(abs(np.linalg.norm(pp_i - pp_j) - np.linalg.norm(pg_i - pg_j)))

    return float(np.mean(errors)) if errors else float("nan")


# ---------------------------------------------------------------------------
# Apply perturbation + evaluate metrics for one (session, perturbation, param)
# ---------------------------------------------------------------------------

def _apply_and_eval(
    gt: np.ndarray,
    valid: np.ndarray,
    lm_coords: Optional[np.ndarray],
    face_mask: Optional[np.ndarray],
    image_gray: Optional[np.ndarray],
    calib_p1: Optional[np.ndarray],
    pert_name: str,
    raw_param: float,
    rng: np.random.Generator,
) -> Optional[Dict[str, float]]:
    """Returns metric dict, or None if the perturbation cannot run on this session."""
    cfg = _PERTURBATIONS[pert_name]
    param = cfg["raw_to_param"](raw_param)

    depth_pred = gt.copy()

    if pert_name == "baseline_miscal":
        depth_pred = apply_baseline_miscal(gt, valid, scale=param)
    elif pert_name == "gaussian_noise":
        depth_pred = apply_gaussian_noise(gt, valid, sigma_cm=param, rng=rng)
    elif pert_name == "face_bias":
        depth_pred = apply_face_bias(gt, valid, bias_cm=param, face_mask=face_mask)
    elif pert_name == "spatially_varying":
        if image_gray is None:
            return None
        depth_pred = apply_spatially_varying_noise(
            gt, valid, image_gray, sigma_base_cm=param, rng=rng
        )
    elif pert_name == "landmark_noise":
        if lm_coords is None:
            return None
        # depth unchanged; landmark coords perturbed only for L3DE
    else:
        raise ValueError(pert_name)

    nan = float("nan")
    mask = valid

    try:
        d1 = float(delta_accuracy(depth_pred, gt, threshold=1.25, mask=mask))
        r  = float(rmse(depth_pred, gt, mask=mask))
        m  = float(mae(depth_pred, gt, mask=mask))
        ir_vals = {
            label: float(inlier_ratio(depth_pred, gt, threshold=thresh, mask=mask))
            for thresh, label in _IR_THRESHOLDS
        }
    except Exception:
        d1 = r = m = nan
        ir_vals = {label: nan for _, label in _IR_THRESHOLDS}

    l3de_val = nan
    if lm_coords is not None and calib_p1 is not None:
        try:
            fx = float(calib_p1[0, 0])
            fy = float(calib_p1[1, 1])
            cx = float(calib_p1[0, 2])
            cy = float(calib_p1[1, 2])
            pairs = list(FACE_LANDMARK_PAIRS.values())

            if pert_name == "landmark_noise":
                lm_pred = apply_landmark_noise(lm_coords, sigma_px=param, rng=rng)
                l3de_val = _l3de_separate(
                    depth_pred, gt, lm_pred, lm_coords, pairs, fx, fy, cx, cy
                )
            else:
                out = landmark_3d_distance_error(
                    depth_pred, gt, lm_coords, pairs, fx, fy, cx, cy
                )
                l3de_val = float(out.get("mean", nan))
        except Exception:
            pass

    return {
        "delta1":   d1,
        "IR@1mm":   ir_vals.get("IR@1mm",  nan),
        "IR@5mm":   ir_vals.get("IR@5mm",  nan),
        "IR@10mm":  ir_vals.get("IR@10mm", nan),
        "rmse_cm":  r,
        "mae_cm":   m,
        "l3de_cm":  l3de_val,
    }


# ---------------------------------------------------------------------------
# Per-session sweep across all perturbations
# ---------------------------------------------------------------------------

def _run_session(
    session: Session,
    camera: str,
    rng: np.random.Generator,
) -> List[Dict]:
    rows: List[Dict] = []

    try:
        gt = session.load_depth_phys(camera).astype(np.float64)
    except Exception as e:
        print(f"  [SKIP depth] {session}: {e}", file=sys.stderr)
        return rows

    valid = gt > 0
    if not valid.any():
        return rows

    lm_coords: Optional[np.ndarray] = None
    try:
        lm_coords = session.load_landmarks(camera)
    except Exception:
        pass

    face_mask: Optional[np.ndarray] = None
    try:
        face_mask = session.load_mask(camera)
    except Exception:
        pass

    image_gray: Optional[np.ndarray] = None
    try:
        import cv2 as _cv2
        img = session.load_image(camera)
        image_gray = _cv2.cvtColor(img, _cv2.COLOR_BGR2GRAY)
    except Exception:
        pass

    calib_p1: Optional[np.ndarray] = None
    try:
        calib = session.load_calibration()
        calib_p1 = calib["P1"]
    except Exception:
        pass

    sid = getattr(session, "_stem_suffix", str(session))

    for pert_name, cfg in _PERTURBATIONS.items():
        if cfg["needs_lm"] and lm_coords is None:
            continue
        if cfg["needs_image"] and image_gray is None:
            continue

        for raw_param in cfg["params"]:
            result = _apply_and_eval(
                gt, valid, lm_coords, face_mask, image_gray, calib_p1,
                pert_name, raw_param, rng,
            )
            if result is None:
                continue
            row = {
                "session_id":    sid,
                "perturbation":  pert_name,
                "param_display": cfg["x_display"](raw_param),
                **result,
            }
            rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Aggregation  (mean ± std per perturbation × param)
# ---------------------------------------------------------------------------

_ALL_METRIC_KEYS = ["delta1", "IR@1mm", "IR@5mm", "IR@10mm", "rmse_cm", "mae_cm", "l3de_cm"]


def _aggregate(all_rows: List[Dict]) -> Dict[str, Dict[float, Dict[str, Tuple[float, float]]]]:
    """Returns agg[pert_name][param_display][metric_key] = (mean, std)."""
    grouped: Dict[str, Dict[float, Dict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in all_rows:
        pn = row["perturbation"]
        pd = float(row["param_display"])
        for mk in _ALL_METRIC_KEYS:
            v = row.get(mk, float("nan"))
            if not np.isnan(v):
                grouped[pn][pd][mk].append(v)

    agg = {}
    for pn, by_param in grouped.items():
        agg[pn] = {}
        for pd, by_metric in sorted(by_param.items()):
            agg[pn][pd] = {}
            for mk, vals in by_metric.items():
                agg[pn][pd][mk] = (
                    float(np.mean(vals)),
                    float(np.std(vals)) if len(vals) > 1 else 0.0,
                )
    return agg


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# Figure 1 — accuracy metrics
_FIG1_METRICS = [
    ("delta1",  "δ₁",      "#6b7280", "-"),    # gray
    ("IR@1mm",  "IR@1mm",  "#86efac", "-"),    # light green
    ("IR@5mm",  "IR@5mm",  "#16a34a", "-"),    # medium green
    ("IR@10mm", "IR@10mm", "#14532d", "-"),    # dark green
]

# Figure 2 — error metrics
_FIG2_METRICS = [
    ("mae_cm",  "MAE (cm)",  "#ea580c", "-"),  # orange
    ("rmse_cm", "RMSE (cm)", "#2563eb", "-"),  # blue
    ("l3de_cm", "L3DE (cm)", "#dc2626", "-"),  # red
]


def _make_figure(
    agg: Dict,
    metric_specs: list,
    n_sessions: int,
    y_label: str,
    output_path: Path,
    show: bool,
    share_y: bool = False,
    shaded_bands: bool = True,
) -> None:
    n_panels = len(_PERT_ORDER)
    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(4.2 * n_panels, 5.0),
        sharey=share_y,
    )
    if n_panels == 1:
        axes = [axes]

    legend_handles = []
    legend_labels  = []

    for col, pert_name in enumerate(_PERT_ORDER):
        ax = axes[col]
        cfg = _PERTURBATIONS[pert_name]
        by_param = agg.get(pert_name, {})
        params   = sorted(by_param.keys())

        if not params:
            ax.set_visible(False)
            continue

        for mk, label, color, ls in metric_specs:
            y  = [by_param[p].get(mk, (float("nan"), 0.0))[0] for p in params]
            ye = [by_param[p].get(mk, (float("nan"), 0.0))[1] for p in params]

            line, = ax.plot(
                params, y,
                color=color, linestyle=ls,
                linewidth=2.0, marker="o", markersize=5,
                label=label, zorder=3,
            )
            if shaded_bands:
                ax.fill_between(
                    params,
                    [yi - ei for yi, ei in zip(y, ye)],
                    [yi + ei for yi, ei in zip(y, ye)],
                    color=color, alpha=0.15, zorder=2,
                )
            if col == 0:
                legend_handles.append(line)
                legend_labels.append(label)

        ax.set_xlabel(cfg["x_label"], fontsize=13)
        if col == 0:
            ax.set_ylabel(y_label, fontsize=13)
        ax.set_title(cfg["title"], fontsize=14, pad=8)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=12)

    fig.legend(
        legend_handles, legend_labels,
        loc="lower center",
        ncol=len(metric_specs),
        fontsize=12,
        framealpha=0.9,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Figure saved → {output_path}")

    if show:
        matplotlib.use("TkAgg")
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Metric sensitivity analysis — two figures (accuracy / error).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("root", help="Dataset root directory.")
    p.add_argument("--split",    default=None,
                   help="CSV with session_id column to restrict evaluation.")
    p.add_argument("--camera",   default="left", choices=["left", "mid", "right"])
    p.add_argument("--sessions", type=int, default=None, metavar="N",
                   dest="max_sessions",
                   help="Evaluate only first N sessions (smoke-test).")
    p.add_argument("--seed",     type=int, default=0)
    p.add_argument("--output-csv",  default=None, dest="output_csv")
    p.add_argument("--output-fig1", default=None, dest="output_fig1",
                   help="Path for accuracy figure (δ₁ + IR).")
    p.add_argument("--output-fig2", default=None, dest="output_fig2",
                   help="Path for error figure (MAE, RMSE, L3DE).")
    p.add_argument("--show", action="store_true",
                   help="Display figures interactively after saving.")
    p.add_argument("--no-bands", action="store_true", dest="no_bands",
                   help="Disable ±1 std shaded bands around each line.")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = _parse_args(argv)
    rng  = np.random.default_rng(args.seed)

    root     = Path(args.root)
    out_csv  = Path(args.output_csv)  if args.output_csv  else root / "results" / "metric_sensitivity.csv"
    out_fig1 = Path(args.output_fig1) if args.output_fig1 else root / "results" / "sensitivity_accuracy.png"
    out_fig2 = Path(args.output_fig2) if args.output_fig2 else root / "results" / "sensitivity_error.png"

    dataset  = Dataset.from_root(root)
    sessions = list(dataset)

    if args.split is not None:
        import csv as _csv
        with open(args.split) as f:
            keep = {row["session_id"] for row in _csv.DictReader(f)}
        sessions = [s for s in sessions
                    if getattr(s, "_stem_suffix", str(s)) in keep]

    if args.max_sessions is not None:
        sessions = sessions[:args.max_sessions]

    n = len(sessions)
    print(f"Sessions : {n}")
    print(f"Camera   : {args.camera}")
    print()

    all_rows: List[Dict] = []
    for i, session in enumerate(sessions):
        sid = getattr(session, "_stem_suffix", str(session))
        print(f"  [{i+1:>{len(str(n))}}/{n}] {sid}")
        try:
            rows = _run_session(session, args.camera, rng)
            all_rows.extend(rows)
        except Exception:
            print(f"  [ERROR] {sid}:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

    if not all_rows:
        print("No results — check dataset root.", file=sys.stderr)
        sys.exit(1)

    # --- CSV ---
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        # map internal keys → CSV field names
        _key_map = {
            "delta1": "delta1", "IR@1mm": "ir_1mm", "IR@5mm": "ir_5mm",
            "IR@10mm": "ir_10mm", "rmse_cm": "rmse_cm",
            "mae_cm": "mae_cm", "l3de_cm": "l3de_cm",
        }
        for row in all_rows:
            out = {k: row.get(k, float("nan")) for k in ["session_id", "perturbation", "param_display"]}
            for src, dst in _key_map.items():
                out[dst] = row.get(src, float("nan"))
            writer.writerow(out)
    print(f"\nCSV saved → {out_csv}  ({len(all_rows)} rows)")

    agg = _aggregate(all_rows)

    bands = not args.no_bands
    _make_figure(
        agg, _FIG1_METRICS, n,
        y_label="Metric value  [0 – 1]",
        output_path=out_fig1,
        show=False,
        share_y=True,
        shaded_bands=bands,
    )
    _make_figure(
        agg, _FIG2_METRICS, n,
        y_label="Error (cm)",
        output_path=out_fig2,
        show=args.show,
        share_y=False,
        shaded_bands=bands,
    )


if __name__ == "__main__":
    main()
