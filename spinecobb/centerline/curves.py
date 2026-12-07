"""Cobb-equivalent curve measurement on a spine centreline. NumPy/SciPy only.

A centreline is an (M, 2) array of (x, y) points, top (T1) -> bottom (L5), in
any pixel frame. The angle maths:

1. resample the polyline to ``n_samples`` points evenly spaced in arc length;
2. smooth x(s), y(s) with a Gaussian whose sigma is a fixed fraction of the
   spine length (scale invariant); the ends are padded by odd reflection
   (linear extrapolation) so the end tangents are not pulled to vertical;
3. tangent angle theta(s) = atan2(dx/ds, dy/ds) in degrees (0 = vertical,
   positive when the spine runs towards image-right going down);
4. turning points of theta(s) with ``spinecobb.geometry.turning_points``;
5. each stretch between consecutive turning points is one curve whose angle is
   |theta(end) - theta(start)|: the centreline equivalent of a Cobb angle.

The apex of a curve is the centreline point farthest from the chord between
its two ends; the curve is "thoracic" when the apex lies above
``boundary_frac`` of the T1-top -> L5-bottom arc length, else "lumbar".
The default boundary is the mean T11/T12 position on the AASCE train labels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from spinecobb.geometry import turning_points
from spinecobb.types import BL, BR, TL, TR

# Calibrated on the AASCE train split only (449 ground-truth spines):
# * boundary: mean arc-length fraction of the T11/T12 disc midpoint, 0.572
#   (median 0.570, std 0.017), the centreline analogue of geometry.py's
#   apex-index-10.5 rule;
# * smoothing / prominence: grid search minimising |centreline - measure_curves|
#   on ground-truth centrelines (Gaussian sigma 0.06 of spine length,
#   prominence 4 deg; Savitzky-Golay derivatives were worse at the ends).
DEFAULT_BOUNDARY_FRAC = 0.572
DEFAULT_WINDOW_FRAC = 0.06  # Gaussian sigma as a fraction of spine length
DEFAULT_PROMINENCE_DEG = 4.0
DEFAULT_MIN_CURVE_DEG = 5.0
N_SAMPLES = 201


@dataclass
class CenterlineCurve:
    angle_deg: float
    region: str  # "thoracic" | "lumbar"
    convex_side: str  # "left" | "right" in image coordinates
    top_xy: Tuple[float, float]
    bottom_xy: Tuple[float, float]
    apex_xy: Tuple[float, float]


@dataclass
class CenterlineResult:
    points: np.ndarray  # (M, 2) float32 centreline, original pixels, top -> bottom
    curves: List[CenterlineCurve] = field(default_factory=list)
    upper: Optional[CenterlineCurve] = None  # largest thoracic curve
    lower: Optional[CenterlineCurve] = None  # largest lumbar curve
    quality: float = 0.0  # 0..1
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Centreline from landmarks (ground truth, training targets)
# --------------------------------------------------------------------------
def centerline_from_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """(N,4,2) corners -> (3N,2) centreline: superior-endplate midpoint,
    vertebra centre and inferior-endplate midpoint of every vertebra."""
    lm = np.asarray(landmarks, dtype=np.float64).reshape(-1, 4, 2)
    sup = 0.5 * (lm[:, TL] + lm[:, TR])
    inf = 0.5 * (lm[:, BL] + lm[:, BR])
    cen = lm.mean(axis=1)
    return np.stack([sup, cen, inf], axis=1).reshape(-1, 2)


def boundary_fraction_from_landmarks(landmarks: np.ndarray, upper_index: int = 10) -> float:
    """Arc-length fraction (T1 top = 0, L5 bottom = 1) of the midpoint between
    the centres of vertebra ``upper_index`` and ``upper_index + 1`` (T11/T12)."""
    lm = np.asarray(landmarks, dtype=np.float64).reshape(-1, 4, 2)
    pts = centerline_from_landmarks(lm)
    s = _arclength(pts)
    # the disc midpoint lies between the inferior-endplate midpoint of the upper
    # vertebra and the superior-endplate midpoint of the next one
    i_inf = 3 * upper_index + 2
    s_target = s[i_inf] + 0.5 * float(np.linalg.norm(pts[i_inf + 1] - pts[i_inf]))
    return float(s_target / max(s[-1], 1e-9))


# --------------------------------------------------------------------------
# Profile
# --------------------------------------------------------------------------
def _arclength(pts: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def resample(points: np.ndarray, n: int = N_SAMPLES) -> Tuple[np.ndarray, np.ndarray]:
    """Even arc-length resampling -> (n,2) points and (n,) arc length."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9])
    pts = pts[keep]
    if len(pts) < 2:
        raise ValueError("centreline needs at least 2 distinct points")
    s = _arclength(pts)
    t = np.linspace(0.0, s[-1], n)
    out = np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)
    return out, t


def _odd_pad(v: np.ndarray, pad: int) -> np.ndarray:
    pad = min(pad, len(v) - 1)
    lo = 2.0 * v[0] - v[1:pad + 1][::-1]
    hi = 2.0 * v[-1] - v[-pad - 1:-1][::-1]
    return np.concatenate([lo, v, hi]), pad


def tangent_profile(points: np.ndarray, window_frac: float = DEFAULT_WINDOW_FRAC,
                    n: int = N_SAMPLES) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (resampled points (n,2), smoothed points (n,2), theta_deg (n,)).

    ``window_frac`` is the Gaussian sigma as a fraction of the spine length.
    """
    pts, _ = resample(points, n)
    sig = max(0.5, float(window_frac) * (n - 1))
    sm = np.empty_like(pts)
    for j in range(2):
        v, pad = _odd_pad(pts[:, j], int(np.ceil(4 * sig)))
        sm[:, j] = gaussian_filter1d(v, sig, mode="nearest")[pad:pad + n]
    theta = np.degrees(np.arctan2(np.gradient(sm[:, 0]), np.gradient(sm[:, 1])))
    return pts, sm, theta


# --------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------
def _xy(p: np.ndarray) -> Tuple[float, float]:
    return (float(p[0]), float(p[1]))


def measure_centerline(points: np.ndarray,
                       min_curve_deg: float = DEFAULT_MIN_CURVE_DEG,
                       prominence_deg: float = DEFAULT_PROMINENCE_DEG,
                       window_frac: float = DEFAULT_WINDOW_FRAC,
                       boundary_frac: float = DEFAULT_BOUNDARY_FRAC,
                       n: int = N_SAMPLES) -> Tuple[List[CenterlineCurve], Optional[CenterlineCurve],
                                                    Optional[CenterlineCurve], dict]:
    """Curves on a centreline -> (curves, upper, lower, diagnostics)."""
    pts, sm, theta = tangent_profile(points, window_frac=window_frac, n=n)
    piv = turning_points(theta, prominence_deg)
    curves: List[CenterlineCurve] = []
    for k in range(len(piv) - 1):
        p0, p1 = int(piv[k]), int(piv[k + 1])
        if p1 <= p0:
            continue
        angle = abs(float(theta[p1] - theta[p0]))
        if angle < min_curve_deg:
            continue
        a, b = sm[p0], sm[p1]
        d = b - a
        norm = math.hypot(float(d[0]), float(d[1])) or 1.0
        rel = sm[p0:p1 + 1] - a
        cross = (d[0] * rel[:, 1] - d[1] * rel[:, 0]) / norm
        j = int(np.argmax(np.abs(cross)))
        apex = p0 + j
        convex = "right" if cross[j] < 0 else "left"
        frac = apex / float(n - 1)
        region = "thoracic" if frac < boundary_frac else "lumbar"
        curves.append(CenterlineCurve(angle_deg=angle, region=region, convex_side=convex,
                                      top_xy=_xy(sm[p0]), bottom_xy=_xy(sm[p1]), apex_xy=_xy(sm[apex])))
    thor = [c for c in curves if c.region == "thoracic"]
    lumb = [c for c in curves if c.region == "lumbar"]
    upper = max(thor, key=lambda c: c.angle_deg) if thor else None
    lower = max(lumb, key=lambda c: c.angle_deg) if lumb else None
    diag = {"n_turning_points": float(len(piv)),
            "theta_range_deg": float(theta.max() - theta.min()),
            "length_px": float(_arclength(pts)[-1])}
    return curves, upper, lower, diag
