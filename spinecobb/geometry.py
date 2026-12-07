"""Cobb-angle geometry on vertebra corner landmarks.

Input everywhere is a float array (N, 4, 2) of corners ordered
[top-left, top-right, bottom-left, bottom-right], (x, y) in image pixels,
vertebrae top -> bottom (see spinecobb.types).

Two measurements are produced:

* ``measure_curves``: the clinical Cobb method. Each vertebra gets a signed
  endplate tilt; the tilt profile down the spine is reduced to its significant
  turning points (extremes); every stretch between two consecutive extremes is
  one curve, measured between the superior endplate of the upper end vertebra
  and the inferior endplate of the lower end vertebra.
* ``aasce_cobb_angles``: a clean re-implementation of the official AASCE-2019
  challenge formula (cobb_evaluate.py of the upstream project, see THIRD_PARTY_NOTICES.md),
  kept for comparison with published benchmarks and dataset labels.

Sign convention for tilts: degrees in (-90, 90], positive when the image-right
end of the endplate is lower in the image (y grows downwards).
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .types import BL, BR, TL, TR, CobbResult, Curve, Line

# Apex index 0..10 (T1..T11) -> thoracic, 11..16 (T12..L5) -> lumbar on a
# 17-vertebra spine. For other N we compare the relative position with the
# same boundary (halfway between index 10 and 11 out of 16).
_THORACIC_REL_LIMIT = 10.5 / 16.0
# Tilts within this many degrees of the extreme are treated as ties when
# choosing an end vertebra; ties resolve towards the curve's interior.
_END_TIE_TOL_DEG = 0.5


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _wrap_line_angle(deg: np.ndarray) -> np.ndarray:
    """Map an angle of an undirected line into (-90, 90]."""
    out = (np.asarray(deg, dtype=np.float64) + 90.0) % 180.0 - 90.0
    out = np.where(out == -90.0, 90.0, out)
    return out


def _segment_tilt(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    d = np.asarray(q, dtype=np.float64) - np.asarray(p, dtype=np.float64)
    return _wrap_line_angle(np.degrees(np.arctan2(d[..., 1], d[..., 0])))


def endplate_tilts(landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (superior, inferior) endplate tilts in degrees, each shape (N,)."""
    lm = np.asarray(landmarks, dtype=np.float64).reshape(-1, 4, 2)
    sup = _segment_tilt(lm[:, TL], lm[:, TR])
    inf = _segment_tilt(lm[:, BL], lm[:, BR])
    return sup, inf


def vertebra_centres(landmarks: np.ndarray) -> np.ndarray:
    lm = np.asarray(landmarks, dtype=np.float64).reshape(-1, 4, 2)
    return lm.mean(axis=1)


def angle_between_lines(line_a: Sequence[Sequence[float]], line_b: Sequence[Sequence[float]]) -> float:
    """Angle in degrees, in [0, 180), between two lines given as point pairs.

    Each line is treated as undirected and oriented image-left -> image-right,
    so two endplate lines give the Cobb angle directly, including severe curves
    above 90 degrees.
    """
    ta = float(_segment_tilt(np.asarray(line_a[0], float), np.asarray(line_a[1], float)))
    tb = float(_segment_tilt(np.asarray(line_b[0], float), np.asarray(line_b[1], float)))
    return abs(ta - tb)


def region_for_apex(apex: int, n: int) -> str:
    if n <= 1:
        return "thoracic"
    rel = apex / float(n - 1)
    return "thoracic" if rel < _THORACIC_REL_LIMIT else "lumbar"


# --------------------------------------------------------------------------
# Turning points of the tilt profile
# --------------------------------------------------------------------------
def _smooth(v: np.ndarray) -> np.ndarray:
    if len(v) < 3:
        return v.copy()
    padded = np.concatenate([[v[0]], v, [v[-1]]])
    return 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]


def _drop_monotone(v: np.ndarray, piv: List[int]) -> List[int]:
    changed = True
    while changed and len(piv) > 2:
        changed = False
        out = [piv[0]]
        for k in range(1, len(piv) - 1):
            a, b, c = v[out[-1]], v[piv[k]], v[piv[k + 1]]
            if (a <= b <= c) or (a >= b >= c):
                changed = True
                continue
            out.append(piv[k])
        out.append(piv[-1])
        piv = out
    return piv


def turning_points(profile: np.ndarray, prominence_deg: float) -> List[int]:
    """Indices of the significant alternating extremes of ``profile``.

    Starts from every local extreme (plus both ends) and repeatedly removes the
    smallest swing while it is below ``prominence_deg``: an interior swing
    removes both of its pivots (merging the neighbouring stretches), a swing at
    either end removes the end pivot. The result alternates max/min.
    """
    v = np.asarray(profile, dtype=np.float64)
    n = len(v)
    if n == 0:
        return []
    if n == 1:
        return [0]
    piv = _drop_monotone(v, list(range(n)))
    while len(piv) > 2:
        swings = np.abs(np.diff(v[piv]))
        k = int(np.argmin(swings))
        if swings[k] >= prominence_deg:
            break
        if k == 0:
            del piv[0]
        elif k == len(piv) - 2:
            del piv[-1]
        else:
            del piv[k:k + 2]
        piv = _drop_monotone(v, piv)
    return piv


def _pick_end(values: np.ndarray, lo: int, hi: int, sign: float, prefer_high: bool) -> int:
    """Most extreme index of sign*values in [lo, hi]; near-ties go to the high
    index when prefer_high else to the low index."""
    idx = np.arange(lo, hi + 1)
    s = sign * values[lo:hi + 1]
    best = s.max()
    cand = idx[s >= best - _END_TIE_TOL_DEG]
    return int(cand.max() if prefer_high else cand.min())


# --------------------------------------------------------------------------
# Clinical Cobb measurement
# --------------------------------------------------------------------------
def _point(p: np.ndarray) -> Tuple[float, float]:
    return (float(p[0]), float(p[1]))


def _make_curve(lm: np.ndarray, sup: np.ndarray, inf: np.ndarray, u: int, l: int) -> Curve:
    n = lm.shape[0]
    angle = abs(float(sup[u]) - float(inf[l]))
    centres = lm.mean(axis=1)
    a, b = centres[u], centres[l]
    d = b - a
    norm = math.hypot(float(d[0]), float(d[1])) or 1.0
    idx = np.arange(u, l + 1)
    rel = centres[idx] - a
    cross = (d[0] * rel[:, 1] - d[1] * rel[:, 0]) / norm  # >0: image-left of the u->l line
    k = int(np.argmax(np.abs(cross)))
    apex = int(idx[k])
    # cross < 0 means the apex lies to image-right of the chord (d points downwards).
    convex = "right" if cross[k] < 0 else "left"
    upper_line: Line = (_point(lm[u, TL]), _point(lm[u, TR]))
    lower_line: Line = (_point(lm[l, BL]), _point(lm[l, BR]))
    return Curve(
        angle_deg=angle,
        upper_end=int(u),
        lower_end=int(l),
        apex=apex,
        convex_side=convex,
        region=region_for_apex(apex, n),
        upper_line=upper_line,
        lower_line=lower_line,
    )


def find_curves(landmarks: np.ndarray, min_curve_deg: float = 5.0,
                prominence_deg: Optional[float] = None) -> List[Curve]:
    """All curves with Cobb angle >= ``min_curve_deg``, top -> bottom."""
    lm = np.asarray(landmarks, dtype=np.float64).reshape(-1, 4, 2)
    n = lm.shape[0]
    if n < 2:
        return []
    if prominence_deg is None:
        prominence_deg = max(2.0, 0.75 * float(min_curve_deg))
    sup, inf = endplate_tilts(lm)
    vt = 0.5 * (sup + inf)          # vertebra-level tilt: averages 8 corner positions
    piv = turning_points(_smooth(vt), prominence_deg)
    curves: List[Curve] = []
    for k in range(len(piv) - 1):
        p0, p1 = piv[k], piv[k + 1]
        if p1 <= p0:
            continue
        # Direction: +1 when tilt decreases from the upper to the lower end.
        sign = 1.0 if vt[p0] >= vt[p1] else -1.0
        lo_u = piv[k - 1] + 1 if k > 0 else 0
        hi_l = piv[k + 2] - 1 if k + 2 < len(piv) else n - 1
        u = _pick_end(vt, lo_u, p1 - 1, sign, prefer_high=True)
        l = _pick_end(vt, p0 + 1, hi_l, -sign, prefer_high=False)
        if u >= l:
            u, l = p0, p1
        c = _make_curve(lm, sup, inf, u, l)
        if c.angle_deg >= min_curve_deg:
            curves.append(c)
    return curves


def measure_curves(landmarks: np.ndarray, min_curve_deg: float = 5.0,
                   image_height: Optional[float] = None) -> CobbResult:
    """Clinical Cobb measurement of every curve plus the AASCE reference angles.

    ``image_height`` is only used by the AASCE formula (its S-curve branch
    compares vertebra positions with the image height). When omitted, the
    spine's own vertical extent stands in for it; see ``aasce_cobb_angles``.
    """
    lm = np.asarray(landmarks, dtype=np.float64).reshape(-1, 4, 2)
    n = lm.shape[0]
    if n == 0:
        return CobbResult()
    sup, inf = endplate_tilts(lm)
    tilts = np.stack([sup, inf], axis=1).reshape(-1).astype(np.float32)
    curves = find_curves(lm, min_curve_deg=min_curve_deg)
    thor = [c for c in curves if c.region == "thoracic"]
    lumb = [c for c in curves if c.region == "lumbar"]
    upper = max(thor, key=lambda c: c.angle_deg) if thor else None
    lower = max(lumb, key=lambda c: c.angle_deg) if lumb else None
    aasce = aasce_cobb_angles(lm, image_height=image_height) if n >= 2 else np.zeros(3, np.float32)
    return CobbResult(curves=curves, upper=upper, lower=lower,
                      aasce_angles=aasce.astype(np.float32), tilts_deg=tilts)


# --------------------------------------------------------------------------
# AASCE-2019 official formula
# --------------------------------------------------------------------------
def _safe_den(x: float) -> float:
    return x if abs(x) > 1e-9 else (1e-9 if x >= 0 else -1e-9)


def _aasce_is_s(mid_p_v: np.ndarray) -> bool:
    """S-shape test of the official code: does the endplate-midpoint centreline
    (all but the last two points) cross the chord from the first to the last
    point? Implemented as in the reference: the sign pattern of
    (y_i - y_end)/(y_0 - y_end) - (x_i - x_end)/(x_0 - x_end)."""
    num = mid_p_v.shape[0]
    if num < 3:
        return False
    last = mid_p_v[num - 1]
    first = mid_p_v[0]
    dy = _safe_den(float(first[1] - last[1]))
    dx = _safe_den(float(first[0] - last[0]))
    ll = (mid_p_v[:num - 2, 1] - last[1]) / dy - (mid_p_v[:num - 2, 0] - last[0]) / dx
    a = float(np.sum(ll)) ** 2          # == sum(sum(ll ll^T))
    b = float(np.sum(np.abs(ll))) ** 2  # == sum(sum(|ll ll^T|))
    return not abs(a - b) < 1e-4


def aasce_cobb_angles(landmarks: np.ndarray, image_height: Optional[float] = None) -> np.ndarray:
    """Official AASCE-2019 Cobb formula, returning float32 [a1, a2, a3] degrees.

    a1 is the largest angle between any two vertebra mid-lines (the main curve).
    a2/a3 follow the reference code exactly, including its S-shape branch: for
    an S-shaped spine whose main curve lies in the upper half of the image they
    are the proximal-thoracic and thoracolumbar/lumbar angles; otherwise the
    reference's alternative branch. For a non-S spine a2/a3 are the angles of
    the main curve's end vertebrae to the first/last vertebra. The order is the
    reference's return order, which is what the dataset's angle labels use.

    Deviations from the reference, both only for degenerate input:
    * ``image_height`` is needed by the S branch; if None, ``y_min + y_max`` of
      the landmarks is used, i.e. "upper half" means upper half of the spine.
    * a zero denominator in the S test (perfectly vertical chord) is replaced by
      a tiny epsilon instead of producing NaN.
    """
    pts = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
    num_pts = pts.shape[0]
    nv = num_pts // 4
    if nv < 2:
        return np.zeros(3, dtype=np.float32)
    vnum = nv - 1
    if image_height is None:
        h2 = float(pts[:, 1].min() + pts[:, 1].max())
    else:
        h2 = float(image_height)

    mid_p_v = (pts[0::2] + pts[1::2]) / 2.0                     # endplate midpoints, 2N
    left = (pts[0::4] + pts[2::4]) / 2.0                         # (TL+BL)/2
    right = (pts[1::4] + pts[3::4]) / 2.0                        # (TR+BR)/2
    vec_m = right - left                                         # vertebra mid-lines, N
    dot_v = vec_m @ vec_m.T
    mod = np.sqrt(np.sum(vec_m ** 2, axis=1))[:, None]
    mod_v = mod @ mod.T
    mod_v = np.where(mod_v == 0, 1e-12, mod_v)
    angles = np.arccos(np.clip(dot_v / mod_v, 0.0, 1.0))        # N x N radians
    pos1 = np.argmax(angles, axis=1)
    maxt = np.max(angles, axis=1)
    pos2 = int(np.argmax(maxt))
    a1 = float(np.max(maxt))
    if not _aasce_is_s(mid_p_v):
        a2 = float(angles[0, pos2])
        a3 = float(angles[vnum, pos1[pos2]])
    else:
        if (mid_p_v[pos2 * 2, 1] + mid_p_v[pos1[pos2] * 2, 1]) < h2:
            a2 = float(np.max(angles[pos2, :pos2 + 1]))
            a3 = float(np.max(angles[pos1[pos2], pos1[pos2]:vnum + 1]))
        else:
            row = angles[pos2, :pos2 + 1]
            a2 = float(np.max(row))
            pos1_1 = int(np.argmax(row))
            a3 = float(np.max(angles[pos1_1, :pos1_1 + 1]))
    return np.degrees(np.array([a1, a2, a3])).astype(np.float32)


# --------------------------------------------------------------------------
# Synthetic spines (tests, demos, smoke checks)
# --------------------------------------------------------------------------
def tilt_profile(knots: Sequence[Tuple[float, float]], n: int = 17) -> np.ndarray:
    """Piecewise-linear vertebra tilt profile from (index, tilt_deg) knots."""
    xs = [float(k[0]) for k in knots]
    ys = [float(k[1]) for k in knots]
    return np.interp(np.arange(n, dtype=np.float64), xs, ys)


def synthetic_spine(tilts_deg: Sequence[float], top_centre: Tuple[float, float] = (500.0, 150.0),
                    width: float = 60.0, height: float = 40.0, disc: float = 12.0,
                    growth: float = 0.5) -> np.ndarray:
    """Rectangular vertebrae whose endplates have exactly the given tilts.

    A linear tilt profile over a stretch makes the centreline a circular arc,
    so the true Cobb angle between two vertebrae is the tilt difference.
    Width and height grow by ``growth`` (fraction) from the first to the last.
    Returns float32 (N, 4, 2) in contract corner order.
    """
    th = np.radians(np.asarray(tilts_deg, dtype=np.float64))
    n = len(th)
    f = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(1)
    ws = width * (1.0 + growth * f)
    hs = height * (1.0 + growth * f)
    centres = np.zeros((n, 2))
    centres[0] = top_centre
    for i in range(1, n):
        step = 0.5 * (hs[i - 1] + hs[i]) + disc
        t = 0.5 * (th[i - 1] + th[i])
        centres[i] = centres[i - 1] + step * np.array([-math.sin(t), math.cos(t)])
    out = np.zeros((n, 4, 2))
    for i in range(n):
        ex = np.array([math.cos(th[i]), math.sin(th[i])])
        ey = np.array([-math.sin(th[i]), math.cos(th[i])])
        c, hw, hh = centres[i], ws[i] / 2.0, hs[i] / 2.0
        out[i, TL] = c - hw * ex - hh * ey
        out[i, TR] = c + hw * ex - hh * ey
        out[i, BL] = c - hw * ex + hh * ey
        out[i, BR] = c + hw * ex + hh * ey
    return out.astype(np.float32)


def mirror_landmarks(landmarks: np.ndarray, image_width: float) -> np.ndarray:
    """Mirror horizontally (x -> W - 1 - x) and restore contract corner order."""
    lm = np.asarray(landmarks, dtype=np.float64).copy()
    lm[..., 0] = (image_width - 1.0) - lm[..., 0]
    lm = lm[:, [TR, TL, BR, BL], :]
    return lm.astype(np.float32)
