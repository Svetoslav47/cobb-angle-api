"""Straighten-then-detect (experimental, off by default).

Severe curves on small whole-torso films defeat the landmark detector (method
1): it was trained on tightly framed AASCE images where vertebrae are roughly
upright, so strongly tilted vertebrae around a 60-100 degree bend are drawn
nearly level, misplaced, or skipped. This module

1. decodes a spine centreline from the centreline network output (method 2)
   *across* spine-region fragments (``chained_centerline``; the stock decoder
   keeps only the largest fragment, which on blurry films is often half the
   spine);
2. resamples the image along that centreline into a straight strip framed like
   the detector's training data (``StraightenMap``), so that every vertebra
   appears roughly upright;
3. maps the detector's corners from the strip back to original pixels with the
   same map, so angles are measured in the original image. Curvature the
   centreline missed (smoothing, under-estimation) remains as a mild residual
   tilt in the strip, which the detector measures, so the two add up.

NumPy / cv2 / SciPy only (no torch), so it works with the ONNX backend.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .centerline import codec as cl_codec


# --------------------------------------------------------------------------
# 1. Centreline across fragments
# --------------------------------------------------------------------------
def chained_centerline(prob: np.ndarray, orig_hw: Tuple[int, int], band_thr: float = 0.5,
                       peak_thr: float = 0.2, min_frac_of_largest: float = 0.04,
                       max_gap_frac: float = 0.12, max_dx_frac: float = 0.12,
                       win: int = 3, max_dx: int = 3, smooth_cost: float = 0.15) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
    """Centreline (original pixels, top -> bottom) through the largest spine-region
    component plus the components stacked above / below it.

    A component joins the chain when it is not tiny (``min_frac_of_largest`` of
    the largest area), its vertical gap to the chain is below ``max_gap_frac``
    of the network height and its centreline end is within ``max_dx_frac`` of
    the network width of the chain's end. Rows between fragments are bridged
    by the centreline channel's own peak where it is strong enough, otherwise
    by linear interpolation.
    """
    band, line = np.asarray(prob[0]), np.asarray(prob[1])
    H, W = band.shape
    diag: Dict[str, float] = {"n_components": 0.0, "n_chained": 0.0, "chain_frac": 0.0}
    n, lab, stats, _ = cv2.connectedComponentsWithStats((band > band_thr).astype(np.uint8), connectivity=8)
    if n <= 1:
        return None, diag
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    big = int(np.argmax(areas)) + 1
    keep = [i + 1 for i in range(n - 1) if areas[i] >= min_frac_of_largest * areas.max()]
    diag["n_components"] = float(len(keep))

    def rows_of(c):
        top = stats[c, cv2.CC_STAT_TOP]
        return int(top), int(top + stats[c, cv2.CC_STAT_HEIGHT] - 1)

    def peak_x(mask, y):
        row = np.where(mask[y], line[y], 0.0)
        k = int(np.argmax(row))
        if row[k] < peak_thr:
            return None, 0.0
        a, b = max(0, k - win), min(W, k + win + 1)
        wt = row[a:b].astype(np.float64)
        return float((wt * np.arange(a, b)).sum() / max(wt.sum(), 1e-9)), float(row[k])

    def end_x(c, which):
        m = cv2.dilate((lab == c).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        y0, y1 = rows_of(c)
        ys = range(y0, y1 + 1) if which == "top" else range(y1, y0 - 1, -1)
        for y in ys:
            x, _ = peak_x(m, y)
            if x is not None:
                return x
        return None

    chain = [big]
    used = {big}
    for direction in ("up", "down"):
        while True:
            cy0 = min(rows_of(c)[0] for c in chain)
            cy1 = max(rows_of(c)[1] for c in chain)
            best, best_gap = None, None
            for c in keep:
                if c in used:
                    continue
                y0, y1 = rows_of(c)
                if direction == "up" and y1 < cy0 + 3:
                    gap = cy0 - y1
                elif direction == "down" and y0 > cy1 - 3:
                    gap = y0 - cy1
                else:
                    continue
                if gap > max_gap_frac * H:
                    continue
                ref = min(chain, key=lambda q: rows_of(q)[0]) if direction == "up" else \
                    max(chain, key=lambda q: rows_of(q)[1])
                xa = end_x(ref, "top" if direction == "up" else "bottom")
                xb = end_x(c, "bottom" if direction == "up" else "top")
                if xa is None or xb is None or abs(xa - xb) > max_dx_frac * W + 0.5 * max(gap, 0):
                    continue
                if best is None or gap < best_gap:
                    best, best_gap = c, gap
            if best is None:
                break
            chain.append(best)
            used.add(best)
    mask = np.isin(lab, chain)
    dil = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    rows = np.where(mask.any(axis=1))[0]
    y0, y1 = int(rows[0]), int(rows[-1])
    # Most probable smooth path through the centreline channel (dynamic
    # programming, one x per row): emission -log(line), transition
    # ``smooth_cost * dx^2`` with |dx| <= ``max_dx`` px per row. Allowed area:
    # the chained fragments (dilated) and, in rows between fragments, a band
    # around the neighbouring fragments' x range. Unlike a per-row argmax this
    # does not jump sideways on broad, weak responses (blurry segments).
    allowed = dil.copy()
    xs_lo = np.where(mask.any(axis=0))[0]
    gap_lo, gap_hi = max(0, int(xs_lo[0]) - 8), min(W, int(xs_lo[-1]) + 9)
    for y in range(y0, y1 + 1):
        if not mask[y].any():
            allowed[y, gap_lo:gap_hi] = True
    R = y1 - y0 + 1
    em = -np.log(np.clip(np.where(allowed[y0:y1 + 1], line[y0:y1 + 1], 0.0), 0.02, 1.0)).astype(np.float64)
    em[~allowed[y0:y1 + 1]] = 1e3
    shifts = np.arange(-max_dx, max_dx + 1)
    trans = smooth_cost * shifts.astype(np.float64) ** 2
    acc = em[0].copy()
    back = np.zeros((R, W), np.int16)
    for r in range(1, R):
        cand = np.full((len(shifts), W), np.inf)
        for j, dx in enumerate(shifts):
            # predecessor x' = x - dx
            if dx >= 0:
                cand[j, dx:] = acc[:W - dx] + trans[j]
            else:
                cand[j, :W + dx] = acc[-dx:] + trans[j]
        k = np.argmin(cand, axis=0)
        acc = cand[k, np.arange(W)] + em[r]
        back[r] = shifts[k]
    path = np.zeros(R, np.int64)
    path[-1] = int(np.argmin(acc))
    for r in range(R - 1, 0, -1):
        path[r - 1] = path[r] - int(back[r, path[r]])
    xs, ys, pk = [], [], []
    for r in range(R):
        y = y0 + r
        k = int(path[r])
        a_, b_ = max(0, k - win), min(W, k + win + 1)
        row = np.where(allowed[y, a_:b_], line[y, a_:b_], 0.0).astype(np.float64)
        x = float((row * np.arange(a_, b_)).sum() / row.sum()) if row.sum() > 1e-6 else float(k)
        xs.append(x)
        ys.append(float(y))
        pk.append(float(line[y, k]))
    pk_a = np.asarray(pk)
    valid = pk_a >= peak_thr
    if valid.sum() < 10:
        return None, diag
    end_thr = max(peak_thr, 0.5 * float(np.median(pk_a[valid])))
    strong = np.where(pk_a >= end_thr)[0]
    i0, i1 = int(strong[0]), int(strong[-1])
    yy = np.asarray(ys[i0:i1 + 1])
    xx = np.asarray(xs[i0:i1 + 1])
    diag["row_coverage"] = float(valid[i0:i1 + 1].mean())
    diag["n_chained"] = float(len(chain))
    diag["chain_frac"] = float(len(yy)) / H
    pts = cl_codec.to_orig(np.stack([xx, yy], axis=1), orig_hw)
    return pts, diag


# --------------------------------------------------------------------------
# 2. Straightening map
# --------------------------------------------------------------------------
@dataclass
class StraightenMap:
    mapx: np.ndarray          # (Hs, Ws) float32: strip pixel -> original x
    mapy: np.ndarray
    length: float             # centreline arc length, original pixels
    info: Dict[str, float] = field(default_factory=dict)

    def to_original(self, pts: np.ndarray) -> np.ndarray:
        """Strip pixel coordinates (..., 2) -> original pixels (bilinear on the map)."""
        p = np.asarray(pts, np.float32)
        flat = p.reshape(-1, 1, 2)
        fx = np.ascontiguousarray(flat[..., 0])
        fy = np.ascontiguousarray(flat[..., 1])
        ox = cv2.remap(self.mapx, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        oy = cv2.remap(self.mapy, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # beyond the strip edges: continue linearly using the border gradient
        return np.stack([ox.reshape(-1), oy.reshape(-1)], axis=1).reshape(p.shape).astype(np.float32)


def _smooth_centerline(points: np.ndarray, n: int, sigma_frac: float) -> Tuple[np.ndarray, np.ndarray, float]:
    from .centerline.curves import resample
    pts, s = resample(points, n)
    sig = max(0.5, sigma_frac * (n - 1))
    sm = np.empty_like(pts)
    for j in range(2):
        v = pts[:, j]
        pad = min(int(np.ceil(4 * sig)), n - 1)
        lo = 2.0 * v[0] - v[1:pad + 1][::-1]
        hi = 2.0 * v[-1] - v[-pad - 1:-1][::-1]
        vv = np.concatenate([lo, v, hi])
        sm[:, j] = gaussian_filter1d(vv, sig, mode="nearest")[pad:pad + n]
    return sm, s, float(s[-1])


def build_map(points: np.ndarray, image_hw: Tuple[int, int], out_h: int = 1024,
              half_width_frac: float = 0.24, top_frac: float = 0.06, bottom_frac: float = 0.12,
              sigma_frac: float = 0.05, n: int = 401) -> StraightenMap:
    """Strip whose vertical axis is arc length along the smoothed centreline and
    whose horizontal axis is the signed normal offset. Margins are fractions of
    the centreline length L; the strip is ``out_h`` px tall and
    ``2 * half_width_frac * L`` scaled accordingly wide."""
    sm, s, L = _smooth_centerline(points, n, sigma_frac)
    d = np.gradient(sm, axis=0)
    t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)       # unit tangent (down the spine)
    nrm = np.stack([t[:, 1], -t[:, 0]], axis=1)                              # unit normal (towards image-right)
    s_lo, s_hi = -top_frac * L, L * (1.0 + bottom_frac)
    total = s_hi - s_lo
    scale = total / float(out_h)                                             # original px per strip px
    half_w = half_width_frac * L
    out_w = int(round(2 * half_w / scale))
    out_w = max(64, out_w + (out_w % 2))
    v = s_lo + (np.arange(out_h, dtype=np.float64) + 0.5) * scale            # arc length per strip row
    u = (np.arange(out_w, dtype=np.float64) + 0.5 - out_w / 2.0) * scale     # normal offset per strip column
    vc = np.clip(v, 0.0, L)
    cx, cy = np.interp(vc, s, sm[:, 0]), np.interp(vc, s, sm[:, 1])
    tx, ty = np.interp(vc, s, t[:, 0]), np.interp(vc, s, t[:, 1])
    tn = np.hypot(tx, ty)
    tx, ty = tx / tn, ty / tn
    nx, ny = ty, -tx
    ext = v - vc                                                             # beyond the ends: straight on
    cx, cy = cx + ext * tx, cy + ext * ty
    mapx = (cx[:, None] + u[None, :] * nx[:, None]).astype(np.float32)
    mapy = (cy[:, None] + u[None, :] * ny[:, None]).astype(np.float32)
    # fold check: curvature radius vs half width
    ang = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    kappa = np.abs(np.gradient(ang, s))
    info = {"length": L, "scale": scale, "s_lo": s_lo, "out_w": float(out_w), "out_h": float(out_h),
            "max_curvature_x_halfwidth": float(kappa.max() * half_w),
            "tangent_range_deg": float(np.degrees(ang.max() - ang.min()))}
    return StraightenMap(mapx=mapx, mapy=mapy, length=L, info=info)


def warp(image: np.ndarray, smap: StraightenMap) -> np.ndarray:
    return cv2.remap(image, smap.mapx, smap.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def chained_centerline_result(prob: np.ndarray, orig_hw: Tuple[int, int]):
    """CenterlineResult (angles measured as method 2 does) from ``chained_centerline``; None if none."""
    from .centerline.curves import CenterlineResult, measure_centerline
    pts, diag = chained_centerline(prob, orig_hw)
    if pts is None or len(pts) < 10:
        return None
    curves, upper, lower, cdiag = measure_centerline(pts)
    meta = dict(diag)
    meta.update(cdiag)
    return CenterlineResult(points=pts.astype(np.float32), curves=curves, upper=upper, lower=lower,
                            quality=float(diag.get("row_coverage", 0.0)), meta=meta)


def refine_centerline(smap: StraightenMap, strip_landmarks: np.ndarray, max_offset_frac: float = 0.12,
                      max_jump_widths: float = 0.6, sigma_rows: float = 25.0) -> Optional[np.ndarray]:
    """Second straightening pass: a centreline (original pixels) that follows the
    vertebra centres found on the strip (``strip_landmarks``, strip pixels).

    Works in strip coordinates: each centre's sideways offset u from the strip
    axis is a residual the first centreline missed. Outliers (far off the axis,
    or jumping more than ``max_jump_widths`` vertebra widths from the median of
    their neighbours) are dropped; the remaining offsets are interpolated along
    the strip, smoothed, held constant beyond the first/last inlier, and mapped
    back through the first map. Returns None when fewer than 5 inliers remain.
    """
    lm = np.asarray(strip_landmarks, np.float64).reshape(-1, 4, 2)
    if lm.shape[0] < 5:
        return None
    hs, ws = smap.mapx.shape
    cen = lm.mean(axis=1)
    width = np.linalg.norm(lm[:, 1] - lm[:, 0], axis=1)
    u = cen[:, 0] - ws / 2.0
    v = cen[:, 1]
    keep = np.abs(u) <= max_offset_frac * ws
    idx = np.where(keep)[0]
    if len(idx) >= 3:
        med = np.array([np.median(u[idx[max(0, k - 2):k + 3]]) for k in range(len(idx))])
        ok = np.abs(u[idx] - med) <= max_jump_widths * np.maximum(width[idx], 1.0)
        keep[idx[~ok]] = False
    if keep.sum() < 5:
        return None
    order = np.argsort(v[keep])
    vk, uk = v[keep][order], u[keep][order]
    rows = np.arange(hs, dtype=np.float64)
    off = np.interp(rows, vk, uk)            # constant beyond the ends
    off = gaussian_filter1d(off, sigma_rows, mode="nearest")
    # keep the stretch of the first centreline itself (the strip margins are added again by build_map)
    arc = smap.info.get("s_lo", 0.0) + (rows + 0.5) * smap.info.get("scale", 1.0)
    span = (arc >= 0.0) & (arc <= smap.length)
    if span.sum() < 10:
        return None
    pts = smap.to_original(np.stack([off[span] + ws / 2.0, rows[span]], axis=1).astype(np.float32))
    return pts.astype(np.float64)
