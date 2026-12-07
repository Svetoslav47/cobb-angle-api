"""NumPy/cv2 pre-processing, training targets and mask -> centreline decoding.

Must never import torch (production ships onnxruntime only).

Network contract: input float32 (B, 1, 512, 256) = grey image resized to
512x256 (HxW, aspect not preserved), robust 1-99 percentile contrast stretch,
then (x - 0.5) / 0.25. Output float32 (B, 2, 512, 256) probabilities:
channel 0 = spine region (union of vertebra quads and the discs between them,
T1 superior endplate to L5 inferior endplate), channel 1 = centreline tube
(Gaussian, sigma 2.5 px at network resolution, around the polyline through the
endplate midpoints and centres of T1..L5).
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from spinecobb.types import BL, BR, TL, TR

INPUT_H = 512
INPUT_W = 256
LINE_SIGMA = 2.5


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
def to_gray_uint8(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] not in (3, 4)):
        raise ValueError(f"expected (H,W), (H,W,3) or (H,W,4) image, got shape {img.shape}")
    if img.shape[0] < 2 or img.shape[1] < 2:
        raise ValueError(f"image too small: {img.shape}")
    if img.dtype != np.uint8:
        f = img.astype(np.float32)
        lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
        f = (f - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(f)
        img = np.clip(np.rint(np.nan_to_num(f)), 0, 255).astype(np.uint8)
    if img.ndim == 3:
        code = cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        img = cv2.cvtColor(np.ascontiguousarray(img), code)
    return np.ascontiguousarray(img)


def normalize(resized: np.ndarray) -> np.ndarray:
    f = resized.astype(np.float32)
    lo, hi = np.percentile(f, [1.0, 99.0])
    f = np.clip((f - lo) / max(float(hi - lo), 1.0), 0.0, 1.0)
    return (f - 0.5) / 0.25


def preprocess(image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    """image (any cv2 layout/size) -> (1,1,512,256) float32, original (h, w)."""
    g = to_gray_uint8(image)
    h, w = g.shape
    interp = cv2.INTER_AREA if (h > INPUT_H or w > INPUT_W) else cv2.INTER_LINEAR
    r = cv2.resize(g, (INPUT_W, INPUT_H), interpolation=interp)
    x = normalize(r)[None, None]
    return np.ascontiguousarray(x, dtype=np.float32), (h, w)


def to_net(points: np.ndarray, orig_hw: Tuple[int, int]) -> np.ndarray:
    h, w = orig_hw
    p = np.asarray(points, dtype=np.float64).copy()
    p[..., 0] = (p[..., 0] + 0.5) * INPUT_W / w - 0.5
    p[..., 1] = (p[..., 1] + 0.5) * INPUT_H / h - 0.5
    return p


def to_orig(points: np.ndarray, orig_hw: Tuple[int, int]) -> np.ndarray:
    h, w = orig_hw
    p = np.asarray(points, dtype=np.float64).copy()
    p[..., 0] = (p[..., 0] + 0.5) * w / INPUT_W - 0.5
    p[..., 1] = (p[..., 1] + 0.5) * h / INPUT_H - 0.5
    return p


# --------------------------------------------------------------------------
# Targets (training)
# --------------------------------------------------------------------------
def make_targets(landmarks_net: np.ndarray, hw: Tuple[int, int] = (INPUT_H, INPUT_W),
                 sigma: float = LINE_SIGMA) -> np.ndarray:
    """(N,4,2) landmarks already in network pixels -> float32 (2, H, W) targets."""
    from .curves import centerline_from_landmarks

    h, w = hw
    lm = np.asarray(landmarks_net, dtype=np.float64).reshape(-1, 4, 2)
    sh = 4
    band = np.zeros((h, w), np.uint8)
    polys = []
    for i in range(lm.shape[0]):
        polys.append(lm[i, [TL, TR, BR, BL]])
        if i + 1 < lm.shape[0]:
            polys.append(np.stack([lm[i, BL], lm[i, BR], lm[i + 1, TR], lm[i + 1, TL]]))
    for p in polys:
        cv2.fillPoly(band, [np.round(p * (1 << sh)).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=sh)
    line = np.full((h, w), 255, np.uint8)
    pts = centerline_from_landmarks(lm)
    cv2.polylines(line, [np.round(pts * (1 << sh)).astype(np.int32)], False, 0, 1, cv2.LINE_8, shift=sh)
    d = cv2.distanceTransform(line, cv2.DIST_L2, 5)
    tube = np.exp(-(d * d) / (2.0 * sigma * sigma)).astype(np.float32)
    return np.stack([band.astype(np.float32), tube], axis=0)


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------
def _largest_component(mask: np.ndarray) -> Tuple[np.ndarray, float]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool), 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    return lab == k, float(areas.max() / max(areas.sum(), 1))


def decode(prob: np.ndarray, band_thr: float = 0.5, peak_thr: float = 0.2,
           win: int = 5) -> Tuple[Optional[np.ndarray], dict]:
    """(2,H,W) probabilities -> centreline (M,2) in network pixels (or None) + diagnostics.

    Search rows = rows of the largest connected band component. In each row the
    centreline channel's peak is found inside the dilated component and x is
    the centroid within +-``win`` px of it. The centreline runs from the first
    to the last row whose peak reaches half the median peak (the band extends
    past the line's ends at tilted endplates); weaker interior rows are
    bridged by linear interpolation.
    """
    band, line = prob[0], prob[1]
    h, w = band.shape
    diag = {"band_area_frac": 0.0, "component_frac": 0.0, "row_coverage": 0.0, "line_peak_mean": 0.0,
            "band_conf": 0.0, "extent_frac": 0.0, "touches_top": 0.0, "touches_bottom": 0.0,
            "width_cv": 0.0}
    comp, comp_frac = _largest_component(band > band_thr)
    if comp.sum() < 50:
        return None, diag
    rows = np.where(comp.any(axis=1))[0]
    y0, y1 = int(rows[0]), int(rows[-1])
    if y1 - y0 < 20:
        return None, diag
    dil = cv2.dilate(comp.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    L = np.where(dil, line, 0.0)
    ys = np.arange(y0, y1 + 1)
    sub = L[y0:y1 + 1]
    ks = np.argmax(sub, axis=1)
    peaks = sub[np.arange(len(ys)), ks].astype(np.float64)
    widths = []
    for y in ys:
        cr = np.where(comp[y])[0]
        if cr.size:
            widths.append(float(cr[-1] - cr[0] + 1))
    valid = peaks >= peak_thr
    if valid.sum() < 10:
        return None, diag
    # The centreline's own ends: first/last row where the tube is at least half
    # as strong as typical (the band reaches past them at tilted endplates).
    end_thr = max(peak_thr, 0.5 * float(np.median(peaks[valid])))
    strong = np.where(peaks >= end_thr)[0]
    i0, i1 = int(strong[0]), int(strong[-1])
    xs = np.arange(w, dtype=np.float64)
    px = np.full(len(ys), np.nan)
    for i in range(i0, i1 + 1):
        if not valid[i]:
            continue
        k = int(ks[i])
        a, b = max(0, k - win), min(w, k + win + 1)
        wt = sub[i, a:b].astype(np.float64)
        px[i] = float((wt * xs[a:b]).sum() / max(wt.sum(), 1e-9))
    seg = slice(i0, i1 + 1)
    okm = ~np.isnan(px[seg])
    good = int(okm.sum())
    if good < 10:
        return None, diag
    yy = ys[seg].astype(np.float64)
    xx = np.interp(yy, yy[okm], px[seg][okm])  # bridge weak interior rows
    pts = np.stack([xx, yy], axis=1)
    widths_a = np.asarray(widths) if widths else np.zeros(1)
    diag.update({
        "band_area_frac": float((band > band_thr).mean()),
        "component_frac": comp_frac,
        "row_coverage": good / float(y1 - y0 + 1),
        "line_peak_mean": float(np.mean(peaks[seg])),
        "band_conf": float(band[comp].mean()),
        "extent_frac": (i1 - i0 + 1) / float(h),
        "touches_top": float(y0 <= 1),
        "touches_bottom": float(y1 >= h - 2),
        "width_cv": float(widths_a.std() / max(widths_a.mean(), 1e-9)),
    })
    return np.asarray(pts, dtype=np.float64), diag


def quality_score(diag: dict) -> float:
    """0..1: one clean, decisive, complete spine region with a continuous centreline."""
    if diag.get("row_coverage", 0.0) <= 0.0:
        return 0.0
    q = diag["component_frac"] * diag["row_coverage"]
    q *= min(1.0, diag["line_peak_mean"] / 0.6)
    q *= min(1.0, max(0.0, (diag["band_conf"] - 0.5) / 0.35))
    q *= min(1.0, diag["extent_frac"] / 0.35)
    q *= 1.0 - 0.5 * min(1.0, max(0.0, diag["width_cv"] - 0.35))
    if diag.get("touches_top") or diag.get("touches_bottom"):
        q *= 0.8
    return float(np.clip(q, 0.0, 1.0))
