# Pre/post-processing ported from the Vertebra-Landmark-Detection project
# (pre_proc.processing_test, decoder.DecDecoder, eval.Network.eval), MIT License.
# Its copyright notice and licence text are in THIRD_PARTY_NOTICES.md.
"""NumPy (+cv2 for the resize) pre-processing and decoding. Must never import torch.

Reference test-time behaviour reproduced here:
  * image read by cv2.imread -> 3-channel BGR uint8 (grayscale X-rays become 3
    identical channels), cv2.resize to (W=512, H=1024) with INTER_LINEAR,
    x / 255 - 0.5, HWC -> CHW.  No mean/std, no RGB swap.
  * decode: 3x3 max-pool peak NMS on the sigmoid heatmap, top-K=17 peaks,
    centre = peak + reg offset, corner_i = centre - wh[2i:2i+2], corners in
    order [tl, tr, bl, br]; multiply by down_ratio=4, scale by orig/input
    size; sort vertebrae by centre y.
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

INPUT_H = 1024
INPUT_W = 512
DOWN_RATIO = 4
TOP_K = 17


def to_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Coerce a cv2-style image ((H,W), (H,W,1), (H,W,3) BGR, (H,W,4) BGRA) to (H,W,3) uint8."""
    img = np.asarray(image)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] not in (3, 4)):
        raise ValueError(f"expected (H,W), (H,W,3) or (H,W,4) image, got shape {img.shape}")
    if img.shape[0] < 2 or img.shape[1] < 2:
        raise ValueError(f"image too small: {img.shape}")
    if img.dtype != np.uint8:
        # Not part of the reference (it always sees 8-bit JPEGs); min-max to 8 bit.
        f = img.astype(np.float32)
        lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
        f = (f - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(f)
        img = np.clip(np.rint(f), 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(img)


def content_box(image: np.ndarray, flat_std: float = 3.0, min_frac: float = 0.25) -> Tuple[int, int, int, int]:
    """(x0, y0, x1, y1) exclusive box that drops flat (near-constant) border rows/columns.

    NOT part of the reference pipeline. The model was trained on tightly cropped
    AASCE images and hallucinates vertebrae in uniform padding, so callers may
    crop first. Returns the full image if the box would be implausibly small.
    """
    g = image if image.ndim == 2 else image.mean(axis=2)
    g = g.astype(np.float32)
    h, w = g.shape
    cols = np.where(g.std(axis=0) > flat_std)[0]
    rows = np.where(g.std(axis=1) > flat_std)[0]
    if cols.size == 0 or rows.size == 0:
        return 0, 0, w, h
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    if (x1 - x0) < min_frac * w or (y1 - y0) < min_frac * h:
        return 0, 0, w, h
    return x0, y0, x1, y1


def preprocess(image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Return network input float32 (1,3,1024,512) and the original (h, w)."""
    img = to_bgr_uint8(image)
    h, w = img.shape[:2]
    resized = cv2.resize(img, (INPUT_W, INPUT_H))  # default INTER_LINEAR, as reference
    x = resized.astype(np.float32) / 255.0 - 0.5
    x = x.transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x, dtype=np.float32), (h, w)


def _maxpool3x3(heat: np.ndarray) -> np.ndarray:
    p = np.pad(heat, 1, mode="constant", constant_values=-np.inf)
    h, w = heat.shape
    out = np.full_like(heat, -np.inf)
    for dy in range(3):
        for dx in range(3):
            np.maximum(out, p[dy:dy + h, dx:dx + w], out=out)
    return out


def decode(
    hm: np.ndarray,
    wh: np.ndarray,
    reg: np.ndarray,
    orig_hw: Tuple[int, int],
    k: int = TOP_K,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw head outputs.

    hm (1,1,h,w) or (h,w) sigmoid heatmap; wh (1,8,h,w); reg (1,2,h,w).
    Returns landmarks float32 (k,4,2) [tl,tr,bl,br] (x,y) in original pixels,
    sorted top -> bottom; scores float32 (k,); centres float32 (k,2).
    """
    heat = np.asarray(hm, dtype=np.float32).reshape(hm.shape[-2], hm.shape[-1])
    wh = np.asarray(wh, dtype=np.float32).reshape(8, heat.shape[0], heat.shape[1])
    reg = np.asarray(reg, dtype=np.float32).reshape(2, heat.shape[0], heat.shape[1])
    fh, fw = heat.shape

    keep = _maxpool3x3(heat) == heat
    peaks = (heat * keep).ravel()
    k = min(k, peaks.size)
    idx = np.argpartition(-peaks, k - 1)[:k]
    idx = idx[np.argsort(-peaks[idx], kind="stable")]
    scores = peaks[idx]
    ys_i, xs_i = np.divmod(idx, fw)

    cx = xs_i.astype(np.float32) + reg[0].ravel()[idx]
    cy = ys_i.astype(np.float32) + reg[1].ravel()[idx]
    off = wh.reshape(8, -1)[:, idx].T.reshape(k, 4, 2)  # centre - corner
    centres = np.stack([cx, cy], axis=1)
    corners = centres[:, None, :] - off  # (k,4,2) in heatmap pixels

    h, w = orig_hw
    scale = np.array([DOWN_RATIO * w / INPUT_W, DOWN_RATIO * h / INPUT_H], dtype=np.float32)
    corners = corners * scale
    centres = centres * scale

    order = np.argsort(centres[:, 1], kind="stable")
    return (
        corners[order].astype(np.float32),
        scores[order].astype(np.float32),
        centres[order].astype(np.float32),
    )


# --------------------------------------------------------------------------- level numbering
# NOT part of the reference. The reference keeps the 17 strongest peaks, which on
# ~22% of the AASCE test images is shifted by one level (typically C7 kept, L5
# dropped). The helpers below look at extra candidates just above/below the
# top-17 run, score alternative contiguous 17-runs and report diagnostics.

LEVEL_SELECT_MODES = ("topk", "border")
CAND_K = 40  # peaks decoded for the level analysis
CAND_MIN_SCORE = 0.05  # extension candidates must score above this
MAX_EXTEND = 3  # at most this many extra candidates per side
# "border" rule: L5 centre sits ~1.4 L4-L5 spacings above the bottom of the
# (auto-cropped) image on AASCE training labels (median 1.38, IQR 1.1-1.65).
BOTTOM_GAP_PRIOR = 1.4
BOTTOM_GAP_WEIGHT = 0.2  # score units per spacing of deviation
CUT_GAP = 0.75  # gap (in vertebra spacings) below which the spine looks cut off


def _extend(c: np.ndarray, s: np.ndarray, core: list, rest: list, direction: int) -> list:
    """Greedy chain extension from one end of the core (direction -1 = up, +1 = down)."""
    end, nb = (core[0], core[1]) if direction < 0 else (core[-1], core[-2])
    out: list = []
    while len(out) < MAX_EXTEND:
        sp = abs(c[end, 1] - c[nb, 1])
        best = None
        for k in rest:
            if k in out:
                continue
            dy = (c[k, 1] - c[end, 1]) * direction
            if not (0.5 * sp < dy < 1.8 * sp) or abs(c[k, 0] - c[end, 0]) > 0.8 * sp:
                continue
            if best is None or s[k] > s[best]:
                best = k
        if best is None:
            break
        out.append(best)
        nb, end = end, best
    return out


def select_levels(
    scores: np.ndarray,
    centres: np.ndarray,
    region_hw: Tuple[int, int],
    mode: str = "topk",
    n: int = TOP_K,
) -> Tuple[np.ndarray, dict]:
    """Choose which n candidates are T1..L5 and compute numbering diagnostics.

    scores (K,), centres (K,2) in the pixel frame of the analysed region of size
    region_hw = (h, w) (i.e. after auto-crop, before adding the crop offset), as
    returned by ``decode(..., k=CAND_K)``. Returns (indices into the candidate
    arrays sorted top -> bottom, meta dict). See LandmarkDetector for the keys.
    """
    if mode not in LEVEL_SELECT_MODES:
        raise ValueError(f"level_select must be one of {LEVEL_SELECT_MODES}, got {mode!r}")
    s = np.asarray(scores, np.float64)
    c = np.asarray(centres, np.float64)
    n = min(n, s.size)
    order = np.argsort(-s, kind="stable")
    core = sorted(order[:n].tolist(), key=lambda k: c[k, 1])
    rest = [int(k) for k in order[n:] if s[k] > CAND_MIN_SCORE]
    if n >= 2:
        up = _extend(c, s, core, rest, -1)
        down = _extend(c, s, core, rest, +1)
    else:
        up, down = [], []
    chain = up[::-1] + core + down
    hh = float(region_hw[0])

    def gaps(idx):
        y = c[idx, 1]
        sp_top = max(y[1] - y[0], 1e-6) if len(y) > 1 else 1.0
        sp_bot = max(y[-1] - y[-2], 1e-6) if len(y) > 1 else 1.0
        return y[0] / sp_top, (hh - y[-1]) / sp_bot

    def objective(st, use_prior):
        idx = chain[st:st + n]
        val = float(s[idx].sum())
        if use_prior:
            val -= BOTTOM_GAP_WEIGHT * abs(gaps(idx)[1] - BOTTOM_GAP_PRIOR)
        return val

    starts = list(range(len(chain) - n + 1))
    topk_st = len(up)
    alt_obj = [objective(st, True) for st in starts]
    border_st = starts[int(np.argmax(alt_obj))]
    st = topk_st if mode == "topk" else border_st
    use_prior = mode == "border"
    objs = alt_obj if use_prior else [objective(x, False) for x in starts]
    others = [objs[i] for i, x in enumerate(starts) if x != st]
    sel = chain[st:st + n]
    if others:
        margin = objs[starts.index(st)] - max(others)
    else:  # no plausible neighbour: as if the alternative candidate scored 0
        margin = float(min(s[sel[0]], s[sel[-1]]))
    top_gap, bottom_gap = gaps(sel)
    meta = {
        "level_n_candidates": int((s >= 0.1).sum()),
        "level_chain_len": int(len(chain)),
        "level_extra_above": int(st),
        "level_extra_below": int(len(chain) - st - n),
        "level_score_above": float(s[chain[st - 1]]) if st > 0 else 0.0,
        "level_score_below": float(s[chain[st + n]]) if st + n < len(chain) else 0.0,
        "level_margin": float(margin),
        "level_top_gap": float(top_gap),
        "level_bottom_gap": float(bottom_gap),
        "level_cut_top": bool(top_gap < CUT_GAP),
        "level_cut_bottom": bool(bottom_gap < CUT_GAP),
        "level_alt_shift": int(border_st - topk_st) if mode == "topk" else int(topk_st - border_st),
    }
    return np.asarray(sel, dtype=np.int64), meta


def canonicalize_corners(landmarks: np.ndarray) -> Tuple[np.ndarray, int]:
    """Re-sort each vertebra's 4 corners exactly like the reference's rearrange_pts
    (2 smallest x = left, then smaller y = top) -> [tl, tr, bl, br].

    The network is trained on labels in this order so this is normally a no-op;
    returns (landmarks, number of vertebrae that were changed).
    """
    out = landmarks.copy()
    changed = 0
    for i, quad in enumerate(landmarks):
        xi = np.argsort(quad[:, 0], kind="stable")
        left, right = quad[xi[:2]], quad[xi[2:]]
        left = left[np.argsort(left[:, 1], kind="stable")]
        right = right[np.argsort(right[:, 1], kind="stable")]
        new = np.stack([left[0], right[0], left[1], right[1]])
        if not np.array_equal(new, quad):
            changed += 1
        out[i] = new
    return out, changed
