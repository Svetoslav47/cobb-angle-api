"""Pre-processing for X-rays copied from web pages and articles.

``find_panel(image)`` looks for a figure made of several images side by side
or stacked (before / after, in brace / out of brace, X-ray next to an MRI),
separated by plain bands of one grey level, and returns the box of the first
panel (left-most, then top-most) and the number of panels; ``None`` when the
image is a single picture. Plain borders around the chosen panel are trimmed.
The pipeline measures that panel and maps every coordinate back to the upload.

NumPy / cv2 only.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]   # x0, y0, x1, y1 (exclusive), original pixels

WORK = 600            # analysis resolution (long side)
TOL = 10              # grey levels: a separator line is this flat ...
FLAT_FRAC = 0.985     # ... over this share of its length
MIN_SEP = 2           # separator width, analysis pixels
MIN_PANEL = 0.2       # each side of a split keeps at least this share of the extent
EDGE_ZONE = 0.12      # separators must lie between EDGE_ZONE and 1 - EDGE_ZONE
MIN_BUSY = 0.5        # a panel must be mostly picture: share of non-flat lines
SEP_DARK, SEP_LIGHT = 30, 225   # a separator is near black or near white (not a burnt-out band)


def _flat_lines(g: np.ndarray, axis: int) -> np.ndarray:
    """Boolean per column (axis=0) or row (axis=1): the line is (almost) one grey level."""
    a = g.astype(np.int16)
    med = np.median(a, axis=axis, keepdims=True)
    return (np.abs(a - med) <= TOL).mean(axis=axis) >= FLAT_FRAC


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _split(g: np.ndarray, axis: int) -> Optional[List[Tuple[int, int]]]:
    """Picture intervals along x (axis=0 flat columns) or y (axis=1 flat rows) when at
    least one inner separator exists; None otherwise."""
    flat = _flat_lines(g, axis)
    n = len(flat)
    def extreme(a: int, b: int) -> bool:
        v = float(np.median(g[:, a:b] if axis == 0 else g[a:b, :]))
        return v <= SEP_DARK or v >= SEP_LIGHT

    seps = [(a, b) for a, b in _runs(flat)
            if b - a >= MIN_SEP and a > EDGE_ZONE * n and b < (1 - EDGE_ZONE) * n and extreme(a, b)]
    if not seps:
        return None
    cuts = [0] + [v for s in seps for v in s] + [n]
    parts = [(cuts[k], cuts[k + 1]) for k in range(0, len(cuts), 2)]
    parts = [(a, b) for a, b in parts if b - a >= MIN_PANEL * n * 0.5]
    big = [(a, b) for a, b in parts if (~flat[a:b]).mean() >= MIN_BUSY and b - a >= MIN_PANEL * n]
    return big if len(big) >= 2 else None


def _trim(g: np.ndarray) -> Tuple[int, int, int, int]:
    """Box (x0, y0, x1, y1) without plain border bands."""
    h, w = g.shape
    fc, fr = _flat_lines(g, 0), _flat_lines(g, 1)
    x0 = 0
    while x0 < w - 1 and fc[x0]:
        x0 += 1
    x1 = w
    while x1 > x0 + 1 and fc[x1 - 1]:
        x1 -= 1
    y0 = 0
    while y0 < h - 1 and fr[y0]:
        y0 += 1
    y1 = h
    while y1 > y0 + 1 and fr[y1 - 1]:
        y1 -= 1
    return x0, y0, x1, y1


def find_panel(image: np.ndarray, grey_only: bool = True) -> Optional[Tuple[Box, Dict[str, Any]]]:
    """``grey_only``: colour uploads (phone photos) are left alone -- glare and
    plain backgrounds in photos look like separators."""
    if grey_only and image.ndim == 3:
        from .rectify import PHOTO_CHROMA, chroma_level
        if chroma_level(image) > PHOTO_CHROMA:
            return None
    g = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    s = min(1.0, WORK / float(max(H, W)))
    small = cv2.resize(g, (max(8, int(round(W * s))), max(8, int(round(H * s)))),
                       interpolation=cv2.INTER_AREA) if s < 1 else g
    # trim the outer frame first, so a white page margin is not taken for a separator zone
    tx0, ty0, tx1, ty1 = _trim(small)
    if tx1 - tx0 < 16 or ty1 - ty0 < 16:
        return None
    sub = small[ty0:ty1, tx0:tx1]
    n_panels = 1
    box = (0, 0, sub.shape[1], sub.shape[0])
    for _ in range(2):            # columns, then rows inside the chosen column (2 x 2 grids)
        x0, y0, x1, y1 = box
        cur = sub[y0:y1, x0:x1]
        cols = _split(cur, 0)
        if cols:
            n_panels *= len(cols)
            a, b = cols[0]
            box = (x0 + a, y0, x0 + b, y1)
            continue
        rows = _split(cur, 1)
        if rows:
            n_panels *= len(rows)
            a, b = rows[0]
            box = (x0, y0 + a, x1, y0 + b)
            continue
        break
    if n_panels < 2:
        return None
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = _trim(sub[y0:y1, x0:x1])
    x0, y0, x1, y1 = x0 + px0, y0 + py0, x0 + px1, y0 + py1
    # back to original pixels
    X0 = int(max(0, np.floor((tx0 + x0) / s)))
    Y0 = int(max(0, np.floor((ty0 + y0) / s)))
    X1 = int(min(W, np.ceil((tx0 + x1) / s)))
    Y1 = int(min(H, np.ceil((ty0 + y1) / s)))
    if X1 - X0 < 32 or Y1 - Y0 < 32:
        return None
    return (X0, Y0, X1, Y1), {"panels": int(n_panels)}
