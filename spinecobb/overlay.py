"""Draw the measurement on top of the X-ray (BGR uint8, same size as input)."""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .types import BL, BR, TL, TR, Curve

UPPER_COLOR = (0, 190, 255)     # amber (BGR)
LOWER_COLOR = (255, 170, 40)    # azure
OUTLINE_COLOR = (120, 230, 120)  # soft green
BANNER_COLOR = (0, 0, 210)      # red
CENTERLINE_COLOR = (235, 235, 235)  # near-white, drawn thin and half transparent
CENTERLINE_ALPHA = 0.55
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _to_bgr(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 1:
        return cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


class _Style:
    def __init__(self, h: int, w: int):
        # unit = 1 on a ~1000 px image; a 500 px image still gets readable text
        u = max(0.5, max(h, w) / 1000.0)
        self.u = u
        self.outline = max(1, int(round(1.2 * u)))
        self.line = max(2, int(round(3.0 * u)))
        self.font = max(0.5, 0.75 * u)
        self.small_font = max(0.45, 0.6 * u)
        self.text = max(1, int(round(2.0 * u)))
        self.pad = max(3, int(round(6 * u)))


def _text_box(img: np.ndarray, text: str, org: Tuple[int, int], scale: float, color, thick: int,
              pad: int, degree: bool = False) -> Tuple[int, int, int, int]:
    """Draw text with a dark translucent backing; ``org`` is the box's top-left.
    Appends a small drawn degree ring when ``degree``. Returns the box."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    ring_r = max(2, int(round(th * 0.18)))
    extra = (2 * ring_r + thick + pad // 2) if degree else 0
    bw, bh = tw + extra + 2 * pad, th + base + 2 * pad
    hh, ww = img.shape[:2]
    x = int(min(max(org[0], 0), max(0, ww - bw)))
    y = int(min(max(org[1], 0), max(0, hh - bh)))
    roi = img[y:y + bh, x:x + bw]
    if roi.size:
        roi[:] = (roi.astype(np.float32) * 0.3).astype(np.uint8)
    tx, ty = x + pad, y + pad + th
    # dark outline then colour: legible on bright and dark bone
    cv2.putText(img, text, (tx, ty), FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (tx, ty), FONT, scale, color, thick, cv2.LINE_AA)
    if degree:
        cx = tx + tw + pad // 4 + ring_r + thick
        cy = ty - th + ring_r
        cv2.circle(img, (cx, cy), ring_r, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), ring_r, color, thick, cv2.LINE_AA)
    return x, y, bw, bh


def _extended(line, factor: float, w: int, h: int) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    p = np.asarray(line[0], dtype=np.float64)
    q = np.asarray(line[1], dtype=np.float64)
    if q[0] < p[0]:
        p, q = q, p
    d = q - p
    L = float(np.hypot(d[0], d[1]))
    if L < 1e-6:
        return None
    a = p - d * factor
    b = q + d * factor
    ok, a2, b2 = cv2.clipLine((0, 0, w, h), (int(round(a[0])), int(round(a[1]))),
                              (int(round(b[0])), int(round(b[1]))))
    if not ok:
        return None
    return (a2, b2)


def _overlaps(box, boxes) -> bool:
    x, y, w, h = box
    for (x2, y2, w2, h2) in boxes:
        if x < x2 + w2 and x2 < x + w and y < y2 + h2 and y2 < y + h:
            return True
    return False


def _place(img, text, anchor, side: str, style: _Style, color, taken: List, scale: float,
           degree: bool = False, vcenter: bool = True):
    """Place a label left or right of ``anchor``, nudging down to avoid ``taken``."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, style.text)
    ring = (2 * max(2, int(round(th * 0.18))) + style.text + style.pad // 2) if degree else 0
    bw, bh = tw + ring + 2 * style.pad, th + base + 2 * style.pad
    gap = style.pad * 2
    x = anchor[0] - gap - bw if side == "left" else anchor[0] + gap
    y = anchor[1] - bh // 2 if vcenter else anchor[1]
    hh, ww = img.shape[:2]
    x = int(min(max(x, 0), max(0, ww - bw)))
    y = int(min(max(y, 0), max(0, hh - bh)))
    for _ in range(20):
        if not _overlaps((x, y, bw, bh), taken):
            break
        y = int(min(y + bh // 2 + 1, max(0, hh - bh)))
    box = _text_box(img, text, (x, y), scale, color, style.text, style.pad, degree=degree)
    taken.append(box)
    return box


def _draw_curve(img, curve: Curve, label: str, color, names: List[str], side: str,
                style: _Style, taken: List, lm: np.ndarray) -> None:
    h, w = img.shape[:2]
    for line in (curve.upper_line, curve.lower_line):
        seg = _extended(line, 1.5, w, h)
        if seg is not None:
            cv2.line(img, seg[0], seg[1], (0, 0, 0), style.line + 2, cv2.LINE_AA)
            cv2.line(img, seg[0], seg[1], color, style.line, cv2.LINE_AA)
    ends = []
    for line in (curve.upper_line, curve.lower_line):
        seg = _extended(line, 1.5, w, h)
        if seg is None:
            p = np.asarray(line[0])
            ends.append((int(p[0]), int(p[1])))
            continue
        a, b = seg
        ends.append(a if side == "left" else b)   # a is the image-left end
    nm = lambda i: names[i] if 0 <= i < len(names) else "V%d" % (i + 1)
    # end-vertebra names at the end of each Cobb line
    _place(img, nm(curve.upper_end), ends[0], side, style, color, taken, style.small_font)
    _place(img, nm(curve.lower_end), ends[1], side, style, color, taken, style.small_font)
    # angle label halfway between the lines, a bit further out
    # ...and outside the spine between the end vertebrae so it never covers bone
    span = lm[curve.upper_end:curve.lower_end + 1].reshape(-1, 2)
    xs = [ends[0][0], ends[1][0]] + ([float(span[:, 0].min())] if side == "left" else [float(span[:, 0].max())])
    mx = int(min(xs)) if side == "left" else int(max(xs))
    mid = (mx, int((ends[0][1] + ends[1][1]) / 2))
    _place(img, "%s %.1f" % (label, curve.angle_deg), mid, side, style, color, taken, style.font, degree=True)


def _draw_centerline(img: np.ndarray, result, style: _Style) -> None:
    """Method 2's centreline as a thin, half-transparent line (if present)."""
    cl = getattr(result, "centerline", None)
    pts = getattr(cl, "points", None) if cl is not None else None
    if pts is None:
        return
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = p[np.all(np.isfinite(p), axis=1)]
    if len(p) < 2:
        return
    shift = 3
    poly = np.round(p * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
    thick = max(1, int(round(1.0 * style.u)))
    h, w = img.shape[:2]
    x0 = int(max(0, np.floor(p[:, 0].min()) - 4 * thick))
    x1 = int(min(w, np.ceil(p[:, 0].max()) + 4 * thick + 1))
    y0 = int(max(0, np.floor(p[:, 1].min()) - 4 * thick))
    y1 = int(min(h, np.ceil(p[:, 1].max()) + 4 * thick + 1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    layer = roi.copy()
    off = np.array([x0, y0], np.int32) * (1 << shift)
    cv2.polylines(layer, [poly - off], False, CENTERLINE_COLOR, thick, cv2.LINE_AA, shift)
    img[y0:y1, x0:x1] = cv2.addWeighted(layer, CENTERLINE_ALPHA, roi, 1.0 - CENTERLINE_ALPHA, 0)


def draw_overlay(image: np.ndarray, result) -> np.ndarray:
    """Render the method-2 centreline (thin), vertebra outlines, the reported
    Cobb lines with labels, and a NEEDS REVIEW banner when the measurement is
    flagged."""
    img = _to_bgr(image)
    h, w = img.shape[:2]
    style = _Style(h, w)
    _draw_centerline(img, result, style)
    lm = np.asarray(result.landmarks.landmarks, dtype=np.float64).reshape(-1, 4, 2)
    from .pipeline import vertebra_names   # local import: pipeline imports nothing from here
    names = vertebra_names(lm.shape[0])

    for q in lm:
        poly = np.round(q[[TL, TR, BR, BL]]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [poly], True, OUTLINE_COLOR, style.outline, cv2.LINE_AA)

    taken: List[Tuple[int, int, int, int]] = []
    banner_h = 0
    conf = result.confidence
    if conf is not None and conf.flagged:
        (tw, th), base = cv2.getTextSize("NEEDS REVIEW", FONT, style.font * 1.3, style.text + 1)
        reason = conf.reasons[0] if conf.reasons else ""
        (rw, rh), rbase = cv2.getTextSize(reason, FONT, style.small_font, style.text)
        banner_h = th + base + 2 * style.pad + ((rh + rbase + style.pad) if reason else 0)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), BANNER_COLOR, -1)
        img[:banner_h] = cv2.addWeighted(overlay[:banner_h], 0.85, img[:banner_h], 0.15, 0)
        cv2.putText(img, "NEEDS REVIEW", ((w - tw) // 2, style.pad + th), FONT, style.font * 1.3,
                    (255, 255, 255), style.text + 1, cv2.LINE_AA)
        if reason:
            # shrink the reason to fit the width
            sc = style.small_font * min(1.0, (w - 2 * style.pad) / float(max(rw, 1)))
            (rw, rh), _ = cv2.getTextSize(reason, FONT, sc, style.text)
            cv2.putText(img, reason, ((w - rw) // 2, style.pad + th + base + style.pad + rh), FONT, sc,
                        (255, 255, 255), max(1, style.text - 1), cv2.LINE_AA)
        taken.append((0, 0, w, banner_h))

    cobb = result.cobb
    if cobb.upper is not None:
        _draw_curve(img, cobb.upper, "Upper", UPPER_COLOR, names, "left", style, taken, lm)
    if cobb.lower is not None:
        _draw_curve(img, cobb.lower, "Lower", LOWER_COLOR, names, "right", style, taken, lm)
    return img
