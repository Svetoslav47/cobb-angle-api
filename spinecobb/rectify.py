"""Film finder and rectifier for phone photos of X-ray films (numpy + OpenCV only).

    rr = rectify_photo(image, orient=centerline_estimator_or_None)
    rr.image        # clean grey uint8 film, upright, perspective removed
    rr.H            # 3x3: input pixels -> rr.image pixels
    rr.applied      # False: rr.image is just the grey input (rr.H = identity)

Steps
1. Decide whether this is a photo at all: colour content (chroma) and/or a
   convincing film quadrilateral inside the frame. A plain grey film with no
   inner quadrilateral is returned untouched (grey conversion only).
2. Film quadrilateral: candidates from several threshold masks (film darker
   than a bright lightbox/window, film brighter than a dark bezel/desk) and
   from straight edges; each candidate's hull is fitted with four lines; the
   candidates are scored by the contrast across the four sides (sides cut by
   the frame count as neutral) and plausibility (area, convexity, angles).
3. Perspective removal: the film's true aspect ratio is estimated from the
   quadrilateral with the single-view rectangle method (focal length from
   the vanishing geometry), with a default phone focal
   length when that is ill-conditioned; the quad is warped to an upright
   rectangle at about the photo's own resolution.
4. Orientation: spine films are portrait, so a landscape result is turned a
   quarter; with a centreline estimator, the two upright candidates
   (0 / 180 deg, or 90 / 270) are compared by the spine model's quality.
5. Photometric clean-up in linear light: a smooth floor (haze, reflections,
   screen black) is subtracted and a smooth gain (uneven backlight,
   vignetting) divided out, saturated glare blobs are in-painted, then the
   result is stretched to the full grey range.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

__all__ = ["RectifyResult", "rectify_photo", "find_film_quad", "chroma_level"]

WORK_LONG = 720          # analysis resolution (long side)
MIN_AREA = 0.10          # film quad area, fraction of the frame
MAX_AREA_INNER = 0.97
MIN_SIDE_CONTRAST = 0.06  # |median inside - outside| / 255 along a side (normalised grey)
MIN_SIDE_CONSISTENCY = 0.75  # share of points along a side with a visible step of the same sign
SPINE_CHECK_QUALITY = 0.3  # method-2 quality needed to veto a film quad
ORIENT_MARGIN = 0.3      # method-2 quality margin needed to turn away from the first candidate
DESKEW_MIN_DEG = 4.0     # level the spine axis when no film outline was found ...
DESKEW_MAX_DEG = 30.0    # ... and it leans by this much
GREY_MAX_AREA = 0.8      # grey input: largest film quad area (fraction of the frame) accepted
# No film outline with the upright spine: retry with the centreline of the
# best quarter / half turn (photos taken sideways).
SPINE_ROTATIONS = True
# Still none: accept the best outline without the spine-containment check.
QUAD_FALLBACK = True
# No outline at all: full photometric clean-up anyway (default: global stretch only).
NOFOUND_CLEAN = False
PHOTO_CHROMA = 1.0       # mean |chroma| (grey levels); at or below it the input is grey and left untouched
# A grey image forced through the photo path (photo mode "always"): a digital
# film or a web copy of one, not a photo of a film. On real web images
# the outline finder took a strip of the torso (collimation / body edges) for
# a film and cut the spine to a narrow band; levelling the spine axis rotated
# the film by up to 15 degrees and smeared the borders.
FORCED_GREY_NO_OUTLINE = True    # no film outline is accepted
FORCED_GREY_NO_DESKEW = True     # the spine axis is not levelled


@dataclass
class RectifyResult:
    image: np.ndarray
    H: np.ndarray
    applied: bool
    info: Dict[str, Any] = field(default_factory=dict)


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 1:
        return img[..., 0]
    return cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_BGR2GRAY)


def chroma_level(img: np.ndarray) -> float:
    """Mean absolute chroma (grey levels); ~0 for a grey image stored as BGR."""
    if img.ndim == 2 or img.shape[2] == 1:
        return 0.0
    small = img[::4, ::4, :3].astype(np.float32)
    m = small.mean(axis=2, keepdims=True)
    return float(np.abs(small - m).mean())


def _order(q: np.ndarray) -> np.ndarray:
    """Corners -> TL, TR, BR, BL (image orientation)."""
    q = np.asarray(q, np.float64).reshape(4, 2)
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]                 # clockwise from the left-ish (y down)
    s = q.sum(axis=1)
    k = int(np.argmin(s))                  # TL = smallest x + y
    return np.roll(q, -k, axis=0)


def _line_fit(pts: np.ndarray) -> Optional[np.ndarray]:
    if len(pts) < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([vx, vy, x0, y0], np.float64)


def _intersect(l1, l2) -> Optional[np.ndarray]:
    d1, p1 = l1[:2], l1[2:]
    d2, p2 = l2[:2], l2[2:]
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def _quad_from_contour(cnt: np.ndarray) -> Optional[np.ndarray]:
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    approx = None
    for eps in (0.01, 0.02, 0.03, 0.045, 0.06, 0.08):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            approx = a.reshape(4, 2).astype(np.float64)
            break
        if len(a) < 4:
            break
    if approx is None:
        rect = cv2.minAreaRect(hull)
        approx = cv2.boxPoints(rect).astype(np.float64)
    q = _order(approx)
    # refine each side with a robust line through the contour points near it
    pts = cnt.reshape(-1, 2).astype(np.float64)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        if L < 5:
            return q
        n = np.array([-d[1], d[0]]) / L
        t = ((pts - a) @ d) / (L * L)
        dist = np.abs((pts - a) @ n)
        sel = pts[(t > 0.1) & (t < 0.9) & (dist < max(3.0, 0.02 * L))]
        lf = _line_fit(sel) if len(sel) >= 8 else None
        lines.append(lf if lf is not None else np.array([d[0] / L, d[1] / L, a[0], a[1]]))
    out = []
    for i in range(4):
        p = _intersect(lines[(i - 1) % 4], lines[i])
        if p is None or np.linalg.norm(p - q[i]) > 0.1 * math.sqrt(cv2.contourArea(q.astype(np.float32)) + 1):
            p = q[i]
        out.append(p)
    return _order(np.array(out))


def _side_scores(g: np.ndarray, q: np.ndarray) -> Tuple[List[float], List[bool], List[float]]:
    """Per side: contrast across the side (just inside vs just outside), whether
    the side lies on the frame border (cut off), and the share of points along
    the side where the step has the side's sign and is clearly visible
    (a film edge is a straight step along its whole length; anatomy is not)."""
    h, w = g.shape
    c = q.mean(axis=0)
    scores, border, cons = [], [], []
    off = max(3.0, 0.012 * max(h, w))
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d) + 1e-9
        n = np.array([-d[1], d[0]]) / L
        if np.dot(c - (a + b) / 2, n) < 0:
            n = -n                              # n points inwards
        t = np.linspace(0.05, 0.95, 60)[:, None]
        p = a + d * t
        pin, pout = p + n * off, p - n * off
        okin = (pin[:, 0] >= 0) & (pin[:, 0] < w) & (pin[:, 1] >= 0) & (pin[:, 1] < h)
        okout = (pout[:, 0] >= 0) & (pout[:, 0] < w) & (pout[:, 1] >= 0) & (pout[:, 1] < h)
        on_border = okout.mean() < 0.5 or np.mean(
            (p[:, 0] < 3) | (p[:, 0] > w - 4) | (p[:, 1] < 3) | (p[:, 1] > h - 4)) > 0.5
        border.append(bool(on_border))
        ok = okin & okout
        if ok.sum() < 8:
            scores.append(0.0)
            cons.append(0.0)
            continue
        vi = g[pin[ok, 1].astype(int), pin[ok, 0].astype(int)].astype(np.float64)
        vo = g[pout[ok, 1].astype(int), pout[ok, 0].astype(int)].astype(np.float64)
        diff = (vi - vo) / 255.0
        med = float(np.median(diff))
        scores.append(abs(med))
        cons.append(float(np.mean((np.sign(diff) == np.sign(med)) & (np.abs(diff) > 0.04))))
    return scores, border, cons


def _plausible(q: np.ndarray, hw: Tuple[int, int]) -> bool:
    h, w = hw
    if not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
        return False
    area = cv2.contourArea(q.astype(np.float32)) / float(h * w)
    if area < MIN_AREA:
        return False
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if abs(cosang) > math.cos(math.radians(55)):    # corner angle outside 55..125 deg
            return False
    sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    asp = max(sides[0] + sides[2], 1) / max(sides[1] + sides[3], 1)
    asp = max(asp, 1.0 / asp)
    return asp < 5.0


def _candidates(g: np.ndarray) -> List[np.ndarray]:
    h, w = g.shape
    gb = cv2.GaussianBlur(g, (0, 0), 2.0)
    masks = []
    otsu, _ = cv2.threshold(gb, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    levels = sorted(set([int(otsu)] + [int(np.percentile(gb, p)) for p in (20, 35, 50, 65, 80, 90)]))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for t in levels:
        for inv in (False, True):
            m = (gb < t) if not inv else (gb > t)
            m = m.astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
            masks.append(m)
    # edge-closed regions
    e = cv2.Canny(gb, 20, 60)
    e = cv2.dilate(e, np.ones((3, 3), np.uint8))
    masks.append((255 - e) // 255)
    out = []
    for m in masks:
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < MIN_AREA * h * w * 0.6:
                continue
            comp = (lab == i).astype(np.uint8)
            # fill holes: film content contains both bright and dark parts
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            q = _quad_from_contour(cnt)
            if q is not None:
                out.append(q)
    return out


def _hough_candidates(g: np.ndarray, max_per_group: int = 9) -> List[np.ndarray]:
    """Quads from pairs of strong straight lines (film edges survive fingers,
    window bars and clips, which break the threshold masks)."""
    h, w = g.shape
    gb = cv2.GaussianBlur(g, (0, 0), 1.5)
    # thresholds from the gradient distribution: blurred photos have soft edges
    gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    hi = float(np.clip(np.percentile(mag, 92), 20.0, 300.0))
    e = cv2.Canny(gb, 0.4 * hi, hi, L2gradient=True)
    lines = cv2.HoughLines(e, 1, np.pi / 180, int(0.12 * min(h, w)))
    if lines is None:
        return []
    keep: List[Tuple[float, float]] = []
    for rho, th in lines[:, 0, :]:
        if any(abs(rho - r) < 8 and abs(th - t) < np.radians(4) for r, t in keep):
            continue
        keep.append((float(rho), float(th)))
        if len(keep) >= 40:
            break
    vert = [l for l in keep if abs(math.sin(l[1])) < math.sin(math.radians(45))][:max_per_group]
    horz = [l for l in keep if abs(math.sin(l[1])) >= math.sin(math.radians(45))][:max_per_group]

    def inter(l1, l2):
        (r1, t1), (r2, t2) = l1, l2
        A = np.array([[math.cos(t1), math.sin(t1)], [math.cos(t2), math.sin(t2)]])
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        return np.linalg.solve(A, np.array([r1, r2]))

    out = []
    for i in range(len(vert)):
        for j in range(i + 1, len(vert)):
            for k in range(len(horz)):
                for m in range(k + 1, len(horz)):
                    pts = [inter(vert[a_], horz[b_]) for a_ in (i, j) for b_ in (k, m)]
                    if any(p is None for p in pts):
                        continue
                    pts = np.array(pts)
                    if (pts[:, 0].min() < -0.1 * w or pts[:, 0].max() > 1.1 * w or pts[:, 1].min() < -0.1 * h
                            or pts[:, 1].max() > 1.1 * h):
                        continue
                    out.append(_order(pts))
    return out


def find_film_quad(image: np.ndarray, spine: Optional[np.ndarray] = None
                   ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Film quadrilateral (TL, TR, BR, BL) in input pixels, or None.
    ``spine``: optional (M,2) centreline points in input pixels; when given,
    only quads containing the spine are kept and the tightest good one wins
    (the film rather than the lightbox panel or the monitor screen)."""
    g = _gray(image)
    H0, W0 = g.shape
    s = WORK_LONG / float(max(H0, W0))
    gs = cv2.resize(g, (max(8, int(round(W0 * s))), max(8, int(round(H0 * s)))), interpolation=cv2.INTER_AREA)
    gs = cv2.normalize(gs, None, 0, 255, cv2.NORM_MINMAX)
    h, w = gs.shape
    sp = None if spine is None or len(spine) < 10 else np.asarray(spine, np.float32) * s
    good = []
    seen = []
    for q in _candidates(gs) + _hough_candidates(gs):
        if not _plausible(q, (h, w)):
            continue
        if any(np.abs(q - p).max() < 4 for p in seen):
            continue
        seen.append(q)
        area = cv2.contourArea(q.astype(np.float32)) / float(h * w)
        sc, border, cons = _side_scores(gs, q)
        n_border = sum(border)
        if n_border > 2 or area > MAX_AREA_INNER:
            continue
        inner = [c for c, b in zip(sc, border) if not b]
        icons = [c for c, b in zip(cons, border) if not b]
        if not inner:
            continue
        if min(inner) < MIN_SIDE_CONTRAST or min(icons) < MIN_SIDE_CONSISTENCY:
            continue
        if sp is not None:
            qc = q.astype(np.float32).reshape(-1, 1, 2)
            inside = np.mean([cv2.pointPolygonTest(qc, (float(x), float(y)), True) > -0.01 * max(h, w)
                              for x, y in sp])
            if inside < 0.9:
                continue
        score = float(np.mean(icons)) * min(1.0, float(np.mean(inner)) / 0.2) * (1.0 - 0.15 * n_border) \
            * min(1.0, area / 0.3) ** 0.5
        good.append((score, area, q, {"side_contrast": [round(v, 3) for v in sc],
                                      "side_consistency": [round(v, 2) for v in cons],
                                      "border_sides": int(n_border), "area_frac": round(area, 3)}))
    if not good:
        return None, {"quad_found": False, "n_candidates": len(seen), "spine_used": sp is not None}
    top = max(g_[0] for g_ in good)
    if sp is not None:
        # tightest quad among the good ones around the spine
        pick = min([g_ for g_ in good if g_[0] >= 0.6 * top], key=lambda g_: g_[1])
    else:
        pick = max(good, key=lambda g_: g_[0])
    score, _, best, info = pick
    info.update({"quad_found": True, "quad_score": round(score, 4), "n_candidates": len(seen),
                 "spine_used": sp is not None})
    return best / s, info


def _rect_aspect(q: np.ndarray, hw: Tuple[int, int]) -> Tuple[float, float, str]:
    """Width/height of the real rectangle seen as quad q (TL, TR, BR, BL), and f."""
    h, w = hw
    u0, v0 = (w - 1) / 2.0, (h - 1) / 2.0
    m1, m2, m4, m3 = [np.array([p[0] - u0, p[1] - v0, 1.0]) for p in q]   # m1 TL, m2 TR, m3 BL, m4 BR
    try:
        k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
        k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
        n2 = k2 * m2 - m1
        n3 = k3 * m3 - m1
        f_default = 0.78 * max(h, w)
        method = "default_f"
        f = f_default
        if abs(n2[2] * n3[2]) > 1e-9:
            f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
            if f2 > 0:
                fe = math.sqrt(f2)
                if 0.45 * max(h, w) < fe < 2.0 * max(h, w):
                    f, method = fe, "estimated_f"
        num = (n2[0] ** 2 + n2[1] ** 2) / f ** 2 + n2[2] ** 2
        den = (n3[0] ** 2 + n3[1] ** 2) / f ** 2 + n3[2] ** 2
        asp = math.sqrt(num / den)
        if not (0.15 < asp < 6.0) or not math.isfinite(asp):
            raise ValueError
        return asp, f, method
    except (ValueError, ZeroDivisionError, FloatingPointError):
        top = np.linalg.norm(q[1] - q[0]); bot = np.linalg.norm(q[2] - q[3])
        lef = np.linalg.norm(q[3] - q[0]); rig = np.linalg.norm(q[2] - q[1])
        return (top + bot) / max(lef + rig, 1e-6), 0.0, "sides"


def _clean_photometric(g: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Linear-light floor subtraction and gain division with smooth fields,
    glare in-painting, full-range stretch."""
    h, w = g.shape
    x = g.astype(np.float32) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
    # glare: near-saturated compact blobs
    sat = (g >= 250).astype(np.uint8)
    n_glare = 0
    if sat.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(sat, connectivity=8)
        gm = np.zeros_like(sat)
        for i in range(1, n):
            if 0.0003 * h * w <= st[i, cv2.CC_STAT_AREA] < 0.02 * h * w:
                gm[lab == i] = 1
                n_glare += 1
        if gm.any():
            gm = cv2.dilate(gm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            s = 512.0 / max(h, w)
            if s < 1:
                small = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                sm = cv2.resize(gm, (int(w * s), int(h * s)), interpolation=cv2.INTER_NEAREST)
                inp = cv2.inpaint(small, sm, 5, cv2.INPAINT_TELEA)
                inp = cv2.resize(inp, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                inp = cv2.inpaint(g, gm, 5, cv2.INPAINT_TELEA)
            xi = inp.astype(np.float32) / 255.0
            li = np.where(xi <= 0.04045, xi / 12.92, ((xi + 0.055) / 1.055) ** 2.4).astype(np.float32)
            lin = np.where(gm > 0, li, lin)
    # smooth floor / ceiling fields from block percentiles
    nb = 8
    bh, bw = max(1, h // nb), max(1, w // max(2, int(round(nb * w / max(h, 1)))))
    gy, gx = max(1, h // bh), max(1, w // bw)
    small = cv2.resize(lin, (gx * 8, gy * 8), interpolation=cv2.INTER_AREA)
    lo = np.zeros((gy, gx), np.float32)
    hi = np.zeros((gy, gx), np.float32)
    for i in range(gy):
        for j in range(gx):
            blk = small[i * 8:(i + 1) * 8, j * 8:(j + 1) * 8]
            lo[i, j] = np.percentile(blk, 5)
            hi[i, j] = np.percentile(blk, 97)
    # floor: the darkest part of the neighbourhood (haze is smooth); ceiling: brightest
    lo = cv2.erode(lo, np.ones((3, 3), np.uint8))
    hi = cv2.dilate(hi, np.ones((3, 3), np.uint8))
    lo = cv2.GaussianBlur(lo, (0, 0), 1.0)
    hi = cv2.GaussianBlur(hi, (0, 0), 1.0)
    floor = cv2.resize(lo, (w, h), interpolation=cv2.INTER_CUBIC)
    ceil = cv2.resize(hi, (w, h), interpolation=cv2.INTER_CUBIC)
    floor = np.clip(floor, 0, None) * 0.9
    gain = np.maximum(ceil - floor, 1e-3)
    r = np.clip((lin - floor) / gain, 0, 1)
    out = np.power(r, 1 / 2.2)
    lo_p, hi_p = np.percentile(out, [0.5, 99.5])
    out = np.clip((out - lo_p) / max(hi_p - lo_p, 1e-3), 0, 1)
    return np.round(out * 255).astype(np.uint8), {"glare_blobs": n_glare}


def _rot90_h(k: int, w: int, h: int) -> np.ndarray:
    """Homography of np.rot90(img, k) (counter-clockwise k quarter turns) for a w x h image."""
    k %= 4
    if k == 0:
        return np.eye(3)
    if k == 1:   # (x, y) -> (y, w-1-x)
        return np.array([[0, 1, 0], [-1, 0, w - 1], [0, 0, 1.0]])
    if k == 2:
        return np.array([[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1.0]])
    return np.array([[0, -1, h - 1], [1, 0, 0], [0, 0, 1.0]])


def _orient_eval(est: Any, img: np.ndarray) -> Tuple[float, float]:
    """(method-2 quality, lower-vs-upper spine band width ratio). The lumbar
    spine is wider than the upper thoracic spine, so the ratio is > 1 when the
    image is upright (all 118 + 27 test films in a check: 100%)."""
    try:
        r = est.predict(img)
        prob = getattr(est, "last_prob", None)
    except Exception:
        return 0.0, float("nan")
    q = float(getattr(r, "quality", 0.0))
    if prob is None:
        return q, float("nan")
    band = np.asarray(prob)[0] > 0.5
    rows = np.where(band.any(axis=1))[0]
    if len(rows) < 20:
        return q, float("nan")
    wdt = band.sum(axis=1).astype(np.float64)
    y0, y1 = int(rows[0]), int(rows[-1])
    L = y1 - y0
    top = wdt[y0 + int(0.05 * L):y0 + int(0.3 * L) + 1]
    bot = wdt[y1 - int(0.3 * L):y1 - int(0.05 * L) + 1]
    return q, float(bot.mean() / max(top.mean(), 1.0))


def rectify_photo(image: np.ndarray, orient: Any = None, force: bool = False,
                  clean: bool = True,
                  spine_rotations: Optional[bool] = None,
                  fallback_unconstrained: Optional[bool] = None) -> RectifyResult:
    """See the module docstring. ``orient``: optional centreline estimator used
    to choose between upright candidates. ``force``: treat as a photo even
    without colour or a film quad (orientation + photometric clean-up)."""
    g = _gray(image)
    h, w = g.shape
    chroma = chroma_level(image)
    if chroma <= PHOTO_CHROMA and not force:
        # a grey image (a digital film, a scan): never touched. Phone photos are
        # colour JPEGs; in a check, a film's own inner edges (collimation,
        # torso vs. background) were mistaken for a film outline on grey films.
        return RectifyResult(image=g, H=np.eye(3), applied=False,
                             info={"chroma": round(chroma, 2), "is_photo": False, "reason": "grey image"})
    spine = None
    if orient is not None:
        try:
            cl = orient.predict(g)
            pts = np.asarray(getattr(cl, "points", np.zeros((0, 2))), np.float32).reshape(-1, 2)
            if len(pts) >= 10 and float(getattr(cl, "quality", 0.0)) >= SPINE_CHECK_QUALITY:
                spine = pts
        except Exception:
            spine = None
    quad, qinfo = find_film_quad(g, spine=spine)
    use_rot = SPINE_ROTATIONS if spine_rotations is None else bool(spine_rotations)
    if quad is None and orient is not None and use_rot:
        # the spine model expects an upright film: on a photo turned by a quarter
        # (or upside down) its centreline is poor and the containment check
        # rejects the right outline. Retry with the best spine over the turns.
        best = None
        for kk in (1, 3, 2):
            try:
                gr = np.ascontiguousarray(np.rot90(g, kk))
                cl = orient.predict(gr)
                q_ = float(getattr(cl, "quality", 0.0))
                pts = np.asarray(getattr(cl, "points", np.zeros((0, 2))), np.float64).reshape(-1, 2)
            except Exception:
                continue
            if len(pts) >= 10 and q_ >= SPINE_CHECK_QUALITY and (best is None or q_ > best[0]):
                Hinv = np.linalg.inv(_rot90_h(kk, w, h))
                hom = np.hstack([pts, np.ones((len(pts), 1))]) @ Hinv.T
                best = (q_, kk, (hom[:, :2] / hom[:, 2:3]).astype(np.float32))
        if best is not None:
            quad, qinfo = find_film_quad(g, spine=best[2])
            qinfo["spine_turns"] = int(best[1])
    use_fb = QUAD_FALLBACK if fallback_unconstrained is None else bool(fallback_unconstrained)
    if quad is None and spine is not None and use_fb:
        quad, qinfo2 = find_film_quad(g, spine=None)
        if quad is not None:
            qinfo = dict(qinfo2, spine_fallback=True)
    info: Dict[str, Any] = {"chroma": round(chroma, 2), **qinfo}
    if quad is not None and chroma <= PHOTO_CHROMA and not force and (
            qinfo.get("border_sides", 0) > 0 or qinfo.get("area_frac", 1.0) > GREY_MAX_AREA):
        # a grey image: only a film lying fully inside the frame with background
        # all around counts (a digital film's own collimation edges do not)
        info["quad_rejected"] = "grey image without a film fully inside the frame"
        quad = None
    forced_grey = bool(force) and chroma <= PHOTO_CHROMA
    if quad is not None and forced_grey and FORCED_GREY_NO_OUTLINE:
        info["quad_rejected"] = "grey image forced through the photo path"
        quad = None
    is_photo = force or quad is not None or chroma > PHOTO_CHROMA
    info["is_photo"] = bool(is_photo)
    if not is_photo:
        return RectifyResult(image=g, H=np.eye(3), applied=False, info=info)
    H = np.eye(3)
    out = g
    if quad is not None:
        asp, f, method = _rect_aspect(quad, (h, w))
        sides = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
        # output height ~ the longer of the two vertical sides (no upsampling beyond the photo)
        oh = max(sides[1], sides[3])
        ow = oh * asp
        if max(ow, oh) > 1.15 * max(h, w):
            sc = 1.15 * max(h, w) / max(ow, oh)
            ow, oh = ow * sc, oh * sc
        ow, oh = max(16, int(round(ow))), max(16, int(round(oh)))
        dst = np.array([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], np.float32)
        H = cv2.getPerspectiveTransform(quad.astype(np.float32), dst).astype(np.float64)
        out = cv2.warpPerspective(g, H, (ow, oh), flags=cv2.INTER_AREA if max(ow, oh) < max(h, w) * 0.7
                                  else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        info.update({"aspect": round(asp, 4), "focal_px": round(f, 1), "aspect_method": method,
                     "quad": np.round(quad, 1).tolist()})
    # orientation: spine films are portrait
    oh, ow = out.shape
    if quad is not None:
        # the film's own shape: spine films are portrait
        cands = [0, 2] if oh >= ow else [1, 3]
    else:
        # the photo frame says nothing about the film: upright unless the spine model clearly prefers a quarter turn
        cands = [0, 1, 3]
    k = cands[0]
    if orient is not None:
        ev: Dict[int, Tuple[float, float]] = {}

        def get(kk: int) -> Tuple[float, float]:
            if kk not in ev:
                ev[kk] = _orient_eval(orient, np.ascontiguousarray(np.rot90(out, kk)))
            return ev[kk]

        if quad is None:
            # upright unless a quarter turn is clearly better for the spine model
            j = max(cands, key=lambda kk: get(kk)[0])
            k0 = j if get(j)[0] > get(0)[0] + ORIENT_MARGIN else 0
        else:
            k0 = cands[0]
        k1 = (k0 + 2) % 4
        (qa, ra), (qb, rb) = get(k0), get(k1)
        k = k0
        if np.isfinite(ra) and np.isfinite(rb):
            if k0 == 0:
                # people hold a film the right way up: an upright-looking photo is
                # never turned upside down (the width cue is unreliable on photos)
                pass
            elif rb > ra:
                k = k1
        info["orient_quality"] = {str(kk): round(v[0], 3) for kk, v in ev.items()}
        info["orient_width_ratio"] = {str(kk): round(v[1], 3) for kk, v in ev.items() if np.isfinite(v[1])}
    elif quad is None:
        k = 0
    if k:
        R = _rot90_h(k, out.shape[1], out.shape[0])
        out = np.ascontiguousarray(np.rot90(out, k))
        H = R @ H
    info["quarter_turns"] = int(k)
    if quad is None and orient is not None and not (forced_grey and FORCED_GREY_NO_DESKEW):
        # no film outline: level the spine axis (chord of the centreline)
        try:
            cl = orient.predict(out)
            pts = np.asarray(getattr(cl, "points", np.zeros((0, 2))), np.float64).reshape(-1, 2)
            ok = len(pts) >= 20 and float(getattr(cl, "quality", 0.0)) >= SPINE_CHECK_QUALITY
        except Exception:
            ok = False
        if ok:
            n = max(2, len(pts) // 10)
            top, bot = pts[:n].mean(axis=0), pts[-n:].mean(axis=0)
            ang = math.degrees(math.atan2(bot[0] - top[0], bot[1] - top[1]))   # + = bottom to the right
            info["spine_axis_deg"] = round(ang, 2)
            if DESKEW_MIN_DEG <= abs(ang) <= DESKEW_MAX_DEG:
                oh, ow = out.shape
                c = ((ow - 1) / 2.0, (oh - 1) / 2.0)
                M = cv2.getRotationMatrix2D(c, -ang, 1.0)
                cos, sin = abs(M[0, 0]), abs(M[0, 1])
                nw, nh = int(round(oh * sin + ow * cos)), int(round(oh * cos + ow * sin))
                M[0, 2] += (nw - ow) / 2.0
                M[1, 2] += (nh - oh) / 2.0
                out = cv2.warpAffine(out, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                H = np.vstack([M, [0, 0, 1.0]]) @ H
                info["deskew_deg"] = round(-ang, 2)
    if clean and (quad is not None or NOFOUND_CLEAN):
        out, pinfo = _clean_photometric(out)
        info.update(pinfo)
    elif clean:
        # no film outline: the frame still holds background, which local
        # flattening would amplify; a global stretch only
        lo, hi = np.percentile(out, [0.5, 99.5])
        out = np.clip((out.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
    return RectifyResult(image=out, H=H, applied=True, info=info)
