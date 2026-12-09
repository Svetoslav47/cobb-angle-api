"""Physically motivated simulator of a phone photo of an X-ray film.

    photo_bgr, lm_photo, meta = simulate_photo(film_gray, landmarks, severity, rng)

The film (a grey radiograph, bones bright) is placed as a plane in 3-D in front
of a pinhole phone camera and photographed in one of three scenes:

* ``lightbox``  film clipped on a lightbox: bright panel around the film with
  fluorescent-tube banding, panel frame and wall beyond, film clips;
* ``window``    film held against a window: bright, partly textured sky and
  buildings behind, window bars, fingers holding the film edges;
* ``monitor``   film shown on a monitor in a viewer: dark viewer UI, bezel,
  desk/wall around, RGB sub-pixel grid photographed by a sensor without an
  anti-alias filter (moire emerges from the sampling, it is not painted on),
  off-axis contrast loss.

Rendering is done in linear light: backlight x film transmission (or screen
luminance), plus additive light (room reflections on the glossy film/screen,
veiling glare from the bright surround), white-balance casts that differ for
backlight and reflections, vignetting, then the camera: defocus + hand-shake
blur, auto-exposure on the bright surround, shot + read noise with chroma
noise, a tone curve, sharpening (halos), JPEG with 4:2:0 chroma.

Geometry is one homography H (film pixels -> photo pixels): out-of-plane tilt
up to ~25 deg, in-plane roll up to ~20 deg and sometimes a quarter turn, the
film occupying part of the frame, film edges sometimes cut off. The landmarks
are carried through exactly the same H. Everything is deterministic for a
given ``rng`` state. Severity 1..3.

Not simulated (see the build script's notes): lens distortion, rolling
shutter, demosaicing artefacts, multi-frame HDR / local tone mapping, curled
or folded film, a person photographing a printed paper copy.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

__all__ = ["simulate_photo", "SCENES", "apply_h"]

SCENES = ("lightbox", "window", "monitor")
SCENE_P = (0.35, 0.25, 0.40)

# per severity (index 0..2 = severity 1..3)
_TILT = [(0.0, 8.0), (6.0, 16.0), (12.0, 25.0)]        # out-of-plane tilt, deg (total)
_ROLL = [5.0, 12.0, 20.0]                                 # in-plane roll, +- deg
_QUARTER_P = [0.05, 0.12, 0.2]                            # quarter-turn probability
_SCALE = [(0.80, 1.0), (0.62, 0.97), (0.50, 0.95)]        # linear scale vs "film fits frame"
_CUT_P = [0.1, 0.35, 0.55]                                # film edge cut off
_ILLUM = [(0.05, 0.15), (0.12, 0.3), (0.25, 0.5)]         # backlight non-uniformity amplitude
_VIGN = [(0.05, 0.2), (0.15, 0.35), (0.3, 0.5)]           # corner fall-off
_HAZE = [(0.005, 0.025), (0.02, 0.06), (0.05, 0.12)]      # additive diffuse light / mean luminance
_GLARE_N = [(0, 1), (1, 2), (1, 3)]
_GLARE_I = [(0.15, 0.5), (0.3, 1.0), (0.6, 2.5)]          # peak, x backlight (>=1 saturates)
_DEFOCUS = [(0.0, 0.0006), (0.0004, 0.0012), (0.0009, 0.0024)]  # gaussian sigma x frame diag
_MOTION = [(0.0, 0.0008), (0.0, 0.002), (0.001, 0.0045)]  # streak length x frame diag
_ISO_GAIN = [(1.0, 2.0), (1.5, 4.0), (3.0, 8.0)]          # noise multiplier
_JPEG_Q = [(85, 95), (72, 90), (55, 80)]
_CAST = [0.04, 0.08, 0.14]                                 # white-balance error amplitude
_FINGERS_P = {"lightbox": 0.25, "window": 0.9, "monitor": 0.0}


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to (..., 2) points."""
    a = np.asarray(pts, np.float64)
    flat = a.reshape(-1, 2)
    hom = np.hstack([flat, np.ones((len(flat), 1))]) @ np.asarray(H, np.float64).T
    out = hom[:, :2] / hom[:, 2:3]
    return out.reshape(a.shape)


def _u(rng, lohi):
    return float(rng.uniform(lohi[0], lohi[1]))


def _rot(ax: str, deg: float) -> np.ndarray:
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    if ax == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if ax == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _camera_h(fw: float, fh: float, tilt_x: float, tilt_y: float, roll: float, f: float) -> np.ndarray:
    """Film pixels -> normalised image plane (camera centred at 0) for a film of
    unit long side at distance 1.6, rotated by tilt_x / tilt_y / roll (deg)."""
    s = 1.0 / max(fw, fh)
    N = np.array([[s, 0, -0.5 * fw * s], [0, s, -0.5 * fh * s], [0, 0, 1.0]])
    R = _rot("z", roll) @ _rot("x", tilt_x) @ _rot("y", tilt_y)
    t = np.array([0.0, 0.0, 1.6])
    P = np.column_stack([R[:, 0], R[:, 1], t])     # plane z=0 -> camera
    K = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1.0]])
    return K @ P @ N


def _quad(H, w, h):
    return apply_h(H, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64))


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; large sigmas are done on a downsampled copy (fast)."""
    if sigma <= 6.0:
        return cv2.GaussianBlur(x, (0, 0), max(0.3, sigma))
    f = sigma / 3.0
    h, w = x.shape[:2]
    sw, sh = max(2, int(round(w / f))), max(2, int(round(h / f)))
    small = cv2.resize(x, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 3.0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _smooth_noise(rng, h, w, scale_px, octaves=3):
    """Smooth random field ~N(0,1)-ish with features of ~scale_px."""
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    for o in range(octaves):
        sc = max(2.0, scale_px / (2 ** o))
        gh, gw = max(2, int(h / sc) + 2), max(2, int(w / sc) + 2)
        g = rng.normal(0, 1, size=(gh, gw)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        amp *= 0.5
    return out / 1.5


def _fill_poly(mask_shape, quad, value=1.0):
    m = np.zeros(mask_shape, np.float32)
    cv2.fillConvexPoly(m, np.round(quad * 16).astype(np.int32), value, lineType=cv2.LINE_AA, shift=4)
    return m


def _scale_quad(q, k):
    c = q.mean(axis=0)
    return c + (q - c) * k


def _film_texture(film: np.ndarray, rng, lm_box) -> np.ndarray:
    """Film as transmitted luminance factor in [0,1]: perceptual grey -> linear,
    plus burned-in annotation markers and a little film grain."""
    h, w = film.shape
    out = film.copy()
    # side marker / annotation box in a corner away from the spine labels
    if rng.random() < 0.6:
        x0, y0, x1, y1 = lm_box
        size = max(12, int(0.035 * max(h, w)))
        for _ in range(3):
            cx = int(rng.uniform(0.04, 0.2) * w) if rng.random() < 0.5 else int(rng.uniform(0.8, 0.96) * w)
            cy = int(rng.uniform(0.03, 0.15) * h) if rng.random() < 0.6 else int(rng.uniform(0.85, 0.97) * h)
            if x0 - size < cx < x1 + size and y0 - size < cy < y1 + size:
                continue
            txt = "R" if rng.random() < 0.5 else "L"
            cv2.putText(out, txt, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, size / 22.0, 255,
                        max(1, size // 8), cv2.LINE_AA)
            break
    g2 = out.astype(np.float32) / 255.0
    lin = np.power(g2, 2.2)
    grain = rng.normal(0, 0.015, size=(h // 2 + 1, w // 2 + 1)).astype(np.float32)
    grain = cv2.resize(grain, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(lin * (1.0 + grain), 0, 1)


def _finger(canvas_shape, quad, rng, lm_hull, scale):
    """Mask of 1-3 fingers/thumb overlapping the film edge, never on the labels."""
    H, W = canvas_shape
    mask = np.zeros((H, W), np.float32)
    n = int(rng.integers(1, 4))
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for _ in range(n):
        e = edges[int(rng.choice([1, 3, 0, 2], p=[0.35, 0.35, 0.15, 0.15]))]
        a, b = quad[e[0]], quad[e[1]]
        t = rng.uniform(0.15, 0.85)
        p = a + (b - a) * t
        d = b - a
        nrm = np.array([d[1], -d[0]]) / (np.linalg.norm(d) + 1e-9)
        cen = quad.mean(axis=0)
        if np.dot(cen - p, nrm) < 0:
            nrm = -nrm                                 # pointing into the film
        width = scale * rng.uniform(0.045, 0.075)
        length = scale * rng.uniform(0.12, 0.25)
        inside = rng.uniform(0.15, 0.5) * length       # how far into the film
        tip = p + nrm * inside
        base = tip - nrm * length
        # reject if the finger would cover a label
        seg = np.linspace(0, 1, 20)[:, None]
        pts = base + (tip - base) * seg
        dist = np.min(np.hypot(*(pts[:, None, :] - lm_hull[None]).transpose(2, 0, 1)), axis=1)
        if np.any(dist < width * 0.9):
            continue
        m = np.zeros((H, W), np.uint8)
        cv2.line(m, tuple(np.round(base).astype(int)), tuple(np.round(tip).astype(int)), 255,
                 int(max(3, width)), cv2.LINE_AA)
        cv2.circle(m, tuple(np.round(tip).astype(int)), int(max(2, width / 2)), 255, -1, cv2.LINE_AA)
        mask = np.maximum(mask, m.astype(np.float32) / 255.0)
    if mask.any():
        mask = _blur(mask, max(1.0, 0.004 * scale))
    return mask


def _render_screen(film_lin: np.ndarray, H_film_to_canvas: np.ndarray, canvas_hw, rng,
                   ss: int) -> Tuple[np.ndarray, np.ndarray]:
    """Monitor: film resampled to screen pixels, each drawn as RGB stripes with
    gaps, warped onto a supersampled canvas and box-filtered by the sensor."""
    Hc, Wc = canvas_hw
    q = _quad(H_film_to_canvas, film_lin.shape[1], film_lin.shape[0])
    film_h_px = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    cam_per_screen = rng.uniform(0.9, 2.6)               # camera pixels per screen pixel
    sh = max(32, int(film_h_px / cam_per_screen))
    sw = max(16, int(round(sh * film_lin.shape[1] / film_lin.shape[0])))
    screen = cv2.resize(film_lin, (sw, sh), interpolation=cv2.INTER_AREA)
    k = 3
    tex = np.repeat(np.repeat(screen, k, axis=0), k, axis=1)
    sub = np.zeros((k, k, 3), np.float32)
    fill = rng.uniform(0.65, 0.9)
    for c in range(3):                                   # BGR order: R stripe left
        sub[:, 2 - c, c] = 3.0 * fill
    sub[k - 1, :, :] *= rng.uniform(0.3, 0.8)            # dark row between pixel rows
    tile = np.tile(sub, (sh, sw, 1))
    tex3 = tex[..., None] * tile
    # texture pixel -> film pixel -> canvas (supersampled)
    S = np.array([[film_lin.shape[1] / (sw * k), 0, 0.5 * film_lin.shape[1] / (sw * k) - 0.5],
                  [0, film_lin.shape[0] / (sh * k), 0.5 * film_lin.shape[0] / (sh * k) - 0.5], [0, 0, 1]])
    SS = np.diag([ss, ss, 1.0])
    Ht = SS @ H_film_to_canvas @ S
    big = cv2.warpPerspective(tex3, Ht, (Wc * ss, Hc * ss), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)
    small = cv2.resize(big, (Wc, Hc), interpolation=cv2.INTER_AREA)
    m = cv2.warpPerspective(np.ones(film_lin.shape, np.float32), H_film_to_canvas, (Wc, Hc),
                            flags=cv2.INTER_LINEAR)
    return small, m


def simulate_photo(film: np.ndarray, landmarks: np.ndarray, severity: int, rng: np.random.Generator,
                   scene: Optional[str] = None, out_long: Optional[int] = None
                   ) -> Optional[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
    """Return (photo BGR uint8, landmarks in photo pixels, meta) or None when the
    sampled geometry would push a label outside the frame (caller retries)."""
    assert 1 <= severity <= 3
    si = severity - 1
    if film.ndim == 3:
        film = cv2.cvtColor(film, cv2.COLOR_BGR2GRAY)
    lm = np.asarray(landmarks, np.float64)
    fh0, fw0 = film.shape
    scene = scene or str(rng.choice(SCENES, p=SCENE_P))
    meta: Dict[str, Any] = {"scene": scene, "severity": severity}

    # ---------------------------------------------------------------- geometry
    long_side = int(out_long or rng.integers(1600, 2601))
    tilt = _u(rng, _TILT[si])
    phi = rng.uniform(0, 2 * np.pi)
    tilt_x, tilt_y = tilt * math.sin(phi), tilt * math.cos(phi)
    roll = rng.uniform(-_ROLL[si], _ROLL[si])
    quarter = rng.random() < _QUARTER_P[si]
    if quarter:
        roll += 90.0 if rng.random() < 0.5 else -90.0
    film_portrait = fh0 >= fw0
    landscape = (film_portrait == quarter)                # frame orientation follows the film
    if rng.random() < 0.1:
        landscape = not landscape                         # sometimes the "wrong" way round
    W, H = (long_side, int(long_side * 3 / 4)) if landscape else (int(long_side * 3 / 4), long_side)
    f = rng.uniform(0.70, 0.85) * long_side
    Hn = _camera_h(fw0, fh0, tilt_x, tilt_y, roll, f)
    q = _quad(Hn, fw0, fh0)
    bw, bh = np.ptp(q[:, 0]), np.ptp(q[:, 1])
    fit = min(W / bw, H / bh)
    k = _u(rng, _SCALE[si])
    cut = rng.random() < _CUT_P[si]
    if cut:
        k = min(1.12, k * rng.uniform(1.02, 1.12) / max(k, 0.85))
    sc = fit * k
    A = np.diag([sc, sc, 1.0])
    q = apply_h(A @ Hn, np.array([[0, 0], [fw0 - 1, 0], [fw0 - 1, fh0 - 1], [0, fh0 - 1]], np.float64))
    lmq = apply_h(A @ Hn, lm)
    # translation: random position, labels inside with margin; film may overhang when cut
    margin = 0.02 * min(W, H)
    lx0, ly0 = lmq[..., 0].min(), lmq[..., 1].min()
    lx1, ly1 = lmq[..., 0].max(), lmq[..., 1].max()
    qx0, qy0, qx1, qy1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
    # allowed translation ranges
    if cut:
        tx_lo, tx_hi = margin - lx0, W - margin - lx1
        ty_lo, ty_hi = margin - ly0, H - margin - ly1
        over = 0.06
        tx_lo = max(tx_lo, -qx0 - over * (qx1 - qx0)); tx_hi = min(tx_hi, W - qx1 + over * (qx1 - qx0))
        ty_lo = max(ty_lo, -qy0 - over * (qy1 - qy0)); ty_hi = min(ty_hi, H - qy1 + over * (qy1 - qy0))
    else:
        tx_lo, tx_hi = -qx0 + 2, W - qx1 - 2
        ty_lo, ty_hi = -qy0 + 2, H - qy1 - 2
    if tx_lo > tx_hi or ty_lo > ty_hi:
        return None
    # bias towards the centre (people centre the film), more spread at higher severity
    spread = [0.35, 0.6, 0.9][si]
    tx = 0.5 * (tx_lo + tx_hi) + 0.5 * (tx_hi - tx_lo) * spread * rng.uniform(-1, 1)
    ty = 0.5 * (ty_lo + ty_hi) + 0.5 * (ty_hi - ty_lo) * spread * rng.uniform(-1, 1)
    T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])
    Hf = T @ A @ Hn                                         # film px -> photo px
    q = _quad(Hf, fw0, fh0)
    lmp = apply_h(Hf, lm)
    if lmp[..., 0].min() < 1 or lmp[..., 1].min() < 1 or lmp[..., 0].max() > W - 2 or lmp[..., 1].max() > H - 2:
        return None
    frame = _fill_poly((H, W), q)
    meta.update({"tilt_deg": round(tilt, 2), "tilt_x": round(tilt_x, 2), "tilt_y": round(tilt_y, 2),
                 "roll_deg": round(float(roll), 2), "quarter_turn": bool(quarter), "frame_wh": [W, H],
                 "focal_px": round(float(f), 1), "cut": bool(cut),
                 "film_area_frac": round(float(frame.mean()), 3)})

    # film at the working resolution (about 1.3x its size in the photo)
    film_h_photo = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    ds = min(1.0, 1.3 * film_h_photo / fh0)
    if ds < 1.0:
        fw1, fh1 = max(8, int(round(fw0 * ds))), max(8, int(round(fh0 * ds)))
        film_w = cv2.resize(film, (fw1, fh1), interpolation=cv2.INTER_AREA)
    else:
        film_w = film
        fw1, fh1 = fw0, fh0
    S1 = np.array([[fw0 / fw1, 0, 0.5 * fw0 / fw1 - 0.5], [0, fh0 / fh1, 0.5 * fh0 / fh1 - 0.5], [0, 0, 1]])
    Hw = Hf @ S1                                           # working film px -> photo px
    lm_box = (apply_h(np.linalg.inv(S1), lm)[..., 0].min(), apply_h(np.linalg.inv(S1), lm)[..., 1].min(),
              apply_h(np.linalg.inv(S1), lm)[..., 0].max(), apply_h(np.linalg.inv(S1), lm)[..., 1].max())
    trans = _film_texture(film_w, rng, lm_box)               # linear transmission / screen value

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    diag = math.hypot(W, H)
    cen = q.mean(axis=0)
    lm_hull = lmp.reshape(-1, 2)[::2]

    # ---------------------------------------------------------------- scene
    backlight = np.zeros((H, W), np.float32)               # luminance behind / of the film
    surround = np.zeros((H, W, 3), np.float32)             # everything not film (linear RGB, BGR order)
    illum_amp = _u(rng, _ILLUM[si])
    film_rgb_gain = np.ones(3, np.float32)
    if scene == "lightbox":
        panel = _scale_quad(q, rng.uniform(1.08, 1.5))
        panel += rng.uniform(-0.04, 0.04, size=2) * np.array([W, H])
        pm = _fill_poly((H, W), panel)
        ntube = int(rng.integers(2, 5))
        # tubes run along the panel's long axis
        u = ((xx - cen[0]) * math.cos(math.radians(roll)) + (yy - cen[1]) * math.sin(math.radians(roll)))
        period = max(20.0, np.ptp(panel[:, 0]) / ntube)
        tubes = 0.5 + 0.5 * np.cos(2 * np.pi * u / period + rng.uniform(0, 6.3))
        grad = ((xx - cen[0]) * rng.normal() + (yy - cen[1]) * rng.normal()) / diag
        bl = 1.0 + illum_amp * (0.6 * (tubes - 0.5) + 0.8 * grad + 0.3 * _smooth_noise(rng, H, W, diag / 4))
        backlight = np.clip(bl, 0.3, 1.6).astype(np.float32)
        wall = rng.uniform(0.04, 0.25) * (1 + 0.15 * _smooth_noise(rng, H, W, diag / 6))
        frame_ring = _fill_poly((H, W), _scale_quad(panel, 1.04)) - pm
        tint = np.array([rng.uniform(0.95, 1.1), rng.uniform(0.98, 1.08), rng.uniform(0.85, 1.0)], np.float32)
        lb_col = np.array([1.0 + rng.normal(0, 0.03), 1.0 + abs(rng.normal(0, 0.04)), 1.0 + rng.normal(0, 0.05)],
                          np.float32)                     # fluorescent: slightly green/blue
        surround = (wall[..., None] * tint * (1 - pm[..., None])
                    + (backlight * pm)[..., None] * lb_col
                    - 0.7 * (np.clip(frame_ring, 0, 1) * wall)[..., None])
        film_rgb_gain = lb_col
        # film clips along the top edge
        top_a, top_b = q[0], q[1]
        for t in rng.uniform(0.15, 0.85, size=int(rng.integers(0, 3))):
            p = top_a + (top_b - top_a) * t
            r = 0.02 * diag
            cv2.rectangle(surround, tuple(np.round(p - [r, r * 0.6]).astype(int)),
                          tuple(np.round(p + [r, r * 0.6]).astype(int)), (0.05, 0.05, 0.06), -1, cv2.LINE_AA)
        meta["tubes"] = ntube
    elif scene == "window":
        sky = 1.0 + 0.4 * ((yy / H) - 0.5) * rng.uniform(-1, 1) + 0.15 * _smooth_noise(rng, H, W, diag / 3)
        sky_col = np.array([1.12, 1.0, 0.9], np.float32) * rng.uniform(0.9, 1.4)   # BGR: bluish daylight
        surround = sky[..., None] * sky_col
        # buildings / trees: dark blurred shapes
        for _ in range(int(rng.integers(2, 7))):
            m = np.zeros((H, W), np.float32)
            x0 = rng.uniform(-0.1, 1.0) * W
            ww = rng.uniform(0.1, 0.4) * W
            top = rng.uniform(0.3, 0.9) * H
            cv2.rectangle(m, (int(x0), int(top)), (int(x0 + ww), H), 1.0, -1)
            if rng.random() < 0.5:
                cv2.circle(m, (int(x0 + ww / 2), int(top)), int(ww / 2), 1.0, -1)
            m = _blur(m, 0.004 * diag + 1)
            lvl = rng.uniform(0.1, 0.5)
            col = np.array([rng.uniform(0.6, 1.0), rng.uniform(0.7, 1.0), rng.uniform(0.6, 1.0)], np.float32)
            surround = surround * (1 - m[..., None]) + (lvl * m)[..., None] * col
        # window bars
        for _ in range(int(rng.integers(0, 3))):
            m = np.zeros((H, W), np.float32)
            if rng.random() < 0.5:
                x = int(rng.uniform(0.0, 1.0) * W)
                cv2.line(m, (x, 0), (x + int(rng.normal(0, 0.03) * W), H), 1.0, int(0.02 * diag))
            else:
                y = int(rng.uniform(0.0, 1.0) * H)
                cv2.line(m, (0, y), (W, y + int(rng.normal(0, 0.03) * H)), 1.0, int(0.02 * diag))
            surround = surround * (1 - m[..., None]) + (0.06 * m)[..., None]
        # the backlight through the film is the (blurred) scene behind it
        behind = _blur(cv2.cvtColor(surround, cv2.COLOR_BGR2GRAY), 0.03 * diag)
        backlight = np.clip(behind * (1 + illum_amp * _smooth_noise(rng, H, W, diag / 5)), 0.15, 2.0)
        film_rgb_gain = sky_col / sky_col.mean()
    else:  # monitor
        screen = _scale_quad(q, rng.uniform(1.03, 1.35))
        screen += rng.uniform(-0.03, 0.03, size=2) * np.array([W, H])
        sm = _fill_poly((H, W), screen)
        bez = _fill_poly((H, W), _scale_quad(screen, rng.uniform(1.03, 1.08))) - sm
        desk = rng.uniform(0.03, 0.35) * (1 + 0.25 * _smooth_noise(rng, H, W, diag / 8))
        room_col = np.array([rng.uniform(0.75, 0.95), rng.uniform(0.9, 1.0), 1.1], np.float32)  # warm room
        black = rng.uniform(0.004, 0.02)                    # screen black level
        ui = np.full((H, W), black, np.float32)
        # viewer UI: a couple of grey panels / toolbar in the screen area outside the film
        for _ in range(int(rng.integers(1, 4))):
            m = np.zeros((H, W), np.float32)
            p0 = screen[0] + (screen[1] - screen[0]) * rng.uniform(0, 1)
            cv2.circle(m, tuple(np.round(p0).astype(int)), int(rng.uniform(0.02, 0.06) * diag), 1.0, -1)
            ui += m * rng.uniform(0.01, 0.06)
        ui *= sm
        surround = (desk * (1 - np.clip(sm + bez, 0, 1)))[..., None] * room_col + \
            (0.01 * bez)[..., None] + ui[..., None] * np.array([1.05, 1.0, 0.95], np.float32)
        lum = rng.uniform(0.55, 1.0)
        off_axis = 1.0 - min(0.5, (tilt / 25.0) ** 1.5 * rng.uniform(0.15, 0.45))
        # off-axis viewing: gamma shift and luminance loss towards the far side
        grad = ((xx - cen[0]) * math.sin(math.radians(tilt_y)) + (yy - cen[1]) * math.sin(math.radians(tilt_x)))
        grad = grad / (0.5 * diag) * rng.uniform(0.5, 1.5)
        backlight = (lum * off_axis * (1.0 + illum_amp * (0.5 * grad + 0.4 * _smooth_noise(rng, H, W, diag / 3))))
        backlight = np.clip(backlight, 0.1, 1.5).astype(np.float32)
        film_rgb_gain = np.array([1.06, 1.0, 0.95], np.float32) * rng.uniform(0.97, 1.03, size=3).astype(np.float32)
        meta["screen_black"] = round(float(black), 4)
        meta["off_axis_gain"] = round(float(off_axis), 3)

    # ---------------------------------------------------------------- film layer
    ss = 2 if scene == "monitor" else 1
    if scene == "monitor":
        gam = rng.uniform(0.85, 1.25) if tilt > 8 else 1.0   # off-axis gamma shift
        val = np.power(trans, gam).astype(np.float32)
        rgb_film, fm = _render_screen(val, Hw, (H, W), rng, ss)
        film_lin = rgb_film * backlight[..., None] * film_rgb_gain + black * fm[..., None]
        meta["moire_subpixel"] = True
    else:
        tmax = rng.uniform(0.45, 0.85)                       # clearest film transmission
        tmin = rng.uniform(0.0005, 0.006)                    # densest
        t = tmin + (tmax - tmin) * trans
        tw = cv2.warpPerspective(t.astype(np.float32), Hw, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT)
        fm = cv2.warpPerspective(np.ones(t.shape, np.float32), Hw, (W, H), flags=cv2.INTER_LINEAR)
        film_lin = (tw * backlight)[..., None] * film_rgb_gain
        meta["film_tmax"] = round(float(tmax), 3)
    fm3 = fm[..., None]
    scene_lin = film_lin * fm3 + surround * (1 - fm3)

    # fingers in front (lit by the room, not by the backlight)
    if rng.random() < _FINGERS_P[scene]:
        fmask = _finger((H, W), q, rng, lm_hull, max(W, H))
        if fmask.any():
            skin = np.array([0.30, 0.38, 0.55], np.float32) * rng.uniform(0.12, 0.45)   # BGR
            shade = 1 + 0.3 * _smooth_noise(rng, H, W, diag / 30)
            scene_lin = scene_lin * (1 - fmask[..., None]) + (fmask * shade)[..., None] * skin
            meta["fingers"] = True

    # ---------------------------------------------------------------- additive light
    mean_l = float(scene_lin.mean())
    haze_amt = _u(rng, _HAZE[si])
    refl_col = np.array([rng.uniform(0.8, 1.0), rng.uniform(0.9, 1.0), rng.uniform(0.95, 1.15)], np.float32)
    haze = haze_amt * max(mean_l, 0.15) * (1 + 0.6 * _smooth_noise(rng, H, W, diag / 2.5))
    # broad reflection of a window / bright wall on the glossy surface
    if rng.random() < 0.5 + 0.2 * si:
        m = np.zeros((H, W), np.float32)
        c = cen + rng.uniform(-0.3, 0.3, size=2) * np.array([W, H])
        axes = (int(rng.uniform(0.1, 0.3) * W), int(rng.uniform(0.1, 0.35) * H))
        cv2.ellipse(m, tuple(np.round(c).astype(int)), axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
        m = _blur(m, 0.05 * diag)
        haze = haze + m * haze_amt * rng.uniform(1.0, 3.0) * max(mean_l, 0.15)
    scene_lin = scene_lin + (haze * fm)[..., None] * refl_col       # reflections sit on the glossy film/screen
    # specular glare blobs (lamps, window): small, can saturate
    ng = int(rng.integers(_GLARE_N[si][0], _GLARE_N[si][1] + 1))
    for _ in range(ng):
        m = np.zeros((H, W), np.float32)
        # anywhere on the film; at severity 1 keep it away from the spine
        for _try in range(10):
            uv = rng.uniform(0.05, 0.95, size=2)
            p = q[0] + (q[1] - q[0]) * uv[0] + (q[3] - q[0]) * uv[1]
            dmin = np.min(np.hypot(lm_hull[:, 0] - p[0], lm_hull[:, 1] - p[1]))
            if si > 0 or dmin > 0.08 * diag:
                break
        ax = (int(rng.uniform(0.008, 0.04) * diag), int(rng.uniform(0.004, 0.025) * diag))
        cv2.ellipse(m, tuple(np.round(p).astype(int)), ax, rng.uniform(0, 180), 0, 360, 1.0, -1)
        m = _blur(m, 0.006 * diag + 1)
        peak = _u(rng, _GLARE_I[si])
        scene_lin = scene_lin + (m * peak * fm)[..., None] * refl_col
    meta["glare_blobs"] = ng
    meta["haze"] = round(haze_amt, 4)

    # veiling glare: bright surround scatters inside the lens
    veil_amt = rng.uniform(0.01, 0.04) * (1 + si)
    lum = scene_lin.mean(axis=2)
    veil = _blur(lum, 0.08 * diag) * veil_amt
    scene_lin = scene_lin + veil[..., None]

    # ---------------------------------------------------------------- camera
    r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / ((W / 2) ** 2 + (H / 2) ** 2)
    vig = _u(rng, _VIGN[si])
    scene_lin = scene_lin * (1 - vig * r2 ** 1.2)[..., None]
    dsig = _u(rng, _DEFOCUS[si]) * diag
    if dsig > 0.3:
        scene_lin = cv2.GaussianBlur(scene_lin, (0, 0), dsig)
    mlen = _u(rng, _MOTION[si]) * diag
    if mlen >= 2:
        kl = int(round(mlen)) | 1
        ker = np.zeros((kl, kl), np.float32)
        ker[kl // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((kl / 2 - 0.5, kl / 2 - 0.5), rng.uniform(0, 180), 1.0)
        ker = cv2.warpAffine(ker, rot, (kl, kl))
        ker /= ker.sum()
        scene_lin = cv2.filter2D(scene_lin, -1, ker)
    meta["defocus_px"] = round(float(dsig), 2)
    meta["motion_px"] = round(float(mlen), 2)
    # auto exposure: centre-weighted, the bright surround drives it
    wgt = np.exp(-r2 * 2.0)
    lumw = float(np.sum(scene_lin.mean(axis=2) * wgt) / np.sum(wgt))
    p99 = float(np.percentile(scene_lin.mean(axis=2), 99))
    expo = min(0.18 / max(lumw, 1e-4), 0.95 / max(p99, 1e-4)) * rng.uniform(0.8, 1.25)
    expo = float(np.clip(expo, 0.2, 40.0))
    x = scene_lin * expo
    # white-balance error (camera AWB is fooled by the dominant light)
    cast = _CAST[si]
    wb = np.array([1 + rng.uniform(-cast, cast), 1.0, 1 + rng.uniform(-cast, cast)], np.float32)
    x = x * wb
    meta["wb_gain_bgr"] = [round(float(v), 3) for v in wb]
    # sensor noise in linear raw space (shot + read), luminance and chroma
    iso = _u(rng, _ISO_GAIN[si]) * (1.0 + 0.6 * max(0.0, math.log2(max(expo, 1.0) / 2.0)))
    shot = np.sqrt(np.clip(x, 0, None) * 0.0015 * iso)
    noise = rng.normal(0, 1, size=x.shape).astype(np.float32) * shot + \
        rng.normal(0, 0.002 * iso, size=x.shape).astype(np.float32)
    noise = _blur(noise, 0.7)          # demosaic correlates the noise
    x = np.clip(x + noise, 0, None)
    # phone noise reduction (mild smoothing) then tone curve and sharpening
    x = _blur(x, 0.6)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0.0031308, None), 1 / 2.4) - 0.055)
    s_amt = rng.uniform(0.0, 0.25)
    y = np.clip(y, 0, 1)
    y = y + s_amt * (y - 0.5) * (1 - np.abs(2 * y - 1))   # gentle S-curve
    sharp = rng.uniform(0.2, 0.9)
    y = y + sharp * (y - _blur(y, 1.2))
    out = np.clip(np.rint(np.clip(y, 0, 1) * 255.0), 0, 255).astype(np.uint8)
    qj = int(rng.integers(_JPEG_Q[si][0], _JPEG_Q[si][1] + 1))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, qj])
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    meta.update({"exposure": round(expo, 3), "iso_gain": round(float(iso), 2), "jpeg_q": qj,
                 "sharpen": round(float(sharp), 2), "H": np.round(Hf, 8).tolist(), "film_hw": [fh0, fw0],
                 "jpeg_bytes": buf})
    return out, lmp.astype(np.float32), meta
