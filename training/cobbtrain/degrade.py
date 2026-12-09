"""Image degradations for robustness testing (blurry / bad / phone-photo X-rays).

    out_img, out_lm = degrade(image, landmarks, kind, severity, seed=0)

* image: uint8 (H, W) or (H, W, 3) BGR. Output has the SAME shape and dtype.
* landmarks: None or float array (..., 2) of (x, y) pixels, e.g. (N, 4, 2).
  Geometric kinds ("rotation", "phone_photo", and "combo" when it includes one)
  return transformed landmarks; all other kinds return them unchanged (a copy).
* severity: 1 (mild) .. 5 (at the edge of human readability).
* Deterministic for a given (image shape, kind, severity, seed).
* Blur / motion / moire scales are fractions of the image size
  (D = sqrt(H * W)), so a severity means the same thing at 500 px and 3000 px.
"""
from __future__ import annotations

import zlib
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

__all__ = ["KINDS", "degrade"]

KINDS: List[str] = [
    "defocus_blur",
    "motion_blur",
    "low_contrast",
    "underexposure",
    "overexposure",
    "noise",
    "low_resolution",
    "jpeg",
    "rotation",
    "phone_photo",
    "combo",
]

GEOMETRIC_KINDS = ("rotation", "phone_photo")

# ----------------------------------------------------------------- parameters
_DEFOCUS_SIGMA = [0.0015, 0.003, 0.005, 0.008, 0.012]  # x D
_MOTION_LEN = [0.008, 0.016, 0.028, 0.042, 0.06]  # x D
_CONTRAST = [0.6, 0.45, 0.33, 0.24, 0.17]  # remaining contrast fraction
_UNDER = [(0.8, 1.2), (0.65, 1.45), (0.5, 1.75), (0.38, 2.05), (0.28, 2.4)]  # (gain, gamma)
_OVER = [1.3, 1.6, 2.0, 2.5, 3.1]  # exponent k of y = 1 - (1 - x)^k (highlight compression)
_NOISE = [5.0, 10.0, 17.0, 26.0, 38.0]  # gaussian sigma, grey levels
_LOWRES = [0.4, 0.25, 0.16, 0.1, 0.065]  # downscale factor
_JPEG_Q = [50, 32, 20, 12, 7]
_ROT_DEG = [2.0, 4.0, 7.0, 10.5, 15.0]
_PHONE_TILT = [0.02, 0.04, 0.06, 0.085, 0.11]  # corner jitter x min(H, W)
_PHONE_SHADE = [0.15, 0.25, 0.35, 0.45, 0.55]
_PHONE_MOIRE = [2.0, 4.0, 6.0, 9.0, 12.0]
_PHONE_JPEG = [70, 55, 40, 28, 18]


def _rng(kind: str, severity: int, seed: int) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(kind.encode()), severity])


def _diag(img: np.ndarray) -> float:
    return float(np.sqrt(img.shape[0] * img.shape[1]))


def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- photometric


def _defocus(img, s, rng):
    sigma = max(0.3, _DEFOCUS_SIGMA[s - 1] * _diag(img))
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)


def _motion(img, s, rng):
    length = max(3, int(round(_MOTION_LEN[s - 1] * _diag(img))))
    length += 1 - length % 2
    angle = rng.uniform(0, 180)
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    m = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, m, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def _low_contrast(img, s, rng):
    f = _CONTRAST[s - 1]
    x = img.astype(np.float32)
    target = 150.0 + rng.uniform(-15, 15)  # washed-out grey
    return _to_u8(target + (x - x.mean()) * f)


def _under(img, s, rng):
    gain, gamma = _UNDER[s - 1]
    x = img.astype(np.float32) / 255.0
    return _to_u8(255.0 * gain * np.power(x, gamma))


def _over(img, s, rng):
    k = _OVER[s - 1]
    x = img.astype(np.float32) / 255.0
    return _to_u8(255.0 * (1.0 - np.power(1.0 - x, k)))


def _noise(img, s, rng):
    sig = _NOISE[s - 1]
    x = img.astype(np.float32)
    # signal-dependent (shot-like) + read noise, same field on all channels
    n = rng.standard_normal(img.shape[:2]).astype(np.float32)
    std = sig * (0.6 + 0.4 * np.sqrt(np.clip(x if x.ndim == 2 else x.mean(axis=2), 0, 255) / 255.0))
    noise = n * std
    if img.ndim == 3:
        noise = noise[..., None] + 0.15 * sig * rng.standard_normal(img.shape).astype(np.float32)
    return _to_u8(x + noise)


def _lowres(img, s, rng):
    h, w = img.shape[:2]
    f = _LOWRES[s - 1]
    sw, sh = max(8, int(round(w * f))), max(8, int(round(h * f)))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _jpeg_q(img, q):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE if img.ndim == 2 else cv2.IMREAD_COLOR)
    return out.reshape(img.shape)


def _jpeg(img, s, rng):
    return _jpeg_q(img, _JPEG_Q[s - 1])


# ----------------------------------------------------------------- geometric


def _apply_h(lm: Optional[np.ndarray], H: np.ndarray) -> Optional[np.ndarray]:
    if lm is None:
        return None
    a = np.asarray(lm, dtype=np.float64)
    pts = a.reshape(-1, 2)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ H.T
    out = hom[:, :2] / hom[:, 2:3]
    return out.reshape(a.shape).astype(np.asarray(lm).dtype if np.asarray(lm).dtype.kind == "f" else np.float32)


def _border_value(img):
    return 0 if img.ndim == 2 else (0, 0, 0)


def _rotation(img, s, rng, lm):
    h, w = img.shape[:2]
    ang = _ROT_DEG[s - 1] * (rng.uniform(0.8, 1.0)) * (1 if rng.random() < 0.5 else -1)
    m = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), ang, 1.0)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=_border_value(img))
    H = np.vstack([m, [0, 0, 1]])
    return out, _apply_h(lm, H)


def _phone_photo(img, s, rng, lm):
    """Photo of an X-ray on a monitor / lightbox taken with a phone."""
    h, w = img.shape[:2]
    gray_in = img.ndim == 2
    x = img if not gray_in else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # 1. the film occupies a slightly shrunken, perspective-distorted quad
    shrink = 0.93 - 0.025 * s + rng.uniform(-0.02, 0.02)
    cx, cy = w / 2.0, h / 2.0
    hw_, hh_ = w * shrink / 2.0, h * shrink / 2.0
    dst = np.array([[cx - hw_, cy - hh_], [cx + hw_, cy - hh_], [cx + hw_, cy + hh_], [cx - hw_, cy + hh_]])
    jit = _PHONE_TILT[s - 1] * min(h, w)
    dst = dst + rng.uniform(-jit, jit, size=(4, 2))
    dst += rng.uniform(-0.03, 0.03, size=2) * np.array([w, h])
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32)).astype(np.float64)

    # background: dark bezel / desk with a little texture
    bg_level = rng.uniform(15, 60)
    bg = np.full((h, w, 3), bg_level, np.float32)
    bg += rng.normal(0, 4, size=(1, 1, 3)).astype(np.float32)
    bg += cv2.GaussianBlur(rng.normal(0, 6, size=(h, w)).astype(np.float32), (0, 0), 0.01 * _diag(img) + 1)[..., None]
    warped = cv2.warpPerspective(x, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), H, (w, h), flags=cv2.INTER_LINEAR)[..., None]
    # a screen/lightbox shows the film through a slightly lifted black level
    film = warped.astype(np.float32) * (0.85 - 0.03 * s) + 20.0 + 4.0 * s
    out = film * mask + bg * (1 - mask)

    # 2. uneven illumination: linear gradient + vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gdir = rng.uniform(0, 2 * np.pi)
    grad = ((xx - cx) * np.cos(gdir) + (yy - cy) * np.sin(gdir)) / (0.5 * np.hypot(w, h))
    r2 = ((xx - cx) / (0.5 * w)) ** 2 + ((yy - cy) / (0.5 * h)) ** 2
    shade = _PHONE_SHADE[s - 1]
    illum = 1.0 + 0.5 * shade * grad - 0.35 * shade * np.clip(r2, 0, 2)
    out *= illum[..., None]

    # 3. glare: soft bright blob (reflection of a window / lamp)
    gx, gy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.15, 0.85) * h
    gs = rng.uniform(0.08, 0.18) * _diag(img)
    glare = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * gs * gs)))
    out += (20.0 + 14.0 * s) * glare[..., None]

    # 4. moire: two interfering gratings (screen pixel grid vs sensor)
    period = rng.uniform(0.006, 0.012) * _diag(img) + 2.0
    th1, th2 = rng.uniform(0, np.pi), rng.uniform(0, np.pi)
    m1 = np.sin(2 * np.pi * (xx * np.cos(th1) + yy * np.sin(th1)) / period)
    m2 = np.sin(2 * np.pi * (xx * np.cos(th2) + yy * np.sin(th2)) / (period * rng.uniform(1.03, 1.1)))
    out += (_PHONE_MOIRE[s - 1] * m1 * m2 * mask[..., 0])[..., None]

    # colour cast (screen white point / room light)
    out *= np.array([rng.uniform(0.92, 1.05), 1.0, rng.uniform(0.92, 1.08)], np.float32)
    out = _to_u8(out)

    # 5. slight blur + sensor noise + JPEG
    sig = (0.0008 + 0.0008 * s) * _diag(img)
    out = cv2.GaussianBlur(out, (0, 0), sig)
    out = _to_u8(out.astype(np.float32) + rng.normal(0, 1.5 + s, size=out.shape).astype(np.float32))
    if gray_in:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    out = _jpeg_q(out, _PHONE_JPEG[s - 1])
    return out, _apply_h(lm, H)


# ----------------------------------------------------------------- dispatch

_PHOTOMETRIC: Dict[str, Callable] = {
    "defocus_blur": _defocus,
    "motion_blur": _motion,
    "low_contrast": _low_contrast,
    "underexposure": _under,
    "overexposure": _over,
    "noise": _noise,
    "low_resolution": _lowres,
    "jpeg": _jpeg,
}
_GEOMETRIC: Dict[str, Callable] = {"rotation": _rotation, "phone_photo": _phone_photo}


def _copy_lm(lm):
    return None if lm is None else np.array(lm, copy=True)


def degrade(image: np.ndarray, landmarks: Optional[np.ndarray], kind: str, severity: int,
            seed: int = 0) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if kind not in KINDS:
        raise ValueError("unknown kind %r; expected one of %s" % (kind, KINDS))
    severity = int(severity)
    if not 1 <= severity <= 5:
        raise ValueError("severity must be in 1..5, got %r" % severity)
    img = np.asarray(image)
    if img.dtype != np.uint8 or not (img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 3)):
        raise ValueError("image must be uint8 (H, W) or (H, W, 3), got %s %s" % (img.dtype, img.shape))
    img = np.ascontiguousarray(img)
    rng = _rng(kind, severity, seed)

    if kind in _PHOTOMETRIC:
        out = _PHOTOMETRIC[kind](img, severity, rng)
        return out.reshape(img.shape).astype(np.uint8), _copy_lm(landmarks)
    if kind in _GEOMETRIC:
        out, lm = _GEOMETRIC[kind](img, severity, rng, landmarks)
        return out.reshape(img.shape).astype(np.uint8), lm

    # combo: 2-3 distinct kinds, one geometric at most, applied in a sensible order
    pool = [k for k in KINDS if k not in ("combo", "phone_photo")]
    n = int(rng.integers(2, 4))
    picks = list(rng.choice(pool, size=n, replace=False))
    if sum(p in _GEOMETRIC for p in picks) > 1:
        picks = [p for p in picks if p not in _GEOMETRIC] + ["rotation"]
    order = {k: i for i, k in enumerate(["rotation", "underexposure", "overexposure", "low_contrast",
                                         "defocus_blur", "motion_blur", "low_resolution", "noise", "jpeg"])}
    picks.sort(key=lambda k: order[k])
    out, lm = img, _copy_lm(landmarks)
    # the first kind gets the full severity, the others one step less
    lead = int(rng.integers(0, len(picks)))
    for i, k in enumerate(picks):
        sev = severity if i == lead else max(1, severity - 1)
        out, lm = degrade(out, lm, k, sev, seed=int(rng.integers(0, 2 ** 31 - 1)) + i)
    return out, lm


def combo_kinds(severity: int, seed: int = 0) -> List[str]:
    """Return the kinds that ``degrade(..., "combo", severity, seed)`` applies (for logging)."""
    rng = _rng("combo", int(severity), seed)
    pool = [k for k in KINDS if k not in ("combo", "phone_photo")]
    n = int(rng.integers(2, 4))
    picks = list(rng.choice(pool, size=n, replace=False))
    if sum(p in _GEOMETRIC for p in picks) > 1:
        picks = [p for p in picks if p not in _GEOMETRIC] + ["rotation"]
    return picks
