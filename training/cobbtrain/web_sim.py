"""Small web-quality X-ray simulator: what a film looks like after it has been
downloaded from a web page or an open-licence article.

    img, lm, meta = web_small(gray_film, landmarks, rng)

Steps: framing (films: whole / torso / tight; AASCE-style images keep their
framing, with a little extra margin cut or added), uniform downscale to about
350-500 px wide (so about 900-1200 px tall for a spine image; the aspect is
kept, so Cobb angles are unchanged), mild contrast / gamma / brightness
changes, sometimes sharpening (halo) or a slight blur, sometimes burned-in
letters or a side marker (L / R box), then JPEG at quality 35-80. Output is a
grey uint8 image; landmarks follow every step.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

_WORDS = ["L", "R", "AP", "PA", "ERECT", "STANDING", "L", "R", "SCOLIOSIS", "12/03", "2019", "LT", "RT"]


def _text(img: np.ndarray, rng: np.random.Generator, lm: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x0, x1 = float(lm[..., 0].min()), float(lm[..., 0].max())
    for _ in range(int(rng.integers(1, 4))):
        word = str(rng.choice(_WORDS))
        scale = float(rng.uniform(0.4, 1.3)) * w / 450.0
        thick = max(1, int(round(scale * rng.uniform(1.0, 2.5))))
        (tw, th), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        # keep text off the spine (a corner or a side band)
        side_l = x0 - tw - 4 > 2
        side_r = x1 + 4 < w - tw - 2
        if side_l and (not side_r or rng.random() < 0.5):
            x = int(rng.uniform(2, max(3, x0 - tw - 4)))
        elif side_r:
            x = int(rng.uniform(x1 + 4, max(x1 + 5, w - tw - 2)))
        else:
            continue
        y = int(rng.uniform(th + 2, max(th + 3, h - 4)))
        val = int(rng.choice([255, 235, 20])) if rng.random() < 0.85 else int(rng.integers(120, 200))
        if rng.random() < 0.3:   # side marker: letter in a box
            cv2.rectangle(img, (x - 3, y - th - 3), (x + tw + 3, y + 4), val, max(1, thick // 2))
        cv2.putText(img, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, val, thick, cv2.LINE_AA)
    return img


def _frame(g: np.ndarray, lm: np.ndarray, rng: np.random.Generator, is_film: bool):
    h, w = g.shape
    x0, y0 = lm[..., 0].min(), lm[..., 1].min()
    x1, y1 = lm[..., 0].max(), lm[..., 1].max()
    c = lm.mean(axis=1)
    sp = float(np.median(np.linalg.norm(np.diff(c, axis=0), axis=1)))
    bw = x1 - x0
    if is_film:
        mode = rng.choice(["whole", "torso", "tight"], p=[0.25, 0.45, 0.30])
    else:
        mode = rng.choice(["asis", "tight"], p=[0.6, 0.4])
    if mode in ("whole", "asis"):
        return g, lm, str(mode)
    if mode == "torso":
        t, b = y0 - rng.uniform(1.5, 5.0) * sp, y1 + rng.uniform(1.0, 5.0) * sp
        l, r = x0 - rng.uniform(0.8, 3.0) * bw, x1 + rng.uniform(0.8, 3.0) * bw
    else:
        t, b = y0 - rng.uniform(0.5, 1.5) * sp, y1 + rng.uniform(0.6, 2.0) * sp
        l, r = x0 - rng.uniform(0.4, 1.4) * bw, x1 + rng.uniform(0.4, 1.4) * bw
    t, l = int(max(0, np.floor(t))), int(max(0, np.floor(l)))
    b, r = int(min(h, np.ceil(b))), int(min(w, np.ceil(r)))
    if b - t < 64 or r - l < 32:
        return g, lm, "asis"
    return g[t:b, l:r], (lm - np.array([l, t], np.float32)).astype(np.float32), str(mode)


def web_small(gray: np.ndarray, landmarks: np.ndarray, rng: np.random.Generator, is_film: bool = False,
              width: Tuple[int, int] = (350, 500), height: Tuple[int, int] = (900, 1200),
              jpeg_q: Tuple[int, int] = (35, 80), p_text: float = 0.4, max_height: int = 1400) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    lm = np.asarray(landmarks, np.float32).copy()
    g, lm, mode = _frame(g, lm, rng, is_film)
    h, w = g.shape
    # uniform scale: width in range, and height within range where the aspect allows
    # width first; height kept within [height[0], max_height] (narrow AASCE-style
    # crops cannot be both 350+ px wide and at most 1200 px tall)
    s = float(np.clip(rng.uniform(*width) / w, height[0] / h, max_height / h))
    s = min(s, 1.0)
    nw, nh = max(16, int(round(w * s))), max(16, int(round(h * s)))
    out = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
    l2 = lm.astype(np.float64)
    l2[..., 0] = (l2[..., 0] + 0.5) * nw / w - 0.5
    l2[..., 1] = (l2[..., 1] + 0.5) * nh / h - 0.5
    x = out.astype(np.float32) / 255.0
    gamma = float(np.exp(rng.uniform(np.log(0.7), np.log(1.4))))
    x = np.power(np.clip(x, 0, 1), gamma)
    alpha, beta = float(rng.uniform(0.8, 1.25)), float(rng.uniform(-0.08, 0.08))
    x = np.clip((x - 0.5) * alpha + 0.5 + beta, 0, 1)
    out = np.round(x * 255).astype(np.uint8)
    r = rng.random()
    sharp = 0.0
    if r < 0.35:
        sharp = float(rng.uniform(0.3, 1.2))
        bl = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.8, 2.0))
        out = cv2.addWeighted(out, 1 + sharp, bl, -sharp, 0)
    elif r < 0.55:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.4, 0.9))
    text = rng.random() < p_text
    if text:
        out = _text(out, rng, l2)
    q = int(rng.integers(jpeg_q[0], jpeg_q[1] + 1))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return out, l2.astype(np.float32), {"framing": mode, "scale": round(s, 4), "gamma": round(gamma, 3),
                                        "contrast": round(alpha, 3), "sharpen": round(sharp, 2), "text": bool(text),
                                        "jpeg_q": q, "hw": [int(out.shape[0]), int(out.shape[1])]}
