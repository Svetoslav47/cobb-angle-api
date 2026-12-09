"""Phone-photo augmentation for landmark training (what model 1 sees after
the rectifier on a phone photo of a film).

    img, pts, tag = photo_augment(image_bgr, landmarks, rng)

The training film is photographed with ``cobbtrain.photo_sim`` (random scene,
severity 1-3, a smaller photo than at test time to keep it fast), then
* ``rect`` (most samples): rectified with the TRUE film outline plus corner
  noise (a rectifier is never exact) and a small aspect error, turned grey,
  and, most of the time, cleaned with the rectifier's own photometric step;
* ``raw``: the photo itself cut around the film's outline with a margin
  (what model 1 sees when the rectifier finds no film outline).
Landmarks follow every warp.
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from ..photo_sim import apply_h, simulate_photo
from spinecobb.rectify import _clean_photometric


def photo_augment(image: np.ndarray, landmarks: np.ndarray, rng: np.random.Generator,
                  p_raw: float = 0.2, p_clean: float = 0.75) -> Tuple[np.ndarray, np.ndarray, str]:
    g = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lm = np.asarray(landmarks, np.float64)
    sev = int(rng.choice([1, 2, 3], p=[0.3, 0.4, 0.3]))
    res = None
    for _ in range(4):
        res = simulate_photo(g, lm, sev, rng, out_long=int(rng.integers(1000, 1500)))
        if res is not None:
            break
    if res is None:
        return image, np.asarray(landmarks, np.float32), "photo_failed"
    photo, lmp, meta = res
    Hf = np.asarray(meta["H"], np.float64)
    fh, fw = g.shape
    corners = np.array([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]], np.float64)
    q = apply_h(Hf, corners)
    ph, pw = photo.shape[:2]
    if rng.random() < p_raw:
        m = rng.uniform(0.02, 0.12) * max(ph, pw)
        x0, y0 = max(0, int(q[:, 0].min() - m)), max(0, int(q[:, 1].min() - m))
        x1, y1 = min(pw, int(q[:, 0].max() + m)), min(ph, int(q[:, 1].max() + m))
        out = photo[y0:y1, x0:x1]
        pts = lmp.astype(np.float64) - np.array([x0, y0])
        return np.ascontiguousarray(out), pts.astype(np.float32), "photo%d_raw" % sev
    noise = rng.normal(0, 0.006, size=(4, 2)) * max(ph, pw)
    qn = q + noise
    side = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    oh = max(32, int(round(side)))
    ow = max(16, int(round(oh * fw / float(fh) * (1 + rng.normal(0, 0.03)))))
    dst = np.array([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], np.float32)
    Hr = cv2.getPerspectiveTransform(qn.astype(np.float32), dst).astype(np.float64)
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    out = cv2.warpPerspective(grey, Hr, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pts = apply_h(Hr, lmp)
    tag = "photo%d_rect" % sev
    if rng.random() < p_clean:
        out, _ = _clean_photometric(out)
        tag += "_clean"
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR), pts.astype(np.float32), tag
