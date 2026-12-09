# Geometric/photometric augmentation ported from
# https://github.com/yijingru/Vertebra-Landmark-Detection (transform.py, pre_proc.processing_train).
# Copyright (c) 2020 Jingru Yi. MIT License.
# Changes: an explicit np.random.Generator instead of the global numpy RNG (so
# DataLoader workers and epochs get distinct, reproducible streams); landmarks
# are (N,4,2); the horizontal mirror uses x' = W - 1 - x (pixel centres; the
# reference uses W - x, a sub-pixel difference) and swaps left/right corners
# explicitly (the reference relies on rearrange_pts afterwards; we do both).
# Added: an optional cobbtrain.degrade() step on the uint8 image before the
# reference chain.
"""Training-time augmentation: degrade() + the reference's own chain."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from cobbtrain.degrade import KINDS, degrade
from spinecobb.types import BL, BR, TL, TR

from .targets import rearrange_pts

SWAP_LR = [TR, TL, BR, BL]


# ---------------------------------------------------------------- reference transforms
def random_brightness(img: np.ndarray, rng: np.random.Generator, delta: float = 32) -> np.ndarray:
    if rng.integers(2):
        img += rng.uniform(-delta, delta)
    return img


def random_contrast(img: np.ndarray, rng: np.random.Generator, lower: float = 0.5, upper: float = 1.5) -> np.ndarray:
    if rng.integers(2):
        img *= rng.uniform(lower, upper)
    return img


_PERMS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def random_lighting_noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.integers(2):
        img = img[:, :, list(_PERMS[rng.integers(len(_PERMS))])]
    return img


def photometric_distort(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = random_brightness(img, rng)
    img = random_contrast(img, rng)  # the reference picks pd in both branches
    return random_lighting_noise(img, rng)


def expand(img: np.ndarray, pts: np.ndarray, rng: np.random.Generator,
           max_scale: float = 1.5, mean=(0, 0, 0)) -> Tuple[np.ndarray, np.ndarray]:
    if rng.integers(2):
        return img, pts
    h, w, c = img.shape
    ratio = rng.uniform(1, max_scale)
    y1 = rng.uniform(0, h * ratio - h)
    x1 = rng.uniform(0, w * ratio - w)
    if np.max(pts[..., 0]) + int(x1) > w - 1 or np.max(pts[..., 1]) + int(y1) > h - 1:
        return img, pts  # keep all the pts (reference behaviour)
    out = np.zeros((int(h * ratio), int(w * ratio), c), dtype=img.dtype)
    out[:, :, :] = mean
    out[int(y1):int(y1 + h), int(x1):int(x1 + w)] = img
    pts = pts.copy()
    pts[..., 0] += int(x1)
    pts[..., 1] += int(y1)
    return out, pts


def mirror_w(img: np.ndarray, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Horizontal flip; left and right corners swap so the order stays [tl,tr,bl,br]."""
    w = img.shape[1]
    img = np.ascontiguousarray(img[:, ::-1, :])
    pts = pts.copy()
    pts[..., 0] = (w - 1) - pts[..., 0]
    pts = pts[:, SWAP_LR, :]
    return img, pts


def resize(img: np.ndarray, pts: np.ndarray, out_h: int, out_w: int) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    pts = pts.copy()
    pts[..., 0] = pts[..., 0] / w * out_w
    pts[..., 1] = pts[..., 1] / h * out_h
    return cv2.resize(img, (out_w, out_h)), pts


# ---------------------------------------------------------------- degrade step
@dataclass
class AugConfig:
    p_degrade: float = 0.65                      # fraction of samples run through degrade()
    kinds: Sequence[str] = tuple(KINDS)
    severity_probs: Sequence[float] = (0.20, 0.30, 0.25, 0.20, 0.05)  # severity 1..5
    reference_aug: bool = True                   # the reference's photometric+expand+mirror chain
    p_mirror: float = 0.5
    p_photo: float = 0.0                         # fraction run through the phone-photo augmentation instead


def random_degrade(img: np.ndarray, pts: np.ndarray, rng: np.random.Generator, cfg: AugConfig):
    """Returns (img, pts, tag) where tag is 'clean' or 'kind/severity'."""
    if rng.random() >= cfg.p_degrade:
        return img, pts, "clean"
    kind = str(cfg.kinds[int(rng.integers(len(cfg.kinds)))])
    sev = int(rng.choice(np.arange(1, 6), p=np.asarray(cfg.severity_probs) / np.sum(cfg.severity_probs)))
    seed = int(rng.integers(0, 2 ** 31 - 1))
    img, pts = degrade(img, pts, kind, sev, seed=seed)
    return img, np.asarray(pts, np.float32), "%s/%d" % (kind, sev)


def augment_train(image_u8: np.ndarray, landmarks: np.ndarray, rng: np.random.Generator,
                  cfg: Optional[AugConfig], input_h: int, input_w: int):
    """image_u8 (H,W,3) uint8 BGR, landmarks (17,4,2) original pixels.

    Returns (net_input float32 (3,input_h,input_w) in [-0.5,0.5], pts (17,4,2)
    in INPUT pixels, rearranged like the reference, tag).
    """
    pts = np.asarray(landmarks, np.float32).copy()
    tag = "clean"
    img = image_u8
    if cfg is not None and cfg.p_photo > 0 and rng.random() < cfg.p_photo:
        from .photo_aug import photo_augment
        img, pts, tag = photo_augment(img, pts, rng)
    elif cfg is not None:
        img, pts, tag = random_degrade(img, pts, rng, cfg)
    img = img.astype(np.float32)
    if cfg is not None and cfg.reference_aug:
        img = photometric_distort(img, rng)
        img, pts = expand(img, pts, rng)
        if rng.random() < cfg.p_mirror:
            img, pts = mirror_w(img, pts)
    img, pts = resize(img, pts, input_h, input_w)
    img = np.clip(img, 0.0, 255.0)
    x = np.transpose(img / 255.0 - 0.5, (2, 0, 1)).astype(np.float32)
    pts = rearrange_pts(pts)
    return np.ascontiguousarray(x), pts, tag
