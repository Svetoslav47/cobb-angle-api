"""Framing / small-image / bent-curve training data: AASCE tight crops + full-body films, framing / resolution /
curve-amplification augmentation, weighted sampling and fixed validation sets.

Shared by training/finetune_landmarks.py (landmark model) and
training/train_centerline.py (centreline model). Every sample generator returns
a uint8 GRAY image and (17,4,2) landmarks in its pixels; each model turns that
into its own input format.

Data rules:
  * full-body films (``load_test98``): an id is held out for evaluation iff
    ``zlib.crc32(id) % 10 < 3``; those are never loaded here. A few of the
    remaining films (``is_film_val``) are used for validation only.
  * AASCE test is never loaded. AASCE train is split with the rule of the first
    fine-tune (``dataset.is_val_id``).
  * corner order of the film labels is canonicalised (two films have a swapped
    corner pair).
"""
from __future__ import annotations

import os
import zlib
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from cobbtrain.augment_curve import amplify_curve, largest_curve, sample_k
from cobbtrain.degrade import KINDS, degrade

from .dataset import is_val_id
from .targets import rearrange_pts

AASCE_CACHE_H = 1536
FILM_CACHE_H = 2560
SEVERE_DEG = 55.0


def is_film_holdout(sid: str) -> bool:
    return zlib.crc32(sid.encode("utf-8")) % 10 < 3


def is_film_val(sid: str) -> bool:
    """Validation films, chosen among the non-held-out ones (~1 in 10)."""
    return (not is_film_holdout(sid)) and zlib.crc32(("val:" + sid).encode("utf-8")) % 10 == 0


def fix_corners(lm: np.ndarray) -> np.ndarray:
    """Canonical [TL,TR,BL,BR] per vertebra, vertebrae top -> bottom."""
    return rearrange_pts(np.asarray(lm, np.float32))


@dataclass
class Item:
    id: str
    source: str          # "aasce" | "film"
    path: str            # cached .npy (uint8 gray)
    lm: np.ndarray       # (17,4,2) in cached pixels
    largest: float       # largest ground-truth Cobb angle (measure_curves), degrees
    weight: float = 1.0


def _cache_one(src_path: str, lm: np.ndarray, cache_dir: str, key: str, target_h: int) -> Tuple[str, np.ndarray]:
    f = os.path.join(cache_dir, key + ".npz")
    if os.path.exists(f):
        d = np.load(f)
        return f, d["lm"]
    g = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise IOError("cannot read %s" % src_path)
    h, w = g.shape
    sc = min(1.0, target_h / float(h))
    if sc < 1.0:
        nw, nh = max(8, int(round(w * sc))), int(round(h * sc))
        g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
        sx, sy = nw / float(w), nh / float(h)
    else:
        sx = sy = 1.0
    out = np.asarray(lm, np.float64).copy()
    out[..., 0] = (out[..., 0] + 0.5) * sx - 0.5
    out[..., 1] = (out[..., 1] + 0.5) * sy - 0.5
    out = out.astype(np.float32)
    np.savez(f, img=g, lm=out)
    return f, out


def load_image(item: Item) -> np.ndarray:
    return np.load(item.path)["img"]


def build_items(cache_dir: str, aasce_val_fn=None) -> Tuple[List[Item], List[Item], List[Item], List[Item]]:
    """Return (aasce_train, aasce_val, film_train, film_val). Never touches AASCE test or the film hold-out.

    aasce_val_fn(id) -> bool picks the AASCE validation images (default: the
    landmark fine-tuning rule ``dataset.is_val_id``; the centreline model keeps
    its own crc32 rule so its validation images stay unseen)."""
    aasce_val_fn = aasce_val_fn or is_val_id
    from cobbtrain.datasets import load_aasce
    from cobbtrain.evaluation import load_test98

    os.makedirs(cache_dir, exist_ok=True)
    a_tr, a_va, f_tr, f_va = [], [], [], []
    for s in load_aasce("train", skip_bad=True):
        p, lm = _cache_one(s.image_path, s.landmarks, cache_dir, "a_%08x" % zlib.crc32(s.id.encode()), AASCE_CACHE_H)
        it = Item(s.id, "aasce", p, lm, largest_curve(lm))
        (a_va if aasce_val_fn(s.id) else a_tr).append(it)
    for s in load_test98():
        if is_film_holdout(s.id):
            continue
        lm0 = fix_corners(s.landmarks)
        p, lm = _cache_one(s.image_path, lm0, cache_dir, "f_%08x" % zlib.crc32(s.id.encode()), FILM_CACHE_H)
        it = Item(s.id, "film", p, lm, largest_curve(lm))
        (f_va if is_film_val(s.id) else f_tr).append(it)
    return a_tr, a_va, f_tr, f_va


def assign_weights(items: Sequence[Item], w_severe: float = 3.0, w_film: float = 2.5) -> np.ndarray:
    w = []
    for it in items:
        v = w_film if it.source == "film" else 1.0
        if it.largest >= SEVERE_DEG:
            v *= w_severe
        it.weight = v
        w.append(v)
    w = np.asarray(w, np.float64)
    return w / w.sum()


# ----------------------------------------------------------------------------- augmentation
@dataclass
class FilmAug:
    p_clean: float = 0.2          # untouched (apart from model-specific mirror) share
    p_curve: float = 0.35         # curve amplification (if largest curve >= curve_min_deg)
    curve_min_deg: float = 15.0
    p_small: float = 0.3          # downscale to 250-400 px wide (films: p_small_film)
    p_small_film: float = 0.5
    p_degrade: float = 0.5
    severity_probs: Sequence[float] = (0.25, 0.30, 0.25, 0.15, 0.05)
    k_range: Tuple[float, float] = (1.2, 1.8)          # curve amplification limits
    curve_target: Tuple[float, float] = (65.0, 110.0)  # largest-curve target of the amplification
    film_modes: Tuple[float, float, float] = (0.3, 0.4, 0.3)   # whole / torso / tight framing of films
    small_width: Tuple[int, int] = (250, 400)


def spine_geometry(lm: np.ndarray) -> Tuple[float, float, float, float, float]:
    """(x0, y0, x1, y1, spacing) of the T1..L5 corner box."""
    c = lm.mean(axis=1)
    sp = float(np.median(np.linalg.norm(np.diff(c, axis=0), axis=1)))
    return float(lm[..., 0].min()), float(lm[..., 1].min()), float(lm[..., 0].max()), float(lm[..., 1].max()), sp


def framing_crop(img: np.ndarray, lm: np.ndarray, rng: np.random.Generator, mode: str):
    """Crop a film: 'whole' (nearly the full film), 'torso' (spine + generous context,
    typically neck to pelvis), 'tight' (AASCE-like: T1 ~1.2 spacings below the top)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1, sp = spine_geometry(lm)
    bw = x1 - x0
    if mode == "whole":
        t = rng.uniform(0, 0.05) * h
        b = h - rng.uniform(0, 0.05) * h
        l = rng.uniform(0, 0.05) * w
        r = w - rng.uniform(0, 0.05) * w
    elif mode == "torso":
        t = y0 - rng.uniform(2.0, 7.0) * sp
        b = y1 + rng.uniform(1.5, 7.0) * sp
        l = x0 - rng.uniform(0.8, 3.5) * bw
        r = x1 + rng.uniform(0.8, 3.5) * bw
    else:  # tight
        t = y0 - rng.uniform(0.6, 1.6) * sp
        b = y1 + rng.uniform(0.8, 2.2) * sp
        l = x0 - rng.uniform(0.3, 1.3) * bw
        r = x1 + rng.uniform(0.3, 1.3) * bw
    t, l = int(max(0, np.floor(t))), int(max(0, np.floor(l)))
    b, r = int(min(h, np.ceil(b))), int(min(w, np.ceil(r)))
    if b - t < 64 or r - l < 32:
        return img, lm
    return img[t:b, l:r], (lm - np.array([l, t], np.float32)).astype(np.float32)


def downscale(img: np.ndarray, lm: np.ndarray, rng: np.random.Generator, width_range=(250, 400)):
    """Resize so the whole image is 250-400 px wide (like a phone screenshot of a film)."""
    h, w = img.shape[:2]
    nw = int(rng.uniform(*width_range))
    if nw >= w:
        return img, lm
    nh = max(16, int(round(h * nw / float(w))))
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    l2 = np.asarray(lm, np.float64).copy()
    l2[..., 0] = (l2[..., 0] + 0.5) * nw / w - 0.5
    l2[..., 1] = (l2[..., 1] + 0.5) * nh / h - 0.5
    return out, l2.astype(np.float32)


def make_sample(item: Item, rng: np.random.Generator, cfg: FilmAug, img: Optional[np.ndarray] = None):
    """Returns (gray uint8 image, landmarks (17,4,2) float32, tag)."""
    if img is None:
        img = load_image(item)
    lm = item.lm.astype(np.float32).copy()
    tags = []
    if rng.random() < cfg.p_clean:
        return img, lm, "clean"
    if item.source == "film":
        mode = str(rng.choice(["whole", "torso", "tight"], p=list(cfg.film_modes)))
        img, lm = framing_crop(img, lm, rng, mode)
        tags.append(mode)
    if item.largest >= cfg.curve_min_deg and rng.random() < cfg.p_curve:
        k = sample_k(item.largest, rng, k_range=cfg.k_range, target=cfg.curve_target)
        img, lm, info = amplify_curve(img, lm, k)
        tags.append("curve%.2f" % info.k)
    p_small = cfg.p_small_film if (item.source == "film" and tags and tags[0] != "tight") else cfg.p_small
    if rng.random() < p_small:
        img, lm = downscale(img, lm, rng, cfg.small_width)
        tags.append("small")
    if rng.random() < cfg.p_degrade:
        kind = str(KINDS[int(rng.integers(len(KINDS)))])
        sev = int(rng.choice(np.arange(1, 6), p=np.asarray(cfg.severity_probs) / np.sum(cfg.severity_probs)))
        img, lm = degrade(img, lm, kind, sev, seed=int(rng.integers(0, 2 ** 31 - 1)))
        lm = np.asarray(lm, np.float32)
        tags.append("%s/%d" % (kind, sev))
    return np.ascontiguousarray(img), lm, "+".join(tags) or "plain"


# ----------------------------------------------------------------------------- validation sets
def _seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


def validation_cases(a_va: Sequence[Item], f_va: Sequence[Item], torso_severe: bool = False):
    """Fixed validation cases: list of (group, id, gray image, landmarks).

    groups: 'clean' (AASCE val as is), 'degraded' (AASCE val, one degradation at
    severity 3, kind cycling), 'severe' (AASCE val with largest curve >= 20 deg,
    curve amplified so the largest curve is ~75-100 deg), 'film' (val films, full
    frame), 'film_small' (val films downscaled to ~300 px wide).
    """
    out = []
    for i, it in enumerate(a_va):
        img = load_image(it)
        out.append(("clean", it.id, img, it.lm))
        kind = KINDS[i % len(KINDS)]
        dimg, dlm = degrade(img, it.lm, kind, 3, seed=_seed("val", it.id, kind))
        out.append(("degraded", it.id, dimg, np.asarray(dlm, np.float32)))
        if it.largest >= 20:
            rng = np.random.default_rng(_seed("sev", it.id))
            k = float(np.clip(rng.uniform(75, 100) / it.largest, 1.2, 1.8))
            simg, slm, info = amplify_curve(img, it.lm, k)
            if info.k > 1.0:
                out.append(("severe", it.id, simg, slm))
    for it in f_va:
        img = load_image(it)
        out.append(("film", it.id, img, it.lm))
        rng = np.random.default_rng(_seed("small", it.id))
        simg, slm = downscale(img, it.lm, rng, (280, 320))
        out.append(("film_small", it.id, simg, slm))
        if torso_severe and it.largest >= 10:
            # large-curve target class: neck-to-pelvis framing, curve bent to ~70-100 deg, 250-300 px wide, blur
            for v in range(3):
                rng = np.random.default_rng(_seed("torso_sev", it.id, v))
                timg, tlm = framing_crop(img, it.lm, rng, "torso")
                timg, tlm = downscale(timg, tlm, rng, (560, 600))
                k = float(np.clip(rng.uniform(70, 100) / it.largest, 1.2, 5.0))
                bimg, blm, info = amplify_curve(timg, tlm, k)
                if info.k <= 1.0:
                    continue
                bimg, blm = downscale(bimg, blm, rng, (250, 300))
                bimg, blm = degrade(bimg, blm, "defocus_blur", 2, seed=_seed("torso_sev_blur", it.id, v))
                out.append(("torso_severe", it.id, bimg, np.asarray(blm, np.float32)))
    return out


# ----------------------------------------------------------------------------- landmark model
class LandmarkFilmDataset:
    """Torch-style map dataset of ``epoch_size`` weighted random draws per epoch.

    Item i of epoch e uses np.random.default_rng([seed, e, i]), so it is the same
    regardless of DataLoader workers. Output matches LandmarkTrainDataset.
    """

    def __init__(self, items: Sequence[Item], probs: np.ndarray, epoch_size: int, seed: int = 0,
                 cfg: Optional[FilmAug] = None):
        self.items = list(items)
        self.probs = np.asarray(probs, np.float64)
        self.epoch_size = int(epoch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.cfg = cfg or FilmAug()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, index: int):
        from spinecobb.model.codec import DOWN_RATIO, INPUT_H, INPUT_W

        from .augment import AugConfig, augment_train
        from .targets import generate_ground_truth

        rng = np.random.default_rng([self.seed, self.epoch, index])
        it = self.items[int(rng.choice(len(self.items), p=self.probs))]
        g, lm, tag = make_sample(it, rng, self.cfg)
        bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        # reference chain (photometric, expand, mirror); degradation already done above
        ref = AugConfig(p_degrade=0.0)
        x, pts, _ = augment_train(bgr, lm, rng, ref, INPUT_H, INPUT_W)
        t = generate_ground_truth(pts / float(DOWN_RATIO), INPUT_H // DOWN_RATIO, INPUT_W // DOWN_RATIO)
        t["input"] = x
        return t


def largest_signed(pred: np.ndarray, gt: np.ndarray) -> float:
    """Largest predicted Cobb angle minus largest ground-truth one (degrees)."""
    return float(largest_curve(pred) - largest_curve(gt))
