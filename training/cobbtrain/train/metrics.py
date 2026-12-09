"""Landmark / angle metrics shared by fine-tuning validation and checkpoint comparison."""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from spinecobb.geometry import aasce_cobb_angles, measure_curves
from spinecobb.model import codec

MAX_SHIFT = 2


def stable_seed(*parts) -> int:
    """Seed derived from strings/ints, identical across runs and processes."""
    h = hashlib.md5("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def predict_with_model(model, image: np.ndarray, device: str = "cpu", auto_crop: bool = True) -> np.ndarray:
    """Same pipeline as LandmarkDetector.predict (auto-crop, preprocess, decode,
    canonicalize) on an in-memory torch model in eval mode. Returns (17,4,2)."""
    import torch

    img = codec.to_bgr_uint8(image)
    x0 = y0 = 0
    if auto_crop:
        x0, y0, x1, y1 = codec.content_box(img)
        img = img[y0:y1, x0:x1]
    x, hw = codec.preprocess(img)
    with torch.inference_mode():
        hm, wh, reg = model(torch.from_numpy(x).to(device))
        hm, wh, reg = hm.cpu().numpy(), wh.cpu().numpy(), reg.cpu().numpy()
    lm, _, _ = codec.decode(hm, wh, reg, hw)
    lm, _ = codec.canonicalize_corners(lm)
    return (lm + np.array([x0, y0], np.float32)).astype(np.float32)


def best_level_shift(pred: np.ndarray, gt: np.ndarray, max_shift: int = MAX_SHIFT) -> Tuple[int, np.ndarray, np.ndarray]:
    """Shift d in [-max_shift, max_shift] minimising mean centre distance with
    pred[i] matched to gt[i + d]. Returns (d, pred_idx, gt_idx)."""
    pc, gc = pred.mean(axis=1), gt.mean(axis=1)
    n = min(len(pred), len(gt))
    best = None
    for d in range(-max_shift, max_shift + 1):
        i = np.arange(n)
        j = i + d
        m = (j >= 0) & (j < len(gt)) & (i < len(pred))
        if m.sum() < 3:
            continue
        e = float(np.linalg.norm(pc[i[m]] - gc[j[m]], axis=1).mean())
        # prefer d=0 on ties
        key = (e, abs(d))
        if best is None or key < best[0]:
            best = (key, d, i[m], j[m])
    return best[1], best[2], best[3]


def curve_angles(lm: np.ndarray) -> Tuple[float, float]:
    r = measure_curves(lm)
    up = float(r.upper.angle_deg) if r.upper is not None else 0.0
    lo = float(r.lower.angle_deg) if r.lower is not None else 0.0
    return up, lo


def image_metrics(pred: np.ndarray, gt: np.ndarray, image_h: int,
                  gt_aasce: Optional[np.ndarray] = None,
                  gt_curves: Optional[Tuple[float, float]] = None) -> Dict[str, float]:
    pred = np.asarray(pred, np.float64)
    gt = np.asarray(gt, np.float64)
    d, pi, gi = best_level_shift(pred, gt)
    err = np.linalg.norm(pred[pi] - gt[gi], axis=-1)  # (m,4) corner distances
    pa = aasce_cobb_angles(pred, image_height=image_h).astype(np.float64)
    ga = (aasce_cobb_angles(gt, image_height=image_h) if gt_aasce is None else gt_aasce).astype(np.float64)
    pu, pl = curve_angles(pred)
    gu, gl = gt_curves if gt_curves is not None else curve_angles(gt)
    smape = float(np.sum(np.abs(pa - ga)) / max(np.sum(pa + ga), 1e-6) * 100.0)
    return {
        "lm_err_frac": float(err.mean() / image_h),
        "shift": int(d),
        "aasce_ae": np.abs(pa - ga).tolist(),
        "smape": smape,
        "upper_ae": abs(pu - gu),
        "lower_ae": abs(pl - gl),
    }


def aggregate(rows: Sequence[Dict]) -> Dict[str, float]:
    if not rows:
        return {}
    lm = np.array([r["lm_err_frac"] for r in rows])
    ae = np.array([r["aasce_ae"] for r in rows])
    up = np.array([r["upper_ae"] for r in rows])
    lo = np.array([r["lower_ae"] for r in rows])
    both = np.concatenate([up, lo])
    return {
        "n": len(rows),
        "lm_err_median_frac": float(np.median(lm)),
        "lm_err_mean_frac": float(np.mean(lm)),
        "aasce_mae": [float(v) for v in ae.mean(axis=0)],
        "aasce_mae_mean": float(ae.mean()),
        "smape": float(np.mean([r["smape"] for r in rows])),
        "upper_mae": float(up.mean()),
        "lower_mae": float(lo.mean()),
        "upper_within5": float((up <= 5).mean() * 100),
        "upper_within10": float((up <= 10).mean() * 100),
        "lower_within5": float((lo <= 5).mean() * 100),
        "lower_within10": float((lo <= 10).mean() * 100),
        "curves_within5": float((both <= 5).mean() * 100),
        "curves_within10": float((both <= 10).mean() * 100),
        "shifted": int(sum(1 for r in rows if r["shift"] != 0)),
    }


def selection_score(agg: Dict[str, float]) -> float:
    """Single number for model selection (lower is better): mean AASCE angle
    error in degrees + 1000 x mean landmark error as a fraction of image height
    (0.5% of height ~ 5 points, so both terms weigh about the same)."""
    return float(agg["aasce_mae_mean"] + 1000.0 * agg["lm_err_mean_frac"])
