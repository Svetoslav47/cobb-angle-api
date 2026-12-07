"""Confidence scoring and review flagging for one Cobb measurement.

Two families of checks:

* anatomical plausibility of the fused landmarks (count, order, spacing,
  size continuity, quad shape, corner order, image bounds, detector scores);
* agreement across the test-time-augmentation passes (angle spread, landmark
  spread, whether passes agree on which curves exist);
* when the second, independent method (the centreline model) ran: agreement
  between the two methods (``xcheck_*`` details, threshold
  ``max_method_disagreement_deg``). The two angle definitions differ by about
  4-5 degrees on average even on perfect labels, so the threshold is loose.

Diagnostics that are recorded but not gated by default (for fitting
thresholds offline from evaluation records): method 2's ``quality``
(``m2_quality``) and the detector's numbering diagnostics from
``LandmarkResult.meta`` (``level_*``, booleans as 0/1).

Every check produces a raw metric in ``details`` (always, flagged or not) and a
"badness" ratio metric/threshold. A ratio >= 1 flags the case with a short
reason. A raw score is the product of soft per-check terms (1 at ratio 0, 0.5
at ratio 1, 0 at ratio sqrt(2)). The reported score maps unflagged cases to
0.5 + 0.5 * raw (so 0.5..1) and flagged cases to min(raw, 0.49), so a flagged
case never looks trustworthy and the two ranges never overlap.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import BL, BR, TL, TR, CobbResult, LandmarkResult


@dataclass
class ConfidenceConfig:
    # Plausibility defaults sit at about the 99.5th percentile of the 567 clean
    # AASCE-2019 ground-truth spines (bad_labels.txt excluded), so ground truth
    # is flagged ~2-3% of the time. Real annotations are irregular (median
    # neighbour height ratio 1.41), hence the loose height/gap limits.
    expected_vertebrae: int = 17
    # neighbour-to-neighbour ratios (always >= 1) of centre spacing, width, height
    max_spacing_ratio: float = 1.8
    max_width_ratio: float = 1.5
    max_height_ratio: float = 2.6
    # signed gap between the inferior endplate of one vertebra and the superior
    # endplate of the next, measured along the spine, / mean vertebra height
    min_gap_norm: float = -0.35        # below -> overlapping vertebrae
    max_gap_norm: float = 2.7          # above -> a vertebra is probably missing
    # corners more than this fraction of the image size outside the image
    outside_margin_frac: float = 0.01
    # detector scores
    min_vertebra_score: float = 0.3
    min_mean_score: float = 0.5
    # TTA agreement
    max_angle_range_deg: float = 10.0  # max - min of a reported angle across passes
    max_angle_std_deg: float = 5.0
    max_landmark_spread_mean: float = 0.10   # mean per-point spread / vertebra width
    max_landmark_spread_max: float = 0.35    # worst point
    min_presence_agreement: float = 0.75     # fraction of passes agreeing a curve exists or not
    min_pass_fraction: float = 0.5           # passes with the majority vertebra count
    # overall: flag when the product of all soft check terms (score_uncapped)
    # falls below this, i.e. many checks are close to their limits at once.
    # 0 disables the check.
    min_raw_score: float = 0.0
    # flag any measured curve above this angle (the detector under-measures
    # severe curves); inf disables the check.
    max_trusted_angle_deg: float = float("inf")
    # flag when the landmark method and the centreline method disagree by more
    # than this on the upper or the lower curve (a curve missing on one side
    # counts as 0 deg). Only applies when the centreline method ran; inf disables.
    max_method_disagreement_deg: float = 10.0
    # score
    flagged_score_cap: float = 0.49


@dataclass
class Confidence:
    score: float
    flagged: bool
    reasons: List[str] = field(default_factory=list)
    details: Dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------
def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _quad_is_convex(q: np.ndarray) -> bool:
    """Polygon TL -> TR -> BR -> BL must be strictly convex (implies simple)."""
    poly = [q[TL], q[TR], q[BR], q[BL]]
    signs = []
    for i in range(4):
        c = _cross(poly[i], poly[(i + 1) % 4], poly[(i + 2) % 4])
        signs.append(c)
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def _ratio_max(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return 1.0
    a, b = x[:-1], x[1:]
    if np.any(a <= 0) or np.any(b <= 0):
        return float("inf")
    r = np.maximum(a / b, b / a)
    return float(r.max())


def _soft(ratio: float) -> float:
    if not math.isfinite(ratio):
        return 0.0
    return float(min(1.0, max(0.0, 1.0 - 0.5 * ratio * ratio)))


def _fmt(x: float) -> str:
    return "%.1f" % x


def _anatomy(lm: np.ndarray, scores: np.ndarray, image_shape: Tuple[int, ...],
             cfg: ConfidenceConfig, d: Dict[str, float]) -> None:
    n = lm.shape[0]
    d["n_vertebrae"] = float(n)

    h_img, w_img = int(image_shape[0]), int(image_shape[1])
    # corner order inside each vertebra
    lr_bad = (lm[:, TL, 0] >= lm[:, TR, 0]) | (lm[:, BL, 0] >= lm[:, BR, 0])
    tb_bad = (lm[:, TL, 1] >= lm[:, BL, 1]) | (lm[:, TR, 1] >= lm[:, BR, 1])
    n_bad_order = int(np.sum(lr_bad | tb_bad)) if n else 0
    d["n_bad_corner_order"] = float(n_bad_order)

    n_nonconvex = int(sum(0 if _quad_is_convex(q) else 1 for q in lm))
    d["n_nonconvex_quads"] = float(n_nonconvex)

    margin = cfg.outside_margin_frac * max(h_img, w_img)
    if n:
        xs, ys = lm[..., 0], lm[..., 1]
        outside = (xs < -margin) | (xs > w_img - 1 + margin) | (ys < -margin) | (ys > h_img - 1 + margin)
        n_out = int(outside.sum())
    else:
        n_out = 0
    d["n_corners_outside"] = float(n_out)

    if len(scores):
        d["min_score"] = float(np.min(scores))
        d["mean_score"] = float(np.mean(scores))
    else:
        d["min_score"] = 0.0
        d["mean_score"] = 0.0

    centres = lm.mean(axis=1) if n else np.zeros((0, 2))
    if n >= 2:
        dy = np.diff(centres[:, 1])
        d["min_centre_dy"] = float(dy.min())
    else:
        d["min_centre_dy"] = 0.0

    widths = 0.5 * (np.linalg.norm(lm[:, TR] - lm[:, TL], axis=1) + np.linalg.norm(lm[:, BR] - lm[:, BL], axis=1)) if n else np.zeros(0)
    heights = 0.5 * (np.linalg.norm(lm[:, BL] - lm[:, TL], axis=1) + np.linalg.norm(lm[:, BR] - lm[:, TR], axis=1)) if n else np.zeros(0)
    spacing = np.linalg.norm(np.diff(centres, axis=0), axis=1) if n >= 2 else np.zeros(0)
    d["spacing_ratio_max"] = _ratio_max(spacing) if len(spacing) >= 2 else 1.0
    d["width_ratio_max"] = _ratio_max(widths)
    d["height_ratio_max"] = _ratio_max(heights)

    if n >= 2:
        inf_mid = 0.5 * (lm[:-1, BL] + lm[:-1, BR])
        sup_mid = 0.5 * (lm[1:, TL] + lm[1:, TR])
        axis = centres[1:] - centres[:-1]
        axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
        gap = np.sum((sup_mid - inf_mid) * axis, axis=1)
        mean_h = np.maximum(0.5 * (heights[:-1] + heights[1:]), 1e-9)
        gn = gap / mean_h
        d["min_gap_norm"] = float(gn.min())
        d["max_gap_norm"] = float(gn.max())
    else:
        d["min_gap_norm"] = 0.0
        d["max_gap_norm"] = 0.0


def _angle_attr(c: CobbResult, which: str) -> Optional[float]:
    cur = c.upper if which == "upper" else c.lower
    return None if cur is None else float(cur.angle_deg)


def _agreement(fused: LandmarkResult, passes: Sequence[LandmarkResult], cobb: CobbResult,
               pass_cobbs: Sequence[CobbResult], cfg: ConfidenceConfig,
               d: Dict[str, float]) -> None:
    n_pass = len(passes)
    d["n_passes"] = float(n_pass)
    flm = np.asarray(fused.landmarks, dtype=np.float64).reshape(-1, 4, 2)
    same = [p for p in passes if np.asarray(p.landmarks).reshape(-1, 4, 2).shape[0] == flm.shape[0]]
    d["n_passes_used"] = float(len(same))
    frac = len(same) / n_pass if n_pass else 1.0
    d["pass_fraction_used"] = float(frac)

    # landmark spread
    if len(same) >= 2 and flm.shape[0] > 0:
        stack = np.stack([np.asarray(p.landmarks, dtype=np.float64).reshape(-1, 4, 2) for p in same])
        dist = np.linalg.norm(stack - flm[None], axis=-1)            # P x N x 4
        per_point = np.sqrt(np.mean(dist ** 2, axis=0))               # N x 4 RMS
        widths = 0.5 * (np.linalg.norm(flm[:, TR] - flm[:, TL], axis=1)
                        + np.linalg.norm(flm[:, BR] - flm[:, BL], axis=1))
        norm = per_point / np.maximum(widths, 1e-6)[:, None]
        d["landmark_spread_mean"] = float(norm.mean())
        d["landmark_spread_max"] = float(norm.max())
    else:
        d["landmark_spread_mean"] = 0.0
        d["landmark_spread_max"] = 0.0

    for which in ("upper", "lower"):
        vals = [_angle_attr(c, which) for c in pass_cobbs]
        present = [v for v in vals if v is not None]
        fused_present = _angle_attr(cobb, which) is not None
        if vals:
            agree = sum(1 for v in vals if (v is not None) == fused_present) / float(len(vals))
        else:
            agree = 1.0
        d["%s_presence_agreement" % which] = float(agree)
        d["%s_n_present" % which] = float(len(present))
        if len(present) >= 2:
            rng = float(max(present) - min(present))
            std = float(np.std(present))
        else:
            rng, std = 0.0, 0.0
        d["%s_angle_range" % which] = rng
        d["%s_angle_std" % which] = std
    d["max_curve_deg"] = float(max([c.angle_deg for c in cobb.curves], default=0.0))
    if pass_cobbs:
        counts = [len(c.curves) for c in pass_cobbs]
        d["n_curves_min"] = float(min(counts))
        d["n_curves_max"] = float(max(counts))
    else:
        d["n_curves_min"] = d["n_curves_max"] = float(len(cobb.curves))


def _curve_angle(c: Any) -> float:
    return 0.0 if c is None else float(c.angle_deg)


def crosscheck_details(cobb: CobbResult, second: Any) -> Dict[str, float]:
    """Agreement between method 1 (``cobb``) and method 2 (``second``, a
    CenterlineResult or anything with ``upper``/``lower`` curves carrying
    ``angle_deg``, plus ``quality``). A curve missing on one side counts as
    0 deg, so a 14 deg curve that only one method finds is a 14 deg difference.
    If method 2 found no spine at all, both of its curves count as missing."""
    m1u, m1l = _curve_angle(cobb.upper), _curve_angle(cobb.lower)
    up = getattr(second, "upper", None) if second is not None else None
    lo = getattr(second, "lower", None) if second is not None else None
    m2u, m2l = _curve_angle(up), _curve_angle(lo)
    du, dl = abs(m1u - m2u), abs(m1l - m2l)
    agree = (cobb.upper is None) == (up is None) and (cobb.lower is None) == (lo is None)
    pts = getattr(second, "points", None)
    ok = 1.0 if (pts is not None and len(np.asarray(pts).reshape(-1, 2)) > 0) else 0.0
    return {"xcheck_upper_diff": float(du), "xcheck_lower_diff": float(dl),
            "xcheck_max_diff": float(max(du, dl)), "xcheck_presence_agree": 1.0 if agree else 0.0,
            "m2_upper_deg": float(m2u), "m2_lower_deg": float(m2l), "m2_ok": ok,
            "m2_quality": float(getattr(second, "quality", 0.0) or 0.0) if second is not None else 0.0}


def level_details(meta: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Numeric ``level_*`` diagnostics from the detector's LandmarkResult.meta
    (booleans as 0/1). Missing or non-numeric keys are skipped."""
    out: Dict[str, float] = {}
    for k, v in (meta or {}).items():
        if not str(k).startswith("level_"):
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            out[str(k)] = x
    return out


def checks_from_details(d: Dict[str, float], cfg: ConfidenceConfig) -> List[Tuple[float, str]]:
    """Badness ratio (>= 1 flags) and reason for every check, from the raw
    metrics in ``details`` alone. Lets an evaluation re-gate stored results
    under another ConfidenceConfig without re-running the model.

    ``n_corners_outside`` is the one metric that already depends on the config
    (``outside_margin_frac``); everything else is config-free.
    """
    inf = float("inf")
    checks: List[Tuple[float, str]] = []
    n = int(d.get("n_vertebrae", 0))
    checks.append((inf if n != cfg.expected_vertebrae else 0.0,
                   "found %d vertebrae, expected %d" % (n, cfg.expected_vertebrae)))
    k = int(d["n_bad_corner_order"])
    checks.append((inf if k else 0.0, "%d vertebra(e) with left/right or top/bottom corners swapped" % k))
    k = int(d["n_nonconvex_quads"])
    checks.append((inf if k else 0.0, "%d vertebra outline(s) crossed or non-convex" % k))
    k = int(d["n_corners_outside"])
    checks.append((inf if k else 0.0, "%d landmark(s) outside the image" % k))
    # ratio 0 at score 1, ratio 1 exactly at the floor
    checks.append(((1.0 - d["min_score"]) / max(1e-6, 1.0 - cfg.min_vertebra_score),
                   "low detector confidence on a vertebra (min score %.2f)" % d["min_score"]))
    checks.append(((1.0 - d["mean_score"]) / max(1e-6, 1.0 - cfg.min_mean_score),
                   "low mean detector confidence (%.2f)" % d["mean_score"]))
    ordered = n < 2 or d["min_centre_dy"] > 0
    checks.append((0.0 if ordered else inf, "vertebrae out of top-to-bottom order"))
    checks.append(((d["spacing_ratio_max"] - 1) / (cfg.max_spacing_ratio - 1),
                   "uneven spacing between vertebrae (ratio %.2f)" % d["spacing_ratio_max"]))
    checks.append(((d["width_ratio_max"] - 1) / (cfg.max_width_ratio - 1),
                   "abrupt vertebra width change (ratio %.2f)" % d["width_ratio_max"]))
    checks.append(((d["height_ratio_max"] - 1) / (cfg.max_height_ratio - 1),
                   "abrupt vertebra height change (ratio %.2f)" % d["height_ratio_max"]))
    # overlap: ratio grows as gap goes below the (negative) floor; 0.25 ~ a normal disc
    span = max(1e-6, 0.25 - cfg.min_gap_norm)
    checks.append((max(0.0, 0.25 - d["min_gap_norm"]) / span, "overlapping vertebrae"))
    span = max(1e-6, cfg.max_gap_norm - 0.25)
    checks.append((max(0.0, d["max_gap_norm"] - 0.25) / span, "gap between vertebrae (missed vertebra?)"))

    n_pass = int(d.get("n_passes", 0))
    checks.append(((1.0 - d["pass_fraction_used"]) / max(1e-6, 1.0 - cfg.min_pass_fraction) if n_pass else 0.0,
                   "augmented passes disagree on the vertebra count"))
    checks.append((d["landmark_spread_mean"] / cfg.max_landmark_spread_mean,
                   "landmarks unstable across augmented passes"))
    checks.append((d["landmark_spread_max"] / cfg.max_landmark_spread_max,
                   "a landmark is unstable across augmented passes"))
    for which in ("upper", "lower"):
        rng = d["%s_angle_range" % which]
        std = d["%s_angle_std" % which]
        agree = d["%s_presence_agreement" % which]
        checks.append((rng / cfg.max_angle_range_deg,
                       "%s angle varies %s deg across augmented passes" % (which, _fmt(rng))))
        checks.append((std / cfg.max_angle_std_deg,
                       "%s angle std %s deg across augmented passes" % (which, _fmt(std))))
        checks.append(((1.0 - agree) / max(1e-6, 1.0 - cfg.min_presence_agreement),
                       "augmented passes disagree on whether the %s curve exists" % which))
    if math.isfinite(cfg.max_trusted_angle_deg):
        big = d.get("max_curve_deg", 0.0)
        checks.append((big / max(1e-6, cfg.max_trusted_angle_deg),
                       "severe curve (%.0f deg): large curves are often under-measured" % big))
    # cross-check with the second method; absent in records made without it
    if "xcheck_max_diff" in d and math.isfinite(cfg.max_method_disagreement_deg):
        du, dl = float(d.get("xcheck_upper_diff", 0.0)), float(d.get("xcheck_lower_diff", 0.0))
        mx = float(d["xcheck_max_diff"])
        which = "lower" if dl > du else "upper"
        checks.append((mx / max(1e-6, cfg.max_method_disagreement_deg),
                       "the two measurement methods disagree by %.0f degrees on the %s curve" % (mx, which)))
    return checks


def decide(d: Dict[str, float], cfg: ConfidenceConfig) -> Tuple[float, bool, List[str], float]:
    """(score, flagged, reasons, uncapped score) from the metrics in ``details``."""
    if int(d.get("n_vertebrae", 0)) == 0:
        return 0.0, True, ["no vertebrae detected"], 0.0
    reasons: List[str] = []
    raw = 1.0
    for ratio, reason in checks_from_details(d, cfg):
        raw *= _soft(ratio)
        if ratio >= 1.0 and reason and reason not in reasons:
            reasons.append(reason)
    if cfg.min_raw_score > 0 and raw < cfg.min_raw_score:
        reasons.append("low overall confidence (%.2f)" % raw)
    flagged = bool(reasons)
    # Unflagged cases live in [0.5, 1], flagged ones in [0, cap]: the score is
    # never above 0.5 for a case that needs review, and never below for one that does not.
    score = min(raw, cfg.flagged_score_cap) if flagged else 0.5 + 0.5 * raw
    return float(score), flagged, reasons, float(raw)


def assess(fused: LandmarkResult, passes: List[LandmarkResult], cobb: CobbResult,
           pass_cobbs: List[CobbResult], image_shape, config: Optional[ConfidenceConfig] = None,
           second: Any = None, level_meta: Optional[Dict[str, Any]] = None) -> Confidence:
    """``second``: method 2's CenterlineResult (adds the cross-check);
    ``level_meta``: the detector's numbering diagnostics (recorded only)."""
    cfg = config or ConfidenceConfig()
    lm = np.asarray(fused.landmarks, dtype=np.float64).reshape(-1, 4, 2)
    scores = np.asarray(fused.scores, dtype=np.float64).reshape(-1)
    d: Dict[str, float] = {}
    if lm.shape[0] == 0:
        d["n_vertebrae"] = 0.0
        if second is not None:
            d.update(crosscheck_details(cobb, second))
        return Confidence(score=0.0, flagged=True, reasons=["no vertebrae detected"], details=d)
    _anatomy(lm, scores, tuple(image_shape), cfg, d)
    _agreement(fused, passes, cobb, pass_cobbs, cfg, d)
    if second is not None:
        d.update(crosscheck_details(cobb, second))
    d.update(level_details(level_meta if level_meta is not None else getattr(fused, "meta", None)))
    score, flagged, reasons, raw = decide(d, cfg)
    d["score_uncapped"] = raw
    return Confidence(score=score, flagged=flagged, reasons=reasons, details=d)
