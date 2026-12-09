"""Evaluation helpers: datasets, conditions, per-record metrics, gate analysis.

Used by training/evaluate.py (inference, writes records.jsonl) and
training/analyze_eval.py (metrics, charts, gate tuning). Everything below the
"metrics" banner is pure python/numpy on record dicts so it can be unit
tested without a model.

Conventions
-----------
* A *condition* is ``"clean"`` or ``"<kind>@<severity>"`` with a kind from
  ``cobbtrain.degrade.KINDS``, e.g. ``"defocus_blur@4"``.
* The degradation seed is derived from the image id only
  (``condition_seed``); ``degrade`` itself mixes in kind and severity.
* Level shift ``s``: predicted vertebra ``i`` corresponds to ground-truth
  vertebra ``i + s``. ``s = -1`` means the detector's 17 vertebrae sit one
  level too high (it picked up C7 and dropped L5); ``s = +1`` one level too
  low (dropped T1, picked up a vertebra below L5 / the sacrum).
* Angle errors: a curve missing on one side counts as 0 degrees.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import zlib
from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .datasets import Sample, data_root
from spinecobb.types import BL, BR, TL, TR, CobbResult, Curve

# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------
TEST98_DIRNAME = "aasce_test98"


def test98_dir(root: Optional[str] = None) -> str:
    base = os.path.abspath(root) if root else data_root()
    if os.path.isdir(os.path.join(base, TEST98_DIRNAME)):
        return os.path.join(base, TEST98_DIRNAME)
    if os.path.basename(base.rstrip(os.sep)) == TEST98_DIRNAME:
        return base
    raise FileNotFoundError("AASCE test98 not found under %r" % base)


def load_test98(root: Optional[str] = None, verify_images: bool = False) -> List[Sample]:
    """AASCE-2019 challenge test set (98 images) with third-party corner labels.

    Images: ``data/aasce_test98/images/<id>.jpg`` (from the official challenge
    Archive.zip). Labels: ``data/aasce_test98/annotations_repo/repo/dataset/
    MICCAI_98_Annotations/<id>_corner.pts`` (68 lines ``x y`` in original image
    pixels, 17 vertebrae x [TL, TR, BL, BR], top -> bottom; RouterNet expert
    labels mapped back to the original images by sudaoer/AASCE2019-test98-
    annotations). See data/aasce_test98/SOURCE.txt.

    The challenge never published its ground-truth angles, so ``angles`` is NaN;
    evaluate against angles recomputed from the landmarks.
    ``verify_images`` checks each image's sha256 against the label manifest.
    """
    d = test98_dir(root)
    repo = os.path.join(d, "annotations_repo", "repo")
    ann = os.path.join(repo, "dataset", "MICCAI_98_Annotations")
    img_dir = os.path.join(d, "images")
    with open(os.path.join(repo, "manifest.json")) as f:
        manifest = json.load(f)
    out: List[Sample] = []
    for rec in sorted(manifest["samples"], key=lambda r: r["name"]):
        name = rec["name"]
        sid = name[:-4] if name.lower().endswith(".jpg") else name
        pts = np.loadtxt(os.path.join(ann, sid + "_corner.pts"), dtype=np.float64)
        if pts.shape != (68, 2):
            raise ValueError("%s: unexpected corner shape %s" % (sid, pts.shape))
        path = os.path.join(img_dir, name)
        if verify_images:
            with open(path, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
            if digest != rec["raw_sha256"]:
                raise ValueError("%s: image sha256 does not match the label manifest" % sid)
        out.append(Sample(id=sid, image_path=path, landmarks=pts.reshape(17, 4, 2).astype(np.float32),
                          angles=np.full(3, np.nan, np.float32), split="test98"))
    return out


def load_dataset(name: str, root: Optional[str] = None) -> List[Sample]:
    if name == "aasce_test":
        from .datasets import load_aasce
        return load_aasce("test", root=root, skip_bad=True)
    if name == "aasce_train":
        from .datasets import load_aasce
        return load_aasce("train", root=root, skip_bad=True)
    if name == "test98":
        return load_test98(root)
    if name == "spinal_ai2024_test":
        # synthetic test subset 5; all quad counts (labels have no vertebra names)
        from .datasets import load_spinal_ai2024
        return load_spinal_ai2024("test", root=root, require_17=False)
    if name == "extreme_bench":
        return load_extreme_bench(root)
    if name == "photo_bench":
        return load_photo_bench(root)
    if name == "small_bench":
        return load_small_bench(root)
    raise ValueError("unknown dataset %r (aasce_test | aasce_train | test98 | spinal_ai2024_test | extreme_bench"
                     " | photo_bench | small_bench)" % name)


def bench_image_path(base: str, rel: str) -> str:
    """Image path of a benchmark case: absolute, relative to the data root (cases
    written by training/build_*_bench.py), or relative to the data root's parent
    (cases written with a ``data/...`` prefix)."""
    if os.path.isabs(rel):
        return rel
    p = os.path.join(base, rel)
    if os.path.exists(p):
        return p
    return os.path.join(os.path.dirname(base.rstrip(os.sep)), rel)


_PHOTO_CASES: Dict[str, Dict[str, Any]] = {}


def photo_bench_case(case_id: str, root: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The cases.json entry of a phone-photo benchmark case (film-plane labels,
    simulation parameters, dev/heldout half), or None."""
    if not _PHOTO_CASES:
        base = os.path.abspath(root) if root else data_root()
        with open(os.path.join(base, "photo_bench", "cases.json")) as f:
            for c in json.load(f):
                _PHOTO_CASES[c["id"]] = c
    return _PHOTO_CASES.get(case_id)


def load_photo_bench(root: Optional[str] = None) -> List[Sample]:
    """Simulated phone photos of test films (training/build_photo_bench.py).
    ``landmarks`` are in photo pixels; the ground-truth angles come from the
    film-plane labels (``photo_bench_case(id)["film_landmarks"]``)."""
    base = os.path.abspath(root) if root else data_root()
    out: List[Sample] = []
    photo_bench_case("", root)
    for cid, c in _PHOTO_CASES.items():
        path = bench_image_path(base, c["image"])
        out.append(Sample(id=cid, image_path=path, landmarks=np.asarray(c["landmarks"], np.float32),
                          angles=np.full(3, np.nan, np.float32), split="photo_bench"))
    return out


_SMALL_CASES: Dict[str, Dict[str, Any]] = {}


def small_bench_case(case_id: str, root: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The cases.json entry of a small web-quality benchmark case (or None)."""
    if not _SMALL_CASES:
        base = os.path.abspath(root) if root else data_root()
        p = os.path.join(base, "small_bench", "cases.json")
        if os.path.exists(p):
            with open(p) as f:
                for c in json.load(f):
                    _SMALL_CASES[c["id"]] = c
    return _SMALL_CASES.get(case_id)


def load_small_bench(root: Optional[str] = None) -> List[Sample]:
    """Small web-quality versions of the test films (training/build_small_bench.py)."""
    base = os.path.abspath(root) if root else data_root()
    small_bench_case("", root)
    return [Sample(id=cid, image_path=bench_image_path(base, c["image"]),
                   landmarks=np.asarray(c["landmarks"], np.float32), angles=np.full(3, np.nan, np.float32),
                   split="small_bench") for cid, c in _SMALL_CASES.items()]


EXTREME_SPLIT_SEED = "round3-split-20261207"  # fixed string: it defines the released halves


def _extreme_source(case_id: str) -> Tuple[str, str]:
    kind, rest = case_id.split("_", 1) if "_" in case_id else ("", case_id)
    return kind, (rest[:rest.rfind("_v")] if "_v" in rest else rest)


_EXTREME_HALVES: Dict[str, str] = {}


def extreme_bench_half(case_id: str, root: Optional[str] = None) -> str:
    """'dev' or 'heldout' for an extreme-benchmark case. Fixed by the SOURCE image
    (all variants of one film / AASCE image fall in the same half) and stratified
    by source type: within each type, sources are ordered by
    crc32(EXTREME_SPLIT_SEED|source) and assigned alternately."""
    if not _EXTREME_HALVES:
        base = os.path.abspath(root) if root else data_root()
        with open(os.path.join(base, "extreme_bench", "cases.json")) as f:
            ids = [c["id"] for c in json.load(f)]
        by_kind: Dict[str, set] = {}
        for cid in ids:
            k, src = _extreme_source(cid)
            by_kind.setdefault(k, set()).add(src)
        half_of: Dict[Tuple[str, str], str] = {}
        for k, srcs in by_kind.items():
            order = sorted(srcs, key=lambda x: zlib.crc32((EXTREME_SPLIT_SEED + "|" + x).encode("utf-8")))
            for i, src in enumerate(order):
                half_of[(k, src)] = "dev" if i % 2 == 0 else "heldout"
        for cid in ids:
            _EXTREME_HALVES[cid] = half_of[_extreme_source(cid)]
    return _EXTREME_HALVES.get(case_id, "heldout")


def load_extreme_bench(root: Optional[str] = None) -> List[Sample]:
    """Synthetic severe-curve, small whole-torso benchmark built from test images by
    training/build_extreme_bench.py (data/extreme_bench/cases.json)."""
    base = os.path.abspath(root) if root else data_root()
    d = os.path.join(base, "extreme_bench")
    with open(os.path.join(d, "cases.json")) as f:
        cases = json.load(f)
    out: List[Sample] = []
    for c in cases:
        path = bench_image_path(base, c["image"])
        out.append(Sample(id=c["id"], image_path=path, landmarks=np.asarray(c["landmarks"], np.float32),
                          angles=np.full(3, np.nan, np.float32), split="extreme_bench"))
    return out


# ----------------------------------------------------------------------------
# Conditions, seeds, splits
# ----------------------------------------------------------------------------
def default_conditions(severities: Sequence[int] = (2, 4)) -> List[str]:
    from .degrade import KINDS
    return ["clean"] + ["%s@%d" % (k, s) for k in KINDS for s in severities]


def parse_condition(cond: str) -> Tuple[Optional[str], int]:
    """``"clean"`` -> (None, 0); ``"jpeg@4"`` -> ("jpeg", 4)."""
    if cond == "clean":
        return None, 0
    kind, _, sev = cond.partition("@")
    from .degrade import KINDS
    if kind not in KINDS or not sev.isdigit() or not 1 <= int(sev) <= 5:
        raise ValueError("bad condition %r; expected 'clean' or '<kind>@<1..5>'" % cond)
    return kind, int(sev)


def expand_conditions(spec: str) -> List[str]:
    """Comma list; ``all`` = default_conditions(); ``degraded`` = all but clean;
    ``<kind>`` alone = that kind at severities 2 and 4."""
    from .degrade import KINDS
    out: List[str] = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        if tok == "all":
            out += default_conditions()
        elif tok == "degraded":
            out += default_conditions()[1:]
        elif tok in KINDS:
            out += ["%s@2" % tok, "%s@4" % tok]
        else:
            parse_condition(tok)
            out.append(tok)
    seen = set()
    return [c for c in out if not (c in seen or seen.add(c))]


def condition_seed(image_id: str) -> int:
    return int(zlib.crc32(image_id.encode("utf-8")) & 0x7FFFFFFF)


def apply_condition(image: np.ndarray, landmarks: Optional[np.ndarray], cond: str,
                    image_id: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    kind, sev = parse_condition(cond)
    if kind is None:
        return image, None if landmarks is None else np.array(landmarks, copy=True)
    from .degrade import degrade
    return degrade(image, landmarks, kind, sev, seed=condition_seed(image_id))


def _h(s: str) -> int:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:8], 16)


def split_half(image_id: str) -> str:
    """Stable tune/validate assignment of an image (all its conditions go together)."""
    return "tune" if _h("half:" + image_id) % 2 == 0 else "validate"


def stable_subset(ids: Iterable[str], n: int, salt: str = "degraded-subset") -> List[str]:
    """Deterministic pseudo-random subset of ``n`` ids (independent of list order)."""
    ids = sorted(set(ids), key=lambda i: _h(salt + ":" + i))
    return ids[:n] if n and n > 0 else ids


# ----------------------------------------------------------------------------
# Conversion of measurement objects to JSON-able dicts
# ----------------------------------------------------------------------------
def _f(x: float, nd: int = 3) -> float:
    x = float(x)
    if not math.isfinite(x):
        return x
    return round(x, nd)


def curve_dict(c: Optional[Curve], landmarks: np.ndarray) -> Optional[Dict[str, Any]]:
    if c is None:
        return None
    lm = np.asarray(landmarks, dtype=np.float64).reshape(-1, 4, 2)
    y_top = float(min(lm[c.upper_end, TL, 1], lm[c.upper_end, TR, 1]))
    y_bot = float(max(lm[c.lower_end, BL, 1], lm[c.lower_end, BR, 1]))
    return {"angle": _f(c.angle_deg), "upper_end": int(c.upper_end), "lower_end": int(c.lower_end),
            "apex": int(c.apex), "region": str(c.region), "convex_side": str(c.convex_side),
            "y_top": _f(y_top, 1), "y_bottom": _f(y_bot, 1)}


def cobb_dict(cobb: CobbResult, landmarks: np.ndarray) -> Dict[str, Any]:
    return {"upper": curve_dict(cobb.upper, landmarks), "lower": curve_dict(cobb.lower, landmarks),
            "curves": [curve_dict(c, landmarks) for c in cobb.curves],
            "aasce": [_f(a) for a in np.asarray(cobb.aasce_angles, dtype=np.float64)]}


def centerline_curve_dict(c: Any) -> Optional[Dict[str, Any]]:
    """A method-2 CenterlineCurve in the same shape as ``curve_dict`` where it can
    be (angle, region, convex side, y extent), so ``y_iou`` / ``best_match`` work."""
    if c is None:
        return None
    ys = (float(c.top_xy[1]), float(c.bottom_xy[1]))
    return {"angle": _f(c.angle_deg), "region": str(c.region), "convex_side": str(c.convex_side),
            "y_top": _f(min(ys), 1), "y_bottom": _f(max(ys), 1), "apex_y": _f(c.apex_xy[1], 1)}


def centerline_dict(cl: Any) -> Optional[Dict[str, Any]]:
    """Method 2's result for an evaluation record (None when it did not run)."""
    if cl is None:
        return None
    pts = np.asarray(getattr(cl, "points", np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
    meta = getattr(cl, "meta", {}) or {}
    return {"upper": centerline_curve_dict(cl.upper), "lower": centerline_curve_dict(cl.lower),
            "curves": [centerline_curve_dict(c) for c in (cl.curves or [])],
            "quality": _f(getattr(cl, "quality", 0.0), 4), "ok": bool(len(pts) > 0),
            "n_points": int(len(pts)),
            "y_top": _f(pts[:, 1].min(), 1) if len(pts) else None,
            "y_bottom": _f(pts[:, 1].max(), 1) if len(pts) else None,
            "meta": {str(k): _f(v, 4) for k, v in meta.items() if isinstance(v, (int, float, np.number))}}


def crop_dict(decision: Any) -> Optional[Dict[str, Any]]:
    """The crop step's decision for an evaluation record (None when disabled)."""
    if decision is None:
        return None
    box = getattr(decision, "box", None)
    tbox = getattr(decision, "target_box", None)
    return {"status": str(decision.status), "reason": str(decision.reason),
            "applied": bool(decision.applied), "fallback": bool(decision.fallback),
            "box": [int(v) for v in box] if box is not None else None,
            "target_box": [int(v) for v in tbox] if tbox is not None else None,
            "geometry": {str(k): _f(v, 4) for k, v in (decision.geometry or {}).items()}}


def second_opinion_errors(rec: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """|method 2 - gt| for the upper and lower curve (missing = 0 deg); None for
    records without method 2."""
    so = rec.get("second_opinion")
    if not so:
        return None
    g = rec["gt"]
    return {"upper": abs(_ang(so.get("upper")) - _ang(g["upper"])),
            "lower": abs(_ang(so.get("lower")) - _ang(g["lower"]))}


def _vertebra_heights(lm: np.ndarray) -> np.ndarray:
    return 0.5 * (np.linalg.norm(lm[:, BL] - lm[:, TL], axis=1) + np.linalg.norm(lm[:, BR] - lm[:, TR], axis=1))


def landmark_alignment(pred: np.ndarray, gt: np.ndarray, max_shift: int = 2,
                       min_gain: float = 0.75) -> Dict[str, Any]:
    """Mean corner error (px and in GT vertebra heights) raw and after the best
    level shift. A non-zero shift is only reported when it lowers the error to
    below ``min_gain`` x the unshifted error (avoids calling noise a shift)."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1, 4, 2)
    g = np.asarray(gt, dtype=np.float64).reshape(-1, 4, 2)
    vh = float(np.median(_vertebra_heights(g))) if len(g) else 1.0
    vh = vh if vh > 0 else 1.0
    per: Dict[str, float] = {}
    for s in range(-max_shift, max_shift + 1):
        # pred[i] <-> gt[i + s]
        i0 = max(0, -s)
        i1 = min(len(p), len(g) - s)
        if i1 - i0 < 3:
            continue
        e = np.linalg.norm(p[i0:i1] - g[i0 + s:i1 + s], axis=-1).mean()
        per[str(s)] = float(e)
    raw = per.get("0", float("nan"))
    best = 0
    if per:
        s_min = int(min(per, key=lambda k: per[k]))
        if s_min != 0 and (not math.isfinite(raw) or per[str(s_min)] < min_gain * raw):
            best = s_min
    aligned = per.get(str(best), raw)
    return {"raw_px": _f(raw, 2), "raw_rel": _f(raw / vh), "shift": int(best),
            "aligned_px": _f(aligned, 2), "aligned_rel": _f(aligned / vh),
            "per_shift_px": {k: _f(v, 2) for k, v in per.items()}, "gt_vertebra_height_px": _f(vh, 2)}


# ----------------------------------------------------------------------------
# Metrics on record dicts
# ----------------------------------------------------------------------------
def _ang(c: Optional[Dict[str, Any]]) -> float:
    return 0.0 if c is None else float(c["angle"])


def strict_errors(rec: Dict[str, Any]) -> Tuple[float, float]:
    """|pred - gt| for the reported upper and lower curve (missing = 0 deg)."""
    p, g = rec["pred"], rec["gt"]
    return abs(_ang(p["upper"]) - _ang(g["upper"])), abs(_ang(p["lower"]) - _ang(g["lower"]))


def y_iou(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    lo = max(a["y_top"], b["y_top"])
    hi = min(a["y_bottom"], b["y_bottom"])
    inter = max(0.0, hi - lo)
    union = max(a["y_bottom"], b["y_bottom"]) - min(a["y_top"], b["y_top"])
    return inter / union if union > 0 else 0.0


def best_match(curve: Dict[str, Any], candidates: Sequence[Dict[str, Any]],
               min_iou: float = 0.3) -> Optional[Dict[str, Any]]:
    best, best_iou = None, min_iou
    for c in candidates:
        iou = y_iou(curve, c)
        if iou >= best_iou:
            best, best_iou = c, iou
    return best


def relaxed_errors(rec: Dict[str, Any], min_iou: float = 0.3) -> Dict[str, Any]:
    """Errors that ignore the thoracic/lumbar label.

    For each slot (upper, lower): if ground truth has that curve, compare it with
    the predicted curve (any label) that overlaps it most vertically; otherwise,
    if the prediction reports that slot, compare it with the overlapping
    ground-truth curve of any label. Unmatched curves count against 0 deg.
    ``name_swap_*`` is True when the slot's angle is right only because the
    curve was found under the other name.
    """
    p, g = rec["pred"], rec["gt"]
    pc, gc = p.get("curves") or [], g.get("curves") or []
    out: Dict[str, Any] = {}
    for slot in ("upper", "lower"):
        gs, ps = g[slot], p[slot]
        if gs is not None:
            m = best_match(gs, pc, min_iou)
            err = abs(gs["angle"] - (m["angle"] if m else 0.0))
        elif ps is not None:
            m = best_match(ps, gc, min_iou)
            err = abs(ps["angle"] - (m["angle"] if m else 0.0))
        else:
            err = 0.0
        out["relaxed_" + slot] = float(err)
    su, sl = strict_errors(rec)
    out["strict_upper"], out["strict_lower"] = su, sl
    out["name_swap_upper"] = bool(su > 5.0 >= out["relaxed_upper"])
    out["name_swap_lower"] = bool(sl > 5.0 >= out["relaxed_lower"])
    return out


def record_errors(rec: Dict[str, Any]) -> Dict[str, float]:
    r = relaxed_errors(rec)
    r["strict_max"] = max(r["strict_upper"], r["strict_lower"])
    r["relaxed_max"] = max(r["relaxed_upper"], r["relaxed_lower"])
    return r


def error_stats(errors: Sequence[float]) -> Dict[str, Any]:
    e = np.asarray([x for x in errors if x is not None and math.isfinite(x)], dtype=np.float64)
    if len(e) == 0:
        return {"n": 0, "mae": None, "median": None, "pct_within_5": None, "pct_within_10": None, "max": None}
    return {"n": int(len(e)), "mae": _f(e.mean(), 2), "median": _f(np.median(e), 2),
            "pct_within_5": _f(100.0 * np.mean(e <= 5.0), 1), "pct_within_10": _f(100.0 * np.mean(e <= 10.0), 1),
            "max": _f(e.max(), 2)}


def smape(pred: np.ndarray, gt: np.ndarray) -> float:
    """AASCE-2019 SMAPE in percent: sum|p-g| / sum(p+g) over all values of each
    image, averaged over images (pred, gt shape (n_images, 3))."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1, 3)
    g = np.asarray(gt, dtype=np.float64).reshape(-1, 3)
    num = np.abs(p - g).sum(axis=1)
    den = (p + g).sum(axis=1)
    ok = den > 0
    if not ok.any():
        return float("nan")
    return float(100.0 * np.mean(num[ok] / den[ok]))


def gate_stats(errors: Sequence[float], flagged: Sequence[bool], ids: Optional[Sequence[Any]] = None,
               fail_deg: float = 10.0, list_limit: int = 50) -> Dict[str, Any]:
    """Coverage and accuracy of accepted vs flagged results.

    errors: per record worst-of-two angle error; flagged: gate decision.
    A *silent failure* is an accepted record with error > fail_deg.
    """
    e = np.asarray(errors, dtype=np.float64)
    f = np.asarray(flagged, dtype=bool)
    n = len(e)
    acc = ~f
    na, nf = int(acc.sum()), int(f.sum())

    def part(mask: np.ndarray) -> Dict[str, Any]:
        k = int(mask.sum())
        if k == 0:
            return {"n": 0, "pct_within_5": None, "pct_within_10": None, "worst": None, "mae": None}
        x = e[mask]
        return {"n": k, "pct_within_5": _f(100 * np.mean(x <= 5.0), 1),
                "pct_within_10": _f(100 * np.mean(x <= 10.0), 1), "worst": _f(x.max(), 2), "mae": _f(x.mean(), 2)}

    silent = acc & (e > fail_deg)
    ns = int(silent.sum())
    wrong = int((e > fail_deg).sum())
    out = {"n": n, "coverage_pct": _f(100.0 * na / n, 1) if n else None,
           "accepted": part(acc), "flagged": part(f),
           "silent_failures": ns,
           "silent_rate_pct_of_all": _f(100.0 * ns / n, 2) if n else None,
           "silent_rate_pct_of_accepted": _f(100.0 * ns / na, 2) if na else None,
           "silent_upper95_pct_of_accepted": _f(100.0 * rule_of_three_upper(ns, na), 2) if na else None,
           "wrong_total": wrong,
           "wrong_caught_pct": _f(100.0 * (wrong - ns) / wrong, 1) if wrong else None}
    if ids is not None:
        idx = np.where(silent)[0]
        idx = idx[np.argsort(-e[idx])][:list_limit]
        out["silent_list"] = [{"id": ids[i], "error": _f(e[i], 1)} for i in idx]
    return out


def rule_of_three_upper(k: int, n: int) -> float:
    """One-sided 95% upper bound on a rate with k events in n trials
    (exact Clopper-Pearson; equals ~3/n for k = 0)."""
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    from scipy.stats import beta
    return float(beta.ppf(0.95, k + 1, n - k))


def risk_coverage(scores: Sequence[float], errors: Sequence[float], fail_deg: float = 10.0
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accept the k highest-scoring results for k = 1..n.

    Returns (coverage fraction, failure rate among accepted, score threshold),
    one entry per k, ties in score accepted together.
    """
    s = np.asarray(scores, dtype=np.float64)
    bad = (np.asarray(errors, dtype=np.float64) > fail_deg).astype(np.float64)
    order = np.argsort(-s, kind="stable")
    s, bad = s[order], bad[order]
    cum = np.cumsum(bad)
    k = np.arange(1, len(s) + 1)
    # only keep the last index of each tie group
    last = np.r_[s[1:] != s[:-1], True]
    return (k[last] / float(len(s)), cum[last] / k[last], s[last])


def to_json_line(rec: Dict[str, Any]) -> str:
    return json.dumps(rec, separators=(",", ":"), default=_json_default)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError("not JSON serialisable: %r" % type(o))


def read_records(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn last line from an interrupted run
    return out


def fixed_end_errors(rec: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Diagnostic: the angle the *predicted* landmarks give between the
    ground-truth end vertebrae (after the detected level shift), minus the GT
    angle. Small values while the strict error is large mean the error comes
    from choosing different end vertebrae; large values mean the predicted
    endplate tilts themselves are off. Signed: negative = under-measured.
    Needs the raw arrays stored by training/evaluate.py."""
    from spinecobb.geometry import endplate_tilts
    raw = rec.get("raw") or {}
    if "fused" not in raw:
        return {"upper": None, "lower": None}
    pred = np.asarray(raw["fused"], dtype=np.float64).reshape(-1, 4, 2)
    s = int(rec.get("landmarks", {}).get("shift", 0))
    sup, inf = endplate_tilts(pred)
    out: Dict[str, Optional[float]] = {}
    for slot in ("upper", "lower"):
        g = rec["gt"][slot]
        out[slot] = None
        if g is None:
            continue
        pu, pl = g["upper_end"] - s, g["lower_end"] - s
        if 0 <= pu < len(pred) and 0 <= pl < len(pred):
            out[slot] = float(abs(sup[pu] - inf[pl]) - g["angle"])
    return out
