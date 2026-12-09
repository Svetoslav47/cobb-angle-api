"""Scores on evaluation records (training/evaluate.py) and on per-curve rows.

Measures used for every decision in this project:

* ``curve10``  share of labelled curves (upper and lower counted separately)
  whose reported angle is within 10 deg; a curve the label has and the result
  does not counts as 0 deg.
* ``both10``   share of images whose upper AND lower angle are within 10 deg
  (a curve missing on either side counts as 0 deg).
* ``strict``   a labelled curve counts only if the reported curve of the same
  name is within 10 deg AND |our upper end - label upper end| + |our lower end
  - label lower end| <= 2 levels (by name).
* ``strict_oracle``  strict with our end names corrected by the measured level
  shift (what perfect numbering would give with the same detections).
* ``silent``   unflagged results whose worse angle error is above 10 deg.

The committee helpers mirror the served rules in spinecobb/pipeline.py and
spinecobb/committee.py (median member, primary member, large-curve rule,
image level, per-curve level) so thresholds can be refitted offline.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .evaluation import strict_errors

END_TOL_LEVELS = 2
SLOTS = ("upper", "lower")


def strict_ok(p: Optional[Dict[str, Any]], g: Dict[str, Any], shift: int = 0, tol: int = END_TOL_LEVELS) -> bool:
    if p is None:
        return False
    if abs(float(p["angle"]) - float(g["angle"])) > 10.0:
        return False
    e = abs(p["upper_end"] + shift - g["upper_end"]) + abs(p["lower_end"] + shift - g["lower_end"])
    return e <= tol


def curve_errors(rec: Dict[str, Any]) -> List[float]:
    p, g = rec["pred"], rec["gt"]
    out = []
    for slot in SLOTS:
        if g.get(slot) is not None:
            pa = 0.0 if p.get(slot) is None else float(p[slot]["angle"])
            out.append(abs(pa - float(g[slot]["angle"])))
    return out


def large_curve_slice(recs: Sequence[Dict[str, Any]], thresholds=(45.0, 60.0)) -> Dict[str, Any]:
    """Labelled curves at or above each angle: count, share within 10 deg, mean
    signed error (prediction - label; a missing prediction counts as 0 deg)."""
    se = []
    for r in recs:
        for slot in SLOTS:
            g = r["gt"].get(slot)
            if g is None:
                continue
            p = r["pred"].get(slot)
            se.append((float(g["angle"]), (0.0 if p is None else float(p["angle"])) - float(g["angle"])))
    a = np.array(se, float).reshape(-1, 2)
    out: Dict[str, Any] = {}
    for t in thresholds:
        m = a[:, 0] >= t
        out["ge%d" % t] = {"n": int(m.sum()),
                           "within10": round(100 * float(np.mean(np.abs(a[m, 1]) <= 10)), 1) if m.any() else None,
                           "mean_signed": round(float(np.mean(a[m, 1])), 2) if m.any() else None}
    return out


def summarize(recs: Sequence[Dict[str, Any]], flags: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """All measures above for a list of evaluation records."""
    if not recs:
        return {"n": 0}
    worst = np.array([max(strict_errors(r)) for r in recs])
    ce, st, so = [], [], []
    for r in recs:
        s = int((r.get("landmarks") or {}).get("shift", 0))
        for slot in SLOTS:
            g, p = r["gt"].get(slot), r["pred"].get(slot)
            if g is None:
                continue
            pa = 0.0 if p is None else float(p["angle"])
            ce.append(abs(pa - float(g["angle"])) <= 10.0)
            st.append(strict_ok(p, g))
            so.append(strict_ok(p, g, shift=s))
    fl = np.array([bool(r["confidence"]["flagged"]) for r in recs]) if flags is None else np.asarray(flags, bool)
    acc = ~fl
    sh = Counter(int((r.get("landmarks") or {}).get("shift", 0)) for r in recs)
    pct = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else None  # noqa: E731
    return {"n": len(recs), "n_curves": len(ce), "curve10": pct(ce), "both10": pct(worst <= 10),
            "strict": pct(st), "strict_oracle": pct(so),
            "flagged": pct(fl), "silent": int(np.sum(acc & (worst > 10))),
            "unflagged_ok": pct(worst[acc] <= 10) if acc.any() else None,
            "mae_worst": round(float(np.mean(worst)), 2),
            "shifted": int(sum(v for k, v in sh.items() if k)), "shift": {str(k): v for k, v in sorted(sh.items())}}


# ----------------------------------------------------------------------------- committee rows
def committee_rows(recs: Sequence[Dict[str, Any]], photo: Optional[bool] = None) -> List[Dict[str, Any]]:
    """Per image, per slot: member angles (primary first; missing = 0), the
    centreline second opinion (None when it found no such curve) and the label
    angle (None = no labelled curve). Needs records written with --committee
    (``rec["committee"]["upper"]["angles_deg"]``). ``photo``: None = take it from
    the record (rectified image = photo path)."""
    out = []
    for r in recs:
        com = r.get("committee") or {}
        if not com.get("upper") or not com.get("lower"):
            continue
        ph = bool((r.get("rectify") or {}).get("applied")) if photo is None else bool(photo)
        row = {"id": r["id"], "half": r.get("half"), "photo": ph, "slots": {}}
        for slot in SLOTS:
            a = np.array([float(x) for x in com[slot]["angles_deg"]], float)
            so = (r.get("second_opinion") or {}).get(slot)
            g = r["gt"].get(slot)
            row["slots"][slot] = {"a": a, "c": None if so is None else float(so["angle"]),
                                  "gt": None if g is None else float(g["angle"])}
        out.append(row)
    return out


def reported_index(sl: Dict[str, Any], source: str, rule: Optional[tuple]) -> int:
    """Member reported for one slot: ``source`` 'primary' (index 0) or 'committee'
    (median of three); ``rule`` = (min_spread, min_centreline) of the large-curve
    rule (highest member when spread > min_spread and centreline >= min_centreline),
    or None for no rule."""
    a = sl["a"]
    k = 0 if source == "primary" else int(np.argsort(a)[len(a) // 2])
    if rule is not None and sl["c"] is not None and a.max() - a.min() > rule[0] and sl["c"] >= rule[1]:
        k = int(np.argmax(a))
    return k


def image_level(img_spread: float, high: float, low: float) -> str:
    return "high" if img_spread <= high else ("medium" if img_spread <= low else "low")


def curve_level(own: float, img_spread: float, high: float, low: float, other_max: float) -> str:
    """Served per-curve level (spinecobb.pipeline.curve_level)."""
    if img_spread <= high:
        return "high"
    if img_spread > own and img_spread > other_max:
        return "low"
    return "medium" if own <= low else "low"


def level_table(rows: Sequence[Dict[str, Any]], source: str, rule: Optional[tuple], high: float, low: float,
                other_max: Optional[float]) -> Dict[str, Any]:
    """Coverage (share of labelled curves at medium or high) and precision (share
    of those within 10 deg). ``other_max`` None = the image level."""
    n = cov = good = hi = hi_good = 0
    for r in rows:
        img_sp = max(float(np.ptp(r["slots"][s]["a"])) for s in SLOTS)
        for s in SLOTS:
            sl = r["slots"][s]
            if sl["gt"] is None:
                continue
            k = reported_index(sl, source, rule)
            ok = bool(abs(sl["a"][k] - sl["gt"]) <= 10)
            own = float(np.ptp(sl["a"]))
            lv = image_level(img_sp, high, low) if other_max is None else curve_level(own, img_sp, high, low, other_max)
            n += 1
            if lv != "low":
                cov += 1
                good += ok
            if lv == "high":
                hi += 1
                hi_good += ok
    pct = lambda x, y: None if y == 0 else round(100.0 * x / y, 1)  # noqa: E731
    return {"curves": n, "cov": pct(cov, n), "prec": pct(good, cov), "n_wrong_cov": cov - good,
            "hi_cov": pct(hi, n), "hi_prec": pct(hi_good, hi)}


def angle_table(rows: Sequence[Dict[str, Any]], source: str, rule: Optional[tuple]) -> Dict[str, Any]:
    """curve10 / both10 of the reported angle, and what the rule changed against
    the same source without it (over-read = more than 10 deg above the label)."""
    ce, both = [], []
    ch = dict(changed=0, better=0, worse=0, fixed10=0, broke10=0, new_over=0, fixed_under=0)
    for r in rows:
        worst = 0.0
        for s in SLOTS:
            sl = r["slots"][s]
            k = reported_index(sl, source, rule)
            k0 = reported_index(sl, source, None)
            p, p0 = float(sl["a"][k]), float(sl["a"][k0])
            g = sl["gt"]
            gv = 0.0 if g is None else g
            worst = max(worst, abs(p - gv))
            if g is not None:
                ce.append(abs(p - g))
                if abs(p - p0) > 1e-6:
                    ch["changed"] += 1
                    ch["better" if abs(p - g) < abs(p0 - g) else "worse"] += 1
                    ch["fixed10"] += int(abs(p - g) <= 10 < abs(p0 - g))
                    ch["broke10"] += int(abs(p0 - g) <= 10 < abs(p - g))
                    ch["new_over"] += int(p - g > 10 and not p0 - g > 10)
                    ch["fixed_under"] += int(g - p0 > 10 and abs(p - g) <= 10)
        both.append(worst <= 10)
    ce = np.array(ce)
    return {"curves": len(ce), "curve10_n": int(np.sum(ce <= 10)),
            "curve10": round(100 * float(np.mean(ce <= 10)), 1) if len(ce) else None,
            "both10": round(100 * float(np.mean(both)), 1) if both else None, **ch}
