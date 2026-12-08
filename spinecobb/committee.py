"""Committee settings (v3.1, v3.2): the source of the reported angle per path and the
large-curve rule. Settings live in spinecobb/committee.json.

- angle source: "committee" reports, per curve, the member with the median
  angle; "primary" reports the path's default model (as with the committee off).
- large-curve rule (films on, photo path off by default since v3.2): when the
  members' angles for a curve spread by more than
  ``min_spread_deg`` and the spine-centreline second opinion for that curve is
  at least ``min_centreline_deg``, the highest member's curve is reported
  instead of the angle source's choice (most models read large curves too low).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

COMMITTEE_PATH = Path(__file__).resolve().parent / "committee.json"
ANGLE_SOURCES = ("primary", "committee")
SEVERE_RULE_REASON = ("the models disagree and the spine line suggests a large curve; "
                      "the highest model reading is reported")


def _load(path: Any = None) -> Dict[str, Any]:
    try:
        return json.load(open(path or COMMITTEE_PATH))
    except (OSError, ValueError):
        return {}


def check_angle_source(src: Any) -> str:
    s = str(src).strip().lower()
    if s not in ANGLE_SOURCES:
        raise ValueError("angle source must be one of %s, got %r" % (", ".join(ANGLE_SOURCES), src))
    return s


def load_angle_source(path: Any = None) -> Dict[str, str]:
    """Default angle source per path ("standard", "photo"); a missing file or
    block means the committee median on both paths."""
    cfg = _load(path).get("angle_source") or {}
    return {p: check_angle_source(cfg.get(p, "committee")) for p in ("standard", "photo")}


def load_severe_rule(path: Any = None) -> Dict[str, Any]:
    """{"enabled": bool, "standard": {enabled, min_spread_deg, min_centreline_deg},
    "photo": {...}}; a missing file or block means the rule is off."""
    cfg = _load(path).get("severe_rule") or {}
    std = {"enabled": bool(cfg.get("enabled", False)),
           "min_spread_deg": float(cfg.get("min_spread_deg", 5.0)),
           "min_centreline_deg": float(cfg.get("min_centreline_deg", 45.0))}
    ph = dict(std)
    ph.update({k: v for k, v in (cfg.get("photo") or {}).items() if k in ph})
    ph["enabled"] = bool(std["enabled"] and ph["enabled"])
    ph["min_spread_deg"], ph["min_centreline_deg"] = float(ph["min_spread_deg"]), float(ph["min_centreline_deg"])
    return {"enabled": std["enabled"], "standard": std, "photo": ph}


def severe_trigger(angles: Any, centreline_deg: Optional[float], rule: Optional[Dict[str, Any]]) -> bool:
    """The large-curve condition for one curve, whether or not the rule is
    enabled (confidence.large_curve_suspected): the members' angles spread by
    MORE than ``min_spread_deg`` and the centreline angle is AT LEAST
    ``min_centreline_deg``."""
    if not rule:
        return False
    a = np.asarray(angles, dtype=np.float64).reshape(-1)
    if a.size < 2 or centreline_deg is None:
        return False
    c = float(centreline_deg)
    if not np.isfinite(c) or not np.all(np.isfinite(a)):
        return False
    return float(a.max() - a.min()) > float(rule["min_spread_deg"]) and c >= float(rule["min_centreline_deg"])


def severe_pick(angles: Any, centreline_deg: Optional[float], rule: Optional[Dict[str, Any]]) -> Optional[int]:
    """Index of the member to report instead of the angle source's choice, or
    None. Fires when the members' angles (a member without the curve counts as
    0) spread by MORE than ``min_spread_deg`` and the centreline angle for the
    curve is AT LEAST ``min_centreline_deg``; a missing centreline angle never fires."""
    if not rule or not rule.get("enabled"):
        return None
    if severe_trigger(angles, centreline_deg, rule):
        return int(np.argmax(np.asarray(angles, dtype=np.float64).reshape(-1)))
    return None
