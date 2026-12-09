#!/usr/bin/env python
"""Analyse <out-root>/<name>/records.jsonl (training/evaluate.py) -> summary.json + PNG charts.

The gate is re-evaluated from the stored confidence ``details`` with
spinecobb.confidence.decide, so any ConfidenceConfig can be scored without
re-running the model:

  baseline  = the phase-1 thresholds (frozen copy below)
  current   = ConfidenceConfig() as it is now in spinecobb/confidence.py
  tuned     = result of --tune (searched on the 'tune' half only)

Usage (from the repo root; matplotlib is needed for the charts):
  python training/analyze_eval.py --name <run>
  python training/analyze_eval.py --name <run> --tune --targets 1.0,0.5
  python training/analyze_eval.py --name <run> --overlays
  python training/analyze_eval.py --name <run2> --config <runs>/eval/<run>/tuned_config.json

Works on phase-1 records (method 1 only) and on two-stage records (method 2 +
crop + cross-check); the "two_stage" block of summary.json is filled only for
the latter.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import REPO, default_runs_root, setup_sys_path  # noqa: E402

setup_sys_path()
ROOT = str(REPO)

import numpy as np  # noqa: E402

from spinecobb.confidence import ConfidenceConfig, decide  # noqa: E402
from cobbtrain.evaluation import (error_stats, fixed_end_errors, gate_stats, read_records, record_errors,  # noqa: E402
                                  risk_coverage, rule_of_three_upper, second_opinion_errors, smape)

# Phase-1 defaults, frozen so "before tuning" stays reproducible after the
# defaults in spinecobb/confidence.py change.
BASELINE_CONFIG = ConfidenceConfig(
    expected_vertebrae=17, max_spacing_ratio=1.8, max_width_ratio=1.5, max_height_ratio=2.6,
    min_gap_norm=-0.35, max_gap_norm=2.7, outside_margin_frac=0.01, min_vertebra_score=0.3,
    min_mean_score=0.5, max_angle_range_deg=10.0, max_angle_std_deg=5.0, max_landmark_spread_mean=0.10,
    max_landmark_spread_max=0.35, min_presence_agreement=0.75, min_pass_fraction=0.5, flagged_score_cap=0.49, min_raw_score=0.0,
    max_trusted_angle_deg=float("inf"), max_method_disagreement_deg=float("inf"))

FAIL_DEG = 10.0

# Search space for --tune. Values are ordered loose -> strict.
SEARCH: Dict[str, List[float]] = {
    "max_angle_range_deg": [30, 20, 15, 12, 10, 8, 7, 6, 5, 4, 3],
    "max_angle_std_deg": [15, 10, 8, 6, 5, 4, 3, 2.5, 2, 1.5],
    "max_landmark_spread_mean": [0.3, 0.2, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03],
    "max_landmark_spread_max": [1.0, 0.6, 0.45, 0.35, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1],
    "min_presence_agreement": [0.0, 0.5, 0.6, 0.75, 0.8, 0.9, 1.0],
    "min_pass_fraction": [0.0, 0.5, 0.6, 0.75, 0.9, 1.0],
    "min_vertebra_score": [0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6],
    "min_mean_score": [0.0, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75],
    "max_spacing_ratio": [3.0, 2.2, 1.8, 1.6, 1.5, 1.4],
    "max_width_ratio": [2.0, 1.5, 1.4, 1.3, 1.25],
    "max_height_ratio": [4.0, 2.6, 2.2, 1.9, 1.7],
    "max_gap_norm": [4.0, 2.7, 2.2, 1.8, 1.5],
    "min_gap_norm": [-1.0, -0.35, -0.2, -0.1, 0.0],
    "min_raw_score": [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "max_trusted_angle_deg": [float("inf"), 80, 70, 60, 55, 50, 45, 40, 35],
    # only bites on records that have the cross-check (two-stage pipeline)
    "max_method_disagreement_deg": [float("inf"), 30, 25, 20, 17, 15, 12, 10, 8, 6],
}


# ----------------------------------------------------------------------------
def _fmt_cond(r: Dict[str, Any]) -> str:
    return r["condition"]


def enrich(records: List[Dict[str, Any]]) -> None:
    for r in records:
        r["_err"] = record_errors(r)
        r["_fixed_end"] = fixed_end_errors(r)
        d = r["confidence"]["details"]
        if "max_curve_deg" not in d:   # records written before this metric existed
            d["max_curve_deg"] = max([c["angle"] for c in r["pred"]["curves"]], default=0.0)


def gate_flags(records: Sequence[Dict[str, Any]], cfg: ConfidenceConfig) -> Tuple[np.ndarray, np.ndarray, List[List[str]]]:
    flags, scores, reasons = [], [], []
    for r in records:
        s, f, rs, _ = decide(r["confidence"]["details"], cfg)
        flags.append(f)
        scores.append(s)
        reasons.append(rs)
    return np.asarray(flags, bool), np.asarray(scores, float), reasons


def _mean(x):
    return round(float(np.mean(x)), 2) if len(x) else None


def _sgn(r, slot):
    p, g = r["pred"][slot], r["gt"][slot]
    if p is None or g is None:
        return None
    return p["angle"] - g["angle"]


def acc_block(recs: Sequence[Dict[str, Any]], flags: Optional[np.ndarray] = None) -> Dict[str, Any]:
    e = [r["_err"] for r in recs]
    out = {
        "n": len(recs),
        "upper": error_stats([x["strict_upper"] for x in e]),
        "lower": error_stats([x["strict_lower"] for x in e]),
        "worst_of_two": error_stats([x["strict_max"] for x in e]),
        "relaxed_upper": error_stats([x["relaxed_upper"] for x in e]),
        "relaxed_lower": error_stats([x["relaxed_lower"] for x in e]),
        "relaxed_worst_of_two": error_stats([x["relaxed_max"] for x in e]),
        "name_swaps": int(sum(x["name_swap_upper"] or x["name_swap_lower"] for x in e)),
        # diagnostic: predicted landmarks measured between the GT end vertebrae
        "same_ends_abs_err_upper": error_stats([abs(r["_fixed_end"]["upper"]) for r in recs if r["_fixed_end"]["upper"] is not None]),
        "same_ends_abs_err_lower": error_stats([abs(r["_fixed_end"]["lower"]) for r in recs if r["_fixed_end"]["lower"] is not None]),
        "same_ends_bias_upper": _mean([r["_fixed_end"]["upper"] for r in recs if r["_fixed_end"]["upper"] is not None]),
        "same_ends_bias_lower": _mean([r["_fixed_end"]["lower"] for r in recs if r["_fixed_end"]["lower"] is not None]),
        "signed_bias_upper": _mean([_sgn(r, "upper") for r in recs if _sgn(r, "upper") is not None]),
        "signed_bias_lower": _mean([_sgn(r, "lower") for r in recs if _sgn(r, "lower") is not None]),
        "level_shift_pct": round(100.0 * np.mean([r["landmarks"].get("shift", 0) != 0 for r in recs]), 1) if recs else None,
        "level_shift_n": int(sum(r["landmarks"].get("shift", 0) != 0 for r in recs)),
        "landmark_aligned_px_median": round(float(np.nanmedian([r["landmarks"].get("aligned_px", np.nan) for r in recs])), 1) if recs else None,
        "landmark_aligned_rel_median": round(float(np.nanmedian([r["landmarks"].get("aligned_rel", np.nan) for r in recs])), 3) if recs else None,
        "landmark_err_px_median": round(float(np.nanmedian([r["landmarks"]["raw_px"] for r in recs])), 1) if recs else None,
        "landmark_err_rel_median": round(float(np.nanmedian([r["landmarks"].get("raw_rel", np.nan) for r in recs])), 3) if recs else None,
    }
    if flags is not None and len(recs):
        out["flagged_pct"] = round(100.0 * float(np.mean(flags)), 1)
    return out


def aasce_block(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not recs:
        return {}
    p = np.array([r["pred"]["aasce"] for r in recs], float)
    g = np.array([r["gt"]["aasce_formula"] for r in recs], float)
    out = {"n": len(recs), "vs_formula_on_gt_landmarks": {
        "mae_deg": [round(float(x), 2) for x in np.abs(p - g).mean(axis=0)], "smape_pct": round(smape(p, g), 2)}}
    csv = [r["gt"].get("aasce_csv") for r in recs]
    if all(c is not None for c in csv):
        c = np.array(csv, float)
        out["vs_angles_csv"] = {"mae_deg": [round(float(x), 2) for x in np.abs(p - c).mean(axis=0)],
                                "smape_pct": round(smape(p, c), 2)}
    out["order"] = "[main, second, third] as the official AASCE formula returns them"
    return out


def gate_block(recs: Sequence[Dict[str, Any]], flags: np.ndarray, key: str = "strict_max") -> Dict[str, Any]:
    errs = [r["_err"][key] for r in recs]
    ids = ["%s | %s" % (r["id"], r["condition"]) for r in recs]
    return gate_stats(errs, flags, ids=ids, fail_deg=FAIL_DEG)


def by(recs, keyf):
    d = defaultdict(list)
    for i, r in enumerate(recs):
        d[keyf(r)].append(i)
    return d


def full_gate(recs, flags, scores=None):
    """Gate stats for clean, pooled degraded and per kind."""
    out = {}
    groups = {"clean": [i for i, r in enumerate(recs) if r["kind"] == "clean"],
              "degraded": [i for i, r in enumerate(recs) if r["kind"] != "clean"]}
    for name, idx in groups.items():
        if idx:
            sub = [recs[i] for i in idx]
            out[name] = gate_block(sub, flags[idx])
            out[name]["relaxed"] = {k: v for k, v in gate_block(sub, flags[idx], "relaxed_max").items()
                                    if k != "silent_list"}
    out["per_kind"] = {}
    for k, idx in sorted(by(recs, lambda r: r["kind"]).items()):
        g = gate_block([recs[i] for i in idx], flags[idx])
        g.pop("silent_list", None)
        out["per_kind"][k] = g
    out["per_condition"] = {}
    for k, idx in sorted(by(recs, lambda r: r["condition"]).items()):
        g = gate_block([recs[i] for i in idx], flags[idx])
        g.pop("silent_list", None)
        out["per_condition"][k] = g
    return out


# ----------------------------------------------------------------------------
# Tuning
# ----------------------------------------------------------------------------
class VecGate:
    """Vectorised copy of spinecobb.confidence.decide for fast threshold search.
    ``check_against_decide`` verifies it on every record for a given config."""

    COLS = ["n_vertebrae", "n_bad_corner_order", "n_nonconvex_quads", "n_corners_outside", "min_score",
            "mean_score", "min_centre_dy", "spacing_ratio_max", "width_ratio_max", "height_ratio_max",
            "min_gap_norm", "max_gap_norm", "n_passes", "pass_fraction_used", "landmark_spread_mean",
            "landmark_spread_max", "upper_angle_range", "upper_angle_std", "upper_presence_agreement",
            "lower_angle_range", "lower_angle_std", "lower_presence_agreement", "max_curve_deg",
            "xcheck_max_diff"]

    def __init__(self, recs):
        self.recs = recs
        self.m = {c: np.array([float(r["confidence"]["details"].get(c, 0.0)) for r in recs]) for c in self.COLS}
        self.has_xcheck = np.array(["xcheck_max_diff" in r["confidence"]["details"] for r in recs], bool)
        self.err = np.array([r["_err"]["strict_max"] for r in recs])

    def ratios(self, cfg: ConfidenceConfig) -> List[np.ndarray]:
        m = self.m
        inf = np.inf
        n = m["n_vertebrae"]
        z = np.zeros_like(n)
        out = [np.where(n != cfg.expected_vertebrae, inf, 0.0),
               np.where(m["n_bad_corner_order"] > 0, inf, 0.0),
               np.where(m["n_nonconvex_quads"] > 0, inf, 0.0),
               np.where(m["n_corners_outside"] > 0, inf, 0.0),
               (1 - m["min_score"]) / max(1e-6, 1 - cfg.min_vertebra_score),
               (1 - m["mean_score"]) / max(1e-6, 1 - cfg.min_mean_score),
               np.where((n >= 2) & (m["min_centre_dy"] <= 0), inf, 0.0),
               (m["spacing_ratio_max"] - 1) / (cfg.max_spacing_ratio - 1),
               (m["width_ratio_max"] - 1) / (cfg.max_width_ratio - 1),
               (m["height_ratio_max"] - 1) / (cfg.max_height_ratio - 1),
               np.maximum(0.0, 0.25 - m["min_gap_norm"]) / max(1e-6, 0.25 - cfg.min_gap_norm),
               np.maximum(0.0, m["max_gap_norm"] - 0.25) / max(1e-6, cfg.max_gap_norm - 0.25),
               np.where(m["n_passes"] > 0, (1 - m["pass_fraction_used"]) / max(1e-6, 1 - cfg.min_pass_fraction), 0.0),
               m["landmark_spread_mean"] / cfg.max_landmark_spread_mean,
               m["landmark_spread_max"] / cfg.max_landmark_spread_max]
        for w in ("upper", "lower"):
            out += [m[w + "_angle_range"] / cfg.max_angle_range_deg, m[w + "_angle_std"] / cfg.max_angle_std_deg,
                    (1 - m[w + "_presence_agreement"]) / max(1e-6, 1 - cfg.min_presence_agreement)]
        if math.isfinite(cfg.max_trusted_angle_deg):
            out.append(m["max_curve_deg"] / max(1e-6, cfg.max_trusted_angle_deg))
        if math.isfinite(cfg.max_method_disagreement_deg):
            out.append(np.where(self.has_xcheck, m["xcheck_max_diff"] / max(1e-6, cfg.max_method_disagreement_deg), 0.0))
        del z
        return out

    def flags(self, cfg: ConfidenceConfig) -> np.ndarray:
        rs = self.ratios(cfg)
        f = np.zeros(len(self.recs), bool)
        for r in rs:
            f |= r >= 1.0
        if cfg.min_raw_score > 0:
            raw = np.ones(len(self.recs))
            for r in rs:
                with np.errstate(invalid="ignore", over="ignore"):
                    t = np.where(np.isfinite(r), np.clip(1 - 0.5 * r * r, 0, 1), 0.0)
                raw *= t
            f |= raw < cfg.min_raw_score
        f |= self.m["n_vertebrae"] == 0
        return f

    def objective(self, cfg: ConfidenceConfig) -> Tuple[float, float, int, int]:
        f = self.flags(cfg)
        acc = ~f
        na = int(acc.sum())
        ns = int((acc & (self.err > FAIL_DEG)).sum())
        return na / float(len(f)), (100.0 * ns / na if na else 0.0), ns, na

    def check_against_decide(self, cfg: ConfidenceConfig) -> int:
        ref, _, _ = gate_flags(self.recs, cfg)
        return int(np.sum(ref != self.flags(cfg)))


def _objective(recs, cfg, target_pct):
    return VecGate(recs).objective(cfg)


def tune(recs: List[Dict[str, Any]], target_pct: float, start: ConfidenceConfig, seed: int = 0,
         n_random: int = 4000) -> Tuple[ConfidenceConfig, Dict[str, Any]]:
    """Maximise coverage subject to silent failures / accepted <= target_pct,
    measured on ``recs`` only (the tune half).

    1. random search over the SEARCH grid (plus the starting config);
    2. coordinate ascent from the best feasible point: each threshold in turn
       takes the grid value with the highest feasible coverage (ties -> the
       stricter value, for margin), repeated until nothing changes.
    Thresholds not in SEARCH keep their value from ``start``.
    """
    vg = VecGate(recs)
    rng = np.random.default_rng(seed)
    # the cross-check threshold has no effect on records without the cross-check
    names = [n for n in SEARCH if n != "max_method_disagreement_deg" or vg.has_xcheck.any()]

    def make(p):
        return dataclasses.replace(start, **{n: float(SEARCH[n][i]) for n, i in p.items()})

    def score(p):
        cov, rate, ns, na = vg.objective(make(p))
        return (cov if rate <= target_pct else -rate / 100.0), (cov, rate, ns, na)

    # start config as a grid point (nearest value per threshold)
    p0 = {n: int(np.argmin([abs(v - getattr(start, n)) if math.isfinite(v) or math.isfinite(getattr(start, n))
                            else 0.0 for v in SEARCH[n]])) for n in names}
    best_p, best = p0, score(p0)
    for _ in range(n_random):
        p = {n: int(rng.integers(0, len(SEARCH[n]))) for n in names}
        sc = score(p)
        if sc[0] > best[0]:
            best_p, best = p, sc
    changed = True
    while changed:
        changed = False
        for n in names:
            cands = []
            for i in range(len(SEARCH[n])):
                p = dict(best_p)
                p[n] = i
                sc = score(p)
                cands.append((sc[0], i, p, sc))
            top = max(cands, key=lambda t: (t[0], t[1]))
            if top[0] > best[0] + 1e-9:
                best_p, best = top[2], top[3]
                changed = True
    cfg = make(best_p)
    cov, rate, ns, na = best[1]
    mism = vg.check_against_decide(cfg)
    if mism:
        raise RuntimeError("vectorised gate disagrees with confidence.decide on %d records" % mism)
    return cfg, {"coverage_pct": round(100 * cov, 1), "silent_rate_pct_of_accepted": round(rate, 2),
                 "silent_failures": ns, "accepted": na, "n": len(recs), "feasible": rate <= target_pct}


def cfg_dict(cfg: ConfidenceConfig) -> Dict[str, float]:
    return {k: v for k, v in dataclasses.asdict(cfg).items()}


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110})
    return plt


C_UP, C_LO, C_FLAG = "#1f6fb4", "#d9822b", "#7a7a7a"


def chart_severity(recs, flags, path):
    plt = _plt()
    deg_ids = {r["id"] for r in recs if r["kind"] != "clean"}
    kinds = sorted({r["kind"] for r in recs if r["kind"] != "clean"})
    clean = [i for i, r in enumerate(recs) if r["kind"] == "clean" and r["id"] in deg_ids]
    ncol = 4
    nrow = int(math.ceil(len(kinds) / float(ncol)))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.0 * nrow), sharey=True, sharex=True)
    axes = np.atleast_1d(axes).ravel()
    ymax = 0
    for ax, k in zip(axes, kinds):
        sev = [0] + sorted({r["severity"] for r in recs if r["kind"] == k})
        mu, ml, fl = [], [], []
        for s in sev:
            idx = clean if s == 0 else [i for i, r in enumerate(recs) if r["kind"] == k and r["severity"] == s]
            mu.append(np.mean([recs[i]["_err"]["strict_upper"] for i in idx]))
            ml.append(np.mean([recs[i]["_err"]["strict_lower"] for i in idx]))
            fl.append(100 * np.mean(flags[idx]))
        ax.plot(sev, mu, "-o", color=C_UP, label="upper (thoracic)")
        ax.plot(sev, ml, "-s", color=C_LO, label="lower (lumbar)")
        for s, f, y in zip(sev, fl, np.maximum(mu, ml)):
            ax.annotate("%d%% flagged" % round(f), (s, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8, color="#444")
        ymax = max(ymax, max(mu), max(ml))
        ax.set_title(k.replace("_", " "), fontsize=10)
        ax.set_xticks([0, 2, 4])
        ax.set_xticklabels(["clean", "2", "4"])
    for ax in axes[len(kinds):]:
        ax.axis("off")
    for ax in axes[:len(kinds)]:
        ax.set_ylim(0, ymax * 1.3 + 1)
    for i in range(nrow):
        axes[i * ncol].set_ylabel("mean abs error (deg)")
    for ax in axes[(nrow - 1) * ncol:]:
        ax.set_xlabel("severity")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    n_img = len(deg_ids)
    fig.suptitle("Cobb angle error vs degradation severity (%d images, all results incl. flagged; "
                 "label: share flagged by the gate)" % n_img, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)


def chart_accept_flag(recs, flags, path, title):
    plt = _plt()
    e = np.array([r["_err"]["strict_max"] for r in recs])
    clip = 40.0
    bins = np.arange(0, clip + 2.5, 2.5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for ax, (nm, mask) in zip(axes, [("clean", np.array([r["kind"] == "clean" for r in recs])),
                                     ("degraded", np.array([r["kind"] != "clean" for r in recs]))]):
        a = np.clip(e[mask & ~flags], 0, clip)
        f = np.clip(e[mask & flags], 0, clip)
        ax.hist([a, f], bins=bins, color=[C_UP, C_FLAG], label=["accepted (n=%d)" % len(a), "flagged (n=%d)" % len(f)],
                stacked=False)
        ax.axvline(FAIL_DEG, color="#b00", lw=1, ls="--")
        ax.text(FAIL_DEG + 0.5, ax.get_ylim()[1] * 0.92, "10 deg = wrong", color="#b00", fontsize=8)
        ax.set_title("%s images" % nm)
        ax.set_xlabel("worst of upper/lower abs error (deg; last bin = 40+)")
        ax.set_ylabel("results")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def chart_risk_coverage(curves: Dict[str, Tuple[np.ndarray, np.ndarray, Tuple[float, float]]], path, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    colors = ["#1f6fb4", "#d9822b", "#2a9d5c", "#7b4bb7"]
    for (nm, (cov, risk, op)), col in zip(curves.items(), colors):
        ax.plot(100 * cov, 100 * risk, color=col, label=nm)
        ax.plot([100 * op[0]], [100 * op[1]], "o", color=col, ms=6)
    ax.set_xlabel("coverage: results accepted, highest confidence score first (%)")
    ax.set_ylabel("wrong (>10 deg) among accepted (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, title="dot = gate operating point", title_fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.text(0.99, 0.02, "straight tails: flagged results share score ~0 (ties)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Overlays
# ----------------------------------------------------------------------------
def render_overlay(rec: Dict[str, Any], cfg: ConfidenceConfig, path: str, max_h: int = 1400) -> None:
    import cv2

    from spinecobb.confidence import Confidence
    from cobbtrain.evaluation import apply_condition
    from spinecobb.geometry import measure_curves
    from spinecobb.overlay import draw_overlay
    from spinecobb.types import LandmarkResult

    img = cv2.imread(os.path.join(ROOT, rec["image_path"]), cv2.IMREAD_GRAYSCALE)
    img, _ = apply_condition(img, None, rec["condition"], rec["id"])
    fused = np.asarray(rec["raw"]["fused"], np.float32)
    h = img.shape[0]
    cobb = measure_curves(fused, image_height=h)
    s, f, rs, _ = decide(rec["confidence"]["details"], cfg)

    class _R:
        pass
    res = _R()
    res.landmarks = LandmarkResult(fused, np.asarray(rec["raw"]["fused_scores"], np.float32))
    res.cobb = cobb
    res.confidence = Confidence(score=s, flagged=f, reasons=rs)
    cl_pts = (rec.get("raw") or {}).get("centerline")
    if cl_pts:
        cl = _R()
        cl.points = np.asarray(cl_pts, np.float32)
        res.centerline = cl
    out = draw_overlay(img, res)
    gt = np.asarray(rec["raw"]["gt"], np.float64)
    r = max(3, int(round(h / 400)))
    for i, q in enumerate(gt):
        for p in q:
            cv2.circle(out, (int(round(p[0])), int(round(p[1]))), r, (60, 60, 255), -1, cv2.LINE_AA)
        if i in (0, len(gt) - 1):
            cv2.putText(out, "GT T1" if i == 0 else "GT L5", (int(q[0, 0]) - 12 * r * 3, int(q[0, 1])),
                        cv2.FONT_HERSHEY_SIMPLEX, r * 0.3, (60, 60, 255), max(1, r // 2), cv2.LINE_AA)
    scale = min(1.0, max_h / float(h))
    if scale < 1:
        out = cv2.resize(out, (int(out.shape[1] * scale), max_h), interpolation=cv2.INTER_AREA)
    g, p, e = rec["gt"], rec["pred"], rec["_err"]

    def a(c):
        return "-" if c is None else "%.1f (%s)" % (c["angle"], c["region"][0])
    lines = ["%s  %s" % (rec["id"], rec["condition"]),
             "pred U %s L %s" % (a(p["upper"]), a(p["lower"])),
             "GT   U %s L %s" % (a(g["upper"]), a(g["lower"])),
             "err %.1f  relaxed %.1f  shift %+d  lm %.0fpx" % (e["strict_max"], e["relaxed_max"],
                                                               rec["landmarks"].get("shift", 0), rec["landmarks"]["raw_px"]),
             "%s  score %.2f" % ("FLAGGED" if f else "accepted", s)]
    pad = 22
    bar = np.full((pad * len(lines) + 10, out.shape[1], 3), 255, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, t, (6, pad * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, np.vstack([bar, out]))


# ----------------------------------------------------------------------------
def _split_stats(err: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    k = int(mask.sum())
    wrong = int((err[mask] > FAIL_DEG).sum()) if k else 0
    return {"n": k, "wrong_gt10": wrong, "wrong_pct": round(100.0 * wrong / k, 1) if k else None}


def crosscheck_block(recs: Sequence[Dict[str, Any]], thr: float) -> Dict[str, Any]:
    """What the method-disagreement flag alone does: flagged = max |m1 - m2| > thr."""
    recs = [r for r in recs if "xcheck_max_diff" in r["confidence"]["details"]]
    if not recs:
        return {}
    d = np.array([r["confidence"]["details"]["xcheck_max_diff"] for r in recs])
    e = np.array([r["_err"]["strict_max"] for r in recs])
    f = d > thr
    return {"threshold_deg": thr, "n": len(recs), "flagged": _split_stats(e, f), "unflagged": _split_stats(e, ~f),
            "wrong_caught_pct": round(100.0 * int(((e > FAIL_DEG) & f).sum()) / max(1, int((e > FAIL_DEG).sum())), 1)
            if (e > FAIL_DEG).any() else None,
            "presence_disagree": int(sum(r["confidence"]["details"].get("xcheck_presence_agree", 1.0) < 0.5 for r in recs)),
            "max_diff_stats": error_stats(d.tolist())}


def two_stage_block(recs: Sequence[Dict[str, Any]], cfg: ConfidenceConfig) -> Dict[str, Any]:
    """Crop decisions, method-2 accuracy and the cross-check, per clean / degraded."""
    if not any(r.get("second_opinion") is not None or r.get("crop") is not None for r in recs):
        return {}
    out: Dict[str, Any] = {}
    for nm, sub in [("clean", [r for r in recs if r["kind"] == "clean"]),
                    ("degraded", [r for r in recs if r["kind"] != "clean"])]:
        if not sub:
            continue
        blk: Dict[str, Any] = {"n": len(sub)}
        crops = [r.get("crop") for r in sub if r.get("crop")]
        if crops:
            st = defaultdict(int)
            reasons = defaultdict(int)
            for c in crops:
                st[c["status"]] += 1
                if c["status"] == "fallback":
                    reasons[c["reason"]] += 1
            blk["crop_status"] = dict(st)
            blk["crop_fallback_reasons"] = dict(reasons)
            blk["crop_fallback_ids"] = [r["id"] + " | " + r["condition"] for r in sub
                                        if r.get("crop") and r["crop"]["status"] == "fallback"][:50]
        m2 = [second_opinion_errors(r) for r in sub]
        m2 = [x for x in m2 if x is not None]
        if m2:
            blk["second_opinion_accuracy"] = {"upper": error_stats([x["upper"] for x in m2]),
                                              "lower": error_stats([x["lower"] for x in m2]),
                                              "worst_of_two": error_stats([max(x["upper"], x["lower"]) for x in m2])}
        blk["crosscheck_flag"] = crosscheck_block(sub, cfg.max_method_disagreement_deg)
        out[nm] = blk
    return out


def analyse(recs, cfg, label):
    flags, scores, _ = gate_flags(recs, cfg)
    clean_idx = [i for i, r in enumerate(recs) if r["kind"] == "clean"]
    deg_idx = [i for i, r in enumerate(recs) if r["kind"] != "clean"]
    acc = {"clean": acc_block([recs[i] for i in clean_idx], flags[clean_idx]),
           "degraded_pooled": acc_block([recs[i] for i in deg_idx], flags[deg_idx]) if deg_idx else None,
           "per_condition": {k: acc_block([recs[i] for i in idx], flags[idx])
                             for k, idx in sorted(by(recs, _fmt_cond).items())}}
    deg_ids = {r["id"] for r in recs if r["kind"] != "clean"}
    if deg_ids:
        sub = [i for i in clean_idx if recs[i]["id"] in deg_ids]
        acc["clean_same_images_as_degraded"] = acc_block([recs[i] for i in sub], flags[sub])
    block = {"config": label, "accuracy": acc, "gate": full_gate(recs, flags)}
    ts = two_stage_block(recs, cfg)
    if ts:
        block["two_stage"] = ts
    return flags, scores, block


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default=os.path.join(default_runs_root(), "eval"))
    ap.add_argument("--config", default=None, help="JSON file with ConfidenceConfig fields to evaluate as 'tuned'")
    ap.add_argument("--tune", action="store_true", help="search thresholds on the tune half")
    ap.add_argument("--targets", default="1.0,0.5", help="silent-failure targets, %% of accepted")
    ap.add_argument("--overlays", action="store_true")
    args = ap.parse_args(argv)

    d = os.path.join(args.out_root, args.name)
    recs = read_records(os.path.join(d, "records.jsonl"))
    if not recs:
        print("no records in %s" % d)
        return 1
    enrich(recs)
    run = json.load(open(os.path.join(d, "run.json"))) if os.path.exists(os.path.join(d, "run.json")) else {}
    summary: Dict[str, Any] = {
        "name": args.name, "run": {k: v for k, v in run.items() if k != "degraded_ids"},
        "n_records": len(recs), "n_images": len({r["id"] for r in recs}),
        "n_degraded_images": len({r["id"] for r in recs if r["kind"] != "clean"}),
        "definitions": {
            "error": "abs(pred - gt) Cobb angle in degrees for the reported upper (thoracic) and lower (lumbar) "
                     "curve; a curve missing on one side counts as 0 deg. GT = same geometry code on the "
                     "ground-truth landmarks (moved with the image for geometric degradations).",
            "worst_of_two": "max(upper error, lower error) per result",
            "relaxed": "each GT curve compared with the predicted curve of either label that overlaps it most "
                       "vertically (IoU >= 0.3); separates 'angle wrong' from 'right curve, wrong name'",
            "wrong": "worst_of_two > %g deg" % FAIL_DEG,
            "silent_failure": "accepted (not flagged) and wrong",
            "silent_upper95": "one-sided 95%% Clopper-Pearson upper bound on the silent rate among accepted",
            "level_shift": "detected 17 vertebrae best match the labels shifted by 1-2 levels",
        },
    }

    configs = {"baseline_phase1": BASELINE_CONFIG, "current_default": ConfidenceConfig()}
    if args.config:
        configs["tuned"] = ConfidenceConfig(**json.load(open(args.config))["config"])

    # ---------------- tuning
    if args.tune:
        tune_recs = [r for r in recs if r["half"] == "tune"]
        val_recs = [r for r in recs if r["half"] == "validate"]
        tuning: Dict[str, Any] = {"n_tune_records": len(tune_recs), "n_validate_records": len(val_recs),
                                  "n_tune_images": len({r["id"] for r in tune_recs}),
                                  "n_validate_images": len({r["id"] for r in val_recs}),
                                  "baseline_on_tune": dict(zip(["coverage", "silent_rate_pct", "silent", "accepted"],
                                                               _objective(tune_recs, BASELINE_CONFIG, 0)))}
        for t in [float(x) for x in args.targets.split(",")]:
            cfg, res = tune(tune_recs, t, BASELINE_CONFIG)
            fv, _, _ = gate_flags(val_recs, cfg)
            ev = np.array([r["_err"]["strict_max"] for r in val_recs])
            is_clean = np.array([r["kind"] == "clean" for r in val_recs])
            val = {}
            for nm, m in [("all", np.ones(len(val_recs), bool)), ("clean", is_clean), ("degraded", ~is_clean)]:
                g = gate_stats(ev[m], fv[m], ids=["%s | %s" % (r["id"], r["condition"]) for r, k in zip(val_recs, m) if k],
                               fail_deg=FAIL_DEG)
                val[nm] = g
            changed = {k: (getattr(BASELINE_CONFIG, k), v) for k, v in cfg_dict(cfg).items()
                       if getattr(BASELINE_CONFIG, k) != v}
            tuning["target_%g" % t] = {"config": cfg_dict(cfg), "changed_from_baseline": changed,
                                       "on_tune": res, "on_validate": val}
            with open(os.path.join(d, "tuned_config_%g.json" % t), "w") as f:
                json.dump({"target_silent_pct_of_accepted": t, "config": cfg_dict(cfg), "tuned_on": args.name}, f, indent=1)
            print("target %.2f%%: tune %s | validate all: coverage %s%%, silent %d/%d accepted (upper95 %s%%)"
                  % (t, res, val["all"]["coverage_pct"], val["all"]["silent_failures"],
                     val["all"]["accepted"]["n"], val["all"]["silent_upper95_pct_of_accepted"]))
            print("   changed:", changed)
        # baseline on validate for comparison
        fb, _, _ = gate_flags(val_recs, BASELINE_CONFIG)
        ev = np.array([r["_err"]["strict_max"] for r in val_recs])
        is_clean = np.array([r["kind"] == "clean" for r in val_recs])
        tuning["baseline_on_validate"] = {nm: gate_stats(ev[m], fb[m], fail_deg=FAIL_DEG)
                                          for nm, m in [("all", np.ones(len(val_recs), bool)),
                                                        ("clean", is_clean), ("degraded", ~is_clean)]}
        summary["tuning"] = tuning

    # ---------------- per-config analysis
    rc_curves = {}
    summary["by_config"] = {}
    for label, cfg in configs.items():
        flags, scores, block = analyse(recs, cfg, label)
        block["config_values"] = cfg_dict(cfg)
        summary["by_config"][label] = block
        for nm, m in [("clean", np.array([r["kind"] == "clean" for r in recs])),
                      ("degraded", np.array([r["kind"] != "clean" for r in recs]))]:
            if not m.any():
                continue
            e = np.array([r["_err"]["strict_max"] for r in recs])[m]
            cov, risk, thr = risk_coverage(scores[m], e, FAIL_DEG)
            op_cov = float(np.mean(~flags[m]))
            acc = ~flags[m]
            op_risk = float(np.mean(e[acc] > FAIL_DEG)) if acc.any() else 0.0
            if label in ("baseline_phase1", "tuned") or (label == "current_default" and cfg != BASELINE_CONFIG
                                                          and "tuned" not in configs):
                rc_curves["%s, %s" % (nm, label)] = (cov, risk, (op_cov, op_risk))
            # store a compact curve
            pick = np.unique(np.linspace(0, len(cov) - 1, min(len(cov), 60)).astype(int))
            block.setdefault("risk_coverage", {})[nm] = {
                "coverage": [round(float(x), 3) for x in cov[pick]], "wrong_rate_accepted": [round(float(x), 4) for x in risk[pick]],
                "score_threshold": [round(float(x), 4) for x in thr[pick]],
                "aurc": round(float(np.sum(np.diff(cov) * 0.5 * (risk[1:] + risk[:-1]))), 4) if len(cov) > 1 else None}
        if label == "current_default":
            summary["aasce_benchmark"] = {
                "clean": aasce_block([r for r in recs if r["kind"] == "clean"]),
                "degraded_pooled": aasce_block([r for r in recs if r["kind"] != "clean"]),
                "per_condition": {k: aasce_block([recs[i] for i in idx]) for k, idx in sorted(by(recs, _fmt_cond).items())}}
            # level shift analysis on clean
            cl = [r for r in recs if r["kind"] == "clean"]
            sh = [r for r in cl if r["landmarks"].get("shift", 0) != 0]
            summary["level_shift_clean"] = {
                "n_clean": len(cl), "n_shifted": len(sh),
                "shift_values": {str(s): sum(1 for r in sh if r["landmarks"]["shift"] == s) for s in (-2, -1, 1, 2)},
                "shifted_flagged_pct": round(100 * np.mean([decide(r["confidence"]["details"], cfg)[1] for r in sh]), 1) if sh else None,
                "shifted_worst_err": error_stats([r["_err"]["strict_max"] for r in sh]),
                "shifted_relaxed_worst_err": error_stats([r["_err"]["relaxed_max"] for r in sh]),
                "unshifted_worst_err": error_stats([r["_err"]["strict_max"] for r in cl if r["landmarks"].get("shift", 0) == 0]),
                "shifted_with_name_swap": sum(1 for r in sh if r["_err"]["name_swap_upper"] or r["_err"]["name_swap_lower"]),
                "ids": [r["id"] for r in sh]}

    # ---------------- charts
    charts = []
    main_label = "tuned" if "tuned" in configs else "current_default"
    flags_main, _, _ = gate_flags(recs, configs[main_label])
    flags_base, _, _ = gate_flags(recs, BASELINE_CONFIG)
    if any(r["kind"] != "clean" for r in recs):
        p = os.path.join(d, "error_vs_severity.png")
        chart_severity(recs, flags_base, p)
        charts.append(p)
    same = configs[main_label] == BASELINE_CONFIG
    for label, fl in [("baseline_phase1", flags_base)] + ([] if same else [(main_label, flags_main)]):
        p = os.path.join(d, "accepted_vs_flagged_%s.png" % label)
        chart_accept_flag(recs, fl, p, "Error of accepted vs flagged results (gate: %s)" % label.replace("_", " "))
        charts.append(p)
    p = os.path.join(d, "risk_coverage.png")
    chart_risk_coverage(rc_curves, p, "Risk-coverage from the confidence score (%s)" % args.name)
    charts.append(p)
    summary["charts"] = [os.path.relpath(c, d) for c in charts]

    # ---------------- overlays
    if args.overlays:
        od = os.path.join(d, "overlays")
        import shutil
        shutil.rmtree(od, ignore_errors=True)
        os.makedirs(od, exist_ok=True)
        cfg = configs[main_label]
        fl, sc, _ = gate_flags(recs, cfg)
        e = np.array([r["_err"]["strict_max"] for r in recs])
        silent = [i for i in np.argsort(-e) if not fl[i] and e[i] > FAIL_DEG][:10]
        flagged_i = [i for i in range(len(recs)) if fl[i]]
        rng = np.random.default_rng(0)
        typical = list(rng.choice(flagged_i, size=min(5, len(flagged_i)), replace=False)) if flagged_i else []
        made = []
        for tag, idx in [("silent", silent), ("flagged", typical)]:
            for k, i in enumerate(idx):
                r = recs[int(i)]
                fn = os.path.join(od, "%s_%02d_%s_%s.png" % (tag, k, r["id"].replace(" ", "_"), r["condition"].replace("@", "-")))
                render_overlay(r, cfg, fn)
                made.append(os.path.relpath(fn, d))
        summary["overlays"] = {"config": main_label, "files": made}

    def clean_json(o):
        if isinstance(o, float) and not math.isfinite(o):
            return None
        if isinstance(o, dict):
            return {str(k): clean_json(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean_json(v) for v in o]
        if isinstance(o, (np.floating,)):
            return clean_json(float(o))
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump(clean_json(summary), f, indent=1)
    print("wrote %s" % os.path.join(d, "summary.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
