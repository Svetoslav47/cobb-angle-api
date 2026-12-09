#!/usr/bin/env python
"""Refit the committee settings on development halves and report them on held-out halves.

Fits, from evaluation records written with ``training/evaluate.py --committee``
(or ``training/measure_images.py`` with clinician angles):

1. Confidence-level thresholds on the members' angle spread (largest minus
   smallest member angle, worse curve of the image). ``high`` = the loosest
   spread at or below which at least --high-target % of dev images have both
   angles within 10 deg; ``low`` = the smallest spread above which at most
   --low-max % are right. Served: 3.71 / 8.53 (spinecobb/pipeline.py
   COMMITTEE_HIGH_DEG / COMMITTEE_LOW_DEG), fitted this way with 95 / 60 on a
   pool of 412 dev images, with the median angle (``--level-angle median``).
2. The per-curve level's cap on the other curve's spread (COMMITTEE_OTHER_CURVE_MAX_DEG,
   served 12): the largest candidate for which the precision at medium or
   high (share of curves within 10 deg) on every dev set stays within
   --x-tolerance points of the image level's.
3. The large-curve rule per path (spinecobb/committee.json ``severe_rule``):
   when the members' spread is above T_spread and the centreline second
   opinion is at least T_centre, report the highest member. Grid search on the
   pooled dev rows: most curves within 10 deg gained over no rule, then fewest
   curves pushed past 10 deg, then fewest changes. The standard path pools all
   dev sets with the median as base (served 5 / 45); the photo path uses the
   photo dev rows with the primary as base and must not lower both-within-10
   (served 5 / 50, switched off in v3.2 because real images disagreed).

Nothing is written into spinecobb/; the result JSON says which constant or
key each value belongs to.

  python training/fit_committee_thresholds.py \\
      --set clean=<runs>/eval/clean_c --set photo=<runs>/eval/photo_c \\
      --set small=<runs>/eval/small_c --set extreme=<runs>/eval/extreme_c \\
      --set films27=<runs>/eval/films27_c --json <out.json>

Halves: clean-118 records 'tune' = dev and 'validate' = held-out; benchmark
records carry dev / heldout; test98 records are treated as held-out (run only
the 27 held-out films); records without a half (measure_images.py without
--split) are held-out unless --all-dev.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import default_runs_root, set_data_root, setup_sys_path  # noqa: E402

setup_sys_path()

import numpy as np  # noqa: E402

from cobbtrain.evaluation import read_records  # noqa: E402
from cobbtrain.scoring import SLOTS, angle_table, committee_rows, level_table, reported_index  # noqa: E402

HALF = {"tune": "dev", "validate": "heldout", "dev": "dev", "heldout": "heldout"}
SERVED = {"high": 3.71, "low": 8.53, "other_max": 12.0, "rule_standard": (5.0, 45.0), "rule_photo": (5.0, 50.0)}


def load_set(spec: str, all_dev: bool):
    name, runs = spec.split("=", 1)
    recs = []
    for run in runs.split(","):
        p = run if run.endswith(".jsonl") else (os.path.join(run, "records.jsonl") if os.path.isdir(run)
                                                 else os.path.join(default_runs_root(), "eval", run, "records.jsonl"))
        recs += [r for r in read_records(p) if r.get("condition", "clean") == "clean"]
    for r in recs:
        if all_dev:
            r["half"] = "dev"
        elif r.get("dataset") == "test98":
            r["half"] = "heldout"
        elif r.get("dataset") == "extreme_bench":
            from cobbtrain.evaluation import extreme_bench_half
            r["half"] = extreme_bench_half(r["id"])   # from the source film; needs --data-root
        else:
            r["half"] = HALF.get(r.get("half"), "heldout")
    rows = committee_rows(recs)
    if not rows:
        raise SystemExit("set %s: no records with committee member angles (run evaluate.py with --committee)" % name)
    return name, rows


def source_of(row, a) -> str:
    return a.source_photo if row["photo"] else a.source_standard


def rule_of(row, a):
    return a.rule_photo if row["photo"] else a.rule_standard


def worst_error(row, a, angle: str) -> float:
    w = 0.0
    for s in SLOTS:
        sl = row["slots"][s]
        if angle == "median":
            p = float(np.median(sl["a"]))
        else:
            p = float(sl["a"][reported_index(sl, source_of(row, a), rule_of(row, a))])
        w = max(w, abs(p - (sl["gt"] or 0.0)))
    return w


def fit_levels(dev, a):
    sp = np.array([max(float(np.ptp(r["slots"][s]["a"])) for s in SLOTS) for r in dev])
    ok = np.array([worst_error(r, a, a.level_angle) <= 10 for r in dev])
    high = None
    for t in sorted(set(sp)):
        m = sp <= t
        if m.sum() >= 5 and 100 * ok[m].mean() >= a.high_target:
            high = float(t)
    low = None
    for t in sorted(set(sp)):
        m = sp > t
        if m.sum() >= 5 and 100 * ok[m].mean() <= a.low_max:
            low = float(t)
            break
    return high, (low if low is not None else float(sp.max()))


def table_by_path(rows, a, high, low, other_max):
    """Level table with each row's served angle source and rule."""
    out = {}
    for photo in (False, True):
        rs = [r for r in rows if r["photo"] == photo]
        if rs:
            out["photo" if photo else "standard"] = level_table(
                rs, a.source_photo if photo else a.source_standard, a.rule_photo if photo else a.rule_standard,
                high, low, other_max)
    return out


def merged(t):
    """Pool the standard / photo parts of a table (curves weighted)."""
    n = sum(v["curves"] for v in t.values())
    cov = sum(v["curves"] * (v["cov"] or 0) / 100 for v in t.values())
    good = sum(v["curves"] * (v["cov"] or 0) / 100 * (v["prec"] or 0) / 100 for v in t.values())
    return {"curves": n, "cov": round(100 * cov / n, 1) if n else None,
            "prec": round(100 * good / cov, 1) if cov else None}


def fit_other_max(dev_sets, a, high, low):
    best = None
    detail = {}
    for x in a.x_candidates:
        ok = True
        detail[x] = {}
        for name, rows in dev_sets.items():
            base = merged(table_by_path(rows, a, high, low, None))
            new = merged(table_by_path(rows, a, high, low, x))
            drop = (base["prec"] or 0) - (new["prec"] or 0)
            detail[x][name] = {"base": base, "curve_level": new, "precision_drop": round(drop, 1)}
            ok = ok and drop <= a.x_tolerance
        if ok:
            best = x
    return best, detail


def fit_rule(rows, source, constrain_both10: bool):
    base = angle_table(rows, source, None)
    best = None
    for ts, tc in itertools.product((5.0, 8.53, 12.0, 15.0, 20.0, 25.0, 30.0), (30.0, 40.0, 45.0, 50.0, 55.0, 60.0)):
        e = angle_table(rows, source, (ts, tc))
        if constrain_both10 and (e["both10"] or 0) < (base["both10"] or 0):
            continue
        key = (e["curve10_n"] - base["curve10_n"], -e["broke10"], -e["worse"], -e["changed"])
        if best is None or key > best[0]:
            best = (key, (ts, tc), e)
    return base, best


def parse_rule(v):
    if v in (None, "", "off", "none"):
        return None
    t = [float(x) for x in v.split(",")]
    return (t[0], t[1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="name=run[,run...] (repeatable)")
    ap.add_argument("--all-dev", action="store_true", help="treat every record as development data")
    ap.add_argument("--data-root", default=None, help="needed for extreme_bench records (their halves)")
    ap.add_argument("--source-standard", default="committee", choices=["committee", "primary"])
    ap.add_argument("--source-photo", default="primary", choices=["committee", "primary"])
    ap.add_argument("--rule-standard", default="5,45", help="T_spread,T_centre or off (served 5,45)")
    ap.add_argument("--rule-photo", default="off", help="T_spread,T_centre or off (served off)")
    ap.add_argument("--high-target", type=float, default=95.0)
    ap.add_argument("--low-max", type=float, default=60.0)
    ap.add_argument("--level-angle", default="reported", choices=["reported", "median"],
                    help="angle whose error decides 'right' when fitting the levels (we used median)")
    ap.add_argument("--x-candidates", default="10,12,15,20,25,30,40")
    ap.add_argument("--x-tolerance", type=float, default=1.3,
                    help="largest allowed precision drop (points) on any dev set; X=12 lost 1.3, X=15 1.4")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    set_data_root(a.data_root)
    a.rule_standard, a.rule_photo = parse_rule(a.rule_standard), parse_rule(a.rule_photo)
    a.x_candidates = [float(x) for x in a.x_candidates.split(",")]

    sets = dict(load_set(s, a.all_dev) for s in a.set)
    dev_sets = {k: [r for r in v if r["half"] == "dev"] for k, v in sets.items()}
    dev_sets = {k: v for k, v in dev_sets.items() if v}
    held_sets = {k: [r for r in v if r["half"] == "heldout"] for k, v in sets.items()}
    dev = [r for v in dev_sets.values() for r in v]
    for k, v in sets.items():
        print("%-10s images %d (dev %d, held-out %d, photo path %d)" % (
            k, len(v), len(dev_sets.get(k, [])), len(held_sets[k]), sum(r["photo"] for r in v)))
    if not dev:
        raise SystemExit("no development rows: nothing to fit")

    res = {"served": SERVED, "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(a).items()
                                          if k != "set"}, "sets": list(sets)}
    high, low = fit_levels(dev, a)
    print("levels (dev, %d images): high <= %s, low > %s   [served 3.71 / 8.53]" % (len(dev), high, low))
    res["levels"] = {"high_max_spread": high, "low_min_spread": low, "n_dev_images": len(dev),
                     "where": "spinecobb/pipeline.py COMMITTEE_HIGH_DEG / COMMITTEE_LOW_DEG"}
    if high is None:
        print("too few development images to fit the high threshold (needs 5 at or below it); "
              "the cap below is fitted with the served 3.71 / 8.53")
    x, xdetail = fit_other_max(dev_sets, a, high if high is not None else SERVED["high"],
                               low if high is not None else SERVED["low"])
    print("per-curve other-curve cap (dev): %s   [served 12]" % x)
    res["curve_level_other_max"] = {"value": x, "dev": xdetail,
                                    "where": "spinecobb/pipeline.py COMMITTEE_OTHER_CURVE_MAX_DEG"}

    std_dev = [r for r in dev]
    base_s, best_s = fit_rule(std_dev, a.source_standard, False)
    photo_dev = [r for r in dev if r["photo"]]
    res["rule_standard"] = {"where": "spinecobb/committee.json severe_rule.min_spread_deg / min_centreline_deg",
                            "base_dev": base_s, "fitted": None if best_s is None else
                            {"T_spread": best_s[1][0], "T_centre": best_s[1][1], "dev": best_s[2]}}
    if best_s:
        print("large-curve rule, standard (dev pool, base %s): spread > %g, centreline >= %g; curves within 10 %s -> %s"
              % (a.source_standard, best_s[1][0], best_s[1][1], base_s["curve10"], best_s[2]["curve10"]))
    if photo_dev:
        base_p, best_p = fit_rule(photo_dev, a.source_photo, True)
        res["rule_photo"] = {"where": "spinecobb/committee.json severe_rule.photo", "base_dev": base_p,
                             "fitted": None if best_p is None else
                             {"T_spread": best_p[1][0], "T_centre": best_p[1][1], "dev": best_p[2]}}
        if best_p:
            print("large-curve rule, photo (photo dev, base %s): spread > %g, centreline >= %g; curves within 10 "
                  "%s -> %s" % (a.source_photo, best_p[1][0], best_p[1][1], base_p["curve10"], best_p[2]["curve10"]))

    res["heldout"] = {}
    for k, rows in held_sets.items():
        if not rows:
            continue
        blk = {"n_images": len(rows),
               "served_levels": {"image": table_by_path(rows, a, SERVED["high"], SERVED["low"], None),
                                 "curve": table_by_path(rows, a, SERVED["high"], SERVED["low"], SERVED["other_max"])},
               "fitted_levels": None if high is None or x is None else
               {"image": table_by_path(rows, a, high, low, None), "curve": table_by_path(rows, a, high, low, x)},
               "angles": {}}
        for photo in (False, True):
            rs = [r for r in rows if r["photo"] == photo]
            if not rs:
                continue
            src = a.source_photo if photo else a.source_standard
            path = "photo" if photo else "standard"
            blk["angles"][path] = {"no_rule": angle_table(rs, src, None),
                                   "configured_rule": angle_table(rs, src, a.rule_photo if photo else a.rule_standard),
                                   "primary": angle_table(rs, "primary", None),
                                   "median": angle_table(rs, "committee", None)}
        res["heldout"][k] = blk
        print("held-out %-9s %s" % (k, json.dumps({p: {kk: v[kk] for kk in ("curve10", "both10")}
                                                    for p, v in blk["angles"].get("standard", blk["angles"].get("photo", {})).items()})))
        for kind in ("image", "curve"):
            print("   served %s level: %s" % (kind, json.dumps(blk["served_levels"][kind])))
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print("wrote", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
