#!/usr/bin/env python
"""Fit the review-flag thresholds for rectified phone photos (spinecobb/photo_gate.json).

Uses ONLY the development half of a phone-photo benchmark run (records with
``half == "dev"``, from training/evaluate.py --dataset photo_bench), maximises
the share of unflagged results subject to "at least ``--target`` % of unflagged
results have both angles within 10 deg" (training/analyze_eval.py ``tune``:
random + coordinate search over its grid), then reports the fitted gate on the
held-out half. Writes the config to ``--out``; to install it, copy that file
over spinecobb/photo_gate.json.

The served file was fitted with --target 95 --margin 3 --require-outline.

  python training/tune_photo_gate.py --run <runs>/eval/<photo run> --out <file> \
      --target 95 --margin 3 --require-outline
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import default_runs_root, setup_sys_path  # noqa: E402

setup_sys_path()

import numpy as np  # noqa: E402

from analyze_eval import VecGate, enrich, tune  # noqa: E402
from spinecobb.confidence import ConfidenceConfig  # noqa: E402
from cobbtrain.evaluation import read_records  # noqa: E402


def has_outline(r):
    rc = r.get("rectify") or {}
    return bool(rc.get("quad_found")) and not rc.get("quad_rejected")


def stats(recs, cfg, require_outline=False):
    vg = VecGate(recs)
    f = vg.flags(cfg)
    if require_outline:
        f = f | ~np.array([has_outline(r) for r in recs])
    e = vg.err
    acc = ~f
    return {"n": len(recs), "flagged_pct": round(100 * f.mean(), 1),
            "unflagged": int(acc.sum()), "unflagged_within10_pct": round(100 * float(np.mean(e[acc] <= 10)), 1)
            if acc.any() else None,
            "silent": int(np.sum(acc & (e > 10))),
            "flagged_but_right": int(np.sum(f & (e <= 10)))}


def reasons_on_right(recs, cfg):
    """Which checks fire on results that are in fact right (worst error <= 10)."""
    from spinecobb.confidence import decide
    c = Counter()
    for r in recs:
        if r["_err"]["strict_max"] <= 10:
            _, fl, rs, _ = decide(r["confidence"]["details"], cfg)
            for x in rs:
                c[x.split("(")[0].split(" by ")[0].strip()[:60]] += 1
    return c.most_common(10)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="evaluation run folder, or a name under <runs>/eval")
    ap.add_argument("--target", type=float, default=95.0, help="min %% within 10 deg among unflagged (dev half)")
    ap.add_argument("--margin", type=float, default=1.0,
                    help="extra points demanded on the dev half for safety (fit to target + margin)")
    ap.add_argument("--out", required=True, help="JSON to write (copy it over spinecobb/photo_gate.json to install)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--require-outline", action="store_true",
                    help="photos whose film outline was not found are always flagged; fit on the others")
    a = ap.parse_args(argv)
    run_dir = a.run if os.path.isdir(a.run) else os.path.join(default_runs_root(), "eval", a.run)
    recs = read_records(os.path.join(run_dir, "records.jsonl"))
    enrich(recs)
    dev = [r for r in recs if r.get("half") == "dev"]
    held = [r for r in recs if r.get("half") == "heldout"]
    base = ConfidenceConfig()
    print("current gate  dev:", stats(dev, base), " heldout:", stats(held, base))
    print("checks firing on right results (dev, current gate):", reasons_on_right(dev, base))
    fit = [r for r in dev if has_outline(r)] if a.require_outline else dev
    cfg, info = tune(fit, 100.0 - a.target - a.margin, base, seed=a.seed)
    print("fitted on dev:", info)
    sd, sh = stats(dev, cfg, a.require_outline), stats(held, cfg, a.require_outline)
    print("fitted gate   dev:", sd, " heldout:", sh)
    print("checks firing on right results (dev, fitted gate):", reasons_on_right(dev, cfg))
    changed = {k: v for k, v in dataclasses.asdict(cfg).items() if getattr(base, k) != v}
    out = {"run": a.run, "target_unflagged_within10_pct": a.target, "fit_margin": a.margin,
           "flag_without_outline": bool(a.require_outline),
           "fitted_on": "dev half (%d records)" % len(dev),
           "config": {k: ("inf" if isinstance(v, float) and math.isinf(v) else v)
                      for k, v in dataclasses.asdict(cfg).items()},
           "changed_from_default": {k: ("inf" if isinstance(v, float) and math.isinf(v) else v)
                                    for k, v in changed.items()},
           "dev": sd, "heldout": sh,
           "current_gate": {"dev": stats(dev, base), "heldout": stats(held, base)}}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
