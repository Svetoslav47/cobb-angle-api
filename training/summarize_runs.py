#!/usr/bin/env python
"""Score evaluation runs (training/evaluate.py) with the measures used for every decision.

Per run (and per group with --by): curves within 10 deg (curve10), both angles
within 10 deg (both10), strict (angle within 10 deg and end vertebrae within 2
levels in total), strict_oracle (strict after correcting the measured level
shift), share flagged, silent failures (unflagged, worse error > 10 deg),
share right among unflagged, level-shift counts; --large adds labelled curves
of 45 and 60 deg or more. Definitions in cobbtrain/scoring.py.

  python training/summarize_runs.py <run> [<run> ...] [--half heldout] [--by severity,half,scene,source]
      [--ids @file] [--condition clean] [--large] [--json out.json]

A run is a folder with records.jsonl, a records.jsonl path, or a name under <runs>/eval.
--half maps the clean-118 halves onto dev / heldout (tune = dev, validate = heldout); records of
the full-length films (dataset test98) count as held-out (run only the 27 held-out films).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import default_runs_root, setup_sys_path  # noqa: E402

setup_sys_path()

from cobbtrain.evaluation import read_records  # noqa: E402
from cobbtrain.scoring import large_curve_slice, summarize  # noqa: E402

HALF = {"tune": "dev", "validate": "heldout"}


def run_path(run: str) -> str:
    if run.endswith(".jsonl"):
        return run
    if os.path.isdir(run):
        return os.path.join(run, "records.jsonl")
    return os.path.join(default_runs_root(), "eval", run, "records.jsonl")


def keyf(name: str):
    def f(r):
        ph = r.get("photo") or {}
        if name == "severity":
            return ph.get("severity", r.get("severity"))
        if name in ("scene", "source"):
            return ph.get(name)
        if name == "half":
            return half_of(r)
        return r.get(name)
    return f


def half_of(r) -> str:
    """dev / heldout; full-length film records (test98) are all held-out."""
    if r.get("dataset") == "test98":
        return "heldout"
    return HALF.get(r.get("half"), r.get("half"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--by", default="", help="comma list: severity, half, scene, source, kind, condition")
    ap.add_argument("--half", default=None, help="dev | heldout: only that half")
    ap.add_argument("--ids", default=None, help="only these ids: comma list or @file")
    ap.add_argument("--condition", default=None, help="e.g. clean")
    ap.add_argument("--large", action="store_true", help="add labelled curves of 45+ and 60+ deg")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    ids = None
    if a.ids:
        ids = ({ln.strip() for ln in open(a.ids[1:]) if ln.strip()} if a.ids.startswith("@")
               else {t.strip() for t in a.ids.split(",") if t.strip()})
    out = {}
    for run in a.runs:
        recs = read_records(run_path(run))
        if ids is not None:
            recs = [r for r in recs if r["id"] in ids]
        if a.condition:
            recs = [r for r in recs if r.get("condition") == a.condition]
        if a.half:
            recs = [r for r in recs if half_of(r) == a.half]
        blk = {"all": summarize(recs)}
        if a.large:
            blk["all"]["large"] = large_curve_slice(recs)
        for b in [x for x in a.by.split(",") if x]:
            groups = {}
            for r in recs:
                groups.setdefault(str(keyf(b)(r)), []).append(r)
            blk[b] = {k: summarize(v) for k, v in sorted(groups.items())}
        out[run] = blk
        print("%s: %s" % (run, json.dumps(blk["all"])))
        for b in [x for x in a.by.split(",") if x]:
            for k, v in blk[b].items():
                print("  %s=%s: %s" % (b, k, json.dumps(v)))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
