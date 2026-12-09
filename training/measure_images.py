#!/usr/bin/env python
"""Run the served pipeline over your own images and, if you have them, score it
against clinician-measured angles.

Images are decoded exactly as the API does (spinecobb.io.load_image) and
measured with spinecobb.pipeline.CobbPipeline at the served defaults (three
corner models, angle source and large-curve rule from spinecobb/committee.json),
unless options say otherwise. One JSON line per image goes to
<out>/records.jsonl in the record format of training/evaluate.py, so
training/fit_committee_thresholds.py and training/summarize_runs.py read it.
The full API response is kept under "response" (without the two images).

Labels (optional, --labels): a CSV with a header row and the columns

    image        file name (or path relative to --dir) as listed
    upper_deg    clinician's upper (thoracic) Cobb angle; empty = no upper curve
    lower_deg    clinician's lower (lumbar) Cobb angle; empty = no lower curve
    upper_from, upper_to, lower_from, lower_to   (optional) end vertebrae, T1..L5

Without end vertebrae the strict measure is skipped. Angles alone are enough to
score accuracy, choose between models and refit the confidence-level and
large-curve thresholds (HANDOFF.md, "Using your own images").

Split: --split hash (default) puts each image in 'dev' or 'heldout' by a hash
of its file name (half each, stable across runs); fit thresholds on dev only
and report held-out. --split dev / heldout puts every image in one half.

  python training/measure_images.py --dir <images> --labels <angles.csv> --out <dir> [--photo always]
  python training/measure_images.py --list <paths.txt> --out <dir>          # no labels: shares only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import setup_sys_path  # noqa: E402

setup_sys_path()

import numpy as np  # noqa: E402

from cobbtrain.scoring import SLOTS, angle_table, committee_rows, level_table  # noqa: E402

EXTS = ("jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "dcm", "dicom", "dic")


def half_of(name: str) -> str:
    return "dev" if int(hashlib.sha1(("half:" + name).encode("utf-8")).hexdigest()[:8], 16) % 2 == 0 else "heldout"


def read_labels(path: str):
    from spinecobb.types import VERTEBRA_NAMES
    idx = {n: i for i, n in enumerate(VERTEBRA_NAMES)}
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = row["image"].strip()
            lab = {}
            for slot in SLOTS:
                v = (row.get(slot + "_deg") or "").strip()
                if not v:
                    lab[slot] = None
                    continue
                g = {"angle": float(v)}
                a, b = (row.get(slot + "_from") or "").strip().upper(), (row.get(slot + "_to") or "").strip().upper()
                if a in idx and b in idx:
                    g["upper_end"], g["lower_end"] = idx[a], idx[b]
                lab[slot] = g
            out[key] = lab
    return out


def strict_ok(p, g) -> bool:
    if p is None or g is None or "upper_end" not in g:
        return False
    if abs(p["angle"] - g["angle"]) > 10:
        return False
    return abs(p["upper_end"] - g["upper_end"]) + abs(p["lower_end"] - g["lower_end"]) <= 2


def to_record(name: str, payload: dict, label, half: str) -> dict:
    from spinecobb.types import VERTEBRA_NAMES
    idx = {n: i for i, n in enumerate(VERTEBRA_NAMES)}
    conf = payload["confidence"]
    pred, com, so = {}, {}, {}
    for slot in SLOTS:
        c = payload.get(slot + "_curve")
        pred[slot] = None if c is None else {"angle": float(c["angle_deg"]),
                                             "upper_end": idx.get(c["upper_end_vertebra"], -1),
                                             "lower_end": idx.get(c["lower_end_vertebra"], -1)}
        if conf.get("member_angles_deg"):
            com[slot] = {"angles_deg": conf["member_angles_deg"][slot]}
        s = payload.get("second_opinion") or {}
        a = s.get(slot + "_angle_deg")
        so[slot] = None if a is None else {"angle": float(a)}
    gt = None if label is None else {slot: label.get(slot) for slot in SLOTS}
    resp = {k: v for k, v in payload.items() if k not in ("display_jpeg_base64", "overlay_png_base64")}
    return {"id": name, "dataset": "own", "condition": "clean", "half": half,
            "pred": pred, "gt": gt, "committee": com, "second_opinion": so,
            "rectify": {"applied": bool((payload.get("rectification") or {}).get("applied"))},
            "confidence": {"flagged": bool(conf["flagged"]), "level": conf.get("level"),
                           "curve_level": conf.get("curve_level")},
            "response": resp}


def report(recs, rule_standard, rule_photo):
    lab = [r for r in recs if r["gt"] is not None]
    print("\n%d images, %d with labels" % (len(recs), len(lab)))
    lv = [r["confidence"]["level"] for r in recs if r["confidence"]["level"]]
    if lv:
        print("image level shares: %s" % {k: round(100 * lv.count(k) / len(lv), 1) for k in ("high", "medium", "low")})
    if not lab:
        return {}
    out = {}
    # the reported (served) result
    ce, st, n_st, both = [], [], 0, []
    for r in lab:
        w = 0.0
        for slot in SLOTS:
            g, p = r["gt"][slot], r["pred"][slot]
            pa = 0.0 if p is None else p["angle"]
            ga = 0.0 if g is None else g["angle"]
            w = max(w, abs(pa - ga))
            if g is not None:
                ce.append(abs(pa - ga) <= 10)
                if "upper_end" in g:
                    n_st += 1
                    st.append(strict_ok(p, g))
        both.append(w <= 10)
    out["served"] = {"curves": len(ce), "curve10": round(100 * float(np.mean(ce)), 1) if ce else None,
                     "both10": round(100 * float(np.mean(both)), 1),
                     "strict": round(100 * float(np.mean(st)), 1) if st else None, "strict_curves": n_st}
    print("served result: %s" % json.dumps(out["served"]))
    rows = committee_rows(lab)
    for photo in (False, True):
        rs = [r for r in rows if r["photo"] == photo]
        if not rs:
            continue
        path = "photo" if photo else "standard"
        rule = rule_photo if photo else rule_standard
        blk = {"primary": angle_table(rs, "primary", None), "median": angle_table(rs, "committee", None),
               "primary_rule": angle_table(rs, "primary", rule), "median_rule": angle_table(rs, "committee", rule),
               "image_level_served_source": level_table(rs, "primary" if photo else "committee",
                                                        None if photo else rule, 3.71, 8.53, None),
               "curve_level_served_source": level_table(rs, "primary" if photo else "committee",
                                                        None if photo else rule, 3.71, 8.53, 12.0)}
        out[path] = blk
        print("%s path (%d images):" % (path, len(rs)))
        for k, v in blk.items():
            print("   %-28s %s" % (k, json.dumps(v)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", help="folder of images")
    ap.add_argument("--list", help="text file with one image path per line")
    ap.add_argument("--labels", help="CSV of clinician angles (see above)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--photo", default="auto", choices=["auto", "always", "never"], help="the API's photo= mode")
    ap.add_argument("--angle-source", default=None, choices=["primary", "committee"])
    ap.add_argument("--no-committee", action="store_true", help="only the primary model (SPINECOBB_COMMITTEE=0)")
    ap.add_argument("--weights", default=None, help="primary film corner model (.onnx or .pth)")
    ap.add_argument("--photo-weights", default=None, help="primary photo-path corner model")
    ap.add_argument("--committee-weights", default=None, help="comma list of the extra film members")
    ap.add_argument("--committee-photo-weights", default=None, help="comma list of the extra photo members")
    ap.add_argument("--device", default="cpu", help="for .pth weights")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--split", default="hash", choices=["hash", "dev", "heldout"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report-only", action="store_true", help="score the existing records.jsonl again")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rec_path = os.path.join(a.out, "records.jsonl")

    import spinecobb.committee as C
    sr = json.load(open(C.COMMITTEE_PATH))["severe_rule"]
    rule_std = (float(sr["min_spread_deg"]), float(sr["min_centreline_deg"]))
    rule_ph = (float(sr["photo"]["min_spread_deg"]), float(sr["photo"]["min_centreline_deg"]))

    done = {}
    if os.path.exists(rec_path):
        with open(rec_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[r["id"]] = r
                except json.JSONDecodeError:
                    pass
    labels = read_labels(a.labels) if a.labels else {}
    if a.report_only:
        report(list(done.values()), rule_std, rule_ph)
        return 0

    if a.list:
        paths = [ln.strip() for ln in open(a.list) if ln.strip() and not ln.startswith("#")]
    elif a.dir:
        paths = sorted(os.path.join(a.dir, f) for f in os.listdir(a.dir) if f.lower().rsplit(".", 1)[-1] in EXTS)
    else:
        raise SystemExit("give --dir or --list")
    if a.limit:
        paths = paths[:a.limit]

    import spinecobb.pipeline as P
    from cobbtrain.torch_models import make_centerline_estimator, make_landmark_detector
    from spinecobb.io import load_image
    cache = {}

    def det(path):
        if str(path) not in cache:
            cache[str(path)] = make_landmark_detector(path, device=a.device, num_threads=a.threads)
        return cache[str(path)]

    kw = {"committee": not a.no_committee, "angle_source": a.angle_source}
    if not a.no_committee:
        film = a.committee_weights.split(",") if a.committee_weights else [str(p) for p in P.COMMITTEE_EXTRA]
        photo = (a.committee_photo_weights.split(",") if a.committee_photo_weights
                 else [str(p) for p in P.COMMITTEE_PHOTO_EXTRA])
        kw["committee_members"] = [det(w) for w in film]
        kw["committee_photo_members"] = [det(w) for w in photo]
    if a.photo_weights:
        kw["photo_detector"] = det(a.photo_weights)
    pipe = P.CobbPipeline(detector=det(a.weights), centerline=make_centerline_estimator(None, num_threads=a.threads),
                          **kw)

    t0 = time.time()
    with open(rec_path, "a") as out:
        for i, p in enumerate(paths):
            name = os.path.relpath(p, a.dir) if a.dir else os.path.basename(p)
            if name in done:
                continue
            with open(p, "rb") as f:
                data = f.read()
            try:
                img = load_image(data, os.path.basename(p))
            except Exception as e:  # noqa: BLE001 - report and go on, as the API would answer 415/422
                print("skip %s: %s" % (name, e), flush=True)
                continue
            res = pipe.measure(img, photo_mode=a.photo)
            payload = pipe.to_json(res)
            half = half_of(name) if a.split == "hash" else a.split
            lab = labels.get(name, labels.get(os.path.basename(p))) if labels else None
            rec = to_record(name, payload, lab, half)
            # raw values of the review checks (spinecobb.confidence), for a later refit of the flag
            rec["confidence"]["details"] = {k: float(v) for k, v in res.confidence.details.items()}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[name] = rec
            print("%d/%d %s  %.1f s/image" % (i + 1, len(paths), name, (time.time() - t0) / (i + 1)), flush=True)
    res = report(list(done.values()), rule_std, rule_ph)
    with open(os.path.join(a.out, "scores.json"), "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
