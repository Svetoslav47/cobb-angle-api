#!/usr/bin/env python
"""Build the labelled phone-photo benchmark (simulated photos of X-ray films).

Sources (test data only, never training images):
  * AASCE-2019 test split (118 images, bad labels excluded);
  * the 27 fully held-out full-length films (data/aasce_test98/holdout_ids.txt).
Each source gives one case per severity 1, 2, 3 (``cobbtrain.photo_sim``).

Ground truth: the Cobb angles of the ORIGINAL film labels (the film plane; a
therapist measures the film, not the photo). The labels carried through the
photo homography are stored too (``landmarks``, photo pixels) for alignment
checks and overlays.

Split: by source film, stratified by source type: within each type, sources
are ordered by crc32(seed|source) and assigned alternately to dev / heldout.

Writes <data-root>/photo_bench/images/<case>.jpg (the simulated phone JPEG, bytes
as produced), cases.json, split.json, build.json. Deterministic for a --seed
(the released numbers used the default seed). Image paths in cases.json are
relative to the data root.

  python training/build_photo_bench.py --data-root <data> [--seed 20261207] [--workers 3] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import set_data_root, setup_sys_path  # noqa: E402

setup_sys_path()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

SPLIT_SEED = "photo-split-20261207"
MAX_FILM_H = 3200


def _sources():
    from cobbtrain.datasets import load_aasce
    from cobbtrain.evaluation import load_test98
    from cobbtrain.datasets import data_root
    holdout = {ln.strip() for ln in open(os.path.join(data_root(), "aasce_test98", "holdout_ids.txt")) if ln.strip()}
    src = [("aasce", s.id, s.image_path, np.asarray(s.landmarks, np.float32).tolist(), False)
           for s in load_aasce("test", skip_bad=True)]
    src += [("film", s.id, s.image_path, np.asarray(s.landmarks, np.float32).tolist(), True)
            for s in load_test98() if s.id in holdout]
    return src


def _one(job):
    kind, sid, path, lm, film, seed, out_dir, base = job
    from spinecobb.geometry import measure_curves
    from cobbtrain.photo_sim import simulate_photo
    from cobbtrain.train.film_aug import fix_corners
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    lm = np.asarray(lm, np.float32)
    if film:
        lm = fix_corners(lm)
    if g.shape[0] > MAX_FILM_H:
        s = MAX_FILM_H / g.shape[0]
        nw = int(round(g.shape[1] * s))
        lm = lm.copy()
        lm[..., 0] = (lm[..., 0] + 0.5) * nw / g.shape[1] - 0.5
        lm[..., 1] = (lm[..., 1] + 0.5) * MAX_FILM_H / g.shape[0] - 0.5
        g = cv2.resize(g, (nw, MAX_FILM_H), interpolation=cv2.INTER_AREA)
    gt = measure_curves(lm, image_height=g.shape[0])
    out = []
    for sev in (1, 2, 3):
        rng = np.random.default_rng([seed, zlib.crc32(sid.encode()), sev])
        res = None
        for _ in range(12):
            res = simulate_photo(g, lm, sev, rng)
            if res is not None:
                break
        cid = "%s_%s_s%d" % (kind, sid.replace(".jpg", "").replace(" ", "-"), sev)
        if res is None:
            out.append({"id": cid, "skipped": True})
            continue
        img, lmp, meta = res
        buf = meta.pop("jpeg_bytes")
        fn = os.path.join(out_dir, "images", cid + ".jpg")
        with open(fn, "wb") as f:
            f.write(buf.tobytes())
        out.append({"id": cid, "source": kind, "source_id": sid, "severity": sev,
                    "image": os.path.relpath(fn, base), "hw": [int(img.shape[0]), int(img.shape[1])],
                    "gt_upper": round(gt.upper.angle_deg, 2) if gt.upper else None,
                    "gt_lower": round(gt.lower.angle_deg, 2) if gt.lower else None,
                    "landmarks": np.round(lmp, 2).tolist(),
                    "film_landmarks": np.round(lm, 2).tolist(), "film_hw": [int(g.shape[0]), int(g.shape[1])],
                    "meta": meta})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--data-root", default=None, help="data folder (default $SPINECOBB_DATA or ../cobb-angle-data)")
    ap.add_argument("--out", default=None, help="default <data-root>/photo_bench")
    ap.add_argument("--limit", type=int, default=0, help="first N source films only (smoke runs)")
    args = ap.parse_args(argv)
    base = set_data_root(args.data_root)
    args.out = args.out or os.path.join(base, "photo_bench")
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    src = _sources()
    if args.limit:
        src = src[:args.limit]
    jobs = [s + (args.seed, args.out, os.path.dirname(os.path.abspath(args.out))) for s in src]
    cases, skipped = [], []
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(_one, jobs)):
            for c in res:
                (skipped.append(c["id"]) if c.get("skipped") else cases.append(c))
            if i % 10 == 0:
                print("%d/%d sources, %d cases (%.0f s)" % (i + 1, len(jobs), len(cases), time.time() - t0), flush=True)
    # split by source, stratified by type
    split = {}
    for kind in ("aasce", "film"):
        srcs = sorted({c["source_id"] for c in cases if c["source"] == kind},
                      key=lambda x: zlib.crc32((SPLIT_SEED + "|" + x).encode()))
        half = {s: ("dev" if i % 2 == 0 else "heldout") for i, s in enumerate(srcs)}
        for c in cases:
            if c["source"] == kind:
                split[c["id"]] = half[c["source_id"]]
    for c in cases:
        c["half"] = split[c["id"]]
    with open(os.path.join(args.out, "cases.json"), "w") as f:
        json.dump(cases, f)
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(split, f, indent=0)
    scenes = {}
    for c in cases:
        k = (c["meta"]["scene"], c["severity"])
        scenes["%s@%d" % k] = scenes.get("%s@%d" % k, 0) + 1
    with open(os.path.join(args.out, "build.json"), "w") as f:
        json.dump({"seed": args.seed, "n_cases": len(cases), "skipped": skipped,
                   "n_dev": sum(v == "dev" for v in split.values()),
                   "n_heldout": sum(v == "heldout" for v in split.values()),
                   "scene_by_severity": scenes,
                   "film_area_frac_percentiles_5_50_95": np.percentile(
                       [c["meta"]["film_area_frac"] for c in cases], [5, 50, 95]).round(3).tolist(),
                   "ground_truth": "Cobb angles of the original film-plane labels",
                   "command": " ".join(sys.argv)}, f, indent=1)
    print("done: %d cases, %d skipped, %.0f s" % (len(cases), len(skipped), time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
