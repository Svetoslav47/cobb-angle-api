#!/usr/bin/env python
"""Build the small web-quality benchmark (data/small_bench/) from TEST films only.

Sources: the 118 AASCE test images (bad labels excluded) and the 27 held-out
full-length films; two variants each from cobbtrain.web_sim.web_small (about
350-500 px wide, JPEG 35-80, contrast / gamma / sharpening changes, sometimes
burned-in letters). Saved as PNG (the JPEG damage is already in the pixels).
Split by source film, the same half as the phone-photo benchmark
(<data-root>/photo_bench/cases.json, so build that first), so a film is
development or held-out in both. Image paths in cases.json are relative to the
data root.

  python training/build_small_bench.py --data-root <data> [--limit N]
"""
from __future__ import annotations

import json
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import set_data_root, setup_sys_path  # noqa: E402

setup_sys_path()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

SEED = 20261208
N_VARIANTS = 2


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="data folder (default $SPINECOBB_DATA or ../cobb-angle-data)")
    ap.add_argument("--out", default=None, help="default <data-root>/small_bench")
    ap.add_argument("--limit", type=int, default=0, help="first N source films only (smoke runs)")
    args = ap.parse_args(argv)
    base = set_data_root(args.data_root)
    from cobbtrain.datasets import load_aasce
    from cobbtrain.evaluation import load_test98
    from spinecobb.geometry import measure_curves
    from cobbtrain.train.film_aug import fix_corners
    from cobbtrain.web_sim import web_small

    out_dir = args.out or os.path.join(base, "small_bench")
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    photo_cases = json.load(open(os.path.join(base, "photo_bench", "cases.json")))
    half_of = {}
    for c in photo_cases:
        half_of[(c["source"], c["source_id"])] = c["half"]
    holdout = {ln.strip() for ln in open(os.path.join(base, "aasce_test98", "holdout_ids.txt")) if ln.strip()}
    src = [("aasce", s.id, s.image_path, np.asarray(s.landmarks, np.float32), False)
           for s in load_aasce("test", skip_bad=True)]
    src += [("film", s.id, s.image_path, fix_corners(np.asarray(s.landmarks, np.float32)), True)
            for s in load_test98() if s.id in holdout]
    if args.limit:
        src = src[:args.limit]
    cases, split = [], {}
    for kind, sid, path, lm, film in src:
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        gt = measure_curves(lm, image_height=g.shape[0])
        for v in range(N_VARIANTS):
            rng = np.random.default_rng([SEED, zlib.crc32(sid.encode()), v])
            img, l2, meta = web_small(g, lm, rng, is_film=film)
            cid = "%s_%s_w%d" % (kind, sid.replace(".jpg", "").replace(" ", "-"), v)
            fn = os.path.join(out_dir, "images", cid + ".png")
            cv2.imwrite(fn, img)
            half = half_of.get((kind, sid))
            if half is None:
                raise SystemExit("%s %s is not in photo_bench/cases.json: build the photo benchmark first "
                                 "(with the same --limit)" % (kind, sid))
            split[cid] = half
            cases.append({"id": cid, "source": kind, "source_id": sid, "variant": v, "half": half,
                          "image": os.path.relpath(fn, os.path.dirname(os.path.abspath(out_dir))), "hw": [int(img.shape[0]), int(img.shape[1])],
                          "gt_upper": round(gt.upper.angle_deg, 2) if gt.upper else None,
                          "gt_lower": round(gt.lower.angle_deg, 2) if gt.lower else None,
                          "landmarks": np.round(l2, 2).tolist(), "meta": meta})
    json.dump(cases, open(os.path.join(out_dir, "cases.json"), "w"))
    json.dump(split, open(os.path.join(out_dir, "split.json"), "w"), indent=0)
    hw = np.array([c["hw"] for c in cases])
    info = {"seed": SEED, "n_cases": len(cases), "n_dev": sum(v == "dev" for v in split.values()),
            "n_heldout": sum(v == "heldout" for v in split.values()),
            "height_p5_50_95": np.percentile(hw[:, 0], [5, 50, 95]).round().tolist(),
            "width_p5_50_95": np.percentile(hw[:, 1], [5, 50, 95]).round().tolist(),
            "simulator": "spinecobb/web_sim.py", "split": "by source film, same halves as data/photo_bench",
            "ground_truth": "Cobb angles of the original labels (uniform scaling keeps angles)",
            "command": "training/build_small_bench.py"}
    json.dump(info, open(os.path.join(out_dir, "build.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
