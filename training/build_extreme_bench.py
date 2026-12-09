#!/usr/bin/env python
"""Build the synthetic "extreme curve, small whole-torso film" benchmark.

Sources (test data only, never training images):
  * AASCE-2019 test split (118 images, bad labels excluded), one case each;
  * the 27 fully held-out full-length films (data/aasce_test98/holdout_ids.txt),
    ``--film-variants`` cases each, framed neck-to-pelvis ("torso") with wide
    lateral context.

Each case: crop (films only) -> resize to ~2x the final width -> bend the spine
with ``cobbtrain.augment_curve.amplify_curve`` so the ground-truth UPPER Cobb
angle (``measure_curves`` on the moved labels) lands in 60-100 degrees ->
resize to a final width of 250-300 px -> global defocus blur (severity 1-3)
and, for about half the cases, an extra local blur over the mid-thoracic spine
(T5-T10), like the failing real film. Cases whose bend cannot reach the range
without folding are skipped.

Writes <data-root>/extreme_bench/images/<case>.png, cases.json (labels in final
pixels, ground-truth angles, build parameters) and build.json. Deterministic
for a given --seed (the released numbers used the default seed). The dev /
held-out half of a case is derived from its source film
(cobbtrain.evaluation.extreme_bench_half). Image paths in cases.json are
relative to the data root.

  python training/build_extreme_bench.py --data-root <data> [--seed 20261207] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import set_data_root, setup_sys_path  # noqa: E402

setup_sys_path()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from cobbtrain.augment_curve import amplify_curve  # noqa: E402
from cobbtrain.datasets import load_aasce  # noqa: E402
from cobbtrain.degrade import degrade  # noqa: E402
from cobbtrain.evaluation import load_test98  # noqa: E402
from spinecobb.geometry import measure_curves  # noqa: E402
from cobbtrain.train.film_aug import fix_corners, framing_crop  # noqa: E402

UPPER_RANGE = (60.0, 100.0)
MAX_K = 5.0


def _resize(img, lm, new_w):
    h, w = img.shape[:2]
    nh = max(16, int(round(h * new_w / float(w))))
    out = cv2.resize(img, (int(new_w), nh), interpolation=cv2.INTER_AREA if new_w < w else cv2.INTER_LINEAR)
    l2 = np.asarray(lm, np.float64).copy()
    l2[..., 0] = (l2[..., 0] + 0.5) * new_w / w - 0.5
    l2[..., 1] = (l2[..., 1] + 0.5) * nh / h - 0.5
    return out, l2.astype(np.float32)


def _upper(lm):
    r = measure_curves(lm)
    return (r.upper.angle_deg if r.upper else 0.0), (r.lower.angle_deg if r.lower else 0.0)


def _bend_to_range(img, lm, rng):
    """Amplify until the upper curve is in UPPER_RANGE; returns (img, lm, k) or None."""
    u0, _ = _upper(lm)
    if u0 < 8.0:
        return None
    target = rng.uniform(*UPPER_RANGE)
    k = float(np.clip(target / u0, 1.05, MAX_K))
    for _ in range(4):
        wimg, wlm, info = amplify_curve(img, lm, k)
        if info.k <= 1.0:
            return None
        u, _ = _upper(wlm)
        if UPPER_RANGE[0] <= u <= UPPER_RANGE[1]:
            return wimg, wlm, info.k
        # adjust towards the target (the upper curve does not scale exactly with k)
        if u <= 1.0:
            return None
        k = float(np.clip(info.k * target / u, 1.05, MAX_K))
    return None


def _local_blur(img, lm, rng):
    """Extra blur over the T5..T10 rows (soft vertical ramp)."""
    h, w = img.shape[:2]
    y0 = float(lm[4, :, 1].min())
    y1 = float(lm[9, :, 1].max())
    sig = float(rng.uniform(1.2, 2.5))
    bl = cv2.GaussianBlur(img, (0, 0), sig)
    yy = np.arange(h, dtype=np.float32)
    ramp = max(4.0, 0.15 * (y1 - y0))
    a = np.clip(np.minimum((yy - y0 + ramp) / ramp, (y1 + ramp - yy) / ramp), 0, 1)[:, None]
    out = img.astype(np.float32) * (1 - a) + bl.astype(np.float32) * a
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), sig


def make_case(img, lm, rng, film: bool):
    meta = {}
    if film:
        img, lm = framing_crop(img, lm, rng, "torso")
        meta["framing"] = "torso"
    else:
        meta["framing"] = "aasce"
    final_w = int(rng.integers(250, 301))
    work_w = min(img.shape[1], 2 * final_w)
    img, lm = _resize(img, lm, work_w)
    bent = _bend_to_range(img, lm, rng)
    if bent is None:
        return None
    img, lm, k = bent
    meta["k"] = round(float(k), 3)
    img, lm = _resize(img, lm, final_w)
    sev = int(rng.integers(1, 4))
    img, _ = degrade(img, None, "defocus_blur", sev, seed=int(rng.integers(0, 2 ** 31 - 1)))
    meta["defocus_severity"] = sev
    if rng.random() < 0.5:
        img, sig = _local_blur(img, lm, rng)
        meta["local_blur_sigma"] = round(sig, 2)
    if lm[..., 0].min() < 0 or lm[..., 1].min() < 0 or lm[..., 0].max() > img.shape[1] - 1 \
            or lm[..., 1].max() > img.shape[0] - 1:
        return None
    return img, lm, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--film-variants", type=int, default=8)
    ap.add_argument("--aasce-variants", type=int, default=2)
    ap.add_argument("--data-root", default=None, help="data folder (default $SPINECOBB_DATA or ../cobb-angle-data)")
    ap.add_argument("--out", default=None, help="default <data-root>/extreme_bench")
    ap.add_argument("--limit", type=int, default=0, help="first N source images only (smoke runs)")
    args = ap.parse_args(argv)
    base = set_data_root(args.data_root)
    args.out = args.out or os.path.join(base, "extreme_bench")
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    holdout = {ln.strip() for ln in open(os.path.join(base, "aasce_test98", "holdout_ids.txt")) if ln.strip()}
    sources = [("aasce", s, False) for s in load_aasce("test", skip_bad=True)]
    sources += [("film", s, True) for s in load_test98() if s.id in holdout]
    if args.limit:
        sources = sources[:args.limit]
    cases, skipped = [], []
    t0 = time.time()
    for src, s, film in sources:
        g = cv2.imread(s.image_path, cv2.IMREAD_GRAYSCALE)
        lm0 = fix_corners(s.landmarks) if film else np.asarray(s.landmarks, np.float32)
        if film and g.shape[1] > 1400:   # big films: work at ~1400 px wide (the crop is resized further anyway)
            g, lm0 = _resize(g, lm0, 1400)
        nv = args.film_variants if film else args.aasce_variants
        for v in range(nv):
            rng = np.random.default_rng([args.seed, zlib.crc32(s.id.encode()), v])
            out = None
            for attempt in range(6):
                out = make_case(g, lm0, rng, film)
                if out is not None:
                    break
            cid = "%s_%s_v%d" % (src, s.id.replace(".jpg", ""), v)
            if out is None:
                skipped.append(cid)
                continue
            img, lm, meta = out
            u, l = _upper(lm)
            fn = os.path.join(args.out, "images", cid + ".png")
            cv2.imwrite(fn, img)
            cases.append({"id": cid, "source": src, "source_id": s.id, "variant": v,
                          "image": os.path.relpath(fn, os.path.dirname(os.path.abspath(args.out))), "hw": [int(img.shape[0]), int(img.shape[1])],
                          "gt_upper": round(u, 2), "gt_lower": round(l, 2),
                          "landmarks": np.round(lm, 2).tolist(), **meta})
        print("%s %s: %d cases so far (%.0f s)" % (src, s.id, len(cases), time.time() - t0), flush=True)
    with open(os.path.join(args.out, "cases.json"), "w") as f:
        json.dump(cases, f)
    ups = np.array([c["gt_upper"] for c in cases])
    with open(os.path.join(args.out, "build.json"), "w") as f:
        json.dump({"seed": args.seed, "film_variants": args.film_variants, "aasce_variants": args.aasce_variants,
                   "n_cases": len(cases), "n_aasce": sum(c["source"] == "aasce" for c in cases),
                   "n_film": sum(c["source"] == "film" for c in cases), "skipped": skipped,
                   "gt_upper_percentiles_10_50_90": np.percentile(ups, [10, 50, 90]).round(1).tolist(),
                   "upper_range": UPPER_RANGE, "max_k": MAX_K, "command": " ".join(sys.argv)}, f, indent=1)
    print("done: %d cases, %d skipped" % (len(cases), len(skipped)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
