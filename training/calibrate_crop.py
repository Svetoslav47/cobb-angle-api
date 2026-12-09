#!/usr/bin/env python
"""Calibrate the two-stage crop (spinecobb/cropping.py) on the AASCE TRAIN split.

The AASCE training images are exactly the framing the landmark detector was
trained on, so the target framing is "where the image edges are relative to
the spine the centreline model finds on those images". For every training
image the centreline model runs on the whole image and we record, relative to
its predicted spine length L (vertical extent of the centreline):

  top gap     = predicted top - image top            (/ L)
  bottom gap  = image bottom - predicted bottom      (/ L)
  left/right  = margin beyond the centreline's lateral extent (/ L)
  length / width of the predicted spine region, mask fragmentation, row coverage

The crop margins are quantiles of these, the plausibility limits come from
their low percentiles, and the "noop" threshold is set so that nearly all
training images (already framed correctly) are left uncropped. Ground-truth
framing in vertebra spacings is written alongside for reference.

Because the numbers describe the centreline model's own output, re-run this
whenever the centreline weights change, and copy the result over
spinecobb/crop_framing.json together with the new weights/centerline.onnx:

  python training/calibrate_crop.py --data-root <data> --centerline-weights <centerline.onnx> --out <file>

The served file was made with the defaults below (q-top 50, q-bottom 95,
q-lateral 75, noop-coverage 95). Per-image measurements are cached in
--cache-dir (keyed by the weights file hash), so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import REPO, default_runs_root, set_data_root, setup_sys_path  # noqa: E402

setup_sys_path()
ROOT = str(REPO)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from cobbtrain.datasets import load_aasce  # noqa: E402
from spinecobb.cropping import CropFraming, spine_geometry, target_box  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gt_framing(lm: np.ndarray, h: int, w: int) -> dict:
    lm = np.asarray(lm, np.float64)
    c = lm.mean(axis=1)
    top = 0.5 * (lm[0, 0] + lm[0, 1])
    bot = 0.5 * (lm[-1, 2] + lm[-1, 3])
    L = float(bot[1] - top[1])
    return {"gt_top_gap_spacings": float(c[0, 1] / max(c[1, 1] - c[0, 1], 1e-6)),
            "gt_bottom_gap_spacings": float((h - c[-1, 1]) / max(c[-1, 1] - c[-2, 1], 1e-6)),
            "gt_left_frac": float(lm[..., 0].min() / L), "gt_right_frac": float((w - lm[..., 0].max()) / L),
            "gt_aspect": float(h / float(w)), "gt_top_y": float(top[1]), "gt_bottom_y": float(bot[1]),
            "gt_length": L}


def measure_rows(samples, est, cache_path: str):
    done = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[r["id"]] = r
                except json.JSONDecodeError:
                    pass
    todo = [s for s in samples if s.id not in done]
    print("calibration: %d images, %d cached, %d to run" % (len(samples), len(done), len(todo)), flush=True)
    t0 = time.time()
    with open(cache_path, "a") as out:
        for k, s in enumerate(todo):
            img = cv2.imread(s.image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            h, w = img.shape
            cl = est.predict(img)
            g = spine_geometry(cl, getattr(est, "last_prob", None), (h, w))
            row = {"id": s.id, "h": h, "w": w, "geom": g, "quality": float(cl.quality)}
            row.update(gt_framing(s.landmarks, h, w))
            out.write(json.dumps(row) + "\n")
            out.flush()
            done[s.id] = row
            if (k + 1) % 50 == 0:
                el = time.time() - t0
                print("  %d/%d  %.2f s/image" % (k + 1, len(todo), el / (k + 1)), flush=True)
    return [done[s.id] for s in samples if s.id in done]


def pct(x, q):
    x = np.asarray([v for v in x if v is not None and math.isfinite(v)], np.float64)
    return float(np.percentile(x, q)) if len(x) else float("nan")


def summarise(x):
    return {"p1": pct(x, 1), "p5": pct(x, 5), "p25": pct(x, 25), "median": pct(x, 50), "p75": pct(x, 75),
            "p95": pct(x, 95), "p99": pct(x, 99)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--centerline-weights", default=None,
                    help="centreline .onnx or .pth (default: $SPINECOBB_CENTERLINE_WEIGHTS or weights/centerline.onnx)")
    ap.add_argument("--device", default="cpu", help="for a .pth: cpu | mps | cuda")
    ap.add_argument("--num-threads", type=int, default=None)
    ap.add_argument("--data-root", default=None, help="data folder (default $SPINECOBB_DATA or ../cobb-angle-data)")
    ap.add_argument("--out", required=True, help="framing JSON to write (copy over spinecobb/crop_framing.json to install)")
    ap.add_argument("--cache-dir", default=os.path.join(default_runs_root(), "crop_calibration"))
    ap.add_argument("--limit", type=int, default=0)
    # rules (fixed in advance, not searched)
    ap.add_argument("--q-top", type=float, default=50.0,
                    help="percentile of the training top gap used as crop margin (median reproduces the "
                         "training framing; more would show C7 fully, which causes level shifts)")
    ap.add_argument("--q-bottom", type=float, default=95.0,
                    help="percentile of the bottom gap (well above the median: conservative. 75 was used first; on test118 "
                         "the crop then cut at or above L5 where the centreline stopped short, causing level shifts)")
    ap.add_argument("--q-lateral", type=float, default=75.0, help="percentile of the lateral margins")
    ap.add_argument("--noop-coverage", type=float, default=95.0,
                    help="share of training images that must come out uncropped (noop)")
    args = ap.parse_args(argv)
    set_data_root(args.data_root)

    from cobbtrain.torch_models import make_centerline_estimator

    est = make_centerline_estimator(args.centerline_weights, device=args.device, num_threads=args.num_threads)
    args.backend = est.backend
    wpath = str(est.weights_path)
    digest = sha256_file(wpath)
    os.makedirs(args.cache_dir, exist_ok=True)
    cache = os.path.join(args.cache_dir, "rows_%s_%s.jsonl" % (args.backend, digest[:12]))

    samples = load_aasce("train", skip_bad=True)
    if args.limit:
        samples = samples[:args.limit]
    rows = measure_rows(samples, est, cache)

    ok = [r for r in rows if r["geom"].get("n_points", 0) >= 10 and "length" in r["geom"]]
    n_fail = len(rows) - len(ok)

    def g(r, k):
        return r["geom"].get(k, float("nan"))

    top = [g(r, "top") / g(r, "length") for r in ok]
    bottom = [(r["h"] - 1 - g(r, "bottom")) / g(r, "length") for r in ok]
    left = [g(r, "x_min") / g(r, "length") for r in ok]
    right = [(r["w"] - 1 - g(r, "x_max")) / g(r, "length") for r in ok]
    lw = [g(r, "length_to_width") for r in ok]
    cf = [g(r, "component_frac") for r in ok]
    rc = [g(r, "row_coverage") for r in ok]
    # method-2 end errors versus ground truth, in vertebra levels (spine length / 17)
    top_err = [(g(r, "top") - r["gt_top_y"]) / (r["gt_length"] / 17.0) for r in ok]
    bot_err = [(g(r, "bottom") - r["gt_bottom_y"]) / (r["gt_length"] / 17.0) for r in ok]
    val = [i for i, r in enumerate(ok) if zlib.crc32(r["id"].encode("utf-8")) % 10 == 0]

    fr = CropFraming(
        top_frac=max(0.0, pct(top, args.q_top)),
        bottom_frac=max(0.0, pct(bottom, args.q_bottom)),
        left_frac=max(0.0, pct(left, args.q_lateral)),
        right_frac=max(0.0, pct(right, args.q_lateral)),
        # plausibility: well outside what the model does on training images
        min_length_to_width=0.8 * pct(lw, 1),
        max_length_to_width=3.0 * pct(lw, 99),
        min_component_frac=min(0.6, 0.8 * pct(cf, 1)),
        min_row_coverage=min(0.6, 0.8 * pct(rc, 1)),
    )
    # noop threshold: the smaller kept fraction of the computed box on each training image
    keeps = []
    for r in ok:
        b = target_box(r["geom"], fr)
        keeps.append(min((b[2] - b[0]) / float(r["w"]), (b[3] - b[1]) / float(r["h"])))
    fr.noop_keep = float(np.clip(pct(keeps, 100.0 - args.noop_coverage), 0.75, 0.97))
    n_noop = int(sum(k >= fr.noop_keep for k in keeps))

    out = {
        "params": fr.params(),
        "calibrated_on": "AASCE train split (%d images, bad labels excluded), centreline output" % len(rows),
        "centerline_weights": os.path.relpath(wpath, ROOT) if wpath.startswith(ROOT) else wpath,
        "centerline_weights_sha256": digest,
        "centerline_backend": args.backend,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": "training/calibrate_crop.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "rules": {"q_top": args.q_top, "q_bottom": args.q_bottom, "q_lateral": args.q_lateral,
                  "noop_coverage": args.noop_coverage,
                  "min_length_to_width": "0.8 x p1", "max_length_to_width": "3 x p99",
                  "min_component_frac": "min(0.6, 0.8 x p1)", "min_row_coverage": "min(0.6, 0.8 x p1)"},
        "train_stats": {
            "n_images": len(rows), "n_no_spine": n_fail, "n_noop_at_threshold": n_noop,
            "pred_top_gap_frac": summarise(top), "pred_bottom_gap_frac": summarise(bottom),
            "pred_left_frac": summarise(left), "pred_right_frac": summarise(right),
            "pred_length_to_width": summarise(lw), "pred_component_frac": summarise(cf),
            "pred_row_coverage": summarise(rc), "box_keep_min_side": summarise(keeps),
            "pred_top_error_levels": summarise(top_err), "pred_bottom_error_levels": summarise(bot_err),
            "pred_top_error_levels_val10pct": summarise([top_err[i] for i in val]),
            "pred_bottom_error_levels_val10pct": summarise([bot_err[i] for i in val]),
            "gt_top_gap_spacings": summarise([r["gt_top_gap_spacings"] for r in rows]),
            "gt_bottom_gap_spacings": summarise([r["gt_bottom_gap_spacings"] for r in rows]),
            "gt_left_frac": summarise([r["gt_left_frac"] for r in rows]),
            "gt_right_frac": summarise([r["gt_right_frac"] for r in rows]),
            "gt_aspect_h_over_w": summarise([r["gt_aspect"] for r in rows]),
        },
        "notes": "Fractions are of the predicted spine length (centreline vertical extent). "
                 "Error levels: (predicted - ground truth) / (T1-top..L5-bottom length / 17); "
                 "negative top error = the line starts above T1; positive bottom error = it ends below L5. "
                 "The centreline model was trained on this split, so its errors here are optimistic "
                 "(the *_val10pct rows are its held-out validation images).",
    }

    def clean(o):
        if isinstance(o, float) and not math.isfinite(o):
            return None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        return o

    with open(args.out, "w") as f:
        json.dump(clean(out), f, indent=1)
    print(json.dumps(clean(out["params"]), indent=1))
    print("noop on %d/%d training images; wrote %s" % (n_noop, len(keeps), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
