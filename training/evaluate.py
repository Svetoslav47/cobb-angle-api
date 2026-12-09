#!/usr/bin/env python
"""Run the served measurement pipeline over a labelled dataset x conditions grid.

Writes one JSON line per (image, condition) to <out-root>/<name>/records.jsonl
and the run settings to <out-root>/<name>/run.json. Resumable: records already
in the file are skipped, so an interrupted run continues where it stopped.

The pipeline is the served one (spinecobb.pipeline.CobbPipeline): photo
detection and film finder, method 2 (centreline) on the whole image, crop,
method 1 (corner model, six augmented passes) on the crop, cross-check, review
flag. Without --committee only the path's primary corner model runs (as with
SPINECOBB_COMMITTEE=0); with it, the served three-model committee, angle source
and large-curve rule (spinecobb/committee.json), and every record carries the
member angles needed by training/fit_committee_thresholds.py.

Weights: an .onnx file runs on ONNX Runtime (CPU); a .pth checkpoint runs on
PyTorch on --device. Defaults are the served files in weights/.

Datasets: aasce_test (118 with good labels; 'half' = tune / validate),
test98 (98 full-length films; the 27 held-out ones are listed in
aasce_test98/holdout_ids.txt), aasce_train, spinal_ai2024_test, and the
derived benchmarks photo_bench, small_bench, extreme_bench ('half' = dev /
heldout). See HANDOFF.md, "Data".

  python training/evaluate.py --name clean_new --dataset aasce_test --data-root <data> \
      --weights <landmark.onnx> --conditions clean --committee
  python training/evaluate.py --name films27_new --dataset test98 --ids @<data>/aasce_test98/holdout_ids.txt ...
  python training/evaluate.py --name photo_new --dataset photo_bench --photo-weights <landmark_photo.onnx> ...
  python training/evaluate.py --name small_forced --dataset small_bench --force-photo ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobbtrain.paths import default_runs_root, rel_or_abs, set_data_root, setup_sys_path  # noqa: E402

setup_sys_path()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from cobbtrain.evaluation import (apply_condition, centerline_dict, cobb_dict, condition_seed,  # noqa: E402
                                  crop_dict, expand_conditions, extreme_bench_half, landmark_alignment, load_dataset,
                                  parse_condition, read_records, split_half, stable_subset, to_json_line)
from spinecobb.geometry import measure_curves  # noqa: E402


def _r(a, nd=2):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def build_record(sample, cond, image, gt_lm, result, ds_name, args, angles_csv):
    h, w = result.image_shape
    fused = np.asarray(result.landmarks.landmarks, dtype=np.float64)
    rect = getattr(result, "rectify", None) or {}
    photo = None
    if ds_name == "photo_bench":
        from cobbtrain.evaluation import photo_bench_case
        photo = photo_bench_case(sample.id)
    if rect.get("applied") and gt_lm.shape[0]:
        # the result is in rectified-image pixels: map the photo labels there (alignment only)
        from cobbtrain.photo_sim import apply_h
        gt_lm = apply_h(np.asarray(rect["H"], np.float64), gt_lm)
    if photo is not None:
        # ground truth = the film-plane labels (what a therapist measures on the film)
        film_lm = np.asarray(photo["film_landmarks"], np.float64)
        gt_cobb = measure_curves(film_lm, image_height=int(photo["film_hw"][0]))
    else:
        gt_cobb = measure_curves(gt_lm, image_height=h)
    pred = cobb_dict(result.cobb, fused)
    passes_lm = [np.asarray(p.landmarks, dtype=np.float64) for p in result.passes]
    per_pass = []
    for p in passes_lm:
        c = measure_curves(p, image_height=h)
        per_pass.append({"upper": None if c.upper is None else round(float(c.upper.angle_deg), 3),
                         "lower": None if c.lower is None else round(float(c.lower.angle_deg), 3),
                         "n_vertebrae": int(p.shape[0])})
    kind, sev = parse_condition(cond)
    conf = result.confidence
    if fused.shape[0] and gt_lm.shape[0]:
        align = landmark_alignment(fused, gt_lm)
    else:
        align = {"raw_px": float("nan"), "shift": 0}
    return {
        "id": sample.id, "dataset": ds_name, "condition": cond, "kind": kind or "clean", "severity": sev,
        "seed": condition_seed(sample.id) if kind else None, "half": photo["half"] if photo is not None else (
            small_half(sample.id) if ds_name == "small_bench" else
            extreme_bench_half(sample.id) if ds_name == "extreme_bench" else split_half(sample.id)),
        "photo": None if photo is None else {"severity": photo["severity"], "scene": photo["meta"]["scene"],
                                             "source": photo["source"], "source_id": photo["source_id"],
                                             "quarter_turn": photo["meta"]["quarter_turn"],
                                             "roll_deg": photo["meta"]["roll_deg"], "tilt_deg": photo["meta"]["tilt_deg"]},
        "rectify": {k: v for k, v in rect.items() if k not in ("H", "quad")},
        "weights": args.weights or "default", "backend": args.backend, "tta": not args.no_tta,
        "image_hw": [int(h), int(w)], "image_path": rel_or_abs(sample.image_path),
        "pred": pred,
        "gt": dict(cobb_dict(gt_cobb, film_lm if photo is not None else gt_lm), aasce_formula=[round(float(a), 3) for a in gt_cobb.aasce_angles],
                   aasce_csv=angles_csv),
        "confidence": {"flagged": bool(conf.flagged), "score": float(conf.score),
                       "reasons": list(conf.reasons), "details": {k: float(v) for k, v in conf.details.items()}},
        "passes": {"names": list(result.pass_names), "per_pass": per_pass},
        "landmarks": align,
        "timings_ms": {k: round(float(v), 1) for k, v in result.timings_ms.items()},
        # two-stage pipeline (absent in phase-1 records)
        "pipeline": {"centerline": not args.no_centerline, "crop": not (args.no_crop or args.no_centerline),
                     "centerline_weights": None if args.no_centerline else (args.centerline_weights or "default"),
                     "centerline_backend": None if args.no_centerline else args.centerline_backend,
                     "crop_framing": args.crop_framing or "default"},
        "second_opinion": centerline_dict(getattr(result, "centerline", None)),
        "committee": getattr(result, "committee", None) or {},
        "crosscheck": {k: float(v) for k, v in (getattr(result, "crosscheck", None) or {}).items()},
        "crop": crop_dict(getattr(result, "crop", None)),
        "straighten": {k: (float(v) if isinstance(v, (int, float, bool, np.number)) else v)
                       for k, v in (getattr(result, "straighten", None) or {}).items()},
        "level_meta": {k: (float(v) if isinstance(v, (int, float, bool, np.number)) else v)
                       for k, v in (getattr(result.landmarks, "meta", None) or {}).items()},
        # raw arrays: enough to re-run geometry, the gate (spinecobb.confidence.assess) and overlays offline
        "raw": {"fused": _r(fused), "fused_scores": _r(result.landmarks.scores, 4),
                "passes": [_r(p) for p in passes_lm],
                "pass_scores": [_r(p.scores, 4) for p in result.passes],
                "gt": _r(gt_lm),
                "centerline": _r(centerline_points(getattr(result, "centerline", None)), 1)},
    }


def small_half(cid):
    from cobbtrain.evaluation import small_bench_case
    c = small_bench_case(cid)
    return c["half"] if c else None


def centerline_points(cl):
    from spinecobb.pipeline import centerline_points_json
    return centerline_points_json(cl)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output folder under --out-root")
    ap.add_argument("--dataset", default="aasce_test", choices=["aasce_test", "test98", "aasce_train", "spinal_ai2024_test",
                                                       "extreme_bench", "photo_bench", "small_bench"])
    ap.add_argument("--data-root", default=None, help="data folder (default $SPINECOBB_DATA or ../cobb-angle-data)")
    ap.add_argument("--weights", default=None, help="primary corner model for films, .onnx or .pth "
                                                    "(default: $SPINECOBB_WEIGHTS or weights/landmark.onnx)")
    ap.add_argument("--photo-weights", default=None,
                    help="primary corner model of the photo path (default: weights/landmark_photo.onnx)")
    ap.add_argument("--centerline-weights", default=None,
                    help="centreline model, .onnx or .pth (default: weights/centerline.onnx)")
    ap.add_argument("--crop-framing", default=None,
                    help="crop framing JSON (default: spinecobb/crop_framing.json; re-calibrate with "
                         "training/calibrate_crop.py when the centreline weights change)")
    ap.add_argument("--no-crop", action="store_true", help="run method 1 on the whole image")
    ap.add_argument("--no-centerline", action="store_true",
                    help="disable method 2 (and therefore the crop and the cross-check)")
    ap.add_argument("--device", default="cpu", help="for .pth weights: cpu | mps | cuda | auto")
    ap.add_argument("--num-threads", type=int, default=None)
    ap.add_argument("--conditions", default="clean",
                    help="comma list: all | degraded | clean | <kind> | <kind>@<severity> (default clean)")
    ap.add_argument("--limit", type=int, default=0, help="first N images only (0 = all)")
    ap.add_argument("--ids", default=None,
                    help="only these image ids: comma list, or @file with one id per line")
    ap.add_argument("--degraded-subset", type=int, default=0,
                    help="run degraded conditions only on a fixed hashed subset of N images (0 = all)")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--straighten", action="store_true",
                    help="experimental (off in the service): straighten-then-detect for severe curves")
    ap.add_argument("--straighten-min-deg", type=float, default=50.0)
    ap.add_argument("--straighten-level-select", default="topk", choices=["topk", "border"])
    ap.add_argument("--straighten-refine", action="store_true")
    ap.add_argument("--no-rectify", action="store_true", help="no photo path at all (as SPINECOBB_RECTIFY=0)")
    ap.add_argument("--standard-photo-gate", action="store_true",
                    help="judge rectified photos with the standard review thresholds instead of "
                         "spinecobb/photo_gate.json (the default)")
    ap.add_argument("--rect-set", action="append", default=[],
                    help="override a spinecobb.rectify module setting, e.g. SPINE_ROTATIONS=1 (repeatable)")
    ap.add_argument("--committee", action="store_true",
                    help="the served committee: extra corner models on the same crop (see --committee-weights)")
    ap.add_argument("--committee-weights", default=None,
                    help="comma list of the extra film members (default: weights/landmark_alt.onnx,"
                         "weights/landmark_upstream.onnx)")
    ap.add_argument("--committee-photo-weights", default=None,
                    help="comma list of the extra photo members (default: weights/landmark_alt.onnx,"
                         "weights/landmark.onnx)")
    ap.add_argument("--angle-source", default=None, choices=["primary", "committee"],
                    help="override spinecobb/committee.json for both paths")
    ap.add_argument("--force-photo", action="store_true",
                    help="every image takes the photo path (the served photo=always)")
    ap.add_argument("--out-root", default=None, help="default <runs>/eval")
    args = ap.parse_args(argv)
    set_data_root(args.data_root)
    if args.out_root is None:
        args.out_root = os.path.join(default_runs_root(), "eval")
    w = args.weights or ""
    args.backend = "torch" if w.endswith((".pth", ".pt")) else "onnx"
    args.rectify = not args.no_rectify
    cw = args.centerline_weights or ""
    args.centerline_backend = "torch" if cw.endswith((".pth", ".pt")) else "onnx"

    if args.rect_set:
        import spinecobb.rectify as _rmod
        for kv in args.rect_set:
            k, v = kv.split("=", 1)
            old = getattr(_rmod, k)
            setattr(_rmod, k, type(old)(float(v)) if not isinstance(old, bool) else v.strip().lower() in ("1", "true", "yes"))
    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    rec_path = os.path.join(out_dir, "records.jsonl")
    conds = expand_conditions(args.conditions)
    samples = load_dataset(args.dataset)
    if args.ids:
        if args.ids.startswith("@"):
            with open(args.ids[1:]) as f:
                want = {ln.strip() for ln in f if ln.strip()}
        else:
            want = {t.strip() for t in args.ids.split(",") if t.strip()}
        samples = [s for s in samples if s.id in want]
    if args.limit:
        samples = samples[:args.limit]
    deg_ids = set(stable_subset([s.id for s in samples], args.degraded_subset))

    run_info = {"name": args.name, "dataset": args.dataset, "weights": args.weights, "backend": args.backend,
                "device": args.device, "tta": not args.no_tta,
                "centerline": not args.no_centerline, "crop": not (args.no_crop or args.no_centerline),
                "centerline_weights": None if args.no_centerline else args.centerline_weights,
                "centerline_backend": None if args.no_centerline else args.centerline_backend,
                "crop_framing": args.crop_framing,
                "straighten": bool(args.straighten), "straighten_min_deg": args.straighten_min_deg,
                "straighten_level_select": args.straighten_level_select,
                "straighten_refine": bool(args.straighten_refine), "rectify": bool(args.rectify),
                "photo_weights": args.photo_weights, "force_photo": bool(args.force_photo),
                "committee": bool(args.committee), "committee_weights": args.committee_weights,
                "committee_photo_weights": args.committee_photo_weights, "angle_source": args.angle_source,
                "rect_set": list(args.rect_set), "photo_gate": not args.standard_photo_gate,
                "conditions": conds, "n_images": len(samples),
                "degraded_subset": args.degraded_subset, "n_degraded_images": len(deg_ids),
                "degraded_ids": sorted(deg_ids), "argv": sys.argv[1:]}
    run_path = os.path.join(out_dir, "run.json")
    if os.path.exists(run_path):
        old = json.load(open(run_path))
        new_keys = ("centerline", "crop", "centerline_weights", "centerline_backend", "crop_framing")
        for k in ("dataset", "weights", "backend", "tta") + new_keys:
            if k in new_keys and k not in old:   # run.json written before these settings existed
                if run_info[k] not in (False, None):
                    print("refusing to resume a phase-1 run with the two-stage pipeline; use a new --name",
                          file=sys.stderr)
                    return 2
                continue
            if old.get(k) != run_info[k]:
                print("refusing to resume: %s differs from the existing run (%r vs %r); use a new --name"
                      % (k, old.get(k), run_info[k]), file=sys.stderr)
                return 2
    with open(run_path, "w") as f:
        json.dump(run_info, f, indent=1)

    done = {(r["id"], r["condition"]) for r in read_records(rec_path)}
    # drop a torn last line so appends stay valid JSONL
    if os.path.exists(rec_path):
        with open(rec_path, "rb+") as f:
            data = f.read()
            if data and not data.endswith(b"\n"):
                cut = data.rfind(b"\n") + 1
                f.seek(cut)
                f.truncate()

    todo = []
    for s in samples:
        cs = [c for c in conds if (c == "clean" or s.id in deg_ids) and (s.id, c) not in done]
        if cs:
            todo.append((s, cs))
    total = sum(len(cs) for _, cs in todo)
    print("%s: %d images, %d conditions, %d records done, %d to run -> %s"
          % (args.name, len(samples), len(conds), len(done), total, rec_path), flush=True)
    if not total:
        return 0

    import spinecobb.pipeline as _P
    from cobbtrain.torch_models import make_centerline_estimator, make_landmark_detector
    from spinecobb.pipeline import CobbPipeline

    cache = {}

    def _det(path):
        key = str(path)
        if key not in cache:
            cache[key] = make_landmark_detector(key if path else None, device=args.device,
                                                num_threads=args.num_threads)
        return cache[key]

    det = _det(args.weights)
    cl = None
    if not args.no_centerline:
        cl = make_centerline_estimator(args.centerline_weights, device=args.device, num_threads=args.num_threads)
    comm_kw = {}
    if args.committee:
        film = args.committee_weights.split(",") if args.committee_weights else [str(p) for p in _P.COMMITTEE_EXTRA]
        photo = (args.committee_photo_weights.split(",") if args.committee_photo_weights
                 else [str(p) for p in _P.COMMITTEE_PHOTO_EXTRA])
        comm_kw = {"committee": True, "committee_members": [_det(w) for w in film if w],
                   "committee_photo_members": [_det(w) for w in photo if w]}
    else:
        comm_kw = {"committee": False}
    photo_kw = {"rectify": args.rectify}
    if args.rectify and args.photo_weights:
        photo_kw["photo_detector"] = _det(args.photo_weights)
    pipe = CobbPipeline(detector=det, tta=not args.no_tta, centerline=cl, **comm_kw,
                        use_centerline=not args.no_centerline, crop=not args.no_crop,
                        crop_framing=args.crop_framing, straighten=args.straighten,
                        straighten_min_deg=args.straighten_min_deg,
                        straighten_level_select=args.straighten_level_select,
                        straighten_refine=args.straighten_refine, photo_gate=not args.standard_photo_gate,
                        angle_source=args.angle_source, **photo_kw)

    t0 = time.time()
    k = 0
    with open(rec_path, "a") as out:
        for s, cs in todo:
            # phone photos are colour JPEGs, decoded like the service does (BGR)
            image = cv2.imread(s.image_path, cv2.IMREAD_COLOR if args.dataset == "photo_bench"
                               else cv2.IMREAD_GRAYSCALE)
            if image is None:
                print("cannot read %s" % s.image_path, file=sys.stderr)
                continue
            csv_angles = [round(float(a), 3) for a in s.angles] if np.all(np.isfinite(s.angles)) else None
            for c in cs:
                img, gt_lm = apply_condition(image, s.landmarks, c, s.id)
                # --force-photo: the served photo=always mode (CobbPipeline.measure(photo_mode=...))
                res = pipe.measure(img, photo_mode="always") if args.force_photo else pipe.measure(img)
                rec = build_record(s, c, img, np.asarray(gt_lm, np.float64), res, args.dataset, args, csv_angles)
                out.write(to_json_line(rec) + "\n")
                out.flush()
                k += 1
                if k % 20 == 0 or k == total:
                    el = time.time() - t0
                    print("  %d/%d  %.2f s/record  eta %.1f min" % (k, total, el / k, el / k * (total - k) / 60),
                          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
