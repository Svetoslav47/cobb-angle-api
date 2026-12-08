#!/usr/bin/env python
"""Smoke check: the five ONNX models load (three of them vote as a committee), and one synthetic grey image and one
synthetic colour photo of a film go through the pipeline.

Starts no server. Run from the repository root:  python scripts/smoke.py
Exit code 0 on success.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from spinecobb.centerline import CenterlineEstimator  # noqa: E402
from spinecobb.model import LandmarkDetector  # noqa: E402
from spinecobb.pipeline import (CobbPipeline, default_landmark_weights,  # noqa: E402
                                default_photo_landmark_weights)


def main() -> int:
    t0 = time.perf_counter()
    det = LandmarkDetector(weights=default_landmark_weights())
    cl = CenterlineEstimator()
    photo_w = default_photo_landmark_weights()
    if not photo_w:
        print("FAIL: photo corner model not found (weights/landmark_photo.onnx or $SPINECOBB_PHOTO_WEIGHTS)")
        return 1
    photo_det = LandmarkDetector(weights=photo_w)
    print(f"landmark model:   {det.weights_path.name}")
    print(f"photo model:      {photo_det.weights_path.name}")
    print(f"centreline model: {cl.weights_path.name}")
    print(f"models loaded in {time.perf_counter() - t0:.1f} s")

    rng = np.random.default_rng(0)
    img = np.linspace(40, 200, 2048)[:, None] * np.ones((1, 800)) + rng.normal(0, 8, (2048, 800))
    img = np.clip(img, 0, 255).astype(np.uint8)

    pl = CobbPipeline(detector=det, centerline=cl, tta=True, photo_detector=photo_det, committee=True)
    st = pl.committee_status()
    print(f"committee:        {', '.join(st['members'])}; photos: {', '.join(st['photo_members'])}")
    if st["missing"] or len(st["members"]) != 3 or len(st["photo_members"]) != 3:
        print(f"FAIL: committee members missing: {st['missing']}")
        return 1
    t1 = time.perf_counter()
    payload = pl.to_json(pl.measure(img))
    dt = time.perf_counter() - t1
    up, lo = payload["upper_curve"], payload["lower_curve"]
    print(f"synthetic image {img.shape[1]}x{img.shape[0]} measured in {dt:.1f} s "
          f"({payload['model']['tta_passes']} passes)")
    print(f"upper={up and up['angle_deg']} lower={lo and lo['angle_deg']} "
          f"flagged={payload['confidence']['flagged']} (a synthetic image is expected to be flagged)")
    required = {"upper_curve", "lower_curve", "confidence", "vertebrae", "image", "second_opinion", "reported_curves"}
    print(f"confidence level={payload['confidence']['level']} members={payload['confidence']['members']}")
    sr = pl.severe_rule_status()
    print(f"angle source:     films {pl.angle_source['standard']}, photos {pl.angle_source['photo']}; "
          f"large-curve rule films {'on' if sr['standard']['enabled'] else 'off'}, "
          f"photos {'on' if sr['photo']['enabled'] else 'off'}; this image: "
          f"{payload['reported_curves']['angle_source']}, rule fired {payload['confidence']['severe_rule']}")
    print(f"per-curve level:  {payload['confidence']['curve_level']}; "
          f"large curve suspected {payload['confidence']['large_curve_suspected']}")
    if payload["confidence"]["members"] is None:
        print("FAIL: the committee did not run")
        return 1
    missing = required - set(payload)
    if missing:
        print(f"FAIL: missing keys {sorted(missing)}")
        return 1
    if payload.get("rectified") is not None:
        print("FAIL: a grey image must not be treated as a photo")
        return 1

    # a colour "photo": the grey image on a bright, tilted panel with a colour cast
    import cv2

    film = cv2.resize(img, (400, 1024))
    canvas = np.full((1400, 1000, 3), 235, np.uint8)
    src = np.float32([[0, 0], [399, 0], [399, 1023], [0, 1023]])
    dst = np.float32([[290, 150], [700, 180], [680, 1250], [260, 1230]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(cv2.cvtColor(film, cv2.COLOR_GRAY2BGR), H, (1000, 1400))
    mask = cv2.warpPerspective(np.ones(film.shape, np.uint8), H, (1000, 1400)) > 0
    canvas[mask] = warped[mask]
    canvas[..., 0] = np.clip(canvas[..., 0].astype(int) + 10, 0, 255)
    t2 = time.perf_counter()
    photo = pl.to_json(pl.measure(canvas))
    print(f"synthetic photo {canvas.shape[1]}x{canvas.shape[0]} measured in {time.perf_counter() - t2:.1f} s, "
          f"rectified={photo.get('rectified')}")
    if not (photo.get("rectified") or {}).get("applied"):
        print("FAIL: the synthetic photo was not rectified")
        return 1
    print(f"photo angle source: {photo['reported_curves']['angle_source']}; "
          f"rule fired {photo['confidence']['severe_rule']}; per-curve level {photo['confidence']['curve_level']}")
    if photo["reported_curves"]["angle_source"] != pl.angle_source["photo"]:
        print("FAIL: the photo did not use the photo path's angle source")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
