#!/usr/bin/env python
"""Smoke check: both ONNX models load and one synthetic image goes through the pipeline.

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
from spinecobb.pipeline import CobbPipeline, default_landmark_weights  # noqa: E402


def main() -> int:
    t0 = time.perf_counter()
    det = LandmarkDetector(weights=default_landmark_weights())
    cl = CenterlineEstimator()
    print(f"landmark model:   {det.weights_path.name}")
    print(f"centreline model: {cl.weights_path.name}")
    print(f"models loaded in {time.perf_counter() - t0:.1f} s")

    rng = np.random.default_rng(0)
    img = np.linspace(40, 200, 2048)[:, None] * np.ones((1, 800)) + rng.normal(0, 8, (2048, 800))
    img = np.clip(img, 0, 255).astype(np.uint8)

    pl = CobbPipeline(detector=det, centerline=cl, tta=True)
    t1 = time.perf_counter()
    payload = pl.to_json(pl.measure(img))
    dt = time.perf_counter() - t1
    up, lo = payload["upper_curve"], payload["lower_curve"]
    print(f"synthetic image {img.shape[1]}x{img.shape[0]} measured in {dt:.1f} s "
          f"({payload['model']['tta_passes']} passes)")
    print(f"upper={up and up['angle_deg']} lower={lo and lo['angle_deg']} "
          f"flagged={payload['confidence']['flagged']} (a synthetic image is expected to be flagged)")
    required = {"upper_curve", "lower_curve", "confidence", "vertebrae", "image", "second_opinion"}
    missing = required - set(payload)
    if missing:
        print(f"FAIL: missing keys {sorted(missing)}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
