"""CenterlineEstimator: spine centreline -> upper/lower curve angles.

Second, independent measurement for cross-checking the landmark detector.
Importing this module never imports torch; backend="onnx" needs only
onnxruntime + NumPy/SciPy/cv2.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from . import codec
from .curves import (DEFAULT_BOUNDARY_FRAC, DEFAULT_MIN_CURVE_DEG, DEFAULT_PROMINENCE_DEG,
                     DEFAULT_WINDOW_FRAC, CenterlineResult, measure_centerline)

WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"
DEFAULT_FILES = {"onnx": "centerline.onnx"}
ENV_VAR = "SPINECOBB_CENTERLINE_WEIGHTS"


def resolve_weights(weights: Optional[str], backend: str) -> Path:
    """weights arg > $SPINECOBB_CENTERLINE_WEIGHTS > ROOT/weights/centerline.onnx.

    A directory resolves to the backend's default file name inside it.
    """
    if backend not in DEFAULT_FILES:
        raise ValueError(f"backend must be 'onnx', got {backend!r}")
    raw = weights or os.environ.get(ENV_VAR) or str(WEIGHTS_DIR / DEFAULT_FILES[backend])
    path = Path(raw).expanduser()
    if path.is_dir():
        path = path / DEFAULT_FILES[backend]
    if not path.is_file():
        raise FileNotFoundError(f"centreline weights not found: {path}")
    return path


def result_from_prob(prob: np.ndarray, orig_hw: Tuple[int, int],
                     min_curve_deg: float = DEFAULT_MIN_CURVE_DEG,
                     prominence_deg: float = DEFAULT_PROMINENCE_DEG,
                     window_frac: float = DEFAULT_WINDOW_FRAC,
                     boundary_frac: float = DEFAULT_BOUNDARY_FRAC) -> CenterlineResult:
    """(2,512,256) network probabilities -> CenterlineResult in original pixels."""
    pts_net, diag = codec.decode(prob)
    meta = {k: float(v) for k, v in diag.items()}
    if pts_net is None:
        meta["ok"] = 0.0
        return CenterlineResult(points=np.zeros((0, 2), np.float32), quality=0.0, meta=meta)
    pts = codec.to_orig(pts_net, orig_hw)
    curves, upper, lower, cdiag = measure_centerline(
        pts, min_curve_deg=min_curve_deg, prominence_deg=prominence_deg,
        window_frac=window_frac, boundary_frac=boundary_frac)
    meta.update(cdiag)
    meta["ok"] = 1.0
    return CenterlineResult(points=pts.astype(np.float32), curves=curves, upper=upper, lower=lower,
                            quality=codec.quality_score(diag), meta=meta)


class CenterlineEstimator:
    def __init__(self, weights: Optional[str] = None, backend: str = "onnx", device: str = "cpu",
                 num_threads: Optional[int] = None):
        self.backend = backend
        self.device = device
        self.weights_path = resolve_weights(weights, backend)
        self.last_prob: Optional[np.ndarray] = None  # (2,512,256) of the last call, for overlays
        if backend == "onnx":
            if device != "cpu":
                raise ValueError("onnx backend supports device='cpu' only")
            import onnxruntime as ort

            opts = ort.SessionOptions()
            if num_threads:
                opts.intra_op_num_threads = int(num_threads)
                opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(str(self.weights_path), sess_options=opts,
                                              providers=["CPUExecutionProvider"])
            self._input_name = self._sess.get_inputs()[0].name
        else:
            raise ValueError(f"backend must be 'onnx', got {backend!r}")

    def forward_raw(self, x: np.ndarray) -> np.ndarray:
        """(B,1,512,256) float32 -> (B,2,512,256) probabilities."""
        if self.backend == "onnx":
            return self._sess.run(None, {self._input_name: x})[0]
        raise ValueError(f"unsupported backend {self.backend!r}")

    def predict(self, image: np.ndarray) -> CenterlineResult:
        """image: cv2-style uint8 (H,W) grayscale or (H,W,3) BGR, any size."""
        x, hw = codec.preprocess(image)
        prob = np.asarray(self.forward_raw(x), dtype=np.float32)[0]
        self.last_prob = prob
        return result_from_prob(prob, hw)
