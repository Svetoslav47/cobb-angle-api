"""PyTorch back ends for the served detector and centreline estimator.

The served package (``spinecobb``) runs ONNX only. For evaluation on a GPU
(CUDA or Apple MPS) or of a PyTorch checkpoint before export, these classes
keep the served pre- and post-processing and replace only the network call.

    det = make_landmark_detector("model.pth", device="mps")      # or an .onnx file
    est = make_centerline_estimator("centerline_best.pth", device="cpu")
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from spinecobb.centerline.estimator import CenterlineEstimator
from spinecobb.model.detector import LandmarkDetector
from spinecobb.model import codec as lm_codec


def _torch_device(device: str) -> str:
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return device


class TorchLandmarkDetector(LandmarkDetector):
    """``LandmarkDetector`` with a PyTorch network (``.pth`` state dict)."""

    def __init__(self, weights: str, device: str = "cpu", num_threads: Optional[int] = None,
                 auto_crop: bool = True, level_select: str = "topk"):
        import torch

        from .landmark_net import load_spinenet

        if level_select not in lm_codec.LEVEL_SELECT_MODES:
            raise ValueError("level_select must be one of %s" % (lm_codec.LEVEL_SELECT_MODES,))
        self.level_select = level_select
        self.backend = "torch"
        self.num_threads = num_threads
        self.auto_crop = auto_crop
        self.device = _torch_device(device)
        self.weights_path = Path(weights)
        self.last_corner_fixes = 0
        if num_threads:
            torch.set_num_threads(int(num_threads))
        self._torch = torch
        self._model = load_spinenet(str(self.weights_path), device=self.device)

    def forward_raw(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        torch = self._torch
        with torch.inference_mode():
            hm, wh, reg = self._model(torch.from_numpy(x).to(self.device))
            return hm.float().cpu().numpy(), wh.float().cpu().numpy(), reg.float().cpu().numpy()


class TorchCenterlineEstimator(CenterlineEstimator):
    """``CenterlineEstimator`` with a PyTorch network (``centerline_best.pth``)."""

    def __init__(self, weights: str, device: str = "cpu", num_threads: Optional[int] = None):
        import torch

        from .centerline_net import load_centerline_net

        self.backend = "torch"
        self.device = _torch_device(device)
        self.weights_path = Path(weights)
        self.last_prob = None
        if num_threads:
            torch.set_num_threads(int(num_threads))
        self._torch = torch
        self._model = load_centerline_net(str(self.weights_path), device=self.device)

    def forward_raw(self, x: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            return torch.sigmoid(self._model(torch.from_numpy(x).to(self.device))).float().cpu().numpy()


def make_landmark_detector(weights: Optional[str], device: str = "cpu",
                           num_threads: Optional[int] = None) -> LandmarkDetector:
    """An ONNX file (or None = the served default) runs on ONNX Runtime; a .pth on PyTorch."""
    if weights and str(weights).endswith((".pth", ".pt")):
        return TorchLandmarkDetector(str(weights), device=device, num_threads=num_threads)
    return LandmarkDetector(weights=weights, backend="onnx", device="cpu", num_threads=num_threads)


def make_centerline_estimator(weights: Optional[str], device: str = "cpu",
                              num_threads: Optional[int] = None) -> CenterlineEstimator:
    if weights and str(weights).endswith((".pth", ".pt")):
        return TorchCenterlineEstimator(str(weights), device=device, num_threads=num_threads)
    return CenterlineEstimator(weights=weights, backend="onnx", device="cpu", num_threads=num_threads)
