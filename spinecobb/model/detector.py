"""Vertebra landmark detector (corner-offset network; see THIRD_PARTY_NOTICES.md), ONNX Runtime backend."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from spinecobb.types import LandmarkResult

from . import codec

WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"
DEFAULT_FILES = {"onnx": "landmark.onnx"}
ENV_VAR = "SPINECOBB_WEIGHTS"


def resolve_weights(weights: Optional[str], backend: str) -> Path:
    """weights arg > $SPINECOBB_WEIGHTS > ROOT/weights/landmark.onnx.

    A directory is accepted and resolved to the backend's default file name inside it.
    """
    if backend not in DEFAULT_FILES:
        raise ValueError(f"backend must be 'onnx', got {backend!r}")
    raw = weights or os.environ.get(ENV_VAR) or str(WEIGHTS_DIR / DEFAULT_FILES[backend])
    path = Path(raw).expanduser()
    if path.is_dir():
        path = path / DEFAULT_FILES[backend]
    if not path.is_file():
        raise FileNotFoundError(f"landmark weights not found: {path}")
    return path


class LandmarkDetector:
    def __init__(
        self,
        weights: Optional[str] = None,
        backend: str = "onnx",
        device: str = "cpu",
        num_threads: Optional[int] = None,
        auto_crop: bool = True,
        level_select: str = "topk",
    ):
        """auto_crop: drop flat (near-constant) border rows/cols before inference.
        Not in the reference; helps on padded images. Coordinates are still returned
        in the original image frame.

        level_select: which 17 heatmap peaks become T1..L5.
          * "topk" (default, = reference): the 17 strongest peaks.
          * "border": decode up to 40 peaks, extend the top-17 run upwards and
            downwards with plausible extra candidates (score > 0.05, spacing
            0.5-1.8x the neighbouring spacing, small lateral offset, <= 3 per
            side) and choose the contiguous run of 17 maximising
            sum(scores) - 0.2 * |bottom_gap - 1.4|, where bottom_gap is the
            distance from the lowest chosen centre to the bottom of the analysed
            (auto-cropped) image in L4-L5 spacings. The 1.4 prior comes from the
            AASCE training labels; it assumes the film is cropped just below the
            pelvis like AASCE and is not valid for e.g. full-length leg films.

        ``predict`` fills ``LandmarkResult.meta`` with numbering diagnostics in
        every mode (they never change the landmarks). "Chain" below is the
        top-17 run plus the plausible extension candidates, sorted top -> bottom.
          level_n_candidates  int, heatmap peaks with score >= 0.1 anywhere.
          level_chain_len     int, length of the chain (17 = no plausible
                              alternative numbering exists).
          level_extra_above   int, chain candidates above the chosen T1.
          level_extra_below   int, chain candidates below the chosen L5.
          level_score_above   float, score of the candidate right above the
                              chosen T1 (0.0 if none) - a strong one often is
                              the real T1 (chosen run starts one level low).
          level_score_below   float, same for the candidate right below L5 - a
                              strong one often is the real L5 (run includes C7).
          level_margin        float, objective of the chosen run minus the best
                              other contiguous run of the chain (topk: score
                              sum; border: score sum with the border prior).
                              If there is no other run, min(score of chosen
                              T1, score of chosen L5). Small = ambiguous
                              numbering; the main flag for the confidence gate.
          level_top_gap       float, chosen T1 centre to top of the analysed
                              image, in T1-T2 spacings.
          level_bottom_gap    float, chosen L5 centre to bottom of the analysed
                              image, in L4-L5 spacings (AASCE train median 1.4).
          level_cut_top       bool, level_top_gap < 0.75 (spine may be cut off
                              at the top, so the topmost vertebra may not be T1).
          level_cut_bottom    bool, level_bottom_gap < 0.75 (likewise at L5).
          level_alt_shift     int, levels by which the other rule's choice
                              differs (border start - topk start in topk mode,
                              topk - border in border mode; +1 = the other rule
                              would drop the top vertebra and add one below).
        """
        if level_select not in codec.LEVEL_SELECT_MODES:
            raise ValueError(f"level_select must be one of {codec.LEVEL_SELECT_MODES}, got {level_select!r}")
        self.level_select = level_select
        self.backend = backend
        self.num_threads = num_threads
        self.auto_crop = auto_crop
        self.device = device
        self.weights_path = resolve_weights(weights, backend)
        # Number of vertebrae whose corners had to be re-sorted on the last call
        # (should be 0; non-zero means the network emitted an odd quadrilateral).
        self.last_corner_fixes = 0
        if backend == "onnx":
            if device != "cpu":
                raise ValueError("onnx backend supports device='cpu' only")
            import onnxruntime as ort

            opts = ort.SessionOptions()
            if num_threads:
                opts.intra_op_num_threads = int(num_threads)
                opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(
                str(self.weights_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._sess.get_inputs()[0].name
            self._output_names = ["hm", "wh", "reg"]
        else:
            raise ValueError(f"backend must be 'onnx', got {backend!r}")

    def forward_raw(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the network on a preprocessed (1,3,1024,512) float32 batch -> (hm, wh, reg)."""
        if self.backend == "onnx":
            hm, wh, reg = self._sess.run(self._output_names, {self._input_name: x})
            return hm, wh, reg
        raise ValueError(f"unsupported backend {self.backend!r}")

    def predict(self, image: np.ndarray) -> LandmarkResult:
        """image: cv2-style uint8 (H,W) grayscale or (H,W,3) BGR, any size."""
        img = codec.to_bgr_uint8(image)
        x0 = y0 = 0
        if self.auto_crop:
            x0, y0, x1, y1 = codec.content_box(img)
            img = img[y0:y1, x0:x1]
        x, orig_hw = codec.preprocess(img)
        hm, wh, reg = self.forward_raw(x)
        cand_l, cand_s, cand_c = codec.decode(hm, wh, reg, orig_hw, k=codec.CAND_K)
        sel, meta = codec.select_levels(cand_s, cand_c, orig_hw, mode=self.level_select)
        if self.level_select == "topk":
            landmarks, scores, _ = codec.decode(hm, wh, reg, orig_hw)  # exactly the reference path
        else:
            landmarks, scores = cand_l[sel], cand_s[sel]
        landmarks, self.last_corner_fixes = codec.canonicalize_corners(landmarks)
        landmarks = landmarks + np.array([x0, y0], dtype=np.float32)
        return LandmarkResult(
            landmarks=landmarks.astype(np.float32),
            scores=scores.astype(np.float32),
            heatmap=np.asarray(hm, dtype=np.float32)[0, 0],
            meta=meta,
        )
