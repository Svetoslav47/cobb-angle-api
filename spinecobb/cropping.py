"""Two-stage framing: crop the X-ray around the spine found by the centreline
model (method 2) so the landmark detector (method 1) sees the framing it was
trained on.

The landmark detector was trained on AASCE images cropped tightly around
T1..L5 and does not cope with other framings (full-body films). The
centreline model is run first on the whole image; from its centreline and
spine-region mask we derive a crop box, the detector runs on the crop, and
the pipeline maps the landmarks back to original pixels.

Every number that defines the target framing is expressed relative to the
*predicted* spine length ``L`` (vertical extent of the centreline, original
pixels) and lives in ``crop_framing.json`` next to this file, written by
a calibration script (training tooling, not part of this release) from the centreline model's own output on the
AASCE *training* images (so it absorbs that model's end biases and must be
re-run when the centreline weights change):

    y0 = top    - top_frac    * L          (image top edge above the line's top)
    y1 = bottom + bottom_frac * L
    x0 = x_min  - left_frac   * L          (x_min/x_max: centreline's lateral extent)
    x1 = x_max  + right_frac  * L

clipped to the image. No crop is applied ("fallback") when the centreline
output is missing or implausible (too short for its width, fragmented mask,
poor row coverage), and none is needed ("noop") when the box keeps nearly
the whole image (the image is already framed like the training data).

NumPy / cv2 only; never imports torch.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np

FRAMING_PATH = Path(__file__).resolve().parent / "crop_framing.json"

Box = Tuple[int, int, int, int]   # x0, y0, x1, y1 (exclusive), original pixels


@dataclass
class CropFraming:
    # target framing, fractions of the predicted spine length
    top_frac: float = 0.06
    bottom_frac: float = 0.09
    left_frac: float = 0.17
    right_frac: float = 0.17
    # no crop when the box keeps at least this fraction of BOTH image sides
    noop_keep: float = 0.9
    # plausibility of the centreline output (fallback to no crop below these)
    min_length_to_width: float = 4.0    # predicted length / median spine-region width
    max_length_to_width: float = 40.0
    min_component_frac: float = 0.6     # largest spine-region component / all region pixels
    min_row_coverage: float = 0.6       # rows with a centreline peak / rows of the component
    min_points: int = 10
    min_length_px: float = 32.0
    meta: Dict[str, Any] = field(default_factory=dict)  # provenance, not used by the code

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CropFraming":
        params = dict(d.get("params", d))
        known = {k: params[k] for k in cls.__dataclass_fields__ if k in params and k != "meta"}
        return cls(**known, meta={k: v for k, v in d.items() if k != "params"})

    @classmethod
    def load(cls, path: Optional[Union[str, Path]] = None) -> "CropFraming":
        p = Path(path) if path else FRAMING_PATH
        with open(p) as f:
            return cls.from_dict(json.load(f))

    def params(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("meta", None)
        return d


@dataclass
class CropDecision:
    status: str                      # "cropped" | "noop" | "fallback" | "disabled"
    box: Optional[Box] = None        # set only when status == "cropped"
    reason: str = ""
    target_box: Optional[Box] = None  # the computed box (before the noop rule), clipped
    geometry: Dict[str, float] = field(default_factory=dict)

    @property
    def applied(self) -> bool:
        return self.status == "cropped" and self.box is not None

    @property
    def fallback(self) -> bool:
        return self.status == "fallback"


# --------------------------------------------------------------------------
def _largest_component(mask: np.ndarray) -> Tuple[np.ndarray, float]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool), 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    return lab == k, float(areas.max() / max(areas.sum(), 1))


def band_width_px(prob: Optional[np.ndarray], image_hw: Tuple[int, int], thr: float = 0.5) -> float:
    """Median horizontal width (original pixels) of the largest spine-region
    component in the centreline network output ``prob`` (2,h,w); NaN if none."""
    if prob is None:
        return float("nan")
    p = np.asarray(prob)
    if p.ndim != 3 or p.shape[0] < 1:
        return float("nan")
    comp, _ = _largest_component(p[0] > thr)
    if comp.sum() < 10:
        return float("nan")
    rows = np.where(comp.any(axis=1))[0]
    widths = []
    for y in rows:
        xs = np.where(comp[y])[0]
        widths.append(float(xs[-1] - xs[0] + 1))
    net_w = p.shape[2]
    return float(np.median(widths)) * float(image_hw[1]) / float(net_w)


def spine_geometry(cl: Any, prob: Optional[np.ndarray], image_hw: Tuple[int, int]) -> Dict[str, float]:
    """Numbers the crop is computed from, all in original pixels.

    ``cl`` is a CenterlineResult (duck-typed: ``points``, ``meta``)."""
    pts = np.asarray(getattr(cl, "points", np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
    meta = dict(getattr(cl, "meta", {}) or {})
    g: Dict[str, float] = {"n_points": float(len(pts)), "image_h": float(image_hw[0]),
                           "image_w": float(image_hw[1])}
    if len(pts) == 0:
        return g
    top, bottom = float(pts[:, 1].min()), float(pts[:, 1].max())
    g.update({"top": top, "bottom": bottom, "length": bottom - top,
              "x_min": float(pts[:, 0].min()), "x_max": float(pts[:, 0].max()),
              "width": band_width_px(prob, image_hw),
              "component_frac": float(meta.get("component_frac", float("nan"))),
              "row_coverage": float(meta.get("row_coverage", float("nan")))})
    w = g["width"]
    g["length_to_width"] = g["length"] / w if math.isfinite(w) and w > 0 else float("nan")
    return g


def _implausible(g: Dict[str, float], fr: CropFraming) -> str:
    """Reason the centreline output must not be trusted for framing ('' = fine)."""
    if g.get("n_points", 0) < fr.min_points or "length" not in g:
        return "the centreline model found no spine"
    if g["length"] < fr.min_length_px:
        return "the centreline is too short (%.0f px)" % g["length"]
    lw = g.get("length_to_width", float("nan"))
    if math.isfinite(lw) and lw < fr.min_length_to_width:
        return "the centreline is too short for the spine width (ratio %.1f)" % lw
    if math.isfinite(lw) and lw > fr.max_length_to_width:
        return "the spine region is implausibly thin (ratio %.1f)" % lw
    cf = g.get("component_frac", float("nan"))
    if math.isfinite(cf) and cf < fr.min_component_frac:
        return "the spine region is fragmented (largest part %.0f%%)" % (100 * cf)
    rc = g.get("row_coverage", float("nan"))
    if math.isfinite(rc) and rc < fr.min_row_coverage:
        return "the centreline is broken (row coverage %.0f%%)" % (100 * rc)
    return ""


def target_box(g: Dict[str, float], fr: CropFraming) -> Box:
    """Crop box from the spine geometry, clipped to the image (exclusive ends)."""
    h, w = int(g["image_h"]), int(g["image_w"])
    L = g["length"]
    x0 = g["x_min"] - fr.left_frac * L
    x1 = g["x_max"] + fr.right_frac * L
    y0 = g["top"] - fr.top_frac * L
    y1 = g["bottom"] + fr.bottom_frac * L
    bx0 = int(max(0, math.floor(x0)))
    by0 = int(max(0, math.floor(y0)))
    bx1 = int(min(w, math.ceil(x1) + 1))
    by1 = int(min(h, math.ceil(y1) + 1))
    return bx0, by0, bx1, by1


PARTIAL_EDGE_FRAC = 0.05   # the spine line ends this close to the image top / bottom: it runs off the image


def partial_spine_reason(decision: Optional["CropDecision"], framing: Optional[CropFraming] = None) -> str:
    """Plain-language review reason when only part of the spine seems to be in
    the image ('' otherwise): the second method's spine line is too short for
    the width of the spine (fewer vertebrae than T1..L5 in view, e.g. a lumbar
    film or a close-up), and says which image edge it runs off, if any."""
    if decision is None or not decision.fallback:
        return ""
    g = decision.geometry or {}
    fr = framing or CropFraming()
    lw = g.get("length_to_width", float("nan"))
    if not (isinstance(lw, float) and math.isfinite(lw) and lw < fr.min_length_to_width):
        return ""
    h = float(g.get("image_h", 0.0))
    top, bottom = float(g.get("top", float("nan"))), float(g.get("bottom", float("nan")))
    edges = []
    if h > 0 and math.isfinite(top) and top <= PARTIAL_EDGE_FRAC * h:
        edges.append("top")
    if h > 0 and math.isfinite(bottom) and bottom >= (1.0 - PARTIAL_EDGE_FRAC) * h:
        edges.append("bottom")
    if edges:
        return ("only part of the spine is visible: it runs off the %s edge%s of the image, so a curve "
                "may be missing or its vertebrae misnamed" % (" and ".join(edges), "s" if len(edges) > 1 else ""))
    return ("the spine could be traced over a short stretch only; part of it may be hidden or outside the "
            "image, so a curve may be missing or its vertebrae misnamed")


def plan_crop(cl: Any, prob: Optional[np.ndarray], image_hw: Tuple[int, int],
              framing: Optional[CropFraming] = None) -> CropDecision:
    fr = framing or CropFraming.load()
    if cl is None:
        return CropDecision(status="fallback", reason="no centreline result")
    g = spine_geometry(cl, prob, image_hw)
    why = _implausible(g, fr)
    if why:
        return CropDecision(status="fallback", reason=why, geometry=g)
    box = target_box(g, fr)
    bx0, by0, bx1, by1 = box
    h, w = int(image_hw[0]), int(image_hw[1])
    if bx1 - bx0 < 16 or by1 - by0 < 16:
        return CropDecision(status="fallback", reason="crop box degenerate", target_box=box, geometry=g)
    keep_w, keep_h = (bx1 - bx0) / float(w), (by1 - by0) / float(h)
    g["keep_w"], g["keep_h"] = keep_w, keep_h
    if keep_w >= fr.noop_keep and keep_h >= fr.noop_keep:
        return CropDecision(status="noop", reason="image already framed like the training data",
                            target_box=box, geometry=g)
    return CropDecision(status="cropped", box=box, target_box=box, geometry=g)


def crop_image(image: np.ndarray, box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.ascontiguousarray(image[y0:y1, x0:x1])


def to_original(landmarks: np.ndarray, box: Optional[Box]) -> np.ndarray:
    """Landmarks predicted on the crop -> original pixels."""
    lm = np.asarray(landmarks, dtype=np.float32)
    if box is None or lm.size == 0:
        return lm
    return (lm + np.array([box[0], box[1]], dtype=np.float32)).astype(np.float32)
