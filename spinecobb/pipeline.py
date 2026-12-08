"""Measurement pipeline: centreline + crop + detector + TTA + Cobb + cross-check + confidence.

    pipe = CobbPipeline()                 # lazily builds the models
    result = pipe.measure(image)          # cv2-style uint8 (H,W) or (H,W,3)
    payload = pipe.to_json(result)        # JSON-safe dict for the API

Steps of ``measure``:
  1. method 2 (``spinecobb.centerline.CenterlineEstimator``) on the whole image;
  2. crop box from its centreline and spine region (``spinecobb.cropping``),
     falling back to the whole image when its output is implausible;
  3. method 1 (``spinecobb.model.LandmarkDetector``) on the crop with
     test-time augmentation, landmarks mapped back to original pixels;
  4. Cobb angles from method 1's landmarks (these are the reported numbers and
     lines), method 2's angles as a second opinion, and the confidence gate
     with the cross-check between the two.

Any object with ``predict(image) -> LandmarkResult`` works as a detector and
any object with ``predict(image) -> CenterlineResult`` as a centreline model.
``use_centerline=False`` gives the method-1-only pipeline; ``crop=False``
keeps method 2 as a second opinion but runs method 1 on the whole image.
"""
from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .confidence import Confidence, ConfidenceConfig, assess, crosscheck_details
from .cropping import CropDecision, CropFraming, crop_image, plan_crop, to_original
from .geometry import endplate_tilts, measure_curves
from .types import BL, BR, TL, TR, VERTEBRA_NAMES, CobbResult, Curve, LandmarkResult

DEFAULT_MODEL_NAME = "vld-resnet34"
# Landmark weights the service uses unless $SPINECOBB_WEIGHTS (or an explicit
# path) says otherwise.
DEFAULT_LANDMARK_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "landmark.onnx"


def default_landmark_weights() -> "str | None":
    """$SPINECOBB_WEIGHTS wins; else the pipeline default if it exists; else
    None (the detector's own default)."""
    env = os.environ.get("SPINECOBB_WEIGHTS")
    if env:
        return env
    return str(DEFAULT_LANDMARK_WEIGHTS) if DEFAULT_LANDMARK_WEIGHTS.is_file() else None
# Landmark weights for rectified phone photos ($SPINECOBB_PHOTO_WEIGHTS wins;
# "none" disables). Used only when the rectifier was applied.
DEFAULT_PHOTO_LANDMARK_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "landmark_photo.onnx"


def default_photo_landmark_weights() -> "str | None":
    env = os.environ.get("SPINECOBB_PHOTO_WEIGHTS")
    if env:
        return None if env.strip().lower() in ("none", "0", "off") else env
    return str(DEFAULT_PHOTO_LANDMARK_WEIGHTS) if DEFAULT_PHOTO_LANDMARK_WEIGHTS.is_file() else None


# Straighten-then-detect (spinecobb.straighten) for severe curves: the
# pipeline default; the API can override it with $SPINECOBB_STRAIGHTEN.
DEFAULT_STRAIGHTEN = False
# Second straightening pass along the vertebrae found on the first strip
# (one extra un-augmented detector pass); only used when straightening runs.
DEFAULT_STRAIGHTEN_REFINE = False
# Phone-photo film finder / rectifier (spinecobb.rectify) before everything
# else; the API can override it with $SPINECOBB_RECTIFY.
DEFAULT_RECTIFY = True
# Which uploads take the photo path: "auto" (colour photos of a film, decided by
# spinecobb.rectify), "always" (every image, grey films included: film finding,
# normalisation, photo corner model and photo flag thresholds) or "never".
# CobbPipeline(photo_mode=...), measure(image, photo_mode=...); the API reads
# $SPINECOBB_PHOTO_MODE and the ``photo`` query parameter.
PHOTO_MODES = ("auto", "always", "never")
DEFAULT_PHOTO_MODE = "auto"


def check_photo_mode(mode: Any) -> str:
    m = str(mode).strip().lower()
    if m not in PHOTO_MODES:
        raise ValueError("photo mode must be one of %s, got %r" % (", ".join(PHOTO_MODES), mode))
    return m
# Looser review-flag thresholds for rectified phone photos, fitted on the
# development half of a phone-photo test set (tuning tooling, not part of this
# release). On by default: on the held-out half 86.8% of the photos they left
# unflagged were right (7 silent failures) against 78.6% (9) with the ordinary
# ``config``; neither meets the 95% target. ``photo_gate=False`` (the API:
# $SPINECOBB_PHOTO_GATE=0) judges photos with the ordinary ``config``.
DEFAULT_PHOTO_GATE = True
PHOTO_GATE_PATH = Path(__file__).resolve().parent / "photo_gate.json"


# Committee of corner models (the default). The default model of each path
# (``detector`` / ``photo_detector``) is the first member; the extra members
# below run on the same crop with the same augmented passes and each reported
# curve is the one of the member with the median angle (a member without that
# curve counts as 0 deg). Corners, checks, flag and overlay stay with the
# default member. ``confidence.level`` grades the agreement (largest spread
# between members, either curve): high <= COMMITTEE_HIGH_DEG < medium
# <= COMMITTEE_LOW_DEG < low. The thresholds were fitted on development data
# only. The API reads $SPINECOBB_COMMITTEE (0 = the single default model) and
# $SPINECOBB_COMMITTEE_WEIGHTS / $SPINECOBB_COMMITTEE_PHOTO_WEIGHTS
# (comma-separated extra member files; "none" = no extra members).
DEFAULT_COMMITTEE = True
_ROOT = Path(__file__).resolve().parents[1]
COMMITTEE_EXTRA = [_ROOT / "weights" / "landmark_alt.onnx", _ROOT / "weights" / "landmark_upstream.onnx"]
COMMITTEE_PHOTO_EXTRA = [_ROOT / "weights" / "landmark_alt.onnx", _ROOT / "weights" / "landmark.onnx"]
COMMITTEE_HIGH_DEG = 3.71
COMMITTEE_LOW_DEG = 8.53
# v3.1: source of the reported angle per path ("committee" = the median member,
# "primary" = the path's default model, exactly as with the committee off) and
# the large-curve rule (the highest member when the members disagree widely
# and the centreline shows a large curve). Defaults in spinecobb/committee.json
# (films: committee, photos: primary; rule on). The API reads
# $SPINECOBB_ANGLE_SOURCE, the ``angle_source`` query parameter and
# $SPINECOBB_SEVERE_RULE (0 = off). The level, spreads and member angles always
# come from all members.
DEFAULT_SEVERE_RULE = True
ANGLE_SOURCES = ("primary", "committee")


def _env_paths(var: str, default: List[Path]) -> List[Path]:
    v = os.environ.get(var)
    if v is None or not v.strip():
        return list(default)
    if v.strip().lower() in ("none", "0", "off"):
        return []
    return [Path(x.strip()) for x in v.split(",") if x.strip()]


def _member_name(d: Any) -> str:
    """Member name for the response and health: the weight file's stem."""
    wp = getattr(d, "weights_path", None)
    return Path(str(wp)).stem if wp else (type(d).__name__ if d is not None else "member")


def committee_level(spread: Optional[float]) -> Optional[str]:
    if spread is None:
        return None
    if spread <= COMMITTEE_HIGH_DEG:
        return "high"
    return "medium" if spread <= COMMITTEE_LOW_DEG else "low"


# v3.2: per-curve confidence level (confidence.curve_level), for apps
# that show an angle only at medium or high. "high" exactly as confidence.level
# (both curves' spreads <= COMMITTEE_HIGH_DEG); "medium" when the curve's OWN
# spread is <= COMMITTEE_LOW_DEG and the other curve's spread is at most
# COMMITTEE_OTHER_CURVE_MAX_DEG (so one disputed curve no longer sinks the
# other unless it is badly disputed); else "low". Fitted on development data
# only.
COMMITTEE_OTHER_CURVE_MAX_DEG = 12.0


def curve_level(own_spread: Optional[float], image_spread: Optional[float]) -> Optional[str]:
    if own_spread is None or image_spread is None:
        return None
    if image_spread <= COMMITTEE_HIGH_DEG:
        return "high"
    if image_spread > own_spread and image_spread > COMMITTEE_OTHER_CURVE_MAX_DEG:
        return "low"
    return "medium" if own_spread <= COMMITTEE_LOW_DEG else "low"


# Only part of the spine in view (the second method's spine line is too short
# for the spine's width: lumbar films, close-ups, collages): the result is
# flagged and the first reason says so, naming the image edge the spine runs off.
PARTIAL_SPINE_REASON = True
# A grey upload under photo=always has no film outline (its frame is the film);
# the missing outline does not flag it by itself. Mode "auto" never rectifies a
# grey image without an outline, so it is unaffected.
GREY_FRAME_NO_OUTLINE_FLAG = True
# A grey figure of several pictures side by side or stacked, split by plain
# white / black bands (before / after, in / out of brace): only the first
# picture (left-most, then top-most; spinecobb.webprep) is measured, coordinates
# are mapped back to the upload and a review reason says so.
WEB_PANEL_SPLIT = True
# A grey upload rectified without a film outline (photo=always) is judged with
# the ordinary review thresholds instead of the photo thresholds
# (spinecobb/photo_gate.json).
GREY_FRAME_STANDARD_GATE = True


def _photo_chroma() -> float:
    from .rectify import PHOTO_CHROMA
    return float(PHOTO_CHROMA)


def _shift_pts(a: Any, dx: float, dy: float) -> np.ndarray:
    p = np.array(a, dtype=np.float32, copy=True)
    if p.size:
        p[..., 0] += dx
        p[..., 1] += dy
    return p


def _panel_to_upload(res: "MeasureResult", box: Tuple[int, int, int, int], hw: Tuple[int, int],
                     n_panels: int) -> "MeasureResult":
    """A result measured on panel ``box`` of the upload, moved back to upload pixels
    (or, when the panel was rectified as a photo, with the panel offset folded into H)."""
    import dataclasses
    x0, y0 = float(box[0]), float(box[1])
    rect = dict(res.rectify or {})
    T = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
    if rect.get("applied"):
        rect["H"] = (np.asarray(rect["H"], np.float64) @ T).tolist()
    else:
        def mv_lm(r: LandmarkResult) -> LandmarkResult:
            return dataclasses.replace(r, landmarks=_shift_pts(r.landmarks, x0, y0))

        def mv_line(ln: Any) -> Any:
            return tuple((float(p[0]) + x0, float(p[1]) + y0) for p in ln)

        def mv_curve(c: Optional[Curve]) -> Optional[Curve]:
            if c is None:
                return None
            return dataclasses.replace(c, upper_line=mv_line(c.upper_line), lower_line=mv_line(c.lower_line))

        cobb = res.cobb
        curves = [mv_curve(c) for c in cobb.curves]
        pick = {id(c): n for c, n in zip(cobb.curves, curves)}
        cobb = dataclasses.replace(cobb, curves=curves,
                                   upper=pick.get(id(cobb.upper), mv_curve(cobb.upper)),
                                   lower=pick.get(id(cobb.lower), mv_curve(cobb.lower)))
        cl = res.centerline
        if cl is not None and getattr(cl, "points", None) is not None:
            try:
                cl = dataclasses.replace(cl, points=_shift_pts(cl.points, x0, y0))
            except TypeError:
                pass
        cb = res.crop_box
        if cb is not None:
            cb = (int(cb[0] + x0), int(cb[1] + y0), int(cb[2] + x0), int(cb[3] + y0))
        res = dataclasses.replace(res, cobb=cobb, landmarks=mv_lm(res.landmarks),
                                  passes=[mv_lm(p) for p in res.passes], centerline=cl, crop_box=cb,
                                  image_shape=(int(hw[0]), int(hw[1])))
    rect["panel"] = {"box": [int(v) for v in box], "panels": int(n_panels)}
    conf = res.confidence
    why = ("the image holds %d pictures side by side or stacked; only the first (left / top) one was "
           "measured" % n_panels)
    conf.reasons.insert(0, why)
    if not conf.flagged:
        conf.flagged = True
        conf.score = float(min(conf.score, 0.49))
    conf.details["panels"] = float(n_panels)
    return dataclasses.replace(res, rectify=rect, confidence=conf)


def load_photo_config(path: Any = None) -> Optional[ConfidenceConfig]:
    import dataclasses
    import json
    p = Path(path) if path else PHOTO_GATE_PATH
    if not p.is_file():
        return None
    with open(p) as f:
        d = json.load(f).get("config", {})
    names = {fl.name for fl in dataclasses.fields(ConfidenceConfig)}
    kw = {k: (float("inf") if v in ("inf", None) else v) for k, v in d.items() if k in names}
    cfg = ConfidenceConfig(**kw)
    with open(p) as f:
        cfg.flag_without_outline = bool(json.load(f).get("flag_without_outline", False))  # type: ignore[attr-defined]
    return cfg
MAX_CENTERLINE_POINTS = 60
SHRINK_SCALE = 0.9
GAMMA_DARK = 1.5
GAMMA_BRIGHT = 1.0 / 1.5


@dataclass
class MeasureResult:
    cobb: CobbResult
    confidence: Confidence
    landmarks: LandmarkResult        # fused across passes
    image_shape: Tuple[int, int]     # (H, W)
    timings_ms: Dict[str, float]
    # Extra (not in the original spec, safe to ignore): per-pass landmarks in
    # original pixels and their names, for debugging and confidence tuning.
    passes: List[LandmarkResult] = field(default_factory=list)
    pass_names: List[str] = field(default_factory=list)
    # Method 2 (second opinion), the crop step and the cross-check. All
    # optional so code that builds a MeasureResult by hand keeps working.
    centerline: Any = None                         # CenterlineResult or None (method 2 disabled)
    crop: Optional[CropDecision] = None            # None when the crop step is disabled
    crop_box: Optional[Tuple[int, int, int, int]] = None   # x0, y0, x1, y1 actually used
    crosscheck: Dict[str, float] = field(default_factory=dict)
    # Straighten-then-detect (experimental option, see spinecobb.straighten):
    # what was decided and the angles of the path that was NOT reported.
    straighten: Dict[str, Any] = field(default_factory=dict)
    # Phone-photo rectifier: what it did ("applied", "H" input->working pixels,
    # diagnostics) and, when applied, the clean grey image every coordinate in
    # this result refers to (the API draws the overlay on it).
    rectify: Dict[str, Any] = field(default_factory=dict)
    display_image: Optional[np.ndarray] = None
    # committee: member names and angles per curve, spread, level (empty when
    # the committee is off or has fewer than two members).
    committee: Dict[str, Any] = field(default_factory=dict)
    # v3.1: where the reported curves come from: {"primary": name,
    # "angle_source": "primary"|"committee", "upper": {"member", "selection"},
    # "lower": {...}}; selection is "primary", "median" or "highest"
    selection: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Augmentations. Each returns (augmented image, inverse point mapping).
# --------------------------------------------------------------------------
PointMap = Callable[[np.ndarray], np.ndarray]   # (N,4,2) aug coords -> original coords


def _identity_map(lm: np.ndarray) -> np.ndarray:
    return lm


def _aug_identity(img: np.ndarray) -> Tuple[np.ndarray, PointMap]:
    return img, _identity_map


def _aug_hflip(img: np.ndarray) -> Tuple[np.ndarray, PointMap]:
    w = img.shape[1]
    flipped = np.ascontiguousarray(img[:, ::-1])

    def unflip(lm: np.ndarray) -> np.ndarray:
        out = lm.copy()
        out[..., 0] = (w - 1.0) - out[..., 0]
        # image-left in the flipped image is image-right in the original
        return out[:, [TR, TL, BR, BL], :]

    return flipped, unflip


def _gamma_lut(gamma: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.round(255.0 * np.power(x, gamma)), 0, 255).astype(np.uint8)


def _aug_gamma(gamma: float) -> Callable[[np.ndarray], Tuple[np.ndarray, PointMap]]:
    lut = _gamma_lut(gamma)

    def f(img: np.ndarray) -> Tuple[np.ndarray, PointMap]:
        return cv2.LUT(img, lut), _identity_map

    return f


def _aug_clahe(img: np.ndarray) -> Tuple[np.ndarray, PointMap]:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if img.ndim == 2:
        return clahe.apply(img), _identity_map
    if img.shape[2] == 1:
        return clahe.apply(img[..., 0])[..., None], _identity_map
    gray = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    eq = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        eq = np.concatenate([eq, img[..., 3:]], axis=2)
    return eq, _identity_map


def _aug_shrink(img: np.ndarray, scale: float = SHRINK_SCALE) -> Tuple[np.ndarray, PointMap]:
    h, w = img.shape[:2]
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    if small.ndim == 2 and img.ndim == 3:
        small = small[..., None]
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas = np.zeros_like(img)
    canvas[oy:oy + nh, ox:ox + nw] = small
    sx, sy = nw / float(w), nh / float(h)

    def unshrink(lm: np.ndarray) -> np.ndarray:
        out = lm.copy()
        # cv2.resize maps pixel centres: x_new = (x_old + 0.5) * s - 0.5
        out[..., 0] = (out[..., 0] - ox + 0.5) / sx - 0.5
        out[..., 1] = (out[..., 1] - oy + 0.5) / sy - 0.5
        return out

    return canvas, unshrink


TTA_PASSES: List[Tuple[str, Callable[[np.ndarray], Tuple[np.ndarray, PointMap]]]] = [
    ("identity", _aug_identity),
    ("hflip", _aug_hflip),
    ("gamma_dark", _aug_gamma(GAMMA_DARK)),
    ("gamma_bright", _aug_gamma(GAMMA_BRIGHT)),
    ("clahe", _aug_clahe),
    ("shrink_pad", _aug_shrink),
]


# --------------------------------------------------------------------------
def _as_result(res: LandmarkResult) -> LandmarkResult:
    lm = np.asarray(res.landmarks, dtype=np.float32).reshape(-1, 4, 2)
    sc = np.asarray(res.scores, dtype=np.float32).reshape(-1)
    if sc.shape[0] != lm.shape[0]:
        sc = np.ones(lm.shape[0], dtype=np.float32) if sc.size == 0 else np.resize(sc, lm.shape[0]).astype(np.float32)
    meta = getattr(res, "meta", None)
    return LandmarkResult(landmarks=lm, scores=sc, heatmap=getattr(res, "heatmap", None),
                          meta=dict(meta) if isinstance(meta, dict) else {})


def fuse_passes(passes: List[LandmarkResult]) -> Tuple[LandmarkResult, List[int]]:
    """Per-point median over the passes whose vertebra count equals the majority.

    Returns the fused result and the indices of the passes used. Ties in the
    count vote go to the count of the earliest pass (identity first).
    """
    if not passes:
        return LandmarkResult(np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32)), []
    counts = [p.landmarks.shape[0] for p in passes]
    tally = Counter(counts)
    best = max(tally.values())
    majority = next(c for c in counts if tally[c] == best)
    used = [i for i, c in enumerate(counts) if c == majority]
    lm = np.median(np.stack([passes[i].landmarks for i in used]), axis=0).astype(np.float32)
    sc = np.median(np.stack([passes[i].scores for i in used]), axis=0).astype(np.float32)
    heat = passes[used[0]].heatmap
    return LandmarkResult(landmarks=lm, scores=sc, heatmap=heat), used


def vertebra_names(n: int) -> List[str]:
    if n == len(VERTEBRA_NAMES):
        return list(VERTEBRA_NAMES)
    return ["V%d" % (i + 1) for i in range(n)]


def _r1(x: float) -> float:
    return float(round(float(x), 1))


def _pt(p) -> List[float]:
    return [_r1(p[0]), _r1(p[1])]


class CobbPipeline:
    def __init__(self, detector: Any = None, tta: bool = True,
                 config: Optional[ConfidenceConfig] = None, min_curve_deg: float = 5.0,
                 centerline: Any = None, use_centerline: bool = True, crop: bool = True,
                 crop_framing: Any = None, straighten: Optional[bool] = None,
                 straighten_min_deg: float = 50.0, straighten_level_select: str = "topk",
                 straighten_refine: Optional[bool] = None, rectify: Optional[bool] = None,
                 photo_config: Any = "default", photo_detector: Any = None,
                 photo_gate: Optional[bool] = None, photo_mode: Optional[str] = None,
                 committee: Optional[bool] = None, committee_members: Optional[List[Any]] = None,
                 committee_photo_members: Optional[List[Any]] = None,
                 severe_rule: Optional[bool] = None, angle_source: Optional[str] = None):
        """centerline: injected method-2 estimator (built lazily when None).
        use_centerline: False disables method 2 entirely (and therefore the crop).
        crop: False runs method 1 on the whole image (method 2 still cross-checks).
        crop_framing: CropFraming, a path to a framing JSON, or None for the
        packaged spinecobb/crop_framing.json (loaded lazily).
        straighten: None = DEFAULT_STRAIGHTEN. When method 2's centreline
        (decoded across fragments) shows a curve of at least
        ``straighten_min_deg``, method 1 also runs on the image resampled
        along that centreline (spine made straight) and that result, mapped
        back to original pixels, is reported (see spinecobb.straighten)."""
        self._detector = detector
        self._centerline = centerline
        self.use_centerline = bool(use_centerline)
        self.crop = bool(crop)
        self._framing = crop_framing if isinstance(crop_framing, CropFraming) else None
        self._framing_path = None if isinstance(crop_framing, CropFraming) else crop_framing
        self.tta = bool(tta)
        self.config = config or ConfidenceConfig()
        self.min_curve_deg = float(min_curve_deg)
        self.straighten = DEFAULT_STRAIGHTEN if straighten is None else bool(straighten)
        self.straighten_min_deg = float(straighten_min_deg)
        self.straighten_level_select = str(straighten_level_select)
        self.straighten_refine = DEFAULT_STRAIGHTEN_REFINE if straighten_refine is None else bool(straighten_refine)
        # rectify: None = DEFAULT_RECTIFY. Phone photos of a film: find the film,
        # undo perspective / rotation, grey + flatten lighting (spinecobb.rectify);
        # a plain film without colour or an inner film outline is left as it is.
        self.rectify = DEFAULT_RECTIFY if rectify is None else bool(rectify)
        # photo_mode: None = DEFAULT_PHOTO_MODE, or "never" when rectify is off;
        # measure(photo_mode=...) overrides it per call
        self.photo_mode = (check_photo_mode(photo_mode) if photo_mode is not None
                           else (DEFAULT_PHOTO_MODE if self.rectify else "never"))
        # gate thresholds for rectified photos. photo_gate: None = DEFAULT_PHOTO_GATE;
        # with it off, photo_config="default" means the ordinary config. With it
        # on, "default" = packaged photo_gate.json (if present). An explicit
        # ConfidenceConfig (or None = the ordinary config) is used as given.
        self.photo_gate = DEFAULT_PHOTO_GATE if photo_gate is None else bool(photo_gate)
        if isinstance(photo_config, str) and photo_config == "default":
            self.photo_config = load_photo_config() if self.photo_gate else None
        else:
            self.photo_config = photo_config
        # landmark model used on rectified photos (None: built lazily from
        # default_photo_landmark_weights(); falls back to the ordinary detector)
        self._photo_detector = photo_detector
        self._photo_detector_tried = photo_detector is not None
        # committee: None = DEFAULT_COMMITTEE. committee_members /
        # committee_photo_members: injected EXTRA members (detector objects; the
        # default model of the path is always the first member); None = built
        # lazily from COMMITTEE_EXTRA / COMMITTEE_PHOTO_EXTRA or their environment
        # variables (missing or broken
        # files are logged and skipped).
        # with an injected default detector (tests, tools) the committee is only
        # used when asked for explicitly or given its members
        self.committee = (bool(committee) if committee is not None
                          else bool(DEFAULT_COMMITTEE and (detector is None or committee_members is not None)))
        self._committee_extra = committee_members
        self._committee_photo_extra = committee_photo_members
        self.committee_missing: List[str] = []
        # v3.1: large-curve rule (None = DEFAULT_SEVERE_RULE and committee.json)
        # and the angle source per path (None = committee.json defaults; a value
        # applies to both paths)
        from .committee import check_angle_source, load_angle_source, load_severe_rule
        self.severe_rule_cfg = load_severe_rule()
        # severe_rule: None / True = the per-path "enabled" flags of committee.json
        # (v3.2: films on, photo path off); False = off; "all" = on for both paths
        if isinstance(severe_rule, str) and severe_rule.strip().lower() == "all":
            self.severe_rule_mode = "all"
        elif severe_rule is None:
            self.severe_rule_mode = "default" if DEFAULT_SEVERE_RULE else "off"
        else:
            self.severe_rule_mode = "default" if bool(severe_rule) else "off"
        if not self.severe_rule_cfg.get("enabled") and self.severe_rule_mode == "default":
            self.severe_rule_mode = "off"
        self.angle_source = (load_angle_source() if angle_source is None
                             else {p: check_angle_source(angle_source) for p in ("standard", "photo")})


    @property
    def detector(self) -> Any:
        if self._detector is None:
            from spinecobb.model import LandmarkDetector  # lazy: heavy, and may be absent in tests
            self._detector = LandmarkDetector(weights=default_landmark_weights())
        return self._detector

    @property
    def photo_detector(self) -> Any:
        """Landmark model for rectified phone photos; the ordinary detector when
        no photo weights are configured or available."""
        if not self._photo_detector_tried:
            self._photo_detector_tried = True
            w = default_photo_landmark_weights()
            if w:
                from spinecobb.model import LandmarkDetector
                kw = {}
                nt = getattr(self._detector, "num_threads", None)
                if nt:
                    kw["num_threads"] = nt
                try:
                    try:
                        self._photo_detector = LandmarkDetector(weights=w, **kw)
                    except TypeError:
                        self._photo_detector = LandmarkDetector(weights=w)
                except Exception:
                    # a missing or broken photo model must not stop photos from
                    # being measured: fall back to the ordinary detector
                    import logging
                    logging.getLogger(__name__).exception(
                        "photo landmark model could not be loaded; photos use the ordinary landmark model")
                    self._photo_detector = None
        return self._photo_detector if self._photo_detector is not None else self.detector

    def _load_member(self, path: Any, cache: Dict[str, Any]) -> Any:
        key = str(Path(path).resolve())
        if key in cache:
            return cache[key]
        det = None
        for cand in (self._detector, self._photo_detector):
            wp = getattr(cand, "weights_path", None)
            if cand is not None and wp and str(Path(str(wp)).resolve()) == key:
                det = cand
        if det is None:
            if not Path(key).is_file():
                import logging
                logging.getLogger(__name__).warning("committee member missing: %s", Path(key).name)
                self.committee_missing.append(Path(key).name)
                cache[key] = None
                return None
            try:
                from spinecobb.model import LandmarkDetector
                nt = getattr(self._detector, "num_threads", None)
                det = LandmarkDetector(weights=key, **({"num_threads": nt} if nt else {}))
            except Exception:
                import logging
                logging.getLogger(__name__).exception("committee member could not be loaded: %s", Path(key).name)
                self.committee_missing.append(Path(key).name)
                det = None
        cache[key] = det
        return det

    def committee_members(self, photo: bool) -> List[Any]:
        """Extra members (beyond the path's default model) actually available."""
        if not self.committee:
            return []
        attr = "_committee_photo_extra" if photo else "_committee_extra"
        cur = getattr(self, attr)
        if cur is None:
            cache = getattr(self, "_committee_cache", None)
            if cache is None:
                cache = self._committee_cache = {}
            default = self.photo_detector if photo else self.detector
            dkey = str(Path(str(getattr(default, "weights_path", "") or "")).resolve()) if default is not None else ""
            cur = []
            for w in (_env_paths("SPINECOBB_COMMITTEE_PHOTO_WEIGHTS", COMMITTEE_PHOTO_EXTRA) if photo
                      else _env_paths("SPINECOBB_COMMITTEE_WEIGHTS", COMMITTEE_EXTRA)):
                if str(Path(w).resolve()) == dkey:
                    continue          # the default model is already the first member
                d = self._load_member(w, cache)
                if d is not None and d is not default:
                    cur.append(d)
            setattr(self, attr, cur)
        return [d for d in cur if d is not None]

    def committee_status(self) -> Dict[str, Any]:
        """For /api/health: member weight file names per path (default first)."""
        if not self.committee:
            return {"enabled": False}
        g = [self.detector] + self.committee_members(False)
        ph = ([self.photo_detector] + self.committee_members(True)) if self.rectify else []
        def lst(ds):
            return [_member_name(d) for d in ds]
        return {"enabled": True, "members": lst(g), "photo_members": lst(ph),
                "missing": sorted(set(self.committee_missing)),
                "levels_deg": {"high_max": COMMITTEE_HIGH_DEG, "low_above": COMMITTEE_LOW_DEG,
                               "curve_other_max": COMMITTEE_OTHER_CURVE_MAX_DEG},
                "severe_rule": self.severe_rule_status()}

    @property
    def severe_rule(self) -> bool:
        """True when the large-curve rule can replace an angle on some path."""
        return self.severe_rule_mode != "off"

    @severe_rule.setter
    def severe_rule(self, on: Any) -> None:
        if isinstance(on, str) and on.strip().lower() == "all":
            self.severe_rule_mode = "all"
        else:
            self.severe_rule_mode = "default" if bool(on) else "off"

    def _severe_rule_on(self, photo: bool) -> bool:
        if self.severe_rule_mode == "all":
            return True
        return self.severe_rule_mode == "default" and bool(
            self.severe_rule_cfg.get("photo" if photo else "standard", {}).get("enabled"))

    def severe_rule_status(self) -> Dict[str, Any]:
        """For /api/health: whether the large-curve rule is on and its thresholds per path."""
        cfg = self.severe_rule_cfg

        def th(path: str) -> Dict[str, Any]:
            p = cfg.get(path, {})
            return {"enabled": bool(self.committee and self._severe_rule_on(path == "photo")),
                    "min_spread_deg": p.get("min_spread_deg"), "min_centreline_deg": p.get("min_centreline_deg")}
        return {"enabled": bool(self.committee and self.severe_rule), "mode": self.severe_rule_mode,
                "standard": th("standard"), "photo": th("photo")}

    def angle_source_status(self) -> Dict[str, str]:
        """For /api/health: the effective default angle source per path
        ("primary" on both when the committee is off)."""
        if not self.committee:
            return {"standard": "primary", "photo": "primary"}
        return dict(self.angle_source)

    def _committee_fuse(self, cobb: CobbResult, member_cobbs: List[CobbResult], names: List[str],
                        centre: Any = None, photo: bool = False, source: str = "committee"):
        """(cobb with the reported upper / lower curves, info dict). Base choice
        per curve: the median member (source "committee") or the first member
        (source "primary"); the large-curve rule replaces it with the highest
        member when it fires."""
        from .committee import severe_pick, severe_trigger
        allc = [cobb] + member_cobbs
        info: Dict[str, Any] = {"members": names, "angle_source": source}
        out = {}
        spreads = []
        thresholds = self.severe_rule_cfg.get("photo" if photo else "standard") or {}
        rule = dict(thresholds, enabled=True) if self._severe_rule_on(photo) else None
        fired, suspected = {}, {}
        for slot in ("upper", "lower"):
            curves = [getattr(c, slot) for c in allc]
            a = np.array([0.0 if c is None else float(c.angle_deg) for c in curves])
            med = float(np.median(a))
            if source == "primary":
                k, sel = 0, "primary"
                out[slot] = curves[0]
            else:
                k, sel = int(np.argmin(np.abs(a - med))), "median"
                out[slot] = curves[k] if med > 0 else None
            cc = getattr(centre, slot, None) if centre is not None else None
            c_deg = None if cc is None else getattr(cc, "angle_deg", None)
            suspected[slot] = bool(severe_trigger(a, c_deg, thresholds))
            ks = severe_pick(a, c_deg, rule)
            fired[slot] = ks is not None and curves[ks] is not None
            if fired[slot]:
                k, sel = ks, "highest"
                out[slot] = curves[k]
            sp = float(a.max() - a.min())
            spreads.append(sp)
            info[slot] = {"angles_deg": [float(round(v, 2)) for v in a], "spread_deg": sp, "from": names[k],
                          "selection": sel, "severe_rule": fired[slot],
                          "large_curve_suspected": suspected[slot]}
        info["severe_rule"] = fired
        info["spread_deg"] = float(max(spreads))
        info["level"] = committee_level(info["spread_deg"])
        for slot, sp in zip(("upper", "lower"), spreads):
            info[slot]["curve_level"] = curve_level(sp, info["spread_deg"]) if out[slot] is not None else None
        import dataclasses
        fused = dataclasses.replace(cobb, upper=out["upper"], lower=out["lower"])
        return fused, info

    @property
    def centerline(self) -> Any:
        """Method-2 estimator; None when disabled."""
        if not self.use_centerline:
            return None
        if self._centerline is None:
            from spinecobb.centerline import CenterlineEstimator  # lazy, like the detector
            self._centerline = CenterlineEstimator()
        return self._centerline

    @property
    def framing(self) -> CropFraming:
        if self._framing is None:
            self._framing = CropFraming.load(self._framing_path)
        return self._framing

    @property
    def crop_enabled(self) -> bool:
        return self.use_centerline and self.crop

    @property
    def model_name(self) -> str:
        name = getattr(self._detector, "name", None)
        return name if isinstance(name, str) and name else DEFAULT_MODEL_NAME

    def pass_specs(self) -> List[Tuple[str, Callable[[np.ndarray], Tuple[np.ndarray, PointMap]]]]:
        return list(TTA_PASSES) if self.tta else [TTA_PASSES[0]]

    def run_passes(self, image: np.ndarray, det: Any = None) -> Tuple[List[str], List[LandmarkResult], float]:
        """Run every augmentation through the detector; landmarks in original pixels.

        Returns (pass names, results, total inference ms).
        """
        det = self.detector if det is None else det
        names: List[str] = []
        results: List[LandmarkResult] = []
        infer_ms = 0.0
        for name, aug in self.pass_specs():
            aug_img, inverse = aug(image)
            t0 = time.perf_counter()
            raw = det.predict(aug_img)
            infer_ms += (time.perf_counter() - t0) * 1000.0
            res = _as_result(raw)
            lm = inverse(res.landmarks.astype(np.float64)).astype(np.float32) if res.landmarks.shape[0] else res.landmarks
            names.append(name)
            results.append(LandmarkResult(landmarks=lm, scores=res.scores, heatmap=res.heatmap, meta=res.meta))
        return names, results, infer_ms

    def _detect_fused(self, work: np.ndarray, to_orig: Callable[[np.ndarray], np.ndarray], h: int,
                      level_select: Optional[str] = None, det: Any = None):
        """Method 1 with TTA on ``work``; landmarks mapped to original pixels by
        ``to_orig``. Returns (names, passes, infer_ms, fused, used, cobb, pass_cobbs)."""
        det = self.detector if det is None else det
        old = getattr(det, "level_select", None)
        if level_select is not None and old is not None:
            det.level_select = level_select
        try:
            names, passes, infer_ms = self.run_passes(work, det)
        finally:
            if level_select is not None and old is not None:
                det.level_select = old
        passes = [LandmarkResult(landmarks=to_orig(p.landmarks) if p.landmarks.shape[0] else p.landmarks,
                                 scores=p.scores, heatmap=p.heatmap, meta=p.meta) for p in passes]
        fused, used = fuse_passes(passes)
        if passes:
            fused.meta = dict(passes[0].meta)
        cobb = measure_curves(fused.landmarks, min_curve_deg=self.min_curve_deg, image_height=h)
        pass_cobbs = [measure_curves(passes[i].landmarks, min_curve_deg=self.min_curve_deg, image_height=h)
                      for i in used] if len(passes) > 1 else [cobb]
        return names, passes, infer_ms, fused, used, cobb, pass_cobbs

    def _straightened(self, image: np.ndarray, prob: Optional[np.ndarray], h: int, w: int,
                      cl: Any = None, decision: Optional[CropDecision] = None):
        """Straighten-then-detect. Returns (info dict, detection tuple or None, chained centreline or None)."""
        from .straighten import chained_centerline_result, build_map, refine_centerline, warp
        info: Dict[str, Any] = {"enabled": True, "applied": False}
        if prob is None:
            info["reason"] = "no centreline output"
            return info, None, None
        # the stock centreline when it is plausible (it does not run into the neck
        # on full films); the fragment-chaining decoder only when the stock one
        # was rejected as fragmented / implausible
        stock_ok = (cl is not None and len(getattr(cl, "points", [])) >= 10
                    and decision is not None and decision.status != "fallback")
        ccl = cl if stock_ok else chained_centerline_result(prob, (h, w))
        info["centreline_source"] = "stock" if stock_ok else "chained"
        if ccl is None:
            info["reason"] = "no chained centreline"
            return info, None, None
        largest = max([c.angle_deg for c in ccl.curves], default=0.0)
        info["chained_largest_deg"] = float(largest)
        info["chained_upper_deg"] = float(ccl.upper.angle_deg) if ccl.upper is not None else 0.0
        info["chained_lower_deg"] = float(ccl.lower.angle_deg) if ccl.lower is not None else 0.0
        if largest < self.straighten_min_deg:
            info["reason"] = "centreline curve below %.0f deg" % self.straighten_min_deg
            return info, None, ccl
        smap = build_map(ccl.points, (h, w))
        info.update({"map_" + k: float(v) for k, v in smap.info.items()})
        strip = warp(image, smap)
        if self.straighten_refine:
            # pass 1 (no TTA) on the first strip, then re-straighten along its vertebrae
            t0 = time.perf_counter()
            first = _as_result(self.detector.predict(strip)) if self.detector is not None else None
            info["refine_pass1_ms"] = (time.perf_counter() - t0) * 1000.0
            rp = refine_centerline(smap, first.landmarks) if first is not None else None
            info["refined"] = rp is not None
            if rp is not None:
                smap = build_map(rp, (h, w), sigma_frac=0.03)
                strip = warp(image, smap)
        det = self._detect_fused(strip, smap.to_original, h, level_select=self.straighten_level_select)
        info["applied"] = True
        info["reason"] = "severe curve on the centreline (%.0f deg)" % largest
        return info, det, ccl

    def measure(self, image: np.ndarray, photo_mode: Optional[str] = None,
                angle_source: Optional[str] = None) -> MeasureResult:
        """photo_mode / angle_source: per-call overrides (None = the pipeline's)."""
        if angle_source is not None:
            from .committee import check_angle_source
            angle_source = check_angle_source(angle_source)
        if image is None or not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
            raise ValueError("image must be a non-empty (H,W) or (H,W,C) numpy array")
        if WEB_PANEL_SPLIT:
            from .webprep import find_panel
            try:
                found = find_panel(image if image.dtype == np.uint8 else
                                   cv2.normalize(image.astype(np.float32), None, 0, 255,
                                                 cv2.NORM_MINMAX).astype(np.uint8))
            except Exception:
                found = None
            if found is not None:
                (x0, y0, x1, y1), pinfo = found
                res = self._measure_one(np.ascontiguousarray(image[y0:y1, x0:x1]), photo_mode, angle_source)
                return _panel_to_upload(res, (x0, y0, x1, y1), image.shape[:2], int(pinfo.get("panels", 2)))
        return self._measure_one(image, photo_mode, angle_source)

    def _measure_one(self, image: np.ndarray, photo_mode: Optional[str] = None,
                     angle_source: Optional[str] = None) -> MeasureResult:
        t_start = time.perf_counter()
        if image.dtype != np.uint8:   # contract is uint8; be lenient with 16-bit / float input
            image = cv2.normalize(image.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        mode = self.photo_mode if photo_mode is None else check_photo_mode(photo_mode)
        rect: Dict[str, Any] = {"mode": mode, "applied": False}
        rect_ms = 0.0
        force = mode == "always"
        if mode != "never":
            from .rectify import rectify_photo
            t0 = time.perf_counter()
            rr = rectify_photo(image, orient=self.centerline, force=force)
            rect_ms = (time.perf_counter() - t0) * 1000.0
            # H: uploaded-image pixels -> rectified-film pixels, including any
            # quarter / half turn and deskew
            rect = {"enabled": True, **rr.info, "mode": mode, "applied": bool(rr.applied),
                    "H": np.asarray(rr.H).tolist()}
            if rr.applied:
                image = rr.image
        h, w = int(image.shape[0]), int(image.shape[1])

        # 1. method 2 on the whole image
        cl, cl_ms, prob = None, 0.0, None
        est = self.centerline
        if est is not None:
            t0 = time.perf_counter()
            cl = est.predict(image)
            prob = getattr(est, "last_prob", None)
            cl_ms = (time.perf_counter() - t0) * 1000.0

        # 2. crop box
        decision: Optional[CropDecision] = None
        box = None
        if self.crop_enabled or (self.straighten and cl is not None):
            decision = plan_crop(cl, prob, (h, w), self.framing)
            box = decision.box if (decision.applied and self.crop_enabled) else None
        work = crop_image(image, box) if box is not None else image

        # 3. method 1 (+ TTA) on the crop, back to original pixels; or, with the
        # experimental straighten option and a severe curve on the centreline,
        # on the image straightened along the centreline (reported instead).
        t0 = time.perf_counter()
        st: Dict[str, Any] = {}
        second = cl if est is not None else None
        alt = None
        if self.straighten and est is not None:
            st, alt, ccl = self._straightened(image, prob, h, w, cl, decision)
        if alt is not None:
            names, passes, infer_ms, fused, used, cobb, pass_cobbs = alt
            second = ccl
        else:
            to_orig = (lambda lm: to_original(lm, box)) if box is not None else _identity_map
            det1 = self.photo_detector if rect.get("applied") else None
            names, passes, infer_ms, fused, used, cobb, pass_cobbs = self._detect_fused(work, to_orig, h, det=det1)
        # committee: the extra members on the same crop with the same passes
        member_cobbs: List[CobbResult] = []
        member_names: List[str] = []
        primary_name = _member_name(self.photo_detector if rect.get("applied") else self.detector)
        if alt is None and self.committee:
            extra = self.committee_members(bool(rect.get("applied")))
            if extra:
                member_names = [primary_name]
                for d in extra:
                    t1 = time.perf_counter()
                    r = self._detect_fused(work, to_orig, h, det=d)
                    infer_ms += (time.perf_counter() - t1) * 1000.0
                    member_cobbs.append(r[5])
                    member_names.append(_member_name(d))
        infer_total_ms = (time.perf_counter() - t0) * 1000.0

        # 4. confidence (with the cross-check when method 2 ran)
        t0 = time.perf_counter()
        cfg = self.photo_config if (rect.get("applied") and self.photo_config is not None) else self.config
        if GREY_FRAME_STANDARD_GATE and rect.get("applied") \
                and not (rect.get("quad_found") and not rect.get("quad_rejected")) \
                and float(rect.get("chroma", 99.0)) <= _photo_chroma():
            # a grey film forced through the photo path is not a photo: judge it
            # with the ordinary review thresholds
            cfg = self.config
        conf = assess(fused, passes, cobb, pass_cobbs, (h, w), cfg,
                      second=second, level_meta=fused.meta)
        if st.get("applied"):
            conf.details["straightened"] = 1.0
        if rect.get("applied"):
            outline = bool(rect.get("quad_found")) and not rect.get("quad_rejected")
            conf.details["photo_outline_found"] = 1.0 if outline else 0.0
            # a grey upload forced through the photo path (photo=always) is a
            # digital film or a scan: its frame is the film, so there is no
            # outline to find and no perspective to correct -- not a reason to flag
            from .rectify import PHOTO_CHROMA
            grey_frame = (not outline and GREY_FRAME_NO_OUTLINE_FLAG
                          and float(rect.get("chroma", 99.0)) <= PHOTO_CHROMA)
            if grey_frame:
                conf.details["grey_frame"] = 1.0
            need = not outline and not grey_frame and getattr(cfg, "flag_without_outline", False)
            if need and not conf.flagged:
                conf.flagged = True
                conf.score = min(conf.score, cfg.flagged_score_cap)
            if need:
                conf.reasons.append("photo: the edges of the film were not found, so perspective could not be corrected")
        if PARTIAL_SPINE_REASON and decision is not None and conf.details.get("n_vertebrae", 0) > 0:
            from .cropping import partial_spine_reason
            why = partial_spine_reason(decision, self.framing)
            if why:
                conf.details["partial_spine"] = 1.0
                if why not in conf.reasons:
                    conf.reasons.insert(0, why)   # first: the overlay banner shows it
                if not conf.flagged:
                    conf.flagged = True
                    conf.score = float(min(conf.score, cfg.flagged_score_cap))
        xc = crosscheck_details(cobb, second) if est is not None else {}
        committee_info: Dict[str, Any] = {}
        if member_cobbs:
            # angles from the committee; corners, checks and the flag above stay
            # with the default member
            src = angle_source or self.angle_source["photo" if rect.get("applied") else "standard"]
            cobb, committee_info = self._committee_fuse(cobb, member_cobbs, member_names, centre=second,
                                                        photo=bool(rect.get("applied")), source=src)
            if any(committee_info.get("severe_rule", {}).values()):
                from .committee import SEVERE_RULE_REASON
                conf.details["severe_rule"] = 1.0
                if SEVERE_RULE_REASON not in conf.reasons:
                    conf.reasons.append(SEVERE_RULE_REASON)
        # where the reported curves come from
        if committee_info:
            selection = {"primary": primary_name, "angle_source": committee_info["angle_source"]}
            for s_ in ("upper", "lower"):
                rep = getattr(cobb, s_) is not None
                selection[s_] = {"member": committee_info[s_]["from"] if rep else None,
                                 "selection": committee_info[s_]["selection"]}
        else:
            selection = {"primary": primary_name, "angle_source": "primary",
                         **{s_: {"member": primary_name if getattr(cobb, s_) is not None else None,
                                 "selection": "primary"} for s_ in ("upper", "lower")}}
        conf_ms = (time.perf_counter() - t0) * 1000.0
        geom_ms = max(0.0, infer_total_ms - infer_ms)
        total = (time.perf_counter() - t_start) * 1000.0
        timings = {"total": total, "inference": infer_ms + cl_ms, "landmark_inference": infer_ms,
                   "centerline": cl_ms, "geometry": geom_ms, "confidence": conf_ms, "rectify": rect_ms}
        return MeasureResult(cobb=cobb, confidence=conf, landmarks=fused, image_shape=(h, w),
                             timings_ms=timings, passes=passes, pass_names=names,
                             centerline=second if st.get("applied") else cl, crop=decision, crop_box=box,
                             crosscheck=xc, straighten=st, rectify=rect,
                             display_image=image if rect.get("applied") else None, committee=committee_info,
                             selection=selection)

    # ------------------------------------------------------------------ JSON
    def _curve_json(self, c: Optional[Curve], names: List[str]) -> Optional[Dict[str, Any]]:
        if c is None:
            return None

        def nm(i: int) -> str:
            return names[i] if 0 <= i < len(names) else "V%d" % (i + 1)

        return {
            "angle_deg": _r1(c.angle_deg),
            "upper_end_vertebra": nm(c.upper_end),
            "lower_end_vertebra": nm(c.lower_end),
            "apex_vertebra": nm(c.apex),
            "convex_side": str(c.convex_side),
            "region": str(c.region),
            "upper_line": [_pt(c.upper_line[0]), _pt(c.upper_line[1])],
            "lower_line": [_pt(c.lower_line[0]), _pt(c.lower_line[1])],
        }

    def to_json(self, result: MeasureResult) -> Dict[str, Any]:
        lm = np.asarray(result.landmarks.landmarks, dtype=np.float64).reshape(-1, 4, 2)
        sc = np.asarray(result.landmarks.scores, dtype=np.float64).reshape(-1)
        names = vertebra_names(lm.shape[0])
        h, w = result.image_shape
        # signed endplate tilts (spinecobb.geometry.endplate_tilts, as stored by
        # measure_curves: superior, inferior per vertebra), in the corners' space.
        # Cobb angle between vertebrae u (upper) and l (lower):
        # |tilt_superior[u] - tilt_inferior[l]|
        tl = np.asarray(getattr(result.cobb, "tilts_deg", np.zeros(0)), np.float64).reshape(-1)
        if tl.size == 2 * lm.shape[0]:
            sup_t, inf_t = tl[0::2], tl[1::2]
        else:
            sup_t, inf_t = endplate_tilts(lm)
        sel = getattr(result, "selection", None) or {}
        out = {
            "upper_curve": self._with_source(self._curve_json(result.cobb.upper, names), sel.get("upper")),
            "lower_curve": self._with_source(self._curve_json(result.cobb.lower, names), sel.get("lower")),
            "all_curves": [self._curve_json(c, names) for c in result.cobb.curves],
            "confidence": dict({
                "score": float(round(float(result.confidence.score), 2)),
                "flagged": bool(result.confidence.flagged),
                "reasons": [str(r) for r in result.confidence.reasons],
            }, **self._committee_json(result)),
            "vertebrae": [
                {"name": names[i], "corners": [_pt(p) for p in lm[i]],
                 "score": float(round(float(sc[i]), 2)) if i < len(sc) else 0.0,
                 "tilt_superior_deg": _r1(sup_t[i]), "tilt_inferior_deg": _r1(inf_t[i])}
                for i in range(lm.shape[0])
            ],
            "image": {"width": int(w), "height": int(h)},
            "timings_ms": {"total": _r1(result.timings_ms.get("total", 0.0)),
                           "inference": _r1(result.timings_ms.get("inference", 0.0))},
            "model": {"name": self.model_name,
                      "tta_passes": int(len(result.passes) if result.passes else len(self.pass_specs()))},
            "second_opinion": self._second_json(result),
            "centerline": centerline_points_json(getattr(result, "centerline", None)),
            "crop_box": ([int(v) for v in result.crop_box]
                         if getattr(result, "crop_box", None) is not None else None),
        }
        out["reported_curves"] = self._reported_json(sel)
        if self.straighten:   # key present only when the experimental option is on
            out["straightened"] = self._straighten_json(result)
        rc = getattr(result, "rectify", None) or {}
        applied = bool(rc.get("applied"))
        # every coordinate above (vertebra corners, curve lines, centreline,
        # crop box) and ``image`` are in this pixel space
        out["coordinate_space"] = "rectified" if applied else "uploaded"
        H = np.asarray(rc["H"], np.float64) if applied and rc.get("H") is not None else None
        out["rectification"] = {
            "applied": applied,
            "mode": str(rc.get("mode", self.photo_mode)),
            "H": None if H is None else [[float(v) for v in row] for row in H],
            "H_inv": None if H is None else [[float(v) for v in row] for row in np.linalg.inv(H)],
            "rectified_size": {"width": int(w), "height": int(h)} if applied else None,
        }
        if self.rectify:      # key present only when the rectifier option is on
            out["rectified"] = None if not rc.get("applied") else {
                "applied": True,
                "note": "Photo of a film: the film was located, straightened and converted to grey; "
                        "all coordinates refer to the rectified image.",
                "film_outline_found": bool(rc.get("quad_found")) and not rc.get("quad_rejected"),
                "quarter_turns": int(rc.get("quarter_turns", 0))}
        return out

    @staticmethod
    def _with_source(cj: Optional[Dict[str, Any]], src: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """upper_curve / lower_curve: add {"member", "selection"}."""
        if cj is None or not src:
            return cj
        cj["source"] = {"member": src.get("member"), "selection": src.get("selection")}
        return cj

    @staticmethod
    def _reported_json(sel: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Top-level statement of which entries are authoritative."""
        if not sel:
            return None
        prim = sel.get("primary")
        other = {s: bool(sel.get(s, {}).get("member") not in (None, prim)) for s in ("upper", "lower")}
        note = ("upper_curve and lower_curve are the reported results. all_curves and vertebrae come from the "
                "primary model (%s, drawn on the overlay)" % prim)
        if other["upper"] and other["lower"]:
            note += "; both reported curves come from other models, so they differ from all_curves"
        elif any(other.values()):
            note += "; the reported %s curve comes from another model, so it differs from all_curves" % (
                "upper" if other["upper"] else "lower")
        return {"authoritative": ["upper_curve", "lower_curve"], "all_curves_from": prim,
                "angle_source": sel.get("angle_source"), "from_other_model": other, "note": note + "."}

    def _committee_json(self, result: MeasureResult) -> Dict[str, Any]:
        """confidence.level / model_spread_deg / member_angles_deg / members /
        reported_member / severe_rule (null when the committee is off or has
        fewer than two members)."""
        c = getattr(result, "committee", None) or {}
        if not c:
            return {"level": None, "model_spread_deg": None, "member_angles_deg": None, "members": None,
                    "reported_member": None, "severe_rule": None, "curve_level": None,
                    "large_curve_suspected": None}
        return {"level": c.get("level"),
                "model_spread_deg": {s: _r1(c[s]["spread_deg"]) for s in ("upper", "lower")},
                "member_angles_deg": {s: [_r1(v) for v in c[s]["angles_deg"]] for s in ("upper", "lower")},
                "members": list(c.get("members", [])),
                "reported_member": {s: c[s].get("from") for s in ("upper", "lower")},
                "severe_rule": {s: bool(c[s].get("severe_rule", False)) for s in ("upper", "lower")},
                # v3.2: per-curve level (null where no curve is reported) and the
                # large-curve condition as a hint, whether or not the rule replaced the angle
                "curve_level": {s: c[s].get("curve_level") for s in ("upper", "lower")},
                "large_curve_suspected": {s: bool(c[s].get("large_curve_suspected", False))
                                          for s in ("upper", "lower")}}

    def _straighten_json(self, result: MeasureResult) -> Optional[Dict[str, Any]]:
        """None unless the straighten-then-detect path produced the reported result."""
        st = getattr(result, "straighten", None) or {}
        if not st.get("applied"):
            return None
        return {"applied": True,
                "note": "Severe curve: the vertebrae were detected on the image straightened along the "
                        "spine centreline and mapped back.",
                "centreline_largest_deg": _r1(st.get("chained_largest_deg", 0.0))}

    def _second_json(self, result: MeasureResult) -> Optional[Dict[str, Any]]:
        """Method 2's angles and the agreement with method 1 (None if method 2 did not run)."""
        cl = getattr(result, "centerline", None)
        xc = getattr(result, "crosscheck", None) or {}
        if cl is None or "xcheck_max_diff" not in xc:
            return None

        def ang(c: Any) -> Optional[float]:
            return None if c is None else _r1(c.angle_deg)

        thr = float(self.config.max_method_disagreement_deg)
        mx = float(xc["xcheck_max_diff"])
        return {"upper_angle_deg": ang(getattr(cl, "upper", None)),
                "lower_angle_deg": ang(getattr(cl, "lower", None)),
                "max_difference_deg": _r1(mx),
                "agrees": bool(mx <= thr)}


def centerline_points_json(cl: Any, max_points: int = MAX_CENTERLINE_POINTS) -> List[List[float]]:
    """At most ``max_points`` centreline points (original pixels, top to bottom),
    evenly spaced along the line and always including both ends."""
    if cl is None:
        return []
    pts = np.asarray(getattr(cl, "points", np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return []
    if len(pts) > max_points:
        idx = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
        pts = pts[idx]
    return [_pt(p) for p in pts]
