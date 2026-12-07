"""Shared data contracts for the Cobb-angle POC.

Every module in this project codes against these types. Do not change field
names or array shapes without updating every caller.

Conventions used everywhere:
  * Images are numpy uint8 arrays as returned by cv2.imread: (H, W) grayscale or
    (H, W, 3) BGR. Any size.
  * Points are (x, y) in ORIGINAL image pixels (x to the right, y downwards).
  * Vertebrae are ordered top -> bottom. A full spine is 17 vertebrae:
    index 0..11 = T1..T12, index 12..16 = L1..L5.
  * Corners inside one vertebra are ordered [top-left, top-right, bottom-left,
    bottom-right] as seen in the image (image-left = smaller x). This is the
    AASCE-2019 / SpineWeb dataset-16 order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

TL, TR, BL, BR = 0, 1, 2, 3

VERTEBRA_NAMES = [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]

Point = Tuple[float, float]
Line = Tuple[Point, Point]


@dataclass
class LandmarkResult:
    """Output of a vertebra landmark detector for one image.

    landmarks: float32 (N, 4, 2). N vertebrae sorted top -> bottom (N == 17 for
        a full T1..L5 spine, but may differ on unusual images).
    scores: float32 (N,). Detector confidence per vertebra in [0, 1].
    heatmap: optional float32 (h, w) vertebra-centre heatmap, for debugging.
    meta: optional free-form numeric diagnostics from the detector (for example
        how ambiguous the vertebra numbering is). Consumers must tolerate
        missing keys.
    """

    landmarks: np.ndarray
    scores: np.ndarray
    heatmap: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)


@dataclass
class Curve:
    """One spinal curve measured with the Cobb method."""

    angle_deg: float  # Cobb angle, always >= 0
    upper_end: int  # index of the upper end vertebra (0-based, top -> bottom)
    lower_end: int  # index of the lower end vertebra
    apex: int  # index of the apex vertebra
    convex_side: str  # "left" or "right" in image coordinates
    region: str  # "thoracic" or "lumbar", decided by apex position
    upper_line: Line  # superior endplate of the upper end vertebra
    lower_line: Line  # inferior endplate of the lower end vertebra


@dataclass
class CobbResult:
    """All curves found on one spine plus the two the product reports."""

    curves: List[Curve] = field(default_factory=list)
    upper: Optional[Curve] = None  # largest thoracic curve ("upper curve")
    lower: Optional[Curve] = None  # largest thoracolumbar/lumbar curve ("lower curve")
    # Angles from the official AASCE-2019 evaluation formula, kept only so our
    # numbers are comparable with published benchmarks and the dataset's
    # angles.csv. Order is [main, second, third] as that formula defines them.
    # The 2nd and 3rd values are NOT the clinical upper and lower curves: on a
    # C-shaped spine they are the angles from the main curve's end vertebrae to
    # T1 and to L5. Use `upper` and `lower` above for the product.
    aasce_angles: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    # Signed tilt of each endplate versus horizontal, degrees, top -> bottom,
    # length 2N (superior then inferior endplate of each vertebra).
    tilts_deg: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
