"""Vertebra landmark model. Importing this package never imports torch."""
from __future__ import annotations

from .detector import LandmarkDetector, resolve_weights

__all__ = ["LandmarkDetector", "resolve_weights"]
