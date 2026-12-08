"""Release hygiene: no torch, no excluded modules, deploy paths exist, real models load."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_imports_without_torch_or_training_code():
    code = ("import sys, api.app, spinecobb.pipeline, spinecobb.overlay, spinecobb.model, spinecobb.centerline,"
            " spinecobb.rectify;"
            "bad=[m for m in sys.modules if m.split('.')[0] in ('torch','torchvision') or "
            "m.startswith(('spinecobb.training','spinecobb.datasets','spinecobb.evaluation',"
            "'spinecobb.photo_sim','spinecobb.degrade','spinecobb.augment_curve'))];"
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                       env={"SPINECOBB_LOG_LEVEL": "WARNING", "PATH": ""})
    assert r.returncode == 0, r.stdout + r.stderr


def test_docker_paths_exist():
    df = (ROOT / "Dockerfile").read_text()
    compose = (ROOT / "docker-compose.yml").read_text()
    for m in re.finditer(r"^COPY\s+(\S+)", df, re.M):
        src = m.group(1)
        if not src.startswith("$"):
            assert (ROOT / src).exists(), src
    for arg in re.findall(r"^ARG \w+=(\S+)", df, re.M):
        assert (ROOT / arg).is_file(), arg
    for path in re.findall(r"MODEL_PATH: (\S+)", compose):
        assert (ROOT / path).is_file(), path


def test_no_image_files_in_release():
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".dcm", ".dicom", ".dic"}
    found = [p for p in ROOT.rglob("*") if p.suffix.lower() in exts and ".venv" not in p.parts]
    assert not found, found


def test_default_weights_resolve_to_release_files(monkeypatch):
    monkeypatch.delenv("SPINECOBB_WEIGHTS", raising=False)
    monkeypatch.delenv("SPINECOBB_CENTERLINE_WEIGHTS", raising=False)
    from spinecobb.centerline.estimator import resolve_weights as cl_resolve
    from spinecobb.model.detector import resolve_weights as lm_resolve
    from spinecobb.pipeline import default_landmark_weights

    assert lm_resolve(None, "onnx") == ROOT / "weights" / "landmark.onnx"
    assert cl_resolve(None, "onnx") == ROOT / "weights" / "centerline.onnx"
    assert Path(default_landmark_weights()) == ROOT / "weights" / "landmark.onnx"
    with pytest.raises(ValueError):
        lm_resolve(None, "torch")


@pytest.mark.slow
def test_real_pipeline_on_synthetic_image():
    """Both ONNX models load and a synthetic (non-anatomical) image goes through end to end."""
    from spinecobb.pipeline import CobbPipeline

    rng = np.random.default_rng(0)
    img = (np.linspace(40, 200, 1024)[:, None] * np.ones((1, 512)) + rng.normal(0, 8, (1024, 512)))
    img = np.clip(img, 0, 255).astype(np.uint8)
    pl = CobbPipeline(tta=False)
    payload = pl.to_json(pl.measure(img))
    assert {"upper_curve", "lower_curve", "confidence", "vertebrae", "image"} <= set(payload)
    assert payload["image"] == {"width": 512, "height": 1024}
    assert isinstance(payload["confidence"]["flagged"], bool)
    # v3.1: films report the committee median by default and say so
    assert payload["reported_curves"]["angle_source"] == "committee"
    assert set(payload["reported_curves"]["from_other_model"]) == {"upper", "lower"}
    # v3.2: per-curve level and the large-curve hint
    assert set(payload["confidence"]["curve_level"]) == {"upper", "lower"}
    assert set(payload["confidence"]["large_curve_suspected"]) == {"upper", "lower"}
