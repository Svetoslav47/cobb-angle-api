"""Phone-photo path: film finder / rectifier, photo corner model, review-flag thresholds.

Synthetic arrays only; no image files.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from spinecobb.rectify import _rot90_h, chroma_level, find_film_quad, rectify_photo
from spinecobb.types import LandmarkResult

ROOT = Path(__file__).resolve().parents[1]


def apply_h(H, pts):
    """Map (..., 2) points through a 3x3 homography."""
    p = np.asarray(pts, np.float64)
    q = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1) @ np.asarray(H, np.float64).T
    return q[..., :2] / q[..., 2:3]


def _film(h=900, w=400, seed=0):
    """A fake film: textured body and a bright 'spine' of 17 blocks."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 40, np.uint8)
    img = cv2.add(img, cv2.GaussianBlur((rng.random((h, w)) * 120).astype(np.uint8), (0, 0), 6))
    lm = []
    for i in range(17):
        y0 = 60 + i * 45
        x0 = w / 2 - 30 + 15 * np.sin(i / 3.0)
        cv2.rectangle(img, (int(x0), y0), (int(x0 + 60), y0 + 35), 220, -1)
        lm.append([[x0, y0], [x0 + 60, y0], [x0, y0 + 35], [x0 + 60, y0 + 35]])
    return img, np.asarray(lm, np.float32)


def _photo_of_film(img):
    """The film on a bright, tilted panel with a slight colour cast (a phone photo)."""
    canvas = np.full((1200, 900, 3), 235, np.uint8)
    src = np.float32([[0, 0], [399, 0], [399, 899], [0, 899]])
    dst = np.float32([[260, 140], [640, 170], [620, 1050], [230, 1030]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), H, (900, 1200))
    mask = cv2.warpPerspective(np.ones((900, 400), np.uint8), H, (900, 1200)) > 0
    canvas[mask] = warped[mask]
    canvas[..., 0] = np.clip(canvas[..., 0].astype(int) + 8, 0, 255)
    return canvas, H, dst


class _Det:
    def __init__(self, name="main", calls=None):
        self.name, self.calls = name, calls if calls is not None else []

    def predict(self, image):
        self.calls.append(self.name)
        _, lm = _film()
        return LandmarkResult(landmarks=lm, scores=np.ones(17, np.float32))


def test_rectifier_is_noop_on_grey_film():
    img, _ = _film()
    rr = rectify_photo(img)
    assert not rr.applied and np.array_equal(rr.image, img) and np.allclose(rr.H, np.eye(3))
    # a grey image stored with three equal channels is not a photo either
    assert chroma_level(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)) == 0.0
    assert not rectify_photo(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)).applied


def test_rectifier_finds_and_straightens_film():
    img, lm = _film()
    canvas, H, dst = _photo_of_film(img)
    q, _ = find_film_quad(canvas)
    assert q is not None and np.abs(q - dst).max() < 15
    rr = rectify_photo(canvas)
    assert rr.applied and rr.image.ndim == 2 and rr.image.dtype == np.uint8
    lm_r = apply_h(rr.H, apply_h(H.astype(np.float64), lm))
    assert lm_r[0, :, 1].mean() < lm_r[-1, :, 1].mean()       # upright
    sx = np.ptp(lm_r[..., 0]) / np.ptp(lm[..., 0])
    sy = np.ptp(lm_r[..., 1]) / np.ptp(lm[..., 1])
    assert abs(sx / sy - 1) < 0.08                              # perspective removed


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_rot90_homography(k):
    img = np.zeros((30, 20), np.uint8)
    img[5, 7] = 255
    y, x = np.argwhere(np.rot90(img, k) == 255)[0]
    assert np.allclose(apply_h(_rot90_h(k, 20, 30), np.array([[7.0, 5.0]]))[0], [x, y])


def test_pipeline_grey_film_takes_ordinary_path():
    from spinecobb.pipeline import CobbPipeline

    img, _ = _film()
    calls = []
    p = CobbPipeline(detector=_Det("main", calls), photo_detector=_Det("photo", calls),
                     use_centerline=False, tta=False)
    assert p.rectify is True                                    # on by default
    res = p.measure(img)
    assert res.rectify.get("applied") is False and res.display_image is None and calls == ["main"]
    assert p.to_json(res)["rectified"] is None
    p2 = CobbPipeline(detector=_Det(), use_centerline=False, tta=False, rectify=False)
    assert "rectified" not in p2.to_json(p2.measure(img))


def test_pipeline_photo_uses_photo_model_and_reports_rectification():
    from spinecobb.pipeline import CobbPipeline

    img, _ = _film()
    canvas, _, _ = _photo_of_film(img)
    calls = []
    p = CobbPipeline(detector=_Det("main", calls), photo_detector=_Det("photo", calls),
                     use_centerline=False, tta=False)
    res = p.measure(canvas)
    assert res.rectify.get("applied") and calls == ["photo"]
    assert res.display_image is not None and res.image_shape == res.display_image.shape[:2]
    out = p.to_json(res)
    assert out["rectified"]["applied"] is True and out["rectified"]["film_outline_found"] is True


def test_photo_review_thresholds_default_to_tuned_set(monkeypatch):
    from spinecobb import pipeline as P

    assert P.DEFAULT_PHOTO_GATE is True
    p = P.CobbPipeline(detector=_Det(), use_centerline=False, tta=False, photo_gate=False)
    assert p.photo_gate is False and p.photo_config is None
    default = P.CobbPipeline(detector=_Det(), use_centerline=False, tta=False)
    loose = default.photo_config
    assert default.photo_gate is True and loose is not None and loose != p.config
    assert getattr(loose, "flag_without_outline") is True
    # photo_gate=False: a photo is judged by the standard thresholds; default: the tuned set
    img, _ = _film()
    canvas, _, _ = _photo_of_film(img)
    seen = []
    real_assess = P.assess

    def spy(*a, **kw):
        seen.append(a[5])
        return real_assess(*a, **kw)

    monkeypatch.setattr(P, "assess", spy)
    p.measure(canvas)
    default.measure(canvas)
    assert seen[0] is p.config
    assert seen[1] == loose


def test_api_switches(monkeypatch):
    from api import app as A

    seen = {}

    class Stub:
        def __init__(self, detector=None, tta=True, use_centerline=True, crop=True, straighten=None,
                     rectify=None, photo_gate=None):
            seen.update(rectify=rectify, photo_gate=photo_gate)
            self._detector, self.rectify, self.use_centerline, self.crop = detector, rectify, False, crop

    for var in ("SPINECOBB_PHOTO_GATE", "SPINECOBB_RECTIFY", "SPINECOBB_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    A._build_real_pipeline(Stub)
    assert seen == {"rectify": True, "photo_gate": True}
    monkeypatch.setenv("SPINECOBB_PHOTO_GATE", "0")
    monkeypatch.setenv("SPINECOBB_RECTIFY", "0")
    A._build_real_pipeline(Stub)
    assert seen == {"rectify": False, "photo_gate": False}


def test_default_photo_weights_resolve_to_release_file(monkeypatch):
    from spinecobb.pipeline import default_photo_landmark_weights

    monkeypatch.delenv("SPINECOBB_PHOTO_WEIGHTS", raising=False)
    assert Path(default_photo_landmark_weights()) == ROOT / "weights" / "landmark_photo.onnx"
    monkeypatch.setenv("SPINECOBB_PHOTO_WEIGHTS", "none")
    assert default_photo_landmark_weights() is None


def test_missing_photo_model_falls_back_to_ordinary_model(monkeypatch, tmp_path):
    from spinecobb import pipeline as P

    main = _Det()
    monkeypatch.setattr(P, "DEFAULT_PHOTO_LANDMARK_WEIGHTS", tmp_path / "absent.onnx")
    monkeypatch.delenv("SPINECOBB_PHOTO_WEIGHTS", raising=False)
    assert P.CobbPipeline(detector=main, use_centerline=False).photo_detector is main
    # an explicit path that does not exist: logged, then the ordinary model
    monkeypatch.setenv("SPINECOBB_PHOTO_WEIGHTS", str(tmp_path / "also_absent.onnx"))
    p = P.CobbPipeline(detector=main, use_centerline=False, tta=False)
    assert p.photo_detector is main
    canvas, _, _ = _photo_of_film(_film()[0])
    assert p.measure(canvas).rectify.get("applied")


def test_health_reports_photo_model():
    from fastapi.testclient import TestClient

    from api.app import create_app

    class W:
        def __init__(self, name):
            self.weights_path = Path("/secret/dir") / name

    class PL:
        rectify = True
        use_centerline = False
        crop = False
        _detector = W("landmark.onnx")
        _photo_detector = W("landmark_photo.onnx")
        _centerline = None

        def measure(self, image, tta=True):
            raise NotImplementedError

    with TestClient(create_app(pipeline=PL(), overlay_fn=lambda img, res: img)) as c:
        j = c.get("/api/health").json()
    assert j["models"]["photo_landmark"] == {"enabled": True, "loaded": True, "weights": "landmark_photo.onnx"}
    PL._photo_detector = None
    with TestClient(create_app(pipeline=PL(), overlay_fn=lambda img, res: img)) as c:
        j = c.get("/api/health").json()
    assert j["models"]["photo_landmark"] == {"enabled": True, "loaded": False, "weights": None}


@pytest.mark.slow
def test_real_photo_model_on_synthetic_photo():
    """The bundled photo model loads and a synthetic colour photo goes through end to end."""
    from spinecobb.pipeline import CobbPipeline

    canvas, _, _ = _photo_of_film(_film()[0])
    pl = CobbPipeline(tta=False)
    assert Path(pl.photo_detector.weights_path).name == "landmark_photo.onnx"
    payload = pl.to_json(pl.measure(canvas))
    assert payload["rectified"]["applied"] is True
    assert isinstance(payload["confidence"]["flagged"], bool)
