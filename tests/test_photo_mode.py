"""photo=auto|always|never, the rectification object and coordinate_space (synthetic arrays only)."""
import cv2
import numpy as np
import pytest

from spinecobb.types import LandmarkResult


def apply_h(H, pts):
    p = np.asarray(pts, np.float64)
    q = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1) @ np.asarray(H, np.float64).T
    return q[..., :2] / q[..., 2:3]


def _film(h=900, w=400):
    rng = np.random.default_rng(0)
    img = np.full((h, w), 40, np.uint8)
    img = cv2.add(img, cv2.GaussianBlur((rng.random((h, w)) * 120).astype(np.uint8), (0, 0), 6))
    for i in range(17):
        y0 = 60 + i * 45
        x0 = w / 2 - 30 + 15 * np.sin(i / 3.0)
        cv2.rectangle(img, (int(x0), y0), (int(x0 + 60), y0 + 35), 220, -1)
    return img


def _photo(turn=False):
    """The film on a bright tilted panel with a colour cast; optionally the whole photo turned a quarter."""
    img = _film()
    canvas = np.full((1200, 900, 3), 235, np.uint8)
    src = np.float32([[0, 0], [399, 0], [399, 899], [0, 899]])
    dst = np.float32([[260, 140], [640, 170], [620, 1050], [230, 1030]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), H, (900, 1200))
    mask = cv2.warpPerspective(np.ones((900, 400), np.uint8), H, (900, 1200)) > 0
    canvas[mask] = warped[mask]
    canvas[..., 0] = np.clip(canvas[..., 0].astype(int) + 8, 0, 255)
    film_corners = dst.astype(np.float64)
    if turn:   # 90 deg clockwise: (x, y) -> (h-1-y, x)
        hh = canvas.shape[0]
        canvas = np.ascontiguousarray(np.rot90(canvas, -1))
        film_corners = np.stack([hh - 1 - film_corners[:, 1], film_corners[:, 0]], 1)
    return canvas, film_corners


class _Det:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def predict(self, image):
        self.calls.append(self.name)
        h, w = image.shape[:2]
        lm = []
        for i in range(17):
            y0 = h * (0.05 + i * 0.05)
            x0 = w * 0.45
            lm.append([[x0, y0], [x0 + 0.1 * w, y0], [x0, y0 + 0.04 * h], [x0 + 0.1 * w, y0 + 0.04 * h]])
        return LandmarkResult(landmarks=np.asarray(lm, np.float32), scores=np.ones(17, np.float32))


def _pipe(**kw):
    from spinecobb.pipeline import CobbPipeline

    calls = []
    p = CobbPipeline(detector=_Det("main", calls), photo_detector=_Det("photo", calls),
                     use_centerline=False, tta=False, **kw)
    return p, calls


def test_photo_mode_default_and_validation():
    from spinecobb.pipeline import DEFAULT_PHOTO_MODE, check_photo_mode

    assert DEFAULT_PHOTO_MODE == "auto"
    assert _pipe()[0].photo_mode == "auto"
    assert _pipe(rectify=False)[0].photo_mode == "never"
    assert check_photo_mode(" Always ") == "always"
    with pytest.raises(ValueError):
        _pipe(photo_mode="sometimes")
    p, _ = _pipe()
    with pytest.raises(ValueError):
        p.measure(_film(), photo_mode="x")


def test_auto_grey_film_is_uploaded_space():
    p, calls = _pipe()
    js = p.to_json(p.measure(_film()))
    assert calls == ["main"] and js["coordinate_space"] == "uploaded"
    assert js["rectification"] == {"applied": False, "mode": "auto", "H": None, "H_inv": None,
                                   "rectified_size": None}


def test_always_sends_grey_film_through_photo_path():
    p, calls = _pipe()
    res = p.measure(_film(), photo_mode="always")
    js = p.to_json(res)
    assert calls == ["photo"] and res.rectify["applied"]
    assert js["coordinate_space"] == "rectified" and js["rectification"]["mode"] == "always"
    # the photo review thresholds were used (default photo gate)
    assert p.photo_config is not None
    rs = js["rectification"]["rectified_size"]
    assert (rs["height"], rs["width"]) == res.display_image.shape[:2] == (js["image"]["height"], js["image"]["width"])


def test_never_skips_photo_path_on_a_photo():
    canvas, _ = _photo()
    p, calls = _pipe()
    js = p.to_json(p.measure(canvas, photo_mode="never"))
    assert calls == ["main"] and js["coordinate_space"] == "uploaded"
    assert js["rectification"]["applied"] is False and js["rectification"]["mode"] == "never"
    assert js["image"] == {"width": 900, "height": 1200}


@pytest.mark.parametrize("turn", [False, True])
def test_matrix_maps_uploaded_film_onto_rectified_frame(turn):
    """H takes the film's corners in the uploaded photo to the corners of the
    rectified image (turns included); H_inv is its inverse."""
    canvas, corners = _photo(turn)
    p, calls = _pipe()
    res = p.measure(canvas)
    js = p.to_json(res)
    rc = js["rectification"]
    assert rc["applied"] and rc["mode"] == "auto" and js["coordinate_space"] == "rectified"
    H, Hi = np.asarray(rc["H"]), np.asarray(rc["H_inv"])
    assert np.allclose(H @ Hi, np.eye(3), atol=1e-6)
    w, h = rc["rectified_size"]["width"], rc["rectified_size"]["height"]
    assert h > w                                       # upright film
    mapped = apply_h(H, corners)
    frame = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    # each film corner lands near a corner of the rectified frame
    d = np.linalg.norm(mapped[:, None, :] - frame[None, :, :], axis=2).min(axis=1)
    assert d.max() < 0.03 * h, d
    # and the returned corners map back inside the uploaded photo
    pts = np.asarray([c for v in js["vertebrae"] for c in v["corners"]], np.float64)
    back = apply_h(Hi, pts)
    assert (back >= -1).all() and (back[:, 0] < canvas.shape[1]).all() and (back[:, 1] < canvas.shape[0]).all()


def test_api_photo_query_parameter(monkeypatch):
    from fastapi.testclient import TestClient

    from api.app import create_app

    seen = []

    class PL:
        def measure(self, image, tta=True, photo_mode=None):
            seen.append(photo_mode)
            raise RuntimeError("stop")

    def png():
        ok, buf = cv2.imencode(".png", _film())
        return buf.tobytes()

    with TestClient(create_app(pipeline=PL(), overlay_fn=lambda i, r: i)) as c:
        r = c.post("/api/measure?photo=sometimes", files={"file": ("x.png", png(), "image/png")})
        assert r.status_code == 422 and "photo" in r.json()["detail"]
        assert seen == []
        c.post("/api/measure?photo=ALWAYS", files={"file": ("x.png", png(), "image/png")})
        c.post("/api/measure", files={"file": ("x.png", png(), "image/png")})
    assert seen == ["always", None]


def test_api_photo_mode_env(monkeypatch):
    from api import app as A

    seen = {}

    class Stub:
        def __init__(self, detector=None, tta=True, use_centerline=True, crop=True, rectify=None,
                     photo_mode=None):
            seen["photo_mode"] = photo_mode
            self._detector, self.rectify, self.use_centerline, self.crop = detector, False, False, crop

    for v in ("SPINECOBB_PHOTO_MODE", "SPINECOBB_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(v, raising=False)
    A._build_real_pipeline(Stub)
    assert seen["photo_mode"] is None
    monkeypatch.setenv("SPINECOBB_PHOTO_MODE", "always")
    A._build_real_pipeline(Stub)
    assert seen["photo_mode"] == "always"
    monkeypatch.setenv("SPINECOBB_PHOTO_MODE", "bogus")
    A._build_real_pipeline(Stub)
    assert seen["photo_mode"] is None


def test_grey_film_under_always_is_not_flagged_for_a_missing_outline(monkeypatch):
    """A grey upload forced through the photo path has no film outline (its frame
    is the film): that alone must not flag it, nor add the outline reason."""
    import spinecobb.pipeline as pmod

    p, _ = _pipe()
    if p.photo_config is None or not getattr(p.photo_config, "flag_without_outline", False):
        pytest.skip("photo gate without the outline rule")
    outline_reason = "edges of the film were not found"
    res = p.measure(_film(), photo_mode="always")
    assert res.rectify["applied"] and res.rectify["chroma"] <= 1.0
    assert not any(outline_reason in r for r in res.confidence.reasons)
    assert res.confidence.details.get("grey_frame") == 1.0
    # the old behaviour, behind the option
    monkeypatch.setattr(pmod, "GREY_FRAME_NO_OUTLINE_FLAG", False)
    monkeypatch.setattr(pmod, "GREY_FRAME_STANDARD_GATE", False)
    res2 = p.measure(_film(), photo_mode="always")
    assert res2.confidence.flagged and any(outline_reason in r for r in res2.confidence.reasons)
    # a colour photo whose outline is not found keeps the rule
    monkeypatch.setattr(pmod, "GREY_FRAME_NO_OUTLINE_FLAG", True)
    monkeypatch.setattr(pmod, "GREY_FRAME_STANDARD_GATE", True)
    col = cv2.cvtColor(_film(), cv2.COLOR_GRAY2BGR)
    col[..., 0] = np.clip(col[..., 0].astype(int) + 12, 0, 255)
    res3 = p.measure(col, photo_mode="always")
    if res3.rectify.get("applied") and not res3.rectify.get("quad_found"):
        assert res3.confidence.flagged and any(outline_reason in r for r in res3.confidence.reasons)


def test_grey_frame_judged_with_ordinary_thresholds(monkeypatch):
    import spinecobb.pipeline as pmod

    p, _ = _pipe()
    if p.photo_config is None:
        pytest.skip("no photo gate")
    seen = []
    real = pmod.assess

    def spy(*a, **kw):
        seen.append(a[5])
        return real(*a, **kw)

    monkeypatch.setattr(pmod, "assess", spy)
    p.measure(_film(), photo_mode="always")
    assert seen[-1] is p.config
    monkeypatch.setattr(pmod, "GREY_FRAME_STANDARD_GATE", False)
    p.measure(_film(), photo_mode="always")
    assert seen[-1] is p.photo_config
