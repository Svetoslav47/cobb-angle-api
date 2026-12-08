"""The committee of corner models inside CobbPipeline (the default), its switch,
member fallback and the new confidence fields."""
import numpy as np

from spinecobb import pipeline as P
from spinecobb.types import LandmarkResult


def _lm(tilt):
    lm = []
    for i in range(17):
        y0 = 60 + i * 45
        x0 = 170 + 15 * np.sin(i / 3.0)
        a = np.radians(tilt * np.sin(i / 2.5))
        c, s = np.cos(a), np.sin(a)
        pts = np.array([[0, 0], [60, 0], [0, 35], [60, 35]], float) - [30, 17.5]
        lm.append(pts @ np.array([[c, -s], [s, c]]).T + [x0 + 30, y0 + 17.5])
    return np.asarray(lm, np.float32)


class _Det:
    def __init__(self, tilt, name):
        self.tilt, self.weights_path = tilt, "/x/%s.onnx" % name

    def predict(self, image):
        return LandmarkResult(landmarks=_lm(self.tilt), scores=np.ones(17, np.float32))


IMG = (np.random.default_rng(0).random((900, 400)) * 60).astype(np.uint8)


def _pipe(**kw):
    return P.CobbPipeline(detector=_Det(10, "a"), use_centerline=False, tta=False, rectify=False, **kw)


def test_committee_reports_median_curve_and_levels():
    p = _pipe(committee=True, committee_members=[_Det(14, "b"), _Det(40, "c")])
    res = p.measure(IMG)
    singles = [P.CobbPipeline(detector=_Det(t, n), use_centerline=False, tta=False, rectify=False).measure(IMG)
               for t, n in ((10, "a"), (14, "b"), (40, "c"))]
    ups = sorted(s.cobb.upper.angle_deg for s in singles)
    assert abs(res.cobb.upper.angle_deg - ups[1]) < 1e-9
    # corners and the flag stay with the default member
    assert np.allclose(res.landmarks.landmarks, singles[0].landmarks.landmarks)
    assert res.confidence.flagged == singles[0].confidence.flagged
    js = p.to_json(res)
    c = js["confidence"]
    assert c["level"] == "low" and c["members"] == ["a", "b", "c"]
    assert len(c["member_angles_deg"]["upper"]) == 3 and c["model_spread_deg"]["upper"] > 8.53
    assert js["upper_curve"]["angle_deg"] == round(ups[1], 1)


def test_committee_levels_thresholds():
    assert P.committee_level(3.0) == "high" and P.committee_level(5.0) == "medium"
    assert P.committee_level(9.0) == "low" and P.committee_level(None) is None


def test_switch_off_is_the_single_model():
    p0 = _pipe(committee=False, committee_members=[_Det(14, "b"), _Det(40, "c")])
    p1 = _pipe()
    r0, r1 = p0.measure(IMG), p1.measure(IMG)
    assert r0.cobb.upper.angle_deg == r1.cobb.upper.angle_deg
    for p, r in ((p0, r0), (p1, r1)):
        c = p.to_json(r)["confidence"]
        assert c["level"] is None and c["model_spread_deg"] is None and c["member_angles_deg"] is None
    assert p0.committee_status() == {"enabled": False}


def test_missing_members_fall_back_to_default(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "COMMITTEE_EXTRA", [tmp_path / "absent1.onnx", tmp_path / "absent2.onnx"])
    p = _pipe(committee=True)
    assert p.committee_members(False) == []
    res = p.measure(IMG)
    assert p.to_json(res)["confidence"]["level"] is None
    st = p.committee_status()
    assert st["enabled"] and st["members"] == ["a"]
    assert st["missing"] == ["absent1.onnx", "absent2.onnx"]


def test_committee_env_switch_in_api(monkeypatch):
    from api import app as A

    seen = {}

    class Stub:
        def __init__(self, detector=None, tta=True, use_centerline=True, crop=True, committee=None):
            seen["committee"] = committee
            self._detector, self.use_centerline, self.crop, self.committee = detector, False, crop, False

    for var in ("SPINECOBB_COMMITTEE", "SPINECOBB_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    A._build_real_pipeline(Stub)
    assert seen["committee"] is True
    monkeypatch.setenv("SPINECOBB_COMMITTEE", "0")
    A._build_real_pipeline(Stub)
    assert seen["committee"] is False


def test_member_paths_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SPINECOBB_COMMITTEE_WEIGHTS", "%s,%s" % (tmp_path / "m1.onnx", tmp_path / "m2.onnx"))
    p = _pipe(committee=True)
    assert p.committee_members(False) == [] and sorted(p.committee_status()["missing"]) == ["m1.onnx", "m2.onnx"]
    monkeypatch.setenv("SPINECOBB_COMMITTEE_WEIGHTS", "none")
    p2 = _pipe(committee=True)
    assert p2.committee_members(False) == [] and p2.committee_status()["missing"] == []


def test_default_member_files_are_in_the_release(monkeypatch):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for var in ("SPINECOBB_COMMITTEE_WEIGHTS", "SPINECOBB_COMMITTEE_PHOTO_WEIGHTS"):
        monkeypatch.delenv(var, raising=False)
    for w in P.COMMITTEE_EXTRA + P.COMMITTEE_PHOTO_EXTRA:
        assert Path(w).is_file() and Path(w).parent == root / "weights", w
    assert [Path(w).name for w in P.COMMITTEE_EXTRA] == ["landmark_alt.onnx", "landmark_upstream.onnx"]
    assert [Path(w).name for w in P.COMMITTEE_PHOTO_EXTRA] == ["landmark_alt.onnx", "landmark.onnx"]


def test_health_lists_committee():
    from fastapi.testclient import TestClient

    from api.app import create_app

    p = _pipe(committee=True, committee_members=[_Det(14, "b"), _Det(40, "c")])
    with TestClient(create_app(pipeline=p, overlay_fn=lambda i, r: i)) as c:
        j = c.get("/api/health").json()
    cm = j["models"]["committee"]
    assert cm["enabled"] is True and cm["members"] == ["a", "b", "c"] and cm["missing"] == []
