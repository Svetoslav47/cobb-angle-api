"""v3.1: the angle source per path, the large-curve rule (highest member
reported when the members disagree widely and the centreline shows a large
curve), their switches and the response fields that say where each reported
curve comes from; v3.2: per-curve level, the large-curve hint and
the photo-path default of the rule."""
import json

import numpy as np

from spinecobb import committee as C
from spinecobb import pipeline as P
from spinecobb.centerline.curves import CenterlineCurve, CenterlineResult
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

STD = {"enabled": True, "min_spread_deg": 5.0, "min_centreline_deg": 45.0}


# ---------------------------------------------------------------- the rule
def test_pick_fires_on_spread_and_centreline():
    assert C.severe_pick([32.6, 75.2, 34.5], 59.2, STD) == 1


def test_pick_needs_spread_above_threshold():
    assert C.severe_pick([40.0, 45.0, 42.0], 60.0, STD) is None       # spread 5.0 is not > 5
    assert C.severe_pick([40.0, 45.1, 42.0], 60.0, STD) == 1


def test_pick_needs_centreline_at_least_threshold():
    assert C.severe_pick([39.9, 53.0, 36.2], 44.4, STD) is None
    assert C.severe_pick([39.9, 53.0, 36.2], 45.0, STD) == 1


def test_pick_missing_or_bad_centreline_never_fires():
    assert C.severe_pick([30.0, 70.0, 31.0], None, STD) is None
    assert C.severe_pick([30.0, 70.0, 31.0], float("nan"), STD) is None


def test_pick_disabled_or_missing_rule():
    assert C.severe_pick([30.0, 70.0, 31.0], 60.0, dict(STD, enabled=False)) is None
    assert C.severe_pick([30.0, 70.0, 31.0], 60.0, None) is None


def test_packaged_thresholds_and_photo_setting():
    r = C.load_severe_rule()
    assert r["enabled"] is True
    assert r["standard"]["min_spread_deg"] == 5.0 and r["standard"]["min_centreline_deg"] == 45.0
    # v3.2: off by default on the photo path; its thresholds stay for the hint
    assert r["photo"]["enabled"] is False and r["photo"]["min_centreline_deg"] == 50.0
    assert C.severe_pick([30.0, 70.0, 31.0], 47.0, r["standard"]) == 1
    assert C.severe_pick([30.0, 70.0, 31.0], 80.0, r["photo"]) is None
    on = dict(r["photo"], enabled=True)
    # centreline 47 deg: fires on the standard path, not with the photo thresholds
    assert C.severe_pick([30.0, 70.0, 31.0], 47.0, on) is None and C.severe_pick([30.0, 70.0, 31.0], 50.0, on) == 1


def test_missing_block_means_off(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"members": []}))
    r = C.load_severe_rule(p)
    assert r["enabled"] is False and r["photo"]["enabled"] is False


def test_photo_block_cannot_enable_when_rule_off(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"severe_rule": {"enabled": False, "photo": {"enabled": True}}}))
    assert C.load_severe_rule(p)["photo"]["enabled"] is False


# ---------------------------------------------------------------- pipeline
class _Centre:
    """Injected method-2 estimator with fixed upper / lower angles."""

    def __init__(self, upper, lower=None):
        self.upper, self.lower = upper, lower

    def predict(self, image):
        h = image.shape[0]
        pts = np.stack([np.full(50, 200.0), np.linspace(40, h - 40, 50)], 1).astype(np.float32)

        def cc(a, region):
            return None if a is None else CenterlineCurve(angle_deg=a, region=region, convex_side="left",
                                                          top_xy=(200.0, 50.0), bottom_xy=(200.0, 500.0),
                                                          apex_xy=(210.0, 300.0))
        return CenterlineResult(points=pts, upper=cc(self.upper, "thoracic"), lower=cc(self.lower, "lumbar"),
                                quality=0.9)


def _pipe(centre=None, **kw):
    kw.setdefault("committee", True)
    kw.setdefault("committee_members", [_Det(14, "b"), _Det(40, "c")])
    return P.CobbPipeline(detector=_Det(10, "a"), tta=False, rectify=False, crop=False,
                          use_centerline=centre is not None, centerline=centre, **kw)


def _single_uppers():
    return [P.CobbPipeline(detector=_Det(t, n), use_centerline=False, tta=False, rectify=False).measure(IMG)
            .cobb.upper.angle_deg for t, n in ((10, "a"), (14, "b"), (40, "c"))]


def test_pipeline_reports_highest_member_when_rule_fires():
    ups = _single_uppers()
    assert max(ups) - min(ups) > 5 and int(np.argmax(ups)) == 2
    p = _pipe(_Centre(upper=80.0))
    res = p.measure(IMG)
    assert abs(res.cobb.upper.angle_deg - max(ups)) < 1e-9
    js = p.to_json(res)
    c = js["confidence"]
    assert c["severe_rule"]["upper"] is True and c["reported_member"]["upper"] == "c"
    assert C.SEVERE_RULE_REASON in c["reasons"]
    assert js["upper_curve"]["angle_deg"] == round(max(ups), 1)
    # the level still comes from the spread alone
    assert c["level"] == P.committee_level(max(c["model_spread_deg"].values()))


def test_pipeline_keeps_median_with_small_centreline():
    ups = _single_uppers()
    p = _pipe(_Centre(upper=20.0))
    res = p.measure(IMG)
    assert abs(res.cobb.upper.angle_deg - sorted(ups)[1]) < 1e-9
    c = p.to_json(res)["confidence"]
    assert c["severe_rule"] == {"upper": False, "lower": False}
    assert C.SEVERE_RULE_REASON not in c["reasons"]


def test_pipeline_missing_centreline_curve_keeps_median():
    ups = _single_uppers()
    res = _pipe(_Centre(upper=None)).measure(IMG)
    assert abs(res.cobb.upper.angle_deg - sorted(ups)[1]) < 1e-9
    res = _pipe(None).measure(IMG)                       # no centreline model at all
    assert abs(res.cobb.upper.angle_deg - sorted(ups)[1]) < 1e-9


def test_switch_off_is_exactly_the_median():
    ups = _single_uppers()
    p = _pipe(_Centre(upper=80.0), severe_rule=False)
    res = p.measure(IMG)
    assert abs(res.cobb.upper.angle_deg - sorted(ups)[1]) < 1e-9
    c = p.to_json(res)["confidence"]
    assert c["severe_rule"] == {"upper": False, "lower": False}
    assert C.SEVERE_RULE_REASON not in c["reasons"]
    assert p.committee_status()["severe_rule"]["enabled"] is False


def test_committee_off_never_applies():
    p = _pipe(_Centre(upper=80.0), committee=False)
    res = p.measure(IMG)
    assert abs(res.cobb.upper.angle_deg - _single_uppers()[0]) < 1e-9
    c = p.to_json(res)["confidence"]
    assert c["severe_rule"] is None and c["reported_member"] is None
    assert C.SEVERE_RULE_REASON not in c["reasons"]


def test_fuse_uses_photo_thresholds_on_photo_path():
    p = _pipe(None, severe_rule="all")
    singles = [P.CobbPipeline(detector=_Det(t, n), use_centerline=False, tta=False, rectify=False).measure(IMG).cobb
               for t, n in ((10, "a"), (14, "b"), (40, "c"))]
    centre = type("Cl", (), {"upper": type("U", (), {"angle_deg": 47.0})(), "lower": None})()
    _, std = p._committee_fuse(singles[0], singles[1:], ["a", "b", "c"], centre=centre, photo=False)
    _, ph = p._committee_fuse(singles[0], singles[1:], ["a", "b", "c"], centre=centre, photo=True)
    assert std["severe_rule"]["upper"] is True and std["upper"]["from"] == "c"
    assert ph["severe_rule"]["upper"] is False and ph["upper"]["from"] == "b"


def test_health_shows_rule_and_thresholds():
    from fastapi.testclient import TestClient

    from api.app import create_app

    with TestClient(create_app(pipeline=_pipe(None), overlay_fn=lambda i, r: i)) as cl:
        sr = cl.get("/api/health").json()["models"]["committee"]["severe_rule"]
    assert sr["enabled"] is True
    assert sr["standard"] == {"enabled": True, "min_spread_deg": 5.0, "min_centreline_deg": 45.0}
    assert sr["photo"]["min_centreline_deg"] == 50.0 and sr["photo"]["enabled"] is False and sr["mode"] == "default"


def test_env_switch_in_api(monkeypatch):
    from api import app as A

    seen = {}

    class Stub:
        def __init__(self, detector=None, tta=True, use_centerline=True, crop=True, committee=None, severe_rule=None):
            seen["severe_rule"] = severe_rule
            self._detector, self.use_centerline, self.crop, self.committee = detector, False, crop, False

    for var in ("SPINECOBB_SEVERE_RULE", "SPINECOBB_COMMITTEE", "SPINECOBB_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    A._build_real_pipeline(Stub)
    assert seen["severe_rule"] is True
    monkeypatch.setenv("SPINECOBB_SEVERE_RULE", "0")
    A._build_real_pipeline(Stub)
    assert seen["severe_rule"] is False


# ---------------------------------------------------------------- angle source (A) and curve sources (C)
def test_packaged_angle_source_defaults(tmp_path):
    assert C.load_angle_source() == {"standard": "committee", "photo": "primary"}
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"members": []}))
    assert C.load_angle_source(p) == {"standard": "committee", "photo": "committee"}
    import pytest
    with pytest.raises(ValueError):
        C.check_angle_source("mean")


def _uppers_and_names():
    return _single_uppers(), ["a", "b", "c"]


def test_standard_default_is_median_and_says_so():
    ups, names = _uppers_and_names()
    p = _pipe(_Centre(upper=20.0))
    assert p.angle_source == {"standard": "committee", "photo": "primary"}
    js = p.to_json(p.measure(IMG))
    k = int(np.argsort(ups)[1])
    assert js["upper_curve"]["angle_deg"] == round(ups[k], 1)
    assert js["upper_curve"]["source"] == {"member": names[k], "selection": "median"}
    rc = js["reported_curves"]
    assert rc["all_curves_from"] == "a" and rc["angle_source"] == "committee"
    assert rc["from_other_model"]["upper"] is (names[k] != "a") and ("upper curve" in rc["note"] or "both reported curves" in rc["note"])
    assert rc["authoritative"] == ["upper_curve", "lower_curve"]


def test_primary_source_keeps_level_from_all_members():
    ups, _ = _uppers_and_names()
    for p, kw in ((_pipe(_Centre(upper=20.0), angle_source="primary"), {}),
                  (_pipe(_Centre(upper=20.0)), {"angle_source": "primary"})):     # constructor / per call
        js = p.to_json(p.measure(IMG, **kw))
        assert js["upper_curve"]["angle_deg"] == round(ups[0], 1)
        assert js["upper_curve"]["source"] == {"member": "a", "selection": "primary"}
        c = js["confidence"]
        assert c["members"] == ["a", "b", "c"] and len(c["member_angles_deg"]["upper"]) == 3
        assert c["level"] == P.committee_level(max(c["model_spread_deg"].values()))
        assert js["reported_curves"]["angle_source"] == "primary"
        assert js["reported_curves"]["from_other_model"] == {"upper": False, "lower": False}


def test_primary_source_equals_committee_off():
    a = _pipe(_Centre(upper=20.0), angle_source="primary")
    b = _pipe(_Centre(upper=20.0), committee=False)
    ra, rb = a.measure(IMG), b.measure(IMG)
    for s in ("upper", "lower"):
        ca, cb = getattr(ra.cobb, s), getattr(rb.cobb, s)
        assert (ca is None) == (cb is None) and (ca is None or ca.angle_deg == cb.angle_deg)


def test_rule_on_top_of_primary_reports_highest():
    ups, _ = _uppers_and_names()
    p = _pipe(_Centre(upper=80.0), angle_source="primary")
    js = p.to_json(p.measure(IMG))
    assert js["upper_curve"]["angle_deg"] == round(max(ups), 1)
    assert js["upper_curve"]["source"] == {"member": "c", "selection": "highest"}
    assert js["reported_curves"]["from_other_model"]["upper"] is True
    assert C.SEVERE_RULE_REASON in js["confidence"]["reasons"]


def test_photo_path_default_source_is_primary():
    p = _pipe(None)
    singles = [P.CobbPipeline(detector=_Det(t, n), use_centerline=False, tta=False, rectify=False).measure(IMG).cobb
               for t, n in ((10, "a"), (14, "b"), (40, "c"))]
    fused, info = p._committee_fuse(singles[0], singles[1:], ["a", "b", "c"], photo=True,
                                    source=p.angle_source["photo"])
    assert info["upper"]["selection"] == "primary" and fused.upper is singles[0].upper


def test_bad_angle_source_raises():
    import pytest
    with pytest.raises(ValueError):
        _pipe(None).measure(IMG, angle_source="median")
    with pytest.raises(ValueError):
        _pipe(None, angle_source="x")


def test_api_angle_source_query_and_health():
    import cv2
    from fastapi.testclient import TestClient

    from api.app import create_app

    ok, buf = cv2.imencode(".png", IMG)
    seen = []

    class Spy(P.CobbPipeline):
        def measure(self, image, photo_mode=None, angle_source=None):
            seen.append(angle_source)
            return super().measure(image, photo_mode=photo_mode, angle_source=angle_source)

    p = Spy(detector=_Det(10, "a"), tta=False, rectify=False, use_centerline=False, committee=True,
            committee_members=[_Det(14, "b"), _Det(40, "c")])
    with TestClient(create_app(pipeline=p, overlay_fn=lambda i, r: i)) as cl:
        f = {"file": ("x.png", buf.tobytes(), "image/png")}
        r = cl.post("/api/measure?angle_source=median", files=f)
        assert r.status_code == 422 and "angle_source" in r.json()["detail"]
        r = cl.post("/api/measure?angle_source=PRIMARY", files=f)
        assert r.status_code == 200 and r.json()["upper_curve"]["source"]["selection"] == "primary"
        assert cl.post("/api/measure", files=f).status_code == 200
        h = cl.get("/api/health").json()["models"]["angle_source"]
    assert seen == ["primary", None]
    assert h == {"standard": "committee", "photo": "primary"}


def test_angle_source_env_in_api(monkeypatch):
    from api import app as A

    seen = {}

    class Stub:
        def __init__(self, detector=None, tta=True, use_centerline=True, crop=True, committee=None,
                     severe_rule=None, angle_source=None):
            seen["src"] = angle_source
            self._detector, self.use_centerline, self.crop, self.committee = detector, False, crop, False

    for var in ("SPINECOBB_ANGLE_SOURCE", "SPINECOBB_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    A._build_real_pipeline(Stub)
    assert seen["src"] is None                      # committee.json defaults
    monkeypatch.setenv("SPINECOBB_ANGLE_SOURCE", "primary")
    A._build_real_pipeline(Stub)
    assert seen["src"] == "primary"
    monkeypatch.setenv("SPINECOBB_ANGLE_SOURCE", "bogus")
    A._build_real_pipeline(Stub)
    assert seen["src"] is None                      # invalid: logged and ignored



# ---------------------------------------------------------------- v3.2: per-curve level, hint, photo default
def test_curve_level_definition():
    L = P.curve_level
    assert L(2.0, 3.0) == "high"                       # both curves within the high threshold
    assert L(2.0, 6.0) == "medium"                     # the other curve is medium: this one is medium
    assert L(2.0, 12.0) == "medium" and L(2.0, 12.5) == "low"   # other curve badly disputed
    assert L(9.0, 9.0) == "low" and L(8.0, 8.0) == "medium"
    assert L(15.0, 15.0) == "low"                      # the disputed curve itself
    assert L(None, 3.0) is None


def test_pipeline_curve_level_and_level_unchanged():
    p = _pipe(_Centre(upper=20.0))
    c = p.to_json(p.measure(IMG))["confidence"]
    img = max(c["model_spread_deg"].values())
    assert c["level"] == P.committee_level(img)        # image level exactly as before
    for s in ("upper", "lower"):
        if c["member_angles_deg"][s] and max(c["member_angles_deg"][s]) > 0:
            assert c["curve_level"][s] == P.curve_level(c["model_spread_deg"][s], img) or \
                abs(c["model_spread_deg"][s] - P.COMMITTEE_LOW_DEG) < 0.06


def test_hint_reported_even_when_rule_does_not_replace():
    ups = _single_uppers()
    for kw in ({"severe_rule": False}, {}):
        p = _pipe(_Centre(upper=80.0), angle_source="primary", **kw)
        js = p.to_json(p.measure(IMG))
        c = js["confidence"]
        assert c["large_curve_suspected"]["upper"] is True
        if kw:   # rule off: the primary's angle stays, only the hint says "large curve"
            assert c["severe_rule"]["upper"] is False and js["upper_curve"]["angle_deg"] == round(ups[0], 1)
        else:
            assert c["severe_rule"]["upper"] is True and js["upper_curve"]["angle_deg"] == round(max(ups), 1)
    c = _pipe(_Centre(upper=20.0)).to_json(_pipe(_Centre(upper=20.0)).measure(IMG))["confidence"]
    assert c["large_curve_suspected"]["upper"] is False


def test_photo_path_rule_off_by_default_hint_on_all_forces():
    singles = [P.CobbPipeline(detector=_Det(t, n), use_centerline=False, tta=False, rectify=False).measure(IMG).cobb
               for t, n in ((10, "a"), (14, "b"), (40, "c"))]
    centre = type("Cl", (), {"upper": type("U", (), {"angle_deg": 80.0})(), "lower": None})()
    for mode, fires in ((None, False), ("all", True), (False, False)):
        p = _pipe(None) if mode is None else _pipe(None, severe_rule=mode)
        _, info = p._committee_fuse(singles[0], singles[1:], ["a", "b", "c"], centre=centre, photo=True,
                                    source="primary")
        assert info["upper"]["severe_rule"] is fires
        assert info["upper"]["large_curve_suspected"] is True
        assert info["upper"]["from"] == ("c" if fires else "a")
    # films: on by default
    _, info = _pipe(None)._committee_fuse(singles[0], singles[1:], ["a", "b", "c"], centre=centre, photo=False)
    assert info["upper"]["severe_rule"] is True


def test_severe_rule_env_all(monkeypatch):
    from api import app as A

    seen = {}

    class Stub:
        def __init__(self, detector=None, tta=True, use_centerline=True, crop=True, committee=None,
                     severe_rule=None, angle_source=None):
            seen["sr"] = severe_rule
            self._detector, self.use_centerline, self.crop, self.committee = detector, False, crop, False

    for var in ("SPINECOBB_SEVERE_RULE", "SPINECOBB_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    for v, want in (("all", "all"), ("ALL", "all"), ("0", False), ("1", True), ("", True)):
        monkeypatch.setenv("SPINECOBB_SEVERE_RULE", v)
        A._build_real_pipeline(Stub)
        assert seen["sr"] == want


def test_health_reports_mode_and_curve_threshold():
    p = _pipe(None, severe_rule="all")
    st = p.committee_status()
    assert st["severe_rule"]["mode"] == "all" and st["severe_rule"]["photo"]["enabled"] is True
    assert st["levels_deg"]["curve_other_max"] == 12.0
