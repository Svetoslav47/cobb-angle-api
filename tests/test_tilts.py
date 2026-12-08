"""Endplate tilts per vertebra in the response; the Cobb angle between any two
vertebrae is |tilt_superior(upper) - tilt_inferior(lower)| (synthetic spines only)."""
import numpy as np
import pytest

from spinecobb.geometry import endplate_tilts, synthetic_spine, tilt_profile
from spinecobb.types import LandmarkResult


def _pipe(lm):
    from spinecobb.pipeline import CobbPipeline

    class Det:
        def predict(self, image):
            return LandmarkResult(landmarks=lm, scores=np.ones(len(lm), np.float32))

    return CobbPipeline(detector=Det(), use_centerline=False, tta=False, rectify=False)


def _angle(js, upper, lower):
    v = {x["name"]: x for x in js["vertebrae"]}
    return abs(v[upper]["tilt_superior_deg"] - v[lower]["tilt_inferior_deg"])


@pytest.mark.parametrize("knots", [
    [(0, 0), (3, 14), (9, -18), (14, 10), (16, 4)],          # S-curve
    [(0, -5), (8, 40), (16, -35)],                           # large curves
])
def test_tilts_in_response_and_angle_formula(knots):
    lm = synthetic_spine(tilt_profile(knots))
    p = _pipe(lm)
    res = p.measure(np.zeros((1400, 1000), np.uint8))
    js = p.to_json(res)
    sup, inf = endplate_tilts(np.asarray(res.landmarks.landmarks))
    for i, v in enumerate(js["vertebrae"]):
        assert v["tilt_superior_deg"] == round(float(sup[i]), 1)
        assert v["tilt_inferior_deg"] == round(float(inf[i]), 1)
    # the reported curves are reproduced by the formula from the rounded tilts
    curves = [c for c in js["all_curves"]] + [js["upper_curve"], js["lower_curve"]]
    assert any(c is not None for c in curves)
    for c in curves:
        if c is None:
            continue
        assert _angle(js, c["upper_end_vertebra"], c["lower_end_vertebra"]) == pytest.approx(c["angle_deg"], abs=0.11)
    # and for any pair: the exact difference of the stored tilts
    assert abs(float(sup[2]) - float(inf[12])) == pytest.approx(
        _angle(js, js["vertebrae"][2]["name"], js["vertebrae"][12]["name"]), abs=0.11)


def test_tilt_sign_convention():
    """Positive when the image-right end of the endplate is lower in the image."""
    lm = synthetic_spine([10.0] * 17)
    sup, inf = endplate_tilts(lm)
    assert np.allclose(sup, 10.0, atol=1e-3) and np.allclose(inf, 10.0, atol=1e-3)
    lm2 = synthetic_spine([-7.0] * 17)
    assert np.allclose(endplate_tilts(lm2)[0], -7.0, atol=1e-3)


def test_example_script(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    lm = synthetic_spine(tilt_profile([(0, 0), (3, 14), (9, -18), (14, 10), (16, 4)]))
    p = _pipe(lm)
    js = p.to_json(p.measure(np.zeros((1400, 1000), np.uint8)))
    f = tmp_path / "r.json"
    f.write_text(json.dumps(js))
    c = js["all_curves"][0]
    script = Path(__file__).resolve().parents[1] / "examples" / "angle_between.py"
    out = subprocess.run([sys.executable, str(script), str(f), c["upper_end_vertebra"], c["lower_end_vertebra"]],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert abs(float(out.stdout.split(":")[1].split()[0]) - c["angle_deg"]) <= 0.11
    bad = subprocess.run([sys.executable, str(script), str(f), "L5", "T1"], capture_output=True, text=True)
    assert bad.returncode == 1
