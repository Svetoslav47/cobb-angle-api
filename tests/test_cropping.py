from __future__ import annotations

import json
import math

import numpy as np
import pytest

from spinecobb.centerline import CenterlineResult
from spinecobb.cropping import (FRAMING_PATH, CropDecision, CropFraming, band_width_px, crop_image, plan_crop,
                                spine_geometry, target_box, to_original)

FR = CropFraming(top_frac=0.05, bottom_frac=0.1, left_frac=0.2, right_frac=0.25, noop_keep=0.9,
                 min_length_to_width=4.0, max_length_to_width=40.0, min_component_frac=0.6, min_row_coverage=0.6)


def line(x=500.0, y0=1000.0, y1=2000.0, n=200, wobble=0.0):
    y = np.linspace(y0, y1, n)
    x = x + wobble * np.sin(np.linspace(0, np.pi, n))
    return np.stack([x, y], axis=1).astype(np.float32)


def cl(points, **meta):
    m = {"component_frac": 1.0, "row_coverage": 1.0}
    m.update(meta)
    return CenterlineResult(points=np.asarray(points, np.float32), quality=0.9, meta=m)


def band_prob(hw_net=(512, 256), rows=(100, 400), cols=(120, 136)):
    p = np.zeros((2,) + tuple(hw_net), np.float32)
    p[0, rows[0]:rows[1], cols[0]:cols[1]] = 0.9
    return p


def test_packaged_framing_loads_and_is_sane():
    assert FRAMING_PATH.is_file()
    raw = json.loads(FRAMING_PATH.read_text())
    assert "params" in raw and "train_stats" in raw and "centerline_weights_sha256" in raw
    fr = CropFraming.load()
    for k in ("top_frac", "bottom_frac", "left_frac", "right_frac"):
        assert 0.0 <= getattr(fr, k) < 0.5, k
    assert 0.75 <= fr.noop_keep <= 0.97
    assert 0 < fr.min_length_to_width < fr.max_length_to_width


def test_from_dict_ignores_unknown_keys(tmp_path):
    p = tmp_path / "f.json"
    p.write_text(json.dumps({"params": {"top_frac": 0.1, "bogus": 3}, "note": "x"}))
    fr = CropFraming.load(p)
    assert fr.top_frac == 0.1 and fr.meta == {"note": "x"}


def test_crop_box_from_centreline_margins_and_clipping():
    pts = line(x=500, y0=1000, y1=2000, wobble=60)          # L = 1000, x 500..560
    d = plan_crop(cl(pts), None, (4000, 1500), FR)
    assert d.status == "cropped" and d.applied and not d.fallback
    x0, y0, x1, y1 = d.box
    assert y0 == pytest.approx(1000 - 50, abs=1.5) and y1 == pytest.approx(2000 + 100, abs=2)
    assert x0 == pytest.approx(500 - 200, abs=1.5) and x1 == pytest.approx(560 + 250, abs=2)
    # the whole centreline is inside the crop
    assert pts[:, 0].min() >= x0 and pts[:, 0].max() < x1 and pts[:, 1].min() >= y0 and pts[:, 1].max() < y1
    # near the image edge the box is clipped, never padded
    d2 = plan_crop(cl(line(x=50, y0=20, y1=1000)), None, (4000, 1500), FR)
    assert d2.box[0] == 0 and d2.box[1] == 0


def test_noop_when_image_already_framed():
    d = plan_crop(cl(line(x=300, y0=30, y1=1950)), None, (2000, 600), FR)
    assert d.status == "noop" and d.box is None and d.target_box is not None and not d.applied


@pytest.mark.parametrize("result,meta,prob,why", [
    (np.zeros((0, 2)), {}, None, "no spine"),
    (line(y0=1000, y1=1020, n=15), {}, None, "too short"),
    (line(), {"component_frac": 0.3}, None, "fragmented"),
    (line(), {"row_coverage": 0.2}, None, "broken"),
    # 1000 px long but the band is 16 px wide at net res of a 1500 px image -> 94 px: ratio 10.7 OK;
    # 300 px wide -> ratio 3.3: too short for its width
    (line(), {}, band_prob(cols=(100, 151)), "too short for the spine width"),
])
def test_fallback_on_implausible_centreline(result, meta, prob, why):
    d = plan_crop(cl(result, **meta), prob, (4000, 1500), FR)
    assert d.status == "fallback" and d.box is None and d.fallback and why in d.reason


def test_plausible_with_band_width():
    d = plan_crop(cl(line()), band_prob(), (4000, 1500), FR)
    assert d.status == "cropped"
    assert d.geometry["width"] == pytest.approx(16 * 1500 / 256.0)
    assert d.geometry["length_to_width"] == pytest.approx(1000 / (16 * 1500 / 256.0), rel=1e-3)


def test_none_centreline_is_fallback():
    assert plan_crop(None, None, (100, 100), FR).status == "fallback"


def test_band_width_handles_missing_prob():
    assert math.isnan(band_width_px(None, (100, 100)))
    assert math.isnan(band_width_px(np.zeros((2, 64, 32), np.float32), (100, 100)))


def test_crop_and_back_to_original():
    img = np.arange(100 * 80, dtype=np.uint16).reshape(100, 80).astype(np.uint8)
    box = (10, 20, 50, 90)
    sub = crop_image(img, box)
    assert sub.shape == (70, 40) and sub.flags["C_CONTIGUOUS"] and sub[0, 0] == img[20, 10]
    lm = np.zeros((2, 4, 2), np.float32)
    back = to_original(lm, box)
    assert np.all(back[..., 0] == 10) and np.all(back[..., 1] == 20)
    assert to_original(lm, None) is not None and np.all(to_original(lm, None) == 0)


def test_geometry_and_target_box_agree():
    g = spine_geometry(cl(line()), None, (4000, 1500))
    assert g["length"] == pytest.approx(1000) and math.isnan(g["width"])
    assert target_box(g, FR) == plan_crop(cl(line()), None, (4000, 1500), FR).box
    assert isinstance(CropDecision("noop"), CropDecision)


def test_partial_spine_reason_names_the_edge():
    from spinecobb.cropping import partial_spine_reason
    wide = band_prob(cols=(100, 151))                      # ratio ~3: too short for its width
    # the spine line runs off the top edge
    d = plan_crop(cl(line(y0=10, y1=1000)), wide, (4000, 1500), FR)
    assert d.fallback
    r = partial_spine_reason(d, FR)
    assert "only part of the spine is visible" in r and "top edge" in r and "bottom" not in r
    # off both edges
    d = plan_crop(cl(line(y0=5, y1=3990)), band_prob(cols=(0, 250)), (4000, 1500), FR)
    assert "top and bottom edges" in partial_spine_reason(d, FR)
    # short but inside the image: a different, still honest reason
    d = plan_crop(cl(line()), wide, (4000, 1500), FR)
    assert "short stretch" in partial_spine_reason(d, FR)
    # a full spine (cropped / noop) or another fallback cause: no reason
    assert partial_spine_reason(plan_crop(cl(line()), band_prob(), (4000, 1500), FR), FR) == ""
    assert partial_spine_reason(plan_crop(cl(line(), component_frac=0.3), None, (4000, 1500), FR), FR) == ""
    assert partial_spine_reason(None, FR) == ""
