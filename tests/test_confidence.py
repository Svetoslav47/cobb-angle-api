from __future__ import annotations

import copy

import numpy as np
import pytest

from spinecobb.confidence import Confidence, ConfidenceConfig, assess
from spinecobb.geometry import measure_curves, synthetic_spine, tilt_profile
from spinecobb.types import BL, BR, TL, TR, CobbResult, LandmarkResult

S_KNOTS = [(0, 17), (2, 20), (9, -20), (15, 5), (16, 3)]
SHAPE = (1400, 1000)

EXPECTED_KEYS = {
    "n_vertebrae", "n_bad_corner_order", "n_nonconvex_quads", "n_corners_outside",
    "min_score", "mean_score", "min_centre_dy", "spacing_ratio_max", "width_ratio_max",
    "height_ratio_max", "min_gap_norm", "max_gap_norm", "n_passes", "n_passes_used",
    "pass_fraction_used", "landmark_spread_mean", "landmark_spread_max",
    "upper_presence_agreement", "upper_n_present", "upper_angle_range", "upper_angle_std",
    "lower_presence_agreement", "lower_n_present", "lower_angle_range", "lower_angle_std",
    "n_curves_min", "n_curves_max", "score_uncapped", "max_curve_deg",
}


def make_case(lm=None, scores=None, n_pass=6, noise=0.3, seed=0, passes=None):
    rng = np.random.default_rng(seed)
    if lm is None:
        lm = synthetic_spine(tilt_profile(S_KNOTS))
    lm = np.asarray(lm, np.float32)
    if scores is None:
        scores = np.full(lm.shape[0], 0.9, np.float32)
    fused = LandmarkResult(lm, np.asarray(scores, np.float32))
    if passes is None:
        passes = [LandmarkResult((lm + rng.normal(0, noise, lm.shape)).astype(np.float32), fused.scores)
                  for _ in range(n_pass)]
    cobb = measure_curves(lm)
    pass_cobbs = [measure_curves(p.landmarks) for p in passes]
    return fused, passes, cobb, pass_cobbs


def run(*args, **kw):
    fused, passes, cobb, pass_cobbs = make_case(*args, **kw)
    return assess(fused, passes, cobb, pass_cobbs, SHAPE)


def test_clean_case_not_flagged():
    c = run()
    assert isinstance(c, Confidence)
    assert not c.flagged and c.reasons == []
    assert c.score > 0.85
    assert set(c.details) == EXPECTED_KEYS
    assert all(isinstance(v, float) for v in c.details.values())


def test_single_pass_clean():
    fused, _, cobb, _ = make_case()
    c = assess(fused, [fused], cobb, [cobb], SHAPE)
    assert not c.flagged and set(c.details) == EXPECTED_KEYS


def test_missing_vertebra():
    lm = np.delete(synthetic_spine(tilt_profile(S_KNOTS)), 7, axis=0)
    c = run(lm=lm)
    assert c.flagged and c.score < 0.5
    assert any("16 vertebrae" in r for r in c.reasons)
    assert any("gap between vertebrae" in r or "spacing" in r for r in c.reasons)
    assert c.details["n_vertebrae"] == 16.0


def test_swapped_order():
    lm = synthetic_spine(tilt_profile(S_KNOTS))
    lm[[5, 6]] = lm[[6, 5]]
    c = run(lm=lm)
    assert c.flagged and any("out of top-to-bottom order" in r for r in c.reasons)
    assert c.details["min_centre_dy"] < 0


def test_crossed_quad():
    lm = synthetic_spine(tilt_profile(S_KNOTS))
    lm[4, [BL, BR]] = lm[4, [BR, BL]]   # bottom corners swapped -> bow-tie
    c = run(lm=lm)
    assert c.flagged
    assert any("crossed or non-convex" in r for r in c.reasons)
    assert any("swapped" in r for r in c.reasons)
    assert c.details["n_nonconvex_quads"] == 1.0


def test_pass_disagrees_by_15_degrees():
    fused, passes, cobb, pass_cobbs = make_case()
    bad = copy.deepcopy(pass_cobbs[2])
    bad.upper.angle_deg += 15.0
    pass_cobbs[2] = bad
    c = assess(fused, passes, cobb, pass_cobbs, SHAPE)
    assert c.flagged
    assert any("upper angle varies" in r for r in c.reasons)
    assert c.details["upper_angle_range"] == pytest.approx(15.0, abs=1.0)
    assert c.details["lower_angle_range"] < 2.0


def test_pass_disagrees_on_curve_existence():
    fused, passes, cobb, pass_cobbs = make_case()
    for i in (1, 2):
        pc = copy.deepcopy(pass_cobbs[i])
        pc.lower = None
        pass_cobbs[i] = pc
    c = assess(fused, passes, cobb, pass_cobbs, SHAPE)
    assert c.flagged and any("whether the lower curve exists" in r for r in c.reasons)
    assert c.details["lower_presence_agreement"] == pytest.approx(4 / 6)


def test_low_scores():
    scores = np.full(17, 0.9, np.float32)
    scores[10] = 0.1
    c = run(scores=scores)
    assert c.flagged and any("min score 0.10" in r for r in c.reasons)
    c = run(scores=np.full(17, 0.35, np.float32))
    assert c.flagged and any("low mean detector confidence" in r for r in c.reasons)


def test_unstable_landmarks():
    c = run(noise=12.0, seed=3)
    assert c.flagged and any("unstable" in r for r in c.reasons)
    assert c.details["landmark_spread_mean"] > 0.1


def test_corner_outside_image():
    lm = synthetic_spine(tilt_profile(S_KNOTS), top_centre=(20.0, 150.0))
    c = run(lm=lm)
    assert c.flagged and any("outside the image" in r for r in c.reasons)


def test_overlap_detected():
    lm = synthetic_spine(tilt_profile(S_KNOTS))
    lm[8:] -= np.array([0, 40], np.float32)   # push the lower spine up into T8
    c = run(lm=lm)
    assert c.flagged and any("overlapping" in r for r in c.reasons)


def test_vertebra_count_disagreement_across_passes():
    fused, passes, cobb, pass_cobbs = make_case()
    for i in (0, 1, 2, 3):
        passes[i] = LandmarkResult(passes[i].landmarks[:16], passes[i].scores[:16])
    c = assess(fused, passes, cobb, pass_cobbs[4:], SHAPE)
    assert c.flagged and any("vertebra count" in r for r in c.reasons)


def test_no_vertebrae():
    empty = LandmarkResult(np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32))
    c = assess(empty, [empty], CobbResult(), [CobbResult()], SHAPE)
    assert c.flagged and c.score == 0.0 and c.reasons == ["no vertebrae detected"]


def test_config_thresholds_are_used():
    fused, passes, cobb, pass_cobbs = make_case()
    bad = copy.deepcopy(pass_cobbs[0])
    bad.upper.angle_deg += 6.0
    pass_cobbs[0] = bad
    assert not assess(fused, passes, cobb, pass_cobbs, SHAPE).flagged
    strict = ConfidenceConfig(max_angle_range_deg=5.0)
    assert assess(fused, passes, cobb, pass_cobbs, SHAPE, strict).flagged


def test_max_trusted_angle_flags_severe_curves():
    fused, passes, cobb, pass_cobbs = make_case()
    c = assess(fused, passes, cobb, pass_cobbs, SHAPE)
    big = c.details["max_curve_deg"]
    assert big == pytest.approx(max(cu.angle_deg for cu in cobb.curves)) and not c.flagged
    c2 = assess(fused, passes, cobb, pass_cobbs, SHAPE, ConfidenceConfig(max_trusted_angle_deg=big - 1))
    assert c2.flagged and any("severe curve" in r for r in c2.reasons)
    c3 = assess(fused, passes, cobb, pass_cobbs, SHAPE, ConfidenceConfig(max_trusted_angle_deg=big + 1))
    assert not c3.flagged
