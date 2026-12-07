from __future__ import annotations

import numpy as np
import pytest

from spinecobb.geometry import (
    aasce_cobb_angles,
    angle_between_lines,
    endplate_tilts,
    measure_curves,
    mirror_landmarks,
    synthetic_spine,
    tilt_profile,
    turning_points,
)
from spinecobb.types import BL, BR, TL, TR

W = 1000.0

S_KNOTS = [(0, 17), (2, 20), (9, -20), (15, 5), (16, 3)]           # 40 thoracic, 25 lumbar
C_THORACIC = [(0, -13), (3, -15), (10, 15), (16, 14)]              # 30 thoracic only
L_ONLY = [(0, 0), (10, 0), (16, -20)]                              # 20 lumbar only
SEVERE = [(0, 44), (2, 45), (10, -45), (16, -44)]                  # 90 thoracic


def spine(knots, n=17, **kw):
    return synthetic_spine(tilt_profile(knots, n), **kw)


def summary(c):
    return (round(c.angle_deg, 3), c.upper_end, c.lower_end, c.region, c.convex_side)


# ---------------------------------------------------------------- basics
def test_angle_between_lines():
    assert angle_between_lines(((0, 0), (10, 0)), ((0, 0), (10, 10))) == pytest.approx(45.0)
    # direction of the point pair does not matter
    assert angle_between_lines(((10, 0), (0, 0)), ((0, 0), (10, 10))) == pytest.approx(45.0)
    # severe: +50 and -50 degree endplates -> 100 degrees, not 80
    a = ((0, 0), (np.cos(np.radians(50)), np.sin(np.radians(50))))
    b = ((0, 0), (np.cos(np.radians(-50)), np.sin(np.radians(-50))))
    assert angle_between_lines(a, b) == pytest.approx(100.0)
    assert angle_between_lines(((0, 0), (1, 0)), ((5, 5), (9, 5))) == pytest.approx(0.0)


def test_tilt_sign_and_layout():
    lm = spine(S_KNOTS)
    sup, inf = endplate_tilts(lm)
    np.testing.assert_allclose(sup, tilt_profile(S_KNOTS), atol=1e-3)
    np.testing.assert_allclose(inf, tilt_profile(S_KNOTS), atol=1e-3)
    r = measure_curves(lm)
    assert r.tilts_deg.shape == (34,)
    np.testing.assert_allclose(r.tilts_deg[0::2], sup, atol=1e-3)
    np.testing.assert_allclose(r.tilts_deg[1::2], inf, atol=1e-3)
    # positive tilt = image-right end lower
    assert lm[2, TR, 1] > lm[2, TL, 1] and sup[2] > 0


def test_synthetic_corner_order():
    lm = spine(SEVERE)
    assert np.all(lm[:, TL, 0] < lm[:, TR, 0]) and np.all(lm[:, BL, 0] < lm[:, BR, 0])
    assert np.all(lm[:, TL, 1] < lm[:, BL, 1]) and np.all(lm[:, TR, 1] < lm[:, BR, 1])


# ---------------------------------------------------------------- curves
def test_s_curve():
    r = measure_curves(spine(S_KNOTS))
    assert [summary(c) for c in r.curves] == [
        (40.0, 2, 9, "thoracic", "left"),
        (25.0, 9, 15, "lumbar", "right"),
    ]
    assert r.upper is r.curves[0] and r.lower is r.curves[1]
    assert 3 <= r.upper.apex <= 8 and 10 <= r.lower.apex <= 14
    lm = spine(S_KNOTS)
    np.testing.assert_allclose(np.array(r.upper.upper_line), lm[2, [TL, TR]], atol=1e-4)
    np.testing.assert_allclose(np.array(r.upper.lower_line), lm[9, [BL, BR]], atol=1e-4)
    assert angle_between_lines(r.upper.upper_line, r.upper.lower_line) == pytest.approx(40.0, abs=1e-3)


def test_s_curve_mirrored():
    r = measure_curves(mirror_landmarks(spine(S_KNOTS), W))
    assert [summary(c) for c in r.curves] == [
        (40.0, 2, 9, "thoracic", "right"),
        (25.0, 9, 15, "lumbar", "left"),
    ]


def test_c_curve_thoracic_only():
    for lm, side in [(spine(C_THORACIC), "right"), (mirror_landmarks(spine(C_THORACIC), W), "left")]:
        r = measure_curves(lm)
        assert [summary(c) for c in r.curves] == [(30.0, 3, 10, "thoracic", side)]
        assert r.lower is None and r.upper.angle_deg == pytest.approx(30.0, abs=1e-3)
        assert 5 <= r.upper.apex <= 8


def test_lumbar_only():
    for lm, side in [(spine(L_ONLY), "left"), (mirror_landmarks(spine(L_ONLY), W), "right")]:
        r = measure_curves(lm)
        # flat stretch above: the tie resolves to the most caudal flat vertebra (T11)
        assert [summary(c) for c in r.curves] == [(20.0, 10, 16, "lumbar", side)]
        assert r.upper is None and r.lower is r.curves[0]


def test_straight_spine():
    r = measure_curves(spine([(0, 0), (16, 0)]))
    assert r.curves == [] and r.upper is None and r.lower is None
    r = measure_curves(spine([(0, 3), (16, 3)]))      # tilted but straight
    assert r.curves == []
    np.testing.assert_allclose(r.aasce_angles, 0.0, atol=1e-2)


def test_severe_90():
    for lm, side in [(spine(SEVERE), "left"), (mirror_landmarks(spine(SEVERE), W), "right")]:
        r = measure_curves(lm)
        assert [summary(c) for c in r.curves] == [(90.0, 2, 10, "thoracic", side)]


def test_min_curve_threshold():
    lm = spine(S_KNOTS)
    assert len(measure_curves(lm, min_curve_deg=30.0).curves) == 1
    assert [round(c.angle_deg, 2) for c in measure_curves(lm, min_curve_deg=26.0).curves] == [40.0]
    assert [round(c.angle_deg, 2) for c in measure_curves(lm, min_curve_deg=24.0).curves] == [40.0, 25.0]
    # an 8 degree proximal curve is reported at the default threshold, dropped at 9
    knots = [(0, 12), (3, 20), (9, -20), (15, 5), (16, 3)]
    assert [round(c.angle_deg, 2) for c in measure_curves(spine(knots)).curves] == [8.0, 40.0, 25.0]
    assert [round(c.angle_deg, 2) for c in measure_curves(spine(knots), min_curve_deg=9).curves] == [40.0, 25.0]


def test_n_not_17():
    # 12 vertebrae, thoracic curve high, lumbar curve low (relative position)
    knots = [(0, 12), (1, 15), (5, -15), (10, 5), (11, 4)]
    r = measure_curves(spine(knots, n=12))
    assert [summary(c)[:4] for c in r.curves] == [(30.0, 1, 5, "thoracic"), (20.0, 5, 10, "lumbar")]
    # 20 vertebrae
    knots = [(0, 18), (2, 20), (11, -20), (18, 5), (19, 3)]
    r = measure_curves(spine(knots, n=20))
    assert [summary(c)[:4] for c in r.curves] == [(40.0, 2, 11, "thoracic"), (25.0, 11, 18, "lumbar")]
    # degenerate sizes do not crash
    assert measure_curves(np.zeros((0, 4, 2))).curves == []
    assert measure_curves(spine([(0, 0)], n=1)).curves == []


def test_turning_points_merges_small_wiggles():
    v = np.array([0, 10, 20, 18.5, 21, 30, 10, -5, -4, -6, 5], float)
    assert turning_points(v, 3.0) == [0, 5, 9, 10]


# ---------------------------------------------------------------- noise
def _jitter(lm, frac, rng, mode):
    w = np.linalg.norm(lm[:, TR] - lm[:, TL], axis=1)[:, None, None]
    if mode == "gauss":
        nz = rng.normal(0.0, frac, lm.shape)
    else:
        nz = rng.uniform(-frac, frac, lm.shape)
    return (lm + nz * w).astype(np.float32)


@pytest.mark.parametrize("mode,frac", [("gauss", 0.01), ("uniform", 0.02)])
def test_noise_robustness(mode, frac):
    """Every corner jittered independently (sigma 1% of width, or uniform +-2%).

    Over 200 seeds: curve presence never changes, each chosen end vertebra has a
    true tilt within 1.5 deg of the true end vertebra's (i.e. it is the true end
    or on the same plateau), mean |error| <= 1.5 deg, 95th percentile <= 3 deg,
    max <= 4.5 deg.
    """
    cases = [
        (S_KNOTS, [(40.0, 2, 9), (25.0, 9, 15)]),
        (C_THORACIC, [(30.0, 3, 10)]),
        (L_ONLY, [(20.0, 10, 16)]),
        (SEVERE, [(90.0, 2, 10)]),
    ]
    rng = np.random.default_rng(1234)
    for knots, expect in cases:
        lm0 = spine(knots)
        true_t = tilt_profile(knots)
        errs = []
        for _ in range(200):
            r = measure_curves(_jitter(lm0, frac, rng, mode))
            assert len(r.curves) == len(expect), (knots, [summary(c) for c in r.curves])
            for c, (ang, u, l) in zip(r.curves, expect):
                errs.append(abs(c.angle_deg - ang))
                assert abs(true_t[c.upper_end] - true_t[u]) <= 1.5
                assert abs(true_t[c.lower_end] - true_t[l]) <= 1.5
        errs = np.array(errs)
        assert errs.mean() <= 1.5, (knots, errs.mean())
        assert np.percentile(errs, 95) <= 3.0, (knots, np.percentile(errs, 95))
        assert errs.max() <= 4.5, (knots, errs.max())


def test_noise_straight_spine_no_false_curves_at_1pct():
    rng = np.random.default_rng(7)
    lm0 = spine([(0, 0), (16, 0)])
    false = sum(len(measure_curves(_jitter(lm0, 0.01, rng, "gauss")).curves) for _ in range(200))
    assert false == 0


# ---------------------------------------------------------------- AASCE
def test_aasce_s_curve_upper_half():
    lm = spine(S_KNOTS)
    a = aasce_cobb_angles(lm, image_height=float(lm[..., 1].max() + 100))
    # S branch, main curve in the upper half: [main, above-main (PT), below-main (TL/L)]
    np.testing.assert_allclose(a, [40.0, 3.0, 25.0], atol=1e-3)


def test_aasce_s_curve_lower_half_branch():
    lm = spine(S_KNOTS)
    # tiny image height forces the reference's "condition 2" branch
    a = aasce_cobb_angles(lm, image_height=10.0)
    # pos2 = T3 (first vertebra of the 40-degree pair); a2 = max angle T3 vs T1..T3 = 3;
    # pos1_1 = T1, a3 = max angle T1 vs T1 = 0
    np.testing.assert_allclose(a, [40.0, 3.0, 0.0], atol=1e-3)


def test_aasce_c_curve():
    lm = spine(C_THORACIC)
    a = aasce_cobb_angles(lm)
    # not S: a2 = angle(T1, upper end) = 2, a3 = angle(L5, lower end) = 1
    np.testing.assert_allclose(a, [30.0, 2.0, 1.0], atol=1e-3)
    r = measure_curves(lm)
    np.testing.assert_allclose(r.aasce_angles, a, atol=1e-4)


def test_aasce_severe_clips_at_90():
    # the official formula clips cosines at 0, so it cannot report beyond 90
    lm = spine([(0, 50), (16, -50)])
    a = aasce_cobb_angles(lm)
    assert a[0] == pytest.approx(90.0, abs=1e-3)
    assert measure_curves(lm).curves[0].angle_deg == pytest.approx(100.0, abs=1e-3)
