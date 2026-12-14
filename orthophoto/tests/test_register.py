"""Synthetic tests of ``ofs3.orthophoto.register``: no Street View image, no cadastral value.

Each test states the property it checks and the truth it checks it against: the geometry is written in the test
(pinhole projection of a planar wall seen from two positions), never taken from the helper under test. The bit
equivalence against the studied implementation on real canvases is a separate script, because it needs the dataset.
"""
import inspect
import math
import os
import sys

import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import register as rg  # noqa: E402

F = 320.0


def _wall_points(n, z, seed=1):
    """Points on a wall plane at depth z: lateral X in [-10, 10] m, height Y in [-12, 2] m (y down)."""
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(-10, 10, n), rng.uniform(-12, 2, n)], z


def _project(XY, z, ds=0.0, fwd=0.0):
    """Pinhole projection of wall points from a camera displaced ds to the left and fwd towards the wall."""
    return np.c_[F * (XY[:, 0] + ds) / (z - fwd), F * XY[:, 1] / (z - fwd)]


# ---------------------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("z,ds,fwd", [(10.0, 6.0, 0.0), (12.0, -8.0, 1.5), (25.0, 9.0, -2.0)])
def test_projection_of_a_wall_is_the_similarity_of_the_docstring(z, ds, fwd):
    XY, _ = _wall_points(50, z)
    pm, pn = _project(XY, z), _project(XY, z, ds, fwd)
    a, b = z / (z - fwd), F * ds / (z - fwd)
    assert np.allclose(pn, np.c_[a * pm[:, 0] + b, a * pm[:, 1]], atol=1e-9)


@pytest.mark.parametrize("z,ds,fwd", [(10.0, 6.0, 0.0), (12.0, -8.0, 1.5), (25.0, 9.0, -2.0)])
def test_plane_of_recovers_the_depth_and_accepts_the_true_scale(z, ds, fwd):
    fit = dict(a=z / (z - fwd), b=F * ds / (z - fwd), c=0.0, inliers=40)
    ok, d = rg.plane_of(fit, ds, fwd)
    assert ok and d == pytest.approx(z, rel=1e-12)


def test_plane_of_rejects_a_scale_outside_the_tolerance():
    z, ds, fwd = 10.0, 6.0, 1.0
    a_true = z / (z - fwd)
    ok_in, _ = rg.plane_of(dict(a=a_true * 1.14, b=F * ds / (z - fwd), c=0.0, inliers=40), ds, fwd)
    ok_out, _ = rg.plane_of(dict(a=a_true * 1.16, b=F * ds / (z - fwd), c=0.0, inliers=40), ds, fwd)
    assert ok_in and not ok_out


def test_plane_of_rejects_depths_outside_the_prior():
    ds = 6.0
    near = dict(a=1.0, b=F * ds / 1.0, c=0.0, inliers=40)        # d_n = 1 m, below 1.5
    far = dict(a=1.0, b=F * ds / 80.0, c=0.0, inliers=40)        # d_n = 80 m, beyond 60
    assert not rg.plane_of(near, ds, 0.0)[0] and not rg.plane_of(far, ds, 0.0)[0]


def test_plane_of_lower_bound_moves_with_a_forward_offset():
    # The bound is on the main camera's depth d_main = d_n + fwd, the variable of guided_band and depth_band:
    # d_main in [1.5 + max(0, fwd), 60]. d_main = 3.2 m passes with fwd 0 and fails with fwd 2 (below 3.5); d_main = 3.6 m
    # with fwd 2 (d_n = 1.6 m) passes, which the former bound on d_n (d_n >= 1.5 + fwd = 3.5) refused.
    ds = 6.0
    for d_main, fwd, ok in ((3.2, 0.0, True), (3.2, 2.0, False), (3.6, 2.0, True)):
        d_n = d_main - fwd
        fit = dict(a=d_main / d_n, b=F * ds / d_n, c=0.0, inliers=40)
        assert rg.plane_of(fit, ds, fwd)[0] is ok, (d_main, fwd)


def test_plane_of_needs_enough_inliers():
    fit = dict(a=1.0, b=F * 6.0 / 10.0, c=0.0, inliers=rg.MIN_INLIERS - 1)
    assert rg.plane_of(fit, 6.0, 0.0) == (False, None)


# ---------------------------------------------------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------------------------------------------------

def test_ransac_recovers_a_known_similarity_with_outliers():
    rng = np.random.default_rng(3)
    p = rng.uniform(-800, 800, (300, 2))
    a, b, c = 1.08, -190.0, 3.0
    q = a * p + [b, c] + rng.normal(0, 0.3, p.shape)
    q[:90] = rng.uniform(-800, 800, (90, 2))                      # 30 % outliers
    fit = rg.ransac_abc(p, q, np.random.default_rng(0))
    assert fit["a"] == pytest.approx(a, abs=2e-3)
    assert fit["b"] == pytest.approx(b, abs=1.0) and fit["c"] == pytest.approx(c, abs=1.0)
    assert 200 <= fit["inliers"] <= 215


def test_ransac_returns_none_below_min_inliers():
    rng = np.random.default_rng(4)
    p = rng.uniform(-800, 800, (40, 2))
    q = rng.uniform(-800, 800, (40, 2))
    assert rg.ransac_abc(p, q, np.random.default_rng(0)) is None


def test_ransac_rejects_points_ten_pixels_off_the_similarity():
    """270 exact correspondences and 30 displaced by 10 px: with a 4 px inlier distance the 30 are outliers."""
    rng = np.random.default_rng(16)
    p = rng.uniform(-800, 800, (300, 2))
    q = 1.05 * p + [120.0, 1.0]
    q[:30] += [10.0, 0.0]
    fit = rg.ransac_abc(p, q, np.random.default_rng(0))
    assert fit["inliers"] == 270


def test_ransac_needs_twelve_inliers():
    """Eleven exact correspondences are one short of MIN_INLIERS = 12; twelve are enough."""
    rng = np.random.default_rng(17)
    p = rng.uniform(-800, 800, (12, 2))
    q = 0.97 * p + [-60.0, 2.0]
    assert rg.ransac_abc(p[:11], q[:11], np.random.default_rng(0)) is None
    assert rg.ransac_abc(p, q, np.random.default_rng(0))["inliers"] == 12


def test_ransac_is_deterministic_under_the_seed():
    rng = np.random.default_rng(5)
    p = rng.uniform(-800, 800, (120, 2))
    q = 0.95 * p + [40.0, -2.0]
    q[:30] = rng.uniform(-800, 800, (30, 2))
    f1 = rg.ransac_abc(p, q, np.random.default_rng(rg.SEED))
    f2 = rg.ransac_abc(p, q, np.random.default_rng(rg.SEED))
    assert (f1["a"], f1["b"], f1["c"], f1["inliers"]) == (f2["a"], f2["b"], f2["c"], f2["inliers"])


def _descriptors(n, seed):
    return np.random.default_rng(seed).uniform(0, 255, (n, 128)).astype(np.float32)


def test_register_matches_identical_descriptors_and_fits_the_shift():
    XY, z = _wall_points(200, 12.0, seed=6)
    pm, pn = _project(XY, z), _project(XY, z, 6.0, 0.0)
    des = _descriptors(200, 7)
    fit = rg.register((pm, des), (pn, des.copy()))
    assert fit["inliers"] == 200
    assert fit["b"] == pytest.approx(F * 6.0 / 12.0, abs=1e-6) and fit["a"] == pytest.approx(1.0, abs=1e-9)


def test_register_ratio_test_rejects_a_match_whose_second_neighbour_is_close():
    """Each main descriptor has its true partner at L2 distance 8 and a decoy at distance 10: ratio 0.8 > 0.75, so
    Lowe's test (2004, section 7.1) must drop every match; at ratio 0.6 (decoy at 13.3) every match survives."""
    rng = np.random.default_rng(13)
    n = 60
    des = _descriptors(n, 14).astype(np.float64)
    unit = rng.normal(size=(n, 128))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    other = rng.normal(size=(n, 128))
    other -= (other * unit).sum(axis=1, keepdims=True) * unit
    other /= np.linalg.norm(other, axis=1, keepdims=True)
    XY, z = _wall_points(n, 12.0, seed=15)
    pm, pn = _project(XY, z), _project(XY, z, 6.0, 0.0)
    true = (des + 8.0 * unit).astype(np.float32)
    for decoy_dist, expect in ((10.0, 0), (8.0 / 0.6, n)):
        decoy = (des + decoy_dist * other).astype(np.float32)
        fit = rg.register((pm, des.astype(np.float32)), (np.r_[pn, pn + 3000.0], np.r_[true, decoy]))
        assert fit["inliers"] == expect if expect else fit == dict(inliers=0, matches=0)


def test_register_returns_none_with_too_few_keypoints():
    p = np.zeros((rg.MIN_INLIERS - 1, 2))
    d = _descriptors(rg.MIN_INLIERS - 1, 8)
    assert rg.register((p, d), (p, d)) is None


def test_guided_band_contains_every_depth_of_the_prior():
    ds, fwd = 7.0, 1.2
    a_lo, a_hi, b_lo, b_hi = rg.guided_band(ds, fwd)
    for z in np.linspace(rg.GUIDED_Z_M[0] + fwd, rg.GUIDED_Z_M[1], 50):
        assert a_lo <= z / (z - fwd) <= a_hi
        assert b_lo - 1e-9 <= F * ds / (z - fwd) <= b_hi + 1e-9


def test_guided_band_admits_the_measured_scale_spread():
    """Measured without cadastre, unguided wall fits put a / a_geo in [0.909; 1.122]: the band
    must admit that spread at both ends of the depth prior, not only the geometric scale."""
    ds, fwd = 7.0, 1.2
    a_lo, a_hi, _, _ = rg.guided_band(ds, fwd)
    for z in (rg.GUIDED_Z_M[0] + fwd, rg.GUIDED_Z_M[1]):
        a_geo = z / (z - fwd)
        assert a_lo <= a_geo * 0.909 and a_geo * 1.122 <= a_hi


def test_guided_fit_keeps_only_mutual_nearest_pairs():
    """Every main keypoint is duplicated at the same position with a perturbed descriptor: both copies pick the same
    neighbour keypoint, only the exact copy is that keypoint's nearest, so the pairs are n, not 2 n."""
    XY, z = _wall_points(80, 15.0, seed=18)
    ds, fwd = 6.0, 0.5
    pm = _project(XY, z)
    pn = _project(XY, z, ds, fwd)
    des = _descriptors(80, 19)
    noisy = des + np.random.default_rng(20).normal(0, 2.0, des.shape).astype(np.float32)
    fit, _ = rg.register_guided((np.r_[pm, pm], np.r_[des, noisy]), (pn, des.copy()), rg.guided_band(ds, fwd))
    assert fit["matches"] == 80


def test_guided_fit_finds_the_wall_when_descriptors_are_ambiguous():
    """Every main keypoint shares its descriptor with a decoy far outside the band: the ratio test of the unguided fit
    cannot separate them, the band can."""
    XY, z = _wall_points(150, 15.0, seed=9)
    ds, fwd = 6.0, 0.5
    pm = _project(XY, z)
    pn_true = _project(XY, z, ds, fwd)
    decoy = pn_true + [1500.0, 0.0]
    des = _descriptors(150, 10)
    pn = np.r_[pn_true, decoy]
    dn = np.r_[des, des]
    assert rg.register((pm, des), (pn, dn)) == dict(inliers=0, matches=0)
    fit, stats = rg.register_guided((pm, des), (pn, dn), rg.guided_band(ds, fwd))
    assert fit["inliers"] == 150
    ok, d = rg.plane_of(fit, ds, fwd)
    assert ok and d == pytest.approx(z, rel=1e-9)


# ---------------------------------------------------------------------------------------------------------------------
# Motion
# ---------------------------------------------------------------------------------------------------------------------

def _offset_station(main, east_m, north_m):
    lat = main["lat"] + math.degrees(north_m / rg.R_EARTH_M)
    lon = main["lon"] + math.degrees(east_m / (rg.R_EARTH_M * math.cos(math.radians(main["lat"]))))
    return dict(lat=lat, lon=lon)


@pytest.mark.parametrize("heading", [0.0, 90.0, 213.0])
def test_motion_splits_a_known_offset_into_left_and_forward(heading):
    main = dict(lat=48.85, lon=2.35)
    h = math.radians(heading)
    left, fwd = 7.0, 1.5
    # forward unit (sin h, cos h) in (east, north); the camera's left is the forward rotated by +90 deg
    east = fwd * math.sin(h) - left * math.cos(h)
    north = fwd * math.cos(h) + left * math.sin(h)
    ds, f = rg.motion(main, _offset_station(main, east, north), heading)
    assert ds == pytest.approx(left, abs=1e-6) and f == pytest.approx(fwd, abs=1e-6)


def test_motion_without_a_position_returns_none():
    assert rg.motion(dict(lat=48.85, lon=2.35), dict(lat=None, lon=2.35), 0.0) is None


# ---------------------------------------------------------------------------------------------------------------------
# Side choice
# ---------------------------------------------------------------------------------------------------------------------

def _s(d):
    return dict(used="unguided", unguided=dict(d_main_m=d))


def test_choose_keeps_both_sides_within_the_pair_factor():
    assert rg.choose({"minus_t": _s(10.0), "plus_t": _s(14.9)}) == (["minus_t", "plus_t"], [])


def test_choose_keeps_the_nearest_plane_beyond_the_pair_factor():
    assert rg.choose({"minus_t": _s(7.7), "plus_t": _s(16.5)}) == (["minus_t"], ["plus_t"])


def test_choose_ignores_a_side_without_a_passing_fit():
    sides = {"minus_t": dict(used=None, unguided=dict(d_main_m=None)), "plus_t": _s(9.0)}
    assert rg.choose(sides) == (["plus_t"], [])


# ---------------------------------------------------------------------------------------------------------------------
# No cadastre
# ---------------------------------------------------------------------------------------------------------------------

def test_no_public_function_takes_a_cadastral_argument():
    banned = {"d", "d_m", "d_nb", "he", "he_m", "d_registry", "s_m", "band", "b_pred", "a_pred"}
    for name, fn in inspect.getmembers(rg, inspect.isfunction):
        if name.startswith("_") or name == "register_guided":   # register_guided's band comes from guided_band
            continue
        assert not banned & set(inspect.signature(fn).parameters), name


def test_register_station_reads_only_positions_from_the_stations():
    """A station record carrying cadastral keys gives the same result as one carrying only lat and lon."""
    XY, z = _wall_points(200, 12.0, seed=11)
    main = dict(lat=48.85, lon=2.35)
    nb = _offset_station(main, -6.0, 0.0)                         # 6 m to the camera's left at heading 0
    des = _descriptors(200, 12)
    ds, fwd = rg.motion(main, nb, 0.0)
    feats = {"main": (_project(XY, z), des), "minus_t": (_project(XY, z, ds, fwd), des.copy())}
    clean = rg.register_station(feats, {"main": main, "minus_t": nb}, 0.0)
    dirty = rg.register_station(feats, {"main": dict(main, d_m=99.0, he_m=30.0, s_m=0.0),
                                        "minus_t": dict(nb, d_m=1.0, s_m=-50.0)}, 0.0)
    assert clean["kept"] == dirty["kept"] == ["minus_t"]
    assert clean["d_main_m"] == dirty["d_main_m"] == pytest.approx(z, rel=1e-9)


# ---------------------------------------------------------------------------------------------------------------------
# Chained stations
# ---------------------------------------------------------------------------------------------------------------------
Z_WALL, FWD1, DS1, FWD2, DS2 = 20.9, -0.4, -11.6, 0.3, -20.4


def _parent(d_main=Z_WALL):
    return dict(used="guided", guided=dict(a=Z_WALL / (Z_WALL - FWD1), b=rg.F * DS1 / (Z_WALL - FWD1), c=-3.9, d_main_m=d_main, inliers=50))


def _pair():
    zp = Z_WALL - FWD1
    return dict(ds_m=DS2, used="unguided", unguided=dict(a=zp / (zp - FWD2), b=rg.F * DS2 / (zp - FWD2), c=-5.0, inliers=31))


def test_chain_side_is_the_pose_of_the_scene_seen_from_the_child():
    """A wall at a known depth, a parent and a child at known offsets: composed scale, offset and depth are the child's own."""
    s = rg.chain_side(_pair(), "minus_t", _parent())
    ch = s["chained"]
    fwd, ds = FWD1 + FWD2, DS1 + DS2
    assert ch["a"] == pytest.approx(Z_WALL / (Z_WALL - fwd))
    assert ch["b"] == pytest.approx(rg.F * ds / (Z_WALL - fwd))
    assert ch["d_main_m"] == pytest.approx(Z_WALL)
    assert s["used"] == "chained" and s["parent"] == "minus_t" and ch["inliers"] == 31


def test_chain_side_applies_the_pair_after_the_parent_on_columns_and_rows():
    p, q = _parent()["guided"], _pair()["unguided"]
    ch = rg.chain_side(_pair(), "minus_t", _parent())["chained"]
    x, y = 137.0, -412.0
    assert ch["a"] * x + ch["b"] == pytest.approx(q["a"] * (p["a"] * x + p["b"]) + q["b"])
    assert ch["a"] * y + ch["c"] == pytest.approx(q["a"] * (p["a"] * y + p["c"]) + q["c"])


def test_chain_side_depth_is_the_rule_and_not_the_depth_of_the_parent():
    """The fit of the parent need not sit on the wall: 20.48 against 20.9 on a measured case. The rule reads it only in the offset term."""
    z = 20.48
    ch = rg.chain_side(_pair(), "minus_t", _parent(z))["chained"]
    q = _pair()["unguided"]
    want = rg.F * DS2 / q["b"] + z * (1.0 - 1.0 / ch["a"])
    assert ch["d_main_m"] == pytest.approx(want)
    assert abs(ch["d_main_m"] - z) > 0.3


def _reg():
    return dict(sides=dict(minus_t=_parent()), kept=["minus_t"], rejected=[], d_main_m=Z_WALL)


def _chain_fixture(monkeypatch, pair):
    def no_choose(sides):
        raise AssertionError("a chained side reached choose")

    monkeypatch.setattr(rg, "choose", no_choose)
    monkeypatch.setattr(rg, "motion", lambda a, b, h: (DS2, FWD2))
    monkeypatch.setattr(rg, "register_side", lambda fm, fn, ds, fwd, seed=rg.SEED: pair)
    feats = dict(minus_t="f1", far="f2")
    stations = dict(minus_t=dict(lat=48.0, lon=2.0), far=dict(lat=48.0, lon=2.1))
    return feats, stations


def test_register_chained_adds_the_side_and_leaves_the_direct_result_alone(monkeypatch):
    feats, stations = _chain_fixture(monkeypatch, _pair())
    reg = rg.register_chained(_reg(), feats, stations, 88.0, dict(far="minus_t"))
    assert reg["chained"] == ["far"] and reg["chained_skipped"] == {}
    assert reg["sides"]["far"]["used"] == "chained"
    assert reg["kept"] == ["minus_t"] and reg["rejected"] == [] and reg["d_main_m"] == Z_WALL


def test_register_chained_leaves_out_a_role_whose_parent_is_not_kept_and_says_so(monkeypatch, capsys):
    feats, stations = _chain_fixture(monkeypatch, _pair())
    reg = rg.register_chained(_reg(), feats, stations, 88.0, dict(far="plus_t"))
    assert reg["chained"] == [] and "far" not in reg["sides"] and "far" in reg["chained_skipped"]
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


def test_register_chained_leaves_out_a_failed_pair_and_says_so(monkeypatch, capsys):
    feats, stations = _chain_fixture(monkeypatch, dict(ds_m=DS2, used=None))
    reg = rg.register_chained(_reg(), feats, stations, 88.0, dict(far="minus_t"))
    assert reg["chained"] == [] and "far" not in reg["sides"]
    assert "[FALLBACK ALERT]" in capsys.readouterr().out
