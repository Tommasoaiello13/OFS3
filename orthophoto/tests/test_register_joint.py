"""Unit tests of the joint refit v2 of ``register``: the pose-following guided match, the depth
sweep over alias rungs, densify, depth_choice, the plane rule interval, the depth band edges and the chained plane check.

A synthetic periodic facade: the same descriptors repeat every bay, so the registration has alias solutions one bay
apart, as measured on a real case (period about 215 px). No image, no network.
"""
import json
import math

import numpy as np
import pytest

from ofs3.orthophoto import register

F = register.F
DS, FWD = -10.52, -0.18          # minus_t station step and forward offset of a measured case (joint refit record)
D_KEPT = 4.006                   # plus_t kept depth of that case (joint refit record)
Z_TRUE = 4.09                    # the rung predicted for the minus_t side of that case
PERIOD = 215.0                   # facade period of that case, px (measured)


def facade(z, seed=1, bays=7, per_bay=9, rows=6, noise=0.02):
    """Main and neighbour features of one periodic wall at main depth ``z``: descriptors repeat every bay."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(per_bay, rows, 32))
    pts, desc = [], []
    offs = rng.uniform(5, PERIOD - 5, per_bay)
    for k in range(bays):
        for i in range(per_bay):
            for r in range(rows):
                pts.append((40 + k * PERIOD + offs[i], 60 + 80 * r + 3 * i))
                desc.append(base[i, r] + noise * rng.normal(size=32))
    pm = np.array(pts, float)
    dm = np.array(desc, np.float32)
    a = z / (z - FWD)
    b = F * DS / (z - FWD)
    pn = np.c_[a * pm[:, 0] + b, a * pm[:, 1]] + rng.normal(scale=0.4, size=pm.shape)
    dn = (dm + noise * rng.normal(size=dm.shape)).astype(np.float32)
    perm = rng.permutation(len(pn))
    return (pm, dm), (pn[perm], dn[perm]), dict(a=a, b=b)


def two_sides(fm, fn, a_rej, b_rej):
    """Kept plus_t at D_KEPT and the rejected minus_t with a REAL fit at pose (a_rej, b_rej, 0)."""
    kept = dict(ds_m=10.51, fwd_m=FWD, used="unguided", unguided=dict(d_main_m=D_KEPT))
    g = register._side(register.match_pose(fm, fn, a_rej, b_rej, 0.0)[0], "guided", DS, FWD)
    rej = dict(ds_m=DS, fwd_m=FWD, used="guided", guided=g)
    return {"plus_t": kept, "minus_t": rej}


def test_match_pose_recovers_true_pose():
    fm, fn, true = facade(Z_TRUE)
    fit, stats = register.match_pose(fm, fn, true["a"], true["b"], 0.0)
    assert fit["inliers"] >= 0.9 * len(fm[0])
    assert abs(fit["b"] - true["b"]) < 1.0 and abs(fit["a"] - true["a"]) < 0.005


def test_match_pose_at_alias_rung_finds_alias_only_near_it():
    """Seeded one bay off, the narrow box can only lock the alias: the box itself does not choose the rung."""
    fm, fn, true = facade(Z_TRUE)
    b_alias = true["b"] + true["a"] * PERIOD
    fit, _ = register.match_pose(fm, fn, true["a"], b_alias, 0.0)
    assert fit["inliers"] > 0 and abs(fit["b"] - b_alias) < 20.0


def test_sweep_picks_true_rung_and_rejects_v1_alias(capsys):
    """Mirror case of the measured case: the true wall is at 4.09 m, the rejected side sits one bay off (its alias): join kept."""
    fm, fn, true = facade(Z_TRUE)
    feats = {"main": fm, "minus_t": fn}
    b_alias = true["b"] + true["a"] * PERIOD
    sides = two_sides(fm, fn, true["a"], b_alias)
    assert sides["minus_t"]["guided"]["d_main_m"] > 5.0
    kept, rejected = register.joint_refit(feats, sides, ["plus_t"], ["minus_t"])
    s = sides["minus_t"]
    assert kept == ["minus_t", "plus_t"] and rejected == []
    assert s["used"] == "joint" and s["joint_from"] == "guided"
    assert abs(s["joint"]["d_main_m"] - Z_TRUE) < 0.03
    lo, hi = s["joint"]["band"]
    assert abs(lo - D_KEPT / register.JOINT_FACTOR) < 1e-3 and abs(hi - D_KEPT * register.JOINT_FACTOR) < 1e-3
    assert len(s["joint"]["sweep"]) >= 10
    # the alias of the earlier fit (b -602.5, 5.41 m) lies outside the band: no sweep step reaches it
    assert max(z for z, *_ in s["joint"]["sweep"]) < 5.0
    sup = s["joint"]["support"]
    assert sup["margin"] > 0 and sup["joint_inliers"] > sup["own_inliers"]
    # the joint densify record does not overwrite the side's own record
    assert s["densify_joint"]["used"] == "joint" and "c_after_px" in s["densify_joint"]


def test_inverted_band_refused(capsys):
    fm, fn, true = facade(Z_TRUE)
    sides = two_sides(fm, fn, true["a"], true["b"])
    sides["plus_t"]["unguided"]["d_main_m"] = 1.2
    kept, rejected = register.joint_refit({"main": fm, "minus_t": fn}, sides, ["plus_t"], ["minus_t"])
    assert kept == ["plus_t"] and sides["minus_t"]["joint"]["inverted"]
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


def test_sweep_not_kept_when_wall_outside_band():
    """The rejected side truly sees another plane (8 m). The sweep still finds a rung in the band (two bays off,
    measured); the support gate must refuse it because the own pose holds more inliers."""
    fm, fn, true = facade(8.0)
    feats = {"main": fm, "minus_t": fn}
    sides = two_sides(fm, fn, true["a"], true["b"])
    kept, rejected = register.joint_refit(feats, sides, ["plus_t"], ["minus_t"])
    assert kept == ["plus_t"] and rejected == ["minus_t"]
    assert sides["minus_t"]["used"] == "guided"
    sup = sides["minus_t"]["joint"]["support"]
    assert sup["own_inliers"] > sup["joint_inliers"] > 0


def side_out(z, inliers=40):
    fm, fn, true = facade(z)
    fit = register.match_pose(fm, fn, true["a"], true["b"], 0.0)[0]
    s = register._side(fit, "unguided", DS, FWD)
    s["inliers"] = inliers
    return fm, fn, dict(ds_m=DS, fwd_m=FWD, unguided=s, guided=None, used="unguided")


def test_densify_accepts_more_inliers_same_plane():
    fm, fn, out = side_out(Z_TRUE, inliers=20)
    register.densify(fm, fn, out, "unguided")
    assert out["densify"]["accepted"] and out["unguided"]["inliers"] > 20


def test_densify_never_accepts_a_fit_over_the_ceiling():
    fm, fn, out = side_out(Z_TRUE, inliers=20)
    register.densify(fm, fn, out, "unguided", d_max_m=3.5)
    assert not out["densify"]["accepted"] and out["unguided"]["inliers"] == 20


def test_densify_never_accepts_fewer_inliers():
    fm, fn, out = side_out(Z_TRUE, inliers=10 ** 6)
    register.densify(fm, fn, out, "unguided")
    assert not out["densify"]["accepted"]


def test_densify_switch_off(monkeypatch):
    monkeypatch.setattr(register, "REGISTRATION_DENSIFY", False)
    fm, fn, out = side_out(Z_TRUE, inliers=20)
    register.densify(fm, fn, out, "unguided")
    assert out["densify"] == dict(used="unguided", switch=False) and out["unguided"]["inliers"] == 20


def test_depth_choice_mean_within_factor():
    d, rec = register.depth_choice({"plus_t": 4.006, "minus_t": 4.09}, 3.70)
    assert rec["rule"] == "mean" and d == pytest.approx((4.006 + 4.09) / 2)


def test_depth_choice_nearest_foot_across_rungs(capsys):
    d, rec = register.depth_choice({"plus_t": 4.006, "minus_t": 5.41}, 3.70)
    assert rec["rule"] == "nearest_foot" and rec["role"] == "plus_t" and d == 4.006
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


def test_depth_choice_nearest_plane_without_foot():
    d, rec = register.depth_choice({"plus_t": 6.0, "minus_t": 4.0}, None)
    assert rec["rule"] == "nearest_plane" and d == 4.0


def test_depth_choice_single_and_none():
    assert register.depth_choice({"plus_t": 4.0}, None)[0] == 4.0
    assert register.depth_choice({}, None) == (None, dict(rule="none"))


def test_plane_of_same_interval_as_band_positive_fwd():
    """A wall at Z = 3.5 m seen with fwd = 1.2 m (d_n = 2.3 m) lies inside guided_band, so plane_of must
    accept it; the old rule tested d_n >= 1.5 + fwd = 2.7 m and refused it."""
    ds, fwd, z = 10.0, 1.2, 3.5
    fit = dict(a=z / (z - fwd), b=register.F * ds / (z - fwd), c=0.0, inliers=register.MIN_INLIERS + 5)
    ok, d_main = register.plane_of(fit, ds, fwd)
    assert ok and abs(d_main - z) < 1e-9


def test_plane_of_same_interval_as_band_negative_fwd():
    """With fwd = -0.5 m a fit at Z = 1.2 m (below the prior Z >= 1.5 m) must be refused; the old rule
    let it pass because it bounded d_n = 1.7 m instead of Z."""
    ds, fwd, z = 10.0, -0.5, 1.2
    fit = dict(a=z / (z - fwd), b=register.F * ds / (z - fwd), c=0.0, inliers=register.MIN_INLIERS + 5)
    ok, _ = register.plane_of(fit, ds, fwd)
    assert not ok


def test_depth_band_empty_far_end_gives_empty_box(capsys):
    """When the far end of the depth prior is not beyond the forward offset (z_hi <= fwd) the band is
    empty: an alert is printed and the returned box admits no shift."""
    band = register.depth_band(10.0, 5.0, 1.5)
    assert "[FALLBACK ALERT]" in capsys.readouterr().out
    assert band[2] > band[3]


def test_depth_band_swapped_branch_alerts_and_stays_finite(capsys):
    """A footprint farther than DEPTH_BOUND_K times the far end of GUIDED_Z_M gives z_lo > z_hi with z_hi > fwd:
    the alert names the swapped ends and the band stays finite (the depth bound R1 checks the fit afterwards)."""
    d_foot = 2.0 * register.DEPTH_BOUND_K * register.GUIDED_Z_M[1]
    band = register.depth_band(10.0, 0.0, d_foot)
    out = capsys.readouterr().out
    assert "[FALLBACK ALERT]" in out and "swapped ends" in out
    assert all(math.isfinite(v) for v in band)


def test_empty_band_guided_fit_finds_nothing_and_band_is_json_safe():
    """The empty band gives no guided candidate, and the band written to the record holds no infinity."""
    band = register.depth_band(10.0, 5.0, 1.5)
    fm, fn, _ = facade(Z_TRUE)
    fit, stats = register.register_guided(fm, fn, band)
    assert stats["main_with_candidates"] == 0
    assert not fit or fit.get("inliers", 0) == 0
    stored = [round(float(v), 3) if math.isfinite(v) else None for v in band]
    json.dumps(stored, allow_nan=False)


def _model_side(ds, fwd, z_from_cam):
    """A side record as register_side returns it for a fronto parallel wall at z_from_cam from the neighbour camera."""
    b = register.F * ds / z_from_cam
    a = (z_from_cam + fwd) / z_from_cam
    fit = dict(a=a, b=b, c=0.0, inliers=40, d_main_m=z_from_cam + fwd)
    return dict(ds_m=ds, fwd_m=fwd, used="unguided", unguided=fit)


def test_chain_side_plane_check_same_plane_and_off_plane(capsys):
    """The parent at 3.5 m and the pair on the same plane give no shift error; the pair's plane 10 %
    farther (3.85 m from the parent) gives a2 F ds1 (1 / 3.5 - 1 / 3.85) = 24.94 px with a2 = 1, above GUIDED_X_TOL_PX."""
    parent = _model_side(3.0, 0.0, 3.5)
    same = register.chain_side(_model_side(3.0, 0.0, 3.5), "plus_t", parent)
    assert abs(same["chained"]["plane_check"]["shift_error_px"]) < 1e-6
    assert "[FALLBACK ALERT]" not in capsys.readouterr().out
    off = register.chain_side(_model_side(3.0, 0.0, 3.85), "plus_t", parent)
    assert off["chained"]["plane_check"]["shift_error_px"] == pytest.approx(24.94, abs=0.01)
    assert "[FALLBACK ALERT]" in capsys.readouterr().out
    json.dumps(off["chained"], allow_nan=False)


def test_chain_side_plane_check_pins_formula_and_ignores_gps_forward():
    """Chained plane check. Parent: ds1 3 m, fwd1 1 m, wall 3.5 m from the parent camera. Pair: ds2 4 m,
    fwd2 0.8 m, so a2 != 1, ds1 != ds2 and fwd2 != 0 pin the formula. Same plane (2.7 m from the child, 3.5 m from the
    parent): 0 px even when the recorded forward offset is 0.5 m wrong (GPS noise). Off plane (3.4 m from the child,
    4.2 m from the parent): a2 = 4.2 / 3.4, shift a2 F ds1 (1 / 3.5 - 1 / 4.2) = 56.47 px, depth error
    fwd2 (3.5 / 4.2 - 1) = -0.133 m, values computed by hand outside the module."""
    parent = _model_side(3.0, 1.0, 3.5)
    same = _model_side(4.0, 0.8, 2.7)
    same["fwd_m"] = 1.3
    rec = register.chain_side(same, "plus_t", parent)["chained"]["plane_check"]
    assert abs(rec["shift_error_px"]) < 1e-6
    assert rec["z_pair_plane_m"] == pytest.approx(3.5, abs=1e-3)
    assert rec["z_pair_plane_gps_m"] == pytest.approx(4.0, abs=1e-3)
    off = register.chain_side(_model_side(4.0, 0.8, 3.4), "plus_t", parent)["chained"]["plane_check"]
    assert off["shift_error_px"] == pytest.approx(56.47, abs=0.01)
    assert off["z_pair_plane_m"] == pytest.approx(4.2, abs=1e-3)
    assert off["depth_error_m"] == pytest.approx(-0.133, abs=1e-3)
