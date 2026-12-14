"""Depth bound of ``register`` (R1 + R2): synthetic fits only, no image.

A wrong deep plane is
rejected, the right plane is kept, and with no foot the rule is off (the call is the one before the bound).
"""
import pytest

from ofs3.orthophoto import register as rg

DS, FWD = 10.0, 0.0
D_FOOT = 7.7


def _fit_at(z, inliers=40):
    """A fit that the plane rule reads at depth ``z``: ``b = F ds / z``, ``a = 1`` (fwd 0)."""
    import numpy as np
    return dict(a=1.0, b=rg.F * DS / z, c=0.0, inliers=inliers, matches=inliers, P=np.zeros((inliers, 2)))


def _patch(monkeypatch, unguided_z, guided_z):
    seen = {}

    def fake_guided(fm, fn, band, seed=rg.SEED):
        seen["band"] = band
        return (None if guided_z is None else _fit_at(guided_z)), dict(main_with_candidates=1, candidates_mean=1.0)

    monkeypatch.setattr(rg, "register", lambda fm, fn, seed=rg.SEED: _fit_at(unguided_z))
    monkeypatch.setattr(rg, "register_guided", fake_guided)
    # densify re-matches the kept fit on the image features (match_pose); these tests carry no image, so the re-match
    # finds nothing and densify keeps the fit, which is the behaviour under test here.
    monkeypatch.setattr(rg, "match_pose", lambda fm, fn, a, b, c, seed=rg.SEED: (None, dict(main_with_candidates=0,
                                                                                          candidates_mean=0.0)))
    return seen


def test_a_deep_unguided_plane_is_rejected_and_the_guided_plane_inside_the_band_is_kept(monkeypatch, capsys):
    seen = _patch(monkeypatch, unguided_z=33.85, guided_z=5.80)
    s = rg.register_side(None, None, DS, FWD, d_foot_m=D_FOOT)
    assert s["unguided"]["passes"] is False and s["unguided"]["r1_reject"]["d_main_m"] == pytest.approx(33.85)
    assert s["used"] == "guided" and s["guided"]["d_main_m"] == pytest.approx(5.80)
    assert seen["band"] == pytest.approx(rg.depth_band(DS, FWD, D_FOOT))
    assert "R1 rejects the unguided fit" in capsys.readouterr().out
    assert s["depth_bound"] == dict(d_foot_m=D_FOOT, K=rg.DEPTH_BOUND_K)


def test_a_plane_within_the_bound_is_kept_and_no_guided_fit_runs(monkeypatch):
    seen = _patch(monkeypatch, unguided_z=1.4 * D_FOOT, guided_z=5.0)
    s = rg.register_side(None, None, DS, FWD, d_foot_m=D_FOOT)
    assert s["used"] == "unguided" and s["guided"] is None and "band" not in seen


def test_a_deep_guided_plane_is_rejected_too(monkeypatch):
    _patch(monkeypatch, unguided_z=40.0, guided_z=3.0 * D_FOOT)
    s = rg.register_side(None, None, DS, FWD, d_foot_m=D_FOOT)
    assert s["used"] is None and "r1_reject" in s["guided"]


def test_with_no_foot_the_bound_is_off_and_the_wide_band_is_used(monkeypatch):
    seen = _patch(monkeypatch, unguided_z=33.85, guided_z=5.80)
    s = rg.register_side(None, None, DS, FWD)
    assert s["used"] == "unguided" and "depth_bound" not in s and "r1_reject" not in s["unguided"]
    seen = _patch(monkeypatch, unguided_z=70.0, guided_z=33.85)
    s = rg.register_side(None, None, DS, FWD)
    assert seen["band"] == pytest.approx(rg.guided_band(DS, FWD)) and s["used"] == "guided"
    assert rg._bound(None) == {} and rg._bound(D_FOOT) == dict(d_foot_m=D_FOOT)


def test_the_band_is_the_prior_cut_to_k_about_the_foot():
    a_lo, a_hi, b_lo, b_hi = rg.depth_band(DS, FWD, D_FOOT)
    assert b_hi == pytest.approx(rg.F * DS / (D_FOOT / rg.DEPTH_BOUND_K))
    assert b_lo == pytest.approx(rg.F * DS / (D_FOOT * rg.DEPTH_BOUND_K))
    wide = rg.guided_band(DS, FWD)
    assert wide[2] < b_lo and b_hi < wide[3]
