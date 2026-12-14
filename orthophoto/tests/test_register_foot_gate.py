"""Unit tests of the foot override of the joint support gate of ``register.joint_refit``.

The synthetic periodic facade and the two sides come from ``test_register_joint``. The wall of that facade is truly
at 8 m and the kept side reads 4 m (``D_KEPT``), so a join is WRONG against the synthetic truth: the tests fix when
the rule refuses, and name as a stated limit the one case where a foot wrong by a factor 2 makes it join.
No image, no network.
"""
import math

from ofs3.orthophoto import register

import test_register_joint as t


def _run(z_wall, d_foot):
    fm, fn, true = t.facade(z_wall)
    sides = t.two_sides(fm, fn, true["a"], true["b"])
    kept, rejected = register.joint_refit({"main": fm, "minus_t": fn}, sides, ["plus_t"], ["minus_t"], d_foot_m=d_foot)
    return kept, rejected, sides["minus_t"]


def test_foot_gap_helper():
    assert register._foot_gap(4.0, 8.0, None) is None
    assert register._foot_gap(4.0, 8.0, -1.0) is None
    assert register._foot_gap(None, 8.0, 5.0) is None
    assert register._foot_gap(-4.0, 8.0, 5.0) is None
    assert abs(register._foot_gap(4.0, 8.0, 4.0) - math.log(2.0)) < 1e-12
    assert abs(register._foot_gap(4.0, 8.0, 8.0) + math.log(2.0)) < 1e-12


def test_foot_agrees_with_own_pose_refuses_join():
    kept, rejected, s = _run(8.0, 8.0)
    sup = s["joint"]["support"]
    assert rejected == ["minus_t"] and s["used"] == "guided"
    assert sup["rule"] == "inliers" and sup["joined"] is False


def test_foot_within_measured_underread_does_not_flip():
    """Wall at 8 m, foot under-read by the largest measured factor (1.51): the foot does not separate, no join."""
    kept, rejected, s = _run(8.0, 8.0 / 1.51)
    sup = s["joint"]["support"]
    assert rejected == ["minus_t"] and sup["rule"] == "inliers" and sup["joined"] is False


def test_margin_boundary(monkeypatch):
    """Just under and just over the margin, with the depths the rule itself recorded (baseline limit lifted: the
    synthetic pair has a baseline 2.6 times the joint depth)."""
    monkeypatch.setattr(register, "FOOT_MAX_BASELINE_RATIO", 10.0)
    _, _, s0 = _run(8.0, 8.0)
    d_joint, d_own = s0["joint"]["d_main_m"], s0[s0["used"]]["d_main_m"]
    edge = math.sqrt(d_joint * d_own / register.FOOT_MARGIN)
    _, rejected, s = _run(8.0, edge * 1.02)
    assert rejected == ["minus_t"] and s["joint"]["support"]["rule"] == "inliers"
    _, rejected, s = _run(8.0, edge * 0.98)
    assert s["joint"]["support"]["rule"] == "foot"


def test_baseline_limit_refuses_the_override():
    """The foot separates the depths clearly, but the baseline is 2.6 times the joint depth: the inlier count decides
    and the wrong join of the limit test below does not happen."""
    kept, rejected, s = _run(8.0, t.D_KEPT)
    sup = s["joint"]["support"]
    assert sup["foot_gap"] > math.log(register.FOOT_MARGIN) and sup["baseline_ratio"] > register.FOOT_MAX_BASELINE_RATIO
    assert sup["rule"] == "inliers" and sup["joined"] is False and rejected == ["minus_t"] and s["used"] == "guided"


def test_baseline_limit_two_sides(monkeypatch):
    """The limit just under and just over the ratio the pair itself records: under it refuses, over it the foot
    decides. The shipped value 1.0 is the same comparison at another number."""
    _, _, s0 = _run(8.0, t.D_KEPT)
    ratio = s0["joint"]["support"]["baseline_ratio"]
    assert abs(ratio - abs(s0["joint"]["b"]) / register.F) < 1e-3
    monkeypatch.setattr(register, "FOOT_MAX_BASELINE_RATIO", ratio - 0.01)
    _, rejected, s = _run(8.0, t.D_KEPT)
    assert s["joint"]["support"]["rule"] == "inliers" and rejected == ["minus_t"]
    monkeypatch.setattr(register, "FOOT_MAX_BASELINE_RATIO", ratio + 0.01)
    _, rejected, s = _run(8.0, t.D_KEPT)
    assert s["joint"]["support"]["rule"] == "foot" and rejected == []


def test_limit_foot_wrong_by_a_factor_two_joins(monkeypatch):
    """STATED LIMIT, not a correct outcome: own pose holds more inliers and is the true wall, but a foot reading the
    kept side's depth (wrong by a factor 2) makes the rule join."""
    monkeypatch.setattr(register, "FOOT_MAX_BASELINE_RATIO", 10.0)
    kept, rejected, s = _run(8.0, t.D_KEPT)
    sup = s["joint"]["support"]
    assert sup["own_inliers"] > sup["joint_inliers"] > 0
    assert sup["rule"] == "foot" and sup["joined"] is True and s["used"] == "joint" and rejected == []
    assert sup.get("foot_gap_after_densify") is None or sup["foot_gap_after_densify"] > math.log(register.FOOT_MARGIN)


def test_no_foot_keeps_inlier_gate():
    kept, rejected, s = _run(8.0, None)
    sup = s["joint"]["support"]
    assert sup["rule"] == "inliers" and rejected == ["minus_t"] and "foot_gap" not in sup


def test_shipped_limit_separates_the_recorded_cases():
    """Pins the shipped FOOT_MAX_BASELINE_RATIO against the ratios the three real cases recorded on 2026-12-13
    (run records of the real cases): 0.633 must join by the foot, 1.832 and 2.524 must stay with the inlier count. The
    comparison in the code is ``ratio <= limit`` for the join."""
    join, refuse = (0.633,), (1.832, 2.524)
    assert all(r <= register.FOOT_MAX_BASELINE_RATIO for r in join)
    assert all(r > register.FOOT_MAX_BASELINE_RATIO for r in refuse)


def test_limit_equality_joins(monkeypatch):
    """A ratio equal to the limit joins (``<=``)."""
    _, _, s0 = _run(8.0, t.D_KEPT)
    monkeypatch.setattr(register, "FOOT_MAX_BASELINE_RATIO", abs(s0["joint"]["b"]) / register.F)
    _, rejected, s = _run(8.0, t.D_KEPT)
    assert s["joint"]["support"]["rule"] == "foot" and rejected == []
