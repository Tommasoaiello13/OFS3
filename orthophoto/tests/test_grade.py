"""Synthetic tests of ``ofs3.orthophoto.grade``: painted owner, tier and label maps, no Street View image.

Every expected share, grade and row count is computed from the painting in the test. The bit equivalence against the
studied implementation on the stored compositions is a separate script, because it needs the dataset.
"""
import os
import sys

import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import grade as gr  # noqa: E402

IDS = gr.IDS
OCC = np.array([IDS["vegetation"], IDS["car"]])          # a test occluder set; the real one is the owner module's


# ---------------------------------------------------------------------------------------------------------------------
# The studied synthetic control
# ---------------------------------------------------------------------------------------------------------------------

def _painted():
    H, W = 100, 300
    names = ["main", "plus_t", "minus_t"]
    reg = {"plus_t": {"cls": "WALL", "inliers": 10}, "minus_t": {"cls": "WALL", "inliers": 40}}
    owner = np.full((H, W), -1, np.int32)
    tier = np.zeros((H, W), np.int8)
    owner[:, 0:100], tier[:, 0:100] = 0, 1
    owner[:, 100:150], tier[:, 100:150] = 1, 1
    owner[:, 150:200], tier[:, 150:200] = 2, 3
    owner[:, 250:300], tier[:, 250:300] = 2, 2
    valid = np.zeros((3, H, W), bool)
    valid[0, :, 0:150] = True
    occ = np.zeros((3, H, W), bool)
    occ[0, :, 100:150] = True
    return owner, tier, valid, occ, names, reg


def test_painted_shares_grades_and_null():
    """Columns 0..99 main clear (R1), 100..149 a weak owner (10 inliers: R2), 150..199 tier 3 (R3), 200..249 no owner
    (R0), 250..299 tier 2 (R2). Shares 1/3, 1/3, 1/6, 1/6, u = 1/3: PC. Main alone covers 0..149 with its own occluder
    on 100..149: R1 1/3, R3 1/6, R0 1/2, PD; the mosaic is not worse than main alone."""
    owner, tier, valid, occ, names, reg = _painted()
    res, R, prof = gr.evaluate(owner[10:90], tier[10:90], valid[:, 10:90], occ[:, 10:90], names, reg)
    assert res["shares"] == {"R0": round(50 / 300, 4), "R1": round(100 / 300, 4), "R2": round(100 / 300, 4),
                             "R3": round(50 / 300, 4)}
    assert res["grade"] == "PC" and res["main_alone"]["grade"] == "PD" and res["null_holds"]
    assert res["main_alone"]["shares"] == {"R0": 0.5, "R1": round(100 / 300, 4), "R2": 0.0, "R3": round(50 / 300, 4)}
    assert res["columns_untrusted_share"] == round(100 / 300, 4)


def test_painted_base_run():
    """Fence on the bottom 5 rows of columns 0..99 for every station, on the bottom 60 rows of 100..149 (cap at ppm 10:
    30 rows), sidewalk on the bottom 3 rows of 150..199 for one station only while another sees building (no base)."""
    H, W = 100, 300
    labels = np.full((3, H, W), IDS["building"], np.int16)
    vb = np.zeros((3, H, W), bool)
    vb[:, :, 0:200] = True
    labels[:, H - 5:, 0:100] = IDS["fence"]
    labels[:, H - 60:, 100:150] = IDS["fence"]
    labels[0, H - 3:, 150:200] = IDS["sidewalk"]
    M, h = gr.base_mask(labels, vb, 10.0)
    assert (int(h[0]), int(h[120]), int(h[170]), int(h[250])) == (5, 30, 0, 0)
    assert int(M.sum()) == 5 * 100 + 30 * 50


# ---------------------------------------------------------------------------------------------------------------------
# Station quality and classes
# ---------------------------------------------------------------------------------------------------------------------

def test_station_quality():
    reg = {"a": {"cls": "WALL", "inliers": 20}, "b": {"cls": "WALL", "inliers": 19},
           "c": {"cls": "WALL chained", "inliers": 99}, "d": {"cls": "FAR", "inliers": 99}, "e": {"cls": "WALL"}}
    q = gr.station_quality(["main", "a", "b", "c", "d", "e", "f"], reg)
    assert q == dict(main="direct", a="direct", b="weak", c="weak", d="none", e="weak", f="none")


def test_class_precedence():
    """One cell per case: tier 1 direct R1; tier 2 R2; weak owner R2; tier 3 R3; tier 4 R3; unregistered owner on tier 1
    R3; no owner R0 whatever the tier."""
    owner = np.array([0, 0, 1, 0, 0, 2, -1])
    tier = np.array([1, 2, 1, 3, 4, 1, 3])
    R = gr.classify(owner, tier, {0: "direct", 1: "weak", 2: "none"})
    assert R.tolist() == [1, 2, 2, 3, 3, 3, 0]


def test_shares_list_the_four_classes():
    assert set(gr.shares_of(np.array([0, 1, 2, 3]))) == {"R0", "R1", "R2", "R3"}


# ---------------------------------------------------------------------------------------------------------------------
# Grade thresholds (each boundary on both sides)
# ---------------------------------------------------------------------------------------------------------------------

def _sh(r0, r2, r3):
    return dict(R0=r0, R1=1 - r0 - r2 - r3, R2=r2, R3=r3)


@pytest.mark.parametrize("sh,grade", [
    (_sh(0.03, 0.15, 0.02), "PA"), (_sh(0.03, 0.16, 0.02), "PB"), (_sh(0.03, 0.0, 0.021), "PB"),
    (_sh(0.15, 0.0, 0.0), "PB"), (_sh(0.151, 0.0, 0.0), "PC"),
    (_sh(0.35, 0.0, 0.0), "PC"), (_sh(0.351, 0.0, 0.0), "PD")])
def test_grade_thresholds(sh, grade):
    assert gr.grade_of(sh)[0] == grade


def test_untrusted_is_r0_plus_r3():
    assert gr.grade_of(_sh(0.1, 0.3, 0.2)) == ("PC", 0.3)


def test_null_fails_when_the_mosaic_is_worse_than_main():
    """Main alone covers everything clear; the mosaic hands every cell to an unregistered station: PD against PA."""
    H, W = 10, 10
    owner = np.full((H, W), 1)
    tier = np.ones((H, W), np.int8)
    valid = np.ones((2, H, W), bool)
    occ = np.zeros((2, H, W), bool)
    res, _, _ = gr.evaluate(owner, tier, valid, occ, ["main", "x"], {})
    assert res["grade"] == "PD" and res["main_alone"]["grade"] == "PA" and not res["null_holds"]


# ---------------------------------------------------------------------------------------------------------------------
# Base run, coverage, profile
# ---------------------------------------------------------------------------------------------------------------------

def test_base_run_stops_at_the_first_non_base_cell():
    labels = np.full((1, 10, 1), IDS["building"], np.int16)
    labels[0, 7:, 0] = IDS["road"]
    labels[0, 4:6, 0] = IDS["road"]                              # base cells above a gap do not count
    M, h = gr.base_mask(labels, np.ones((1, 10, 1), bool), 100.0)
    assert int(h[0]) == 3 and M[:, 0].tolist() == [False] * 7 + [True] * 3


def test_base_run_ignores_invalid_stations_but_needs_one_valid():
    """Station 1 labels building on the bottom rows but is invalid there: the base run of station 0 stands. Where no
    station is valid the run stops."""
    labels = np.full((2, 6, 2), IDS["building"], np.int16)
    labels[0, 3:, :] = IDS["sidewalk"]
    valid = np.ones((2, 6, 2), bool)
    valid[1, 3:, :] = False
    valid[:, 5, 1] = False
    M, h = gr.base_mask(labels, valid, 100.0)
    assert h.tolist() == [3, 0]


def test_base_cap_rounds_metres_to_rows():
    """BASE_MAX_M 3 m at ppm 2.5 rounds 7.5 to 8 rows (round half to even: 8)."""
    labels = np.full((1, 20, 1), IDS["fence"], np.int16)
    _, h = gr.base_mask(labels, np.ones((1, 20, 1), bool), 2.5)
    assert int(h[0]) == 8


def test_excluded_cells_leave_the_denominator():
    owner = np.zeros((10, 1), int)
    tier = np.ones((10, 1), np.int8)
    tier[8:] = 3
    valid = np.ones((1, 10, 1), bool)
    occ = np.zeros((1, 10, 1), bool)
    exc = np.zeros((10, 1), bool)
    exc[8:] = True
    res, _, _ = gr.evaluate(owner, tier, valid, occ, ["main"], {}, exclude=exc)
    assert res["shares"]["R3"] == 0.0 and res["cells"] == 8 and res["cells_excluded"] == 2


def test_station_count_reports_one_station_cells_without_reclassing():
    """Columns 0..1 seen by main and one neighbour, column 2 by the neighbour alone: one station column share 1/3, the
    R1 cells only the neighbour sees 1/3 of the cells, the class map unchanged."""
    valid = np.zeros((2, 4, 3), bool)
    valid[0, :, :2] = True
    valid[1] = True
    R = np.ones((4, 3), np.int8)
    rep, nst = gr.station_count(valid, R, 0, gr.column_profile(R))
    assert nst.tolist() == [2, 2, 1] and rep["one_station_cols_share"] == round(1 / 3, 4)
    assert rep["one_station_nonmain_share"] == round(1 / 3, 4) and (R == 1).all()
    assert rep["main_covered_cols_share"] == round(2 / 3, 4)


def test_column_profile_with_no_kept_row_reads_zero():
    R = np.zeros((3, 2), np.int8)
    keep = np.array([[True, False]] * 3)
    p = gr.column_profile(R, keep)
    assert p[0].tolist() == [1.0, 0.0]


def test_columns_untrusted_threshold_is_strict():
    """A column with untrusted share exactly 0.5 is trusted; 0.6 is not."""
    owner = np.zeros((10, 2), int)
    tier = np.ones((10, 2), np.int8)
    tier[:5, 0] = 3
    tier[:6, 1] = 3
    res, _, _ = gr.evaluate(owner, tier, np.ones((1, 10, 2), bool), np.zeros((1, 10, 2), bool), ["main"], {})
    assert res["columns_untrusted_share"] == 0.5


# ---------------------------------------------------------------------------------------------------------------------
# record: band rows, facade columns, crowns
# ---------------------------------------------------------------------------------------------------------------------

def _case():
    H, W = 40, 30
    z = dict(names=np.array(["main", "plus_t"]), x0=-15, y0=-30, labels=np.full((2, H, W), IDS["building"], np.int16),
             valid=np.ones((2, H, W), bool), owner_oa=np.zeros((H, W), np.int32), tier_oa=np.ones((H, W), np.int8))
    z["tier_oa"][:, :5] = 3
    rec = dict(px_per_m=10.0, band_rows_px=[-25.0, 5.0], registration={"plus_t": {"cls": "WALL", "inliers": 50}},
               feet_m={"main": 0.0, "plus_t": 1.0}, d_img_m=32.0)
    return rec, z


def test_record_cuts_the_band_and_the_facade_columns():
    rec, z = _case()
    out, xs, _ = gr.record(rec, z, "T", OCC, facade=dict(extent_cols=[5, 29], extent_m=[-1.0, 1.4]))
    assert out["band_rows_local"] == [5, 35] and out["facade_cols"] == [5, 29] and out["shares"]["R3"] == 0.0
    assert out["facade_m"] == [-1.0, 1.4] and xs[0] == -1.0
    out_all, _, _ = gr.record(rec, z, "T", OCC)
    assert out_all["facade_cols"] == [0, 29] and out_all["shares"]["R3"] == round(5 / 30, 4)


def test_crowns_change_no_class_and_no_grade():
    """A crown list only fills residual_crowns: with crowns=None the grade, shares and every other field are equal."""
    rec, z = _case()
    crowns = [dict(x_left_m=-1.0, x_right_m=0.0, width_m=1.0, merged=True)]
    a, _, _ = gr.record(rec, z, "T", OCC, crowns=crowns)
    b, _, _ = gr.record(rec, z, "T", OCC, crowns=None)
    assert a["residual_crowns"] == [dict(x_m=[-1.0, 0.0], width_m=1.0, merged=True, z_m=None, f_union_pred=None,
                                         cause="merged run: no z")]
    assert b["residual_crowns"] == []
    assert {k: v for k, v in a.items() if k != "residual_crowns"} == {k: v for k, v in b.items() if k != "residual_crowns"}


def test_residual_crowns_causes():
    crowns = [dict(x_left_m=0, x_right_m=1, width_m=1, f_union_pred=0.5),
              dict(x_left_m=0, x_right_m=1, width_m=1, f_union_pred=1.0, z_m=7.0),
              dict(x_left_m=0, x_right_m=1, width_m=1, z_m=None, z_source="no evidence"),
              dict(x_left_m=0, x_right_m=1, width_m=1, z_m=None,
                   neighbours={"plus_t": {"flag": "ambiguous (2)", "candidates": [1, 2]}})]
    out = gr.residual_crowns("", crowns)
    assert [e["cause"] for e in out] == ["cleared in part: f_union_pred 0.500", "no evidence", "ambiguous (2) (plus_t)"]
    assert out[2]["candidates"] == {"plus_t": 2} and gr.residual_crowns("_x", crowns) == []


def test_record_reads_the_owner_it_is_given():
    """The owner key is the caller's statement of which vehicle rule built the owner."""
    rec, z = _case()
    z["owner_keep"] = z["owner_oa"].copy()
    z["tier_keep"] = z["tier_oa"].copy()
    z["tier_keep"][:, 5:10] = gr.TIER_VP_KEPT
    a, _, _ = gr.record(rec, z, "T", OCC)
    b, _, _ = gr.record(rec, z, "T", OCC, owner_key="owner_keep", tier_key="tier_keep")
    assert a["shares"]["R3"] == round(5 / 30, 4) and b["shares"]["R3"] == round(10 / 30, 4)


def test_tier_contract_matches_the_owner_module_when_present():
    owner = pytest.importorskip("ofs3.orthophoto.owner")
    assert owner.TIER_VP_KEPT == gr.TIER_VP_KEPT


# ---------------------------------------------------------------------------------------------------------------------
# Edges found by the mutants (mutation testing)
# ---------------------------------------------------------------------------------------------------------------------

def test_main_alone_occluder_outside_its_coverage_is_r0():
    valid = np.array([True, False])
    occ = np.array([True, True])
    assert gr.main_alone(valid, occ).tolist() == [3, 0]


def test_station_covers_a_column_at_exactly_cover_col():
    """A station valid on exactly half the rows of a column covers it; on fewer it does not."""
    valid = np.zeros((2, 4, 2), bool)
    valid[0] = True
    valid[1, :2, 0] = True
    valid[1, :1, 1] = True
    _, nst = gr.station_count(valid, np.ones((4, 2), np.int8), 0, gr.column_profile(np.ones((4, 2), np.int8)))
    assert nst.tolist() == [2, 1]


def test_cells_seen_by_main_alone_are_not_one_station_nonmain():
    valid = np.zeros((2, 3, 1), bool)
    valid[0] = True
    R = np.ones((3, 1), np.int8)
    rep, _ = gr.station_count(valid, R, 0, gr.column_profile(R))
    assert rep["one_station_nonmain_share"] == 0.0


def test_null_holds_on_equal_grades():
    owner = np.zeros((4, 4), int)
    res, _, _ = gr.evaluate(owner, np.ones((4, 4), np.int8), np.ones((1, 4, 4), bool), np.zeros((1, 4, 4), bool),
                            ["main"], {})
    assert res["grade"] == res["main_alone"]["grade"] == "PA" and res["null_holds"]


def test_a_flag_that_is_not_ambiguous_leaves_the_z_source_as_cause():
    crowns = [dict(x_left_m=0, x_right_m=1, width_m=1, z_m=None, z_source="no evidence",
                   neighbours={"plus_t": {"flag": "ok", "candidates": [1]}})]
    assert gr.residual_crowns("", crowns)[0]["cause"] == "no evidence"


def test_band_rows_are_rounded_not_truncated():
    rec, z = _case()
    rec["band_rows_px"] = [-25.6, 5.6]
    out, _, _ = gr.record(rec, z, "T", OCC)
    assert out["band_rows_local"] == [4, 36]



def test_alignment_is_its_own_field_and_never_moves_the_letter():
    rec, z = _case()
    plain, _, _ = gr.record(rec, z, "T", OCC)
    assert "alignment" not in plain
    bad = {"wall": {"p50_px": 40.0, "p90_px": 80.0, "share_over_px": 1.0}, "over_px": 3.0}
    with_al, _, _ = gr.record(rec, z, "T", OCC, alignment=bad)
    assert with_al["alignment"] is bad
    assert {k: v for k, v in with_al.items() if k != "alignment"} == plain


def test_facade_columns_alerts_when_the_caller_has_no_record(capsys):
    """``compose_case`` hands ``facade=None`` when no column is framed: the letter would grade the whole window unsaid."""
    assert gr.facade_columns("", None) == (None, "no facade record: all columns")
    assert "[FALLBACK ALERT] grade.facade_columns" in capsys.readouterr().out


def test_facade_columns_alerts_on_a_record_that_frames_nothing(capsys):
    """An ``extent`` record with ``framed`` False has no ``extent_m``: all columns with the alert, not a TypeError."""
    assert gr.facade_columns("", dict(extent_cols=None, extent_m=None)) == (None, "no facade record: all columns")
    assert "[FALLBACK ALERT] grade.facade_columns" in capsys.readouterr().out


def test_facade_columns_is_silent_on_a_framed_record(capsys):
    got = gr.facade_columns("", dict(extent_cols=[3, 9], extent_m=[1.0, 2.0]))
    assert got == ([3, 9], "facade_extent.json 1.0..2.0 m")
    assert "FALLBACK" not in capsys.readouterr().out


def test_record_writes_the_foot_source_and_the_letter_ignores_it():
    rec, z = _case()
    a, _, _ = gr.record(rec, z, "T", OCC, foot_source="footline")
    b, _, _ = gr.record(rec, z, "T", OCC, foot_source="F h / d_img")
    c, _, _ = gr.record(rec, z, "T", OCC)
    assert a["foot_source"] == "footline" and b["foot_source"] == "F h / d_img" and c["foot_source"] is None
    assert a["grade"] == b["grade"] == c["grade"]
