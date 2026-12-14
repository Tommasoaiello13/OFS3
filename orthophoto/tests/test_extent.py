"""Synthetic tests of ``ofs3.orthophoto.extent``: painted labels, no Street View image, no cadastral value.

Each test paints the situation it checks (a side street seen by one station, a lower roof seen by all, a crown above
the cornice) and states the expected columns or rows from the painting, never from the helper under test. The bit
equivalence against the studied implementation on the stored compositions is a separate script, because it needs the
dataset.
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

from ofs3.orthophoto import extent as ex  # noqa: E402

B, S = ex.BUILDING, ex.SKY
VEG = 8                                               # Cityscapes train id of vegetation (Cordts et al. 2016)


def _scene(n_st=3, H=300, W=900, cornice=80):
    lab = np.full((n_st, H, W), B, np.int16)
    lab[:, :cornice, :] = S
    return lab, np.ones((n_st, H, W), bool)


# ---------------------------------------------------------------------------------------------------------------------
# The studied synthetic control (side street off the plane, lower roof on the plane)
# ---------------------------------------------------------------------------------------------------------------------

def test_side_street_is_cut_and_lower_roof_is_kept():
    """Station 2 alone sees sky at rows 150..219 outside columns [150, 750] (off plane parallax); every station sees sky
    at rows 80..139 on columns 400..460 (a lower roof on the plane). Expected extent [150, 750], cornice 80."""
    lab, val = _scene()
    lab[2, 150:220, :150] = S
    lab[2, 150:220, 751:] = S
    lab[:, 80:140, 400:461] = S
    r = ex.extent_rule(lab, val, 300, ppm=15.0)
    assert r["extent_cols"] == (150, 750) and r["cornice"] == 80
    assert r["D"][400:461].max() == 0.0 and r["D"][:150].min() > ex.D_MAX


# ---------------------------------------------------------------------------------------------------------------------
# Step 1: the cornice
# ---------------------------------------------------------------------------------------------------------------------

def test_cornice_is_the_median_top_building_row_of_clean_columns():
    """Clean columns 0..599 with the cornice at 80 and 600..899 at 100: the median of 600 x 80 and 300 x 100 is 80."""
    lab, val = _scene()
    lab[0, 80:100, 600:] = S
    assert ex.cornice_row(lab[0], val[0]) == (80, 900)


def test_cornice_ignores_columns_with_a_crown_above_the_cornice():
    """A crown (vegetation) on columns 0..499 above a cornice at 120 makes those columns unclean: the cornice is the
    median of the 400 clean columns (row 80), not of all 900 (row 120)."""
    lab, val = _scene()
    lab[0, 30:120, :500] = VEG
    c, n_clean = ex.cornice_row(lab[0], val[0])
    assert (c, n_clean) == (80, 400)


def test_cornice_falls_back_to_every_building_column_when_none_is_clean():
    """A crown above every column: no clean column, the median over every column with a building pixel (row 120)."""
    lab, val = _scene()
    lab[0, 30:120, :] = VEG
    assert ex.cornice_row(lab[0], val[0]) == (120, 0)


def test_cornice_ignores_invalid_pixels_of_the_main_station():
    """Rows 0..29 of the main station are outside its warped image (invalid) and carry a building label: they are not
    the top of anything, the cornice stays at 80."""
    lab, val = _scene()
    lab[0, :30, :] = B
    val[0, :30, :] = False
    assert ex.cornice_row(lab[0], val[0]) == (80, 900)


def test_cornice_reads_the_main_station_only():
    lab, val = _scene()
    lab[1:, :200, :] = S
    assert ex.extent_rule(lab, val, 300, 15.0)["cornice"] == 80


def test_given_cornice_is_used_and_marked():
    lab, val = _scene()
    r = ex.extent_rule(lab, val, 300, 15.0, cornice=50)
    assert r["cornice"] == 50 and r["n_clean"] == -1 and r["rows_tested"] == [90, 300]


# ---------------------------------------------------------------------------------------------------------------------
# Step 2: tested rows and disagreement
# ---------------------------------------------------------------------------------------------------------------------

def test_tested_rows_start_forty_rows_below_the_cornice():
    """Off plane sky for station 2 on rows 80..119 (above cornice + 40) is not tested; on rows 80..120 one row is."""
    lab, val = _scene()
    lab[2, 80:120, :300] = S
    assert ex.extent_rule(lab, val, 300, 15.0)["D"].max() == 0.0
    lab[2, 120, :300] = S
    r = ex.extent_rule(lab, val, 300, 15.0)
    assert r["rows_tested"] == [120, 300] and r["D"][:300].max() == pytest.approx(1 / 180)


def test_tested_rows_keep_at_least_ten_rows_above_r1():
    """Cornice at 80, r1 = 100: cornice + 40 = 120 is past r1, so the tested rows are [90, 100)."""
    lab, val = _scene()
    r = ex.extent_rule(lab, val, 100, 15.0)
    assert r["rows_tested"] == [90, 100] and r["n_rows"] == 10


def test_rows_from_r1_down_are_never_tested():
    """Off plane sky for station 2 on rows 250..299 with r1 = 250 is outside the tested band."""
    lab, val = _scene()
    lab[2, 250:, :300] = S
    assert ex.extent_rule(lab, val, 250, 15.0)["D"].max() == 0.0
    assert ex.extent_rule(lab, val, 251, 15.0)["D"][:300].max() > 0.0


def test_a_station_below_cover_min_does_not_vote():
    """Station 2 sees sky everywhere it is valid on columns 0..299 but is valid on 89 of the 180 tested rows (0.494 <
    0.5): it does not vote, and the two stations left agree. Valid on 90 rows (0.5) it votes."""
    lab, val = _scene()
    lab[2, 120:300, :300] = S
    val[2, 120:211, :300] = False                       # 91 rows invalid, 89 valid
    assert ex.extent_rule(lab, val, 300, 15.0)["D"][:300].max() == 0.0
    val[2, 210, :300] = True                            # 90 valid
    assert ex.extent_rule(lab, val, 300, 15.0)["D"][:300].min() == 1.0


def test_fewer_than_two_voting_stations_give_no_evidence():
    """Main alone valid on columns 0..299 and full of sky there: one voter, D = 0, the column is kept."""
    lab, val = _scene()
    lab[0, 120:, :300] = S
    val[1:, :, :300] = False
    r = ex.extent_rule(lab, val, 300, 15.0)
    assert r["D"][:300].max() == 0.0 and r["extent_cols"] == (0, 899)


def test_disagreement_is_max_minus_min_of_the_voters():
    """Sky shares 0, 0.25 and 0.75 on columns 0..99: D = 0.75."""
    lab, val = _scene()
    lab[1, 120:165, :100] = S
    lab[2, 120:255, :100] = S
    assert ex.extent_rule(lab, val, 300, 15.0)["D"][:100] == pytest.approx(np.full(100, 0.75))


def test_sky_share_counts_valid_pixels_only():
    """Station 2 has sky on rows 120..209 of columns 0..99, all of them invalid: its sky share there is 0."""
    lab, val = _scene()
    lab[2, 120:210, :100] = S
    val[2, 120:210, :100] = False
    r = ex.extent_rule(lab, val, 300, 15.0)
    assert r["sky"][2, :100].max() == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# Step 3: the run
# ---------------------------------------------------------------------------------------------------------------------

def test_threshold_is_strict():
    """D = 0.15 exactly fails (D < D_MAX), D = 0.15 - 1/180 passes."""
    lab, val = _scene()
    lab[2, 120:147, :300] = S                           # 27 / 180 = 0.15
    assert ex.extent_rule(lab, val, 300, 15.0)["extent_cols"] == (300, 899)
    lab[2, 146, :300] = B                               # 26 / 180
    assert ex.extent_rule(lab, val, 300, 15.0)["extent_cols"] == (0, 899)


@pytest.mark.parametrize("ppm,bridged", [(15.0, True), (14.9, False), (14.95, False)])
def test_gaps_up_to_six_metres_are_bridged(ppm, bridged):
    """A gap of 89 failing columns: int(6 x 15) = 90 bridges it (index step 90), int(6 x 14.9) = 89 does not, and
    int(6 x 14.95) = int(89.7) = 89 does not either: the studied code truncates, it does not round."""
    lab, val = _scene()
    lab[2, 120:300, 400:489] = S
    r = ex.extent_rule(lab, val, 300, ppm, gap_m=ex.STUDIED_GAP_M)
    assert (r["extent_cols"] == (0, 899)) is bridged
    if not bridged:
        assert r["extent_cols"] == (489, 899) and len(r["runs"]) == 2


@pytest.mark.parametrize("width,bridged", [(25, True), (26, False)])
def test_product_default_bridges_one_and_three_quarter_metres(width, bridged):
    """The product default GAP_M = 1.75 m at 15 px/m gives a bridge of int(26.25) = 26: a gap of w failing columns is an
    index step of w + 1, so 25 columns are bridged and 26 are not (a run is bridged when it is shorter than the bridge);
    ``gap_m=None`` and the facade extent use it."""
    assert ex.GAP_M == 1.75 and ex.STUDIED_GAP_M == 6.0
    lab, val = _scene()
    lab[2, 120:300, 400:400 + width] = S
    r = ex.extent_rule(lab, val, 300, 15.0)
    assert (r["extent_cols"] == (0, 899)) is bridged
    assert ex.facade_extent(lab, val, 300, 15.0, x0=0, y0=0)["framed"]
    assert (ex.facade_extent(lab, val, 300, 15.0, x0=0, y0=0)["extent_cols"] == (0, 899)) is bridged
    assert ex.facade_extent(lab, val, 300, 15.0, x0=0, y0=0, gap_m=ex.STUDIED_GAP_M)["extent_cols"] == (0, 899)


def test_largest_run_first_maximum_wins_on_a_tie():
    ok = np.array([1, 1, 1, 0, 0, 0, 1, 1, 1], bool)
    assert ex.largest_run(ok, 1) == ((0, 2), [(0, 2), (6, 8)])


def test_largest_run_of_nothing():
    assert ex.largest_run(np.zeros(5, bool), 3) == (None, [])


# ---------------------------------------------------------------------------------------------------------------------
# Metres and the "no building framed here" statement
# ---------------------------------------------------------------------------------------------------------------------

def test_facade_extent_in_metres_about_the_main_foot():
    lab, val = _scene()
    lab[2, 150:220, :150] = S
    lab[2, 150:220, 751:] = S
    out = ex.facade_extent(lab, val, 300, 15.0, x0=-450, y0=-200)
    assert out["framed"] and out["extent_m"] == [-20.0, 20.0]
    assert out["window_m"] == [-30.0, 29.93] and out["cut_left_m"] == 10.0 and out["cut_right_m"] == 9.93
    assert out["cornice_row"] == -120


def test_no_framed_building_is_stated():
    """Every column disagrees beyond D_MAX: the module says no facade is framed instead of failing."""
    lab, val = _scene()
    lab[2, 120:300, :] = S
    out = ex.facade_extent(lab, val, 300, 15.0, x0=0, y0=0)
    assert out["framed"] is False and out["extent_m"] is None and out["extent_cols"] is None


# ---------------------------------------------------------------------------------------------------------------------
# Class ids and inputs
# ---------------------------------------------------------------------------------------------------------------------

def test_class_ids_are_the_cityscapes_train_ids():
    assert (ex.BUILDING, ex.SKY) == (2, 10)


def test_no_public_function_takes_a_cadastral_argument():
    banned = {"d", "d_m", "d_nb", "he", "he_m", "d_registry", "s_m", "band_rows_px", "r0"}
    for name, fn in inspect.getmembers(ex, inspect.isfunction):
        if fn.__module__ == ex.__name__:
            assert not banned & set(inspect.signature(fn).parameters), name



# ---------------------------------------------------------------------------------------------------------------------
# mask_band (opt in, D2): the band top read from a building mask
# ---------------------------------------------------------------------------------------------------------------------

def test_mask_band_reads_the_median_top_of_the_feature_columns_about_the_horizon():
    mask = np.zeros((100, 60), bool)
    tops = [30, 30, 32, 34, 40, 30, 31, 33, 35, 36]
    for i, t in enumerate(tops):
        mask[t:, 20 + i] = True
    mask[5:, 0:10] = True                       # outside the feature columns: never read
    ye, top, c0, c1 = ex.mask_band(mask, uc=25, v0=50, col_half=5)
    assert (c0, c1) == (20, 30)
    assert list(top) == tops
    assert ye == float(np.median(tops)) - 50


def test_mask_band_skips_empty_columns_and_returns_none_without_mask():
    mask = np.zeros((100, 60), bool)
    mask[40:, 22] = True
    mask[44:, 24] = True
    ye, top, c0, c1 = ex.mask_band(mask, uc=25, v0=50, col_half=5)
    assert (top >= 0).sum() == 2 and ye == 42.0 - 50
    assert ex.mask_band(np.zeros((100, 60), bool), 25, 50, 5)[0] is None


def test_mask_band_clips_the_feature_columns_at_the_canvas_edge():
    mask = np.ones((10, 8), bool)
    ye, top, c0, c1 = ex.mask_band(mask, uc=2, v0=3, col_half=5)
    assert (c0, c1) == (0, 7) and ye == -3.0


def test_window_top_open_is_false_on_a_sky_top_row():
    lab, val = _scene(n_st=1)
    r = ex.window_top_open(lab[0], val[0])
    assert r["share"] == 0.0 and r["open"] is False


def test_window_top_open_fires_on_a_tree_over_a_tenth_of_the_top_row():
    lab, val = _scene(n_st=1, W=900)
    lab[0, 0, 100:190] = VEG
    r = ex.window_top_open(lab[0], val[0])
    assert r["share"] == pytest.approx(0.1) and r["open"] is True


def test_window_top_open_reads_valid_cells_only_and_stays_quiet_at_the_limit():
    lab, val = _scene(n_st=1, W=900)
    lab[0, 0, :450] = B
    val[0, 0, :450] = False
    lab[0, 0, 450:472] = B
    r = ex.window_top_open(lab[0], val[0])
    assert r["share"] == pytest.approx(22 / 450) and r["open"] is False


def test_window_top_open_says_open_when_the_top_row_has_no_valid_cell():
    lab, val = _scene(n_st=1)
    val[0, 0, :] = False
    r = ex.window_top_open(lab[0], val[0])
    assert r["share"] is None and r["open"] is True


def _tile(top_row, foot_row=None, size=640):
    lab = np.full((size, size), S, np.int16)
    lab[top_row:, :] = B
    if foot_row is not None:
        lab[foot_row:, :] = 0                         # Cityscapes train id of road (Cordts et al. 2016)
    return lab


def test_row_band_top_at_pitch_zero_is_the_row_of_the_top_pixel_centre():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    f = ex.row_band_from_tiles([(_tile(220, 420), 0.0)], NAMES)
    assert f(10.0, 32.0)[0] == pytest.approx(-99.5)


def test_row_band_top_at_pitch_thirty_follows_the_elevation_of_the_ray():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    f = ex.row_band_from_tiles([(_tile(600, 620), 0.0), (_tile(320), 30.0)], NAMES)
    expect = -320.0 * math.tan(math.radians(30.0) - math.atan(0.5 / 320.0))
    assert f(10.0, 32.0)[0] == pytest.approx(expect)


def test_row_band_leaves_out_pixels_past_the_elevation_cap():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    high = _tile(0)
    high[:, :] = S
    high[0:2, :] = B                                  # past the zenith of a tile at pitch 60: not a wall of this street
    f = ex.row_band_from_tiles([(_tile(300, 620), 0.0), (high, 60.0)], NAMES)
    assert f(10.0, 32.0)[0] == pytest.approx(-19.5)


def test_row_band_falls_back_to_the_image_distance_with_an_alert(capsys):
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    f = ex.row_band_from_tiles([(_tile(300), 0.0)], NAMES)
    ye, yb = f(10.0, 32.0)
    assert yb == pytest.approx(320.0 * ex.config.CAMERA_HEIGHT_M / 10.0)
    assert f.record["foot_source"] == "F h / d_img"
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


def test_row_band_needs_a_pitch_zero_tile_and_a_building():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    with pytest.raises(ValueError):
        ex.row_band_from_tiles([(_tile(300), 30.0)], NAMES)
    with pytest.raises(ValueError):
        ex.row_band_from_tiles([(np.full((640, 640), S, np.int16), 0.0)], NAMES)




def test_row_band_top_counts_only_the_window_columns():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    lab = np.full((640, 640), S, np.int16)
    lab[100:620, 0:40] = B
    lab[300:620, 40:640] = B
    f = ex.row_band_from_tiles([(lab, 0.0)], NAMES)
    whole = f(12.0, 320.0 / 12.0)[0]
    cut = f(12.0, 320.0 / 12.0, (-260, 320))[0]
    assert whole < cut
    assert cut == pytest.approx(300 - 320 + 0.5, abs=1e-9)
    assert f.record["top_cols"] == [-260, 320]


def test_row_band_top_needs_the_area_share_of_the_columns():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    lab = np.full((640, 640), S, np.int16)
    lab[50:620, 300:302] = B
    lab[300:620, :] = B
    f = ex.row_band_from_tiles([(lab, 0.0)], NAMES)
    top = f(12.0, 320.0 / 12.0, (-320, 320))[0]
    assert top == pytest.approx(300 - 320 + 0.5, abs=1e-9)
    assert f.record["top_pixel"] == pytest.approx(50 - 320 + 0.5, abs=1e-9)
    assert f.record["top_k"] == math.ceil(ex.TOP_AREA_SHARE * 640)


def test_row_band_no_building_inside_the_columns_raises():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    f = ex.row_band_from_tiles([(_tile(300), 0.0)], NAMES)
    with pytest.raises(ValueError):
        f(12.0, 320.0 / 12.0, (5000, 5100))


def test_window_top_open_stays_quiet_exactly_at_the_share():
    lab, val = _scene(n_st=1, W=900)
    lab[0, 0, :45] = VEG
    r = ex.window_top_open(lab[0], val[0])
    assert r["share"] == ex.TOP_OPEN_SHARE and r["open"] is False


def test_row_band_cap_leaves_out_a_building_in_front_of_the_camera_past_85_degrees():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    high = np.full((640, 640), S, np.int16)
    high[150:165, :] = B                              # elevation 85.8 to 87.9 degrees at pitch 60, Z still positive
    f = ex.row_band_from_tiles([(_tile(300, 620), 0.0), (high, 60.0)], NAMES)
    assert f(10.0, 32.0)[0] == pytest.approx(-19.5)


def test_row_band_counts_a_pitched_pixel_in_its_canvas_column_not_its_tile_column():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    high = np.full((640, 640), S, np.int16)
    high[220, 420] = B                                # tile column x 100.5 lands at x F / Z = 141.7 on the canvas at pitch 30
    f = ex.row_band_from_tiles([(_tile(300, 620), 0.0), (high, 30.0)], NAMES)
    assert f(10.0, 32.0, cols=(0, 120))[0] == pytest.approx(-19.5)


def test_row_band_foot_uses_the_given_camera_height():
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    f = ex.row_band_from_tiles([(_tile(300), 0.0)], NAMES, h=3.0)
    assert f(10.0, 32.0)[1] == pytest.approx(320.0 * 3.0 / 10.0) and f.record["h_m"] == 3.0


def test_row_band_foot_is_the_footline_row_when_the_detector_accepts(monkeypatch):
    from types import SimpleNamespace
    from ofs3.segmentation.labels import CITYSCAPES_LABELS as NAMES
    monkeypatch.setattr(ex.footline, "detect", lambda *a, **k: SimpleNamespace(ok=True, row=412.0, rejection=None))
    f = ex.row_band_from_tiles([(_tile(300), 0.0)], NAMES)
    assert f(10.0, 32.0)[1] == 412.0 and f.record["foot_source"] == "footline"


def _cornice_case(top_row=20):
    """A main station of 60 rows and 80 columns: sky above ``top_row``, building below."""
    lab = np.full((60, 80), ex.SKY, np.int16)
    lab[top_row:] = ex.BUILDING
    return lab, np.ones((60, 80), bool)


def test_cornice_alerts_when_no_column_is_clean(capsys):
    """The median over every building column ran on a stored case with n_clean 0 and said nothing."""
    lab, valid = _cornice_case(20)
    lab[10:20] = ex.CITYSCAPES_LABELS.index("vegetation")
    assert ex.cornice_row(lab, valid) == (20, 0)
    assert "[FALLBACK ALERT] extent.cornice_row" in capsys.readouterr().out


def test_cornice_is_silent_on_clean_columns(capsys):
    lab, valid = _cornice_case(20)
    assert ex.cornice_row(lab, valid) == (20, 80)
    assert "FALLBACK" not in capsys.readouterr().out


def test_cornice_refuses_a_window_with_no_building():
    """A median of nothing is NaN and ``int`` of it a bare error: the refusal names what is missing."""
    with pytest.raises(ValueError, match="no building pixel"):
        ex.cornice_row(np.full((60, 80), ex.SKY, np.int16), np.ones((60, 80), bool))


def test_rule_refuses_a_band_bottom_above_min_rows():
    """Below ``MIN_ROWS`` the start of the tested rows goes negative and the slice reads the wrong rows without a word."""
    lab, valid = _cornice_case(2)
    with pytest.raises(ValueError, match="MIN_ROWS"):
        ex.extent_rule(np.stack([lab, lab]), np.stack([valid, valid]), ex.MIN_ROWS - 1, 10.0)


def test_rule_counts_and_alerts_the_columns_without_evidence(capsys):
    """Columns where fewer than two stations vote have ``D = 0`` by rule: the count is output, and the rule says so."""
    lab, valid = _cornice_case(5)
    labels, v = np.stack([lab, lab]), np.stack([valid, valid])
    v[1, :, 60:] = False
    r = ex.extent_rule(labels, v, 50, 10.0)
    assert r["no_evidence_cols"] == 20
    assert r["no_evidence_share"] == 0.25
    assert "[FALLBACK ALERT] extent.extent_rule: 20 of 80" in capsys.readouterr().out


def test_rule_is_silent_when_every_column_has_evidence(capsys):
    lab, valid = _cornice_case(5)
    r = ex.extent_rule(np.stack([lab, lab]), np.stack([valid, valid]), 50, 10.0)
    assert (r["no_evidence_cols"], r["no_evidence_share"]) == (0, 0.0)
    assert "FALLBACK" not in capsys.readouterr().out
