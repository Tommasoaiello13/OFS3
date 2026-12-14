"""Offline tests of the truncation verdict (``ofs3.truncation``): synthetic masks and label maps only, no
model and no Street View content. Each branch of the whole blob rule, its edges, the main blob reduction, the per
column top state (visible, hidden, cut, no vote), the axis state order, the input checks and the three combine modes."""
import numpy as np
import pytest

from ofs3 import config
from ofs3 import truncation as T
from ofs3.segmentation.labels import BUILDING, CITYSCAPES_LABELS

SKY, VEG = T.SKY, T.VEGETATION
POLE = CITYSCAPES_LABELS.index("pole")
P = config.TRUNCATION_WHOLE
H = W = 100


def rect(r0, r1, c0, c1, h=H, w=W):
    m = np.zeros((h, w), np.uint8)
    m[r0:r1, c0:c1] = 1
    return m


# --------------------------------------------------------------------------- blob values
def test_blob_values_equal_skimage_regionprops_on_random_shapes():
    """Unions of two overlapping rectangles (L shapes, crosses, steps), then a random hole: one 4-connected blob."""
    from skimage.measure import label, regionprops
    rng = np.random.default_rng(0)
    for _ in range(100):
        r0, c0 = rng.integers(5, 50, 2)
        m = rect(r0, r0 + rng.integers(2, 40), c0, c0 + rng.integers(2, 40))
        r1, c1 = r0 + rng.integers(0, 10), c0 + rng.integers(0, 10)
        m |= rect(r1, r1 + rng.integers(2, 40), c1, c1 + rng.integers(2, 40))
        hr, hc = np.argwhere(m)[rng.integers(0, int(m.sum()))]
        m[hr, hc] = 0
        reg = max(regionprops(label(m, connectivity=1)), key=lambda r: r.area)
        v = T.blob_values(m)
        assert (v["min_row"], v["min_col"], v["max_row"], v["max_col"]) == reg.bbox
        assert v["area"] == reg.area and v["dropped_px"] == int(m.sum()) - reg.area


def test_blob_values_takes_the_largest_component():
    m = rect(40, 90, 20, 80)
    m[0:3, 45:48] = 1                                # a small piece touching the frame top
    v = T.blob_values(m)
    assert v["min_row"] == 40 and v["dropped_px"] == 9
    assert not T.whole_blob_truncated(v)


def test_blob_values_empty():
    v = T.blob_values(np.zeros((H, W), np.uint8))
    assert v["found"] is False and v["area"] == 0 and v["min_row"] is None and v["dropped_px"] == 0


def test_mask_input_checks():
    with pytest.raises(ValueError):
        T.blob_values(np.zeros((H, W, 3), np.uint8))
    prob = np.full((H, W), 0.01)
    with pytest.raises(ValueError):
        T.blob_values(prob)
    nan = rect(0, 90, 20, 80).astype(float)
    nan[50, 50] = np.nan
    with pytest.raises(ValueError):
        T.blob_values(nan)
    assert T.blob_values(rect(0, 90, 20, 80).astype(float))["area"] == 90 * 60


# --------------------------------------------------------------------------- whole blob rule
def test_tolerance_edge_is_inclusive():
    tol = P["tolerance_top_edge_pixels"]
    assert T.whole_blob_truncated(T.blob_values(rect(tol, 90, 20, 80)))
    assert not T.whole_blob_truncated(T.blob_values(rect(tol + 1, 90, 20, 80)))


def test_central_band_edges():
    start, end = P["central_band_start_ratio"] * W, P["central_band_end_ratio"] * W

    def at(centre):
        c0 = int(round(centre - 1))
        return T.blob_values(rect(0, 90, c0, c0 + 2))
    assert T.blob_values(rect(0, 90, 50, 52))["centre_col"] == 51.0
    inside = at(np.ceil(start) + 1)
    outside = at(np.floor(start) - 1)
    assert inside["centre_col"] >= start and outside["centre_col"] < start
    wide = dict(P, significant_width_ratio_A=0.0)   # isolate the band test
    assert T.whole_blob_truncated(inside, wide)
    assert not T.whole_blob_truncated(outside, wide)
    beyond = at(np.ceil(end) + 1)
    assert beyond["centre_col"] > end and not T.whole_blob_truncated(beyond, wide)


def test_scenario_a_needs_height_and_width():
    narrow = T.blob_values(rect(0, 50, 45, 50))            # width 0.05 < 0.137, area 0.025 < 0.296
    assert not T.whole_blob_truncated(narrow)
    wide = T.blob_values(rect(0, 50, 30, 70))              # width 0.40, height 0.50
    assert T.whole_blob_truncated(wide)


def test_scenario_b_alone():
    assert not T.whole_blob_truncated(T.blob_values(rect(0, 100, 45, 55)))
    p = dict(P, significant_width_ratio_A=2.0)             # A can never fire
    assert T.whole_blob_truncated(T.blob_values(rect(0, 100, 20, 80)), p)     # area 0.60
    assert not T.whole_blob_truncated(T.blob_values(rect(0, 20, 20, 80)), p)  # area 0.12


def test_empty_blob_is_never_truncated_and_is_no_facade():
    assert not T.whole_blob_truncated(T.blob_values(np.zeros((H, W), np.uint8)))
    assert T.verdict(np.zeros((H, W), np.uint8), combine="whole").verdict == T.NO_FACADE


# --------------------------------------------------------------------------- axis top reader
def scene(top_row, above=SKY, crown=0, c0=0, c1=W, h=H, w=W):
    """Sky everywhere, building from ``top_row`` down in columns c0..c1, ``crown`` rows of ``above`` over the top."""
    lab = np.full((h, w), SKY, np.int64)
    lab[top_row:, c0:c1] = BUILDING
    lab[max(0, top_row - crown):top_row, c0:c1] = above
    return lab


def test_axis_zone_is_the_study_value():
    """ZONE_HALF is 20; it is read from module 3 (footline.HALF), so a change there must fail here."""
    assert T.AXIS_HALF == 20
    out = T.axis_top(scene(10) == BUILDING, scene(10))
    assert out["n_cols"] == 40                       # W = 100: c_x = 49.5, columns 30..69


def test_column_top_state():
    col = np.full(100, SKY, np.int64)
    col[50:] = BUILDING
    assert T.column_top_state(col, 50, 0, 40) == (T.VISIBLE, SKY)
    assert T.column_top_state(col, 0, 0, 40) == (T.CUT, None)
    assert T.column_top_state(col, 12, 12, 40) == (T.CUT, None)
    tol = config.TRUNCATION_AXIS["frame_top_tol_px"]
    assert tol == 3                                  # the frame top tolerance in pixels
    assert T.column_top_state(col, 12 + tol, 12, 40) == (T.CUT, None)            # within the tolerance: cut
    assert T.column_top_state(col, 12 + tol + 1, 12, 40) == (T.VISIBLE, SKY)     # one row more: voted
    assert T.column_top_state(col, 12 + tol, 12, 40, tol_px=0) == (T.VISIBLE, SKY)
    col[20:50] = VEG                                # 30 of 40 band rows vegetation, sky above it
    assert T.column_top_state(col, 50, 0, 40) == (T.HIDDEN, VEG)
    col[20:50] = SKY
    col[25:50] = BUILDING                            # a mask gap: 25 of 40 band rows building above the read top
    assert T.column_top_state(col, 50, 0, 40) == (T.NO_VOTE, BUILDING)
    col[:] = SKY
    col[30:40] = POLE
    col[50:] = BUILDING
    assert T.column_top_state(col, 50, 0, 20) == (T.HIDDEN, POLE)    # tie 10 / 10: smallest class id (pole 5)


def test_axis_clear_cut_and_crown():
    lab = scene(10)
    out = T.axis_top(lab == BUILDING, lab)
    assert out["state"] == T.CLEAR and out["top_row_median"] == 10.0
    lab = scene(0)
    out = T.axis_top(lab == BUILDING, lab)
    assert out["state"] == T.NOT_CLEAR and out["share_cut"] == 1.0 and out["top_row_median"] is None
    lab = scene(50, above=VEG, crown=30)             # crown 30 rows, sky above the crown: hidden
    out = T.axis_top(lab == BUILDING, lab)
    assert out["state"] == T.OCCLUDED and out["share_hidden"] == 1.0 and out["share_vegetation_above"] == 1.0
    assert out["hidden_by"] == {"vegetation": 1.0} and out["top_row_median"] is None
    assert out["top_row_median_all"] == 50.0


def test_thin_crown_reads_visible_as_the_earlier_rule():
    """Stated limit of the band vote: a crown thinner than half the 40 row band, with sky above it, reads visible."""
    lab = scene(50, above=VEG, crown=12)
    assert T.axis_top(lab == BUILDING, lab)["state"] == T.CLEAR


def test_hidden_share_is_checked_before_the_sky_share():
    lab = scene(50)
    lab[20:50, 30:46] = VEG                          # 16 of 40 zone columns hidden (0.40 >= 0.35), 24 visible (0.60)
    out = T.axis_top(lab == BUILDING, lab)
    assert out["share_hidden"] == 0.4 and out["share_top_visible"] == 0.6 and out["state"] == T.OCCLUDED
    lab = scene(50)
    lab[20:50, 30:43] = VEG                          # 13 of 40 = 0.325 < 0.35: the sky share decides
    assert T.axis_top(lab == BUILDING, lab)["state"] == T.CLEAR
    lab = scene(50)
    lab[20:50, 30:44] = VEG                          # 14 of 40 = 0.35 exactly: the edge is inclusive
    out = T.axis_top(lab == BUILDING, lab)
    assert out["share_hidden"] == 0.35 and out["state"] == T.OCCLUDED and out["reason"] == "hidden"


def test_hidden_by_and_vegetation_shares_are_over_the_zone_columns():
    """8 zone columns under a crown, 4 under a pole, 28 visible; every share is over the 40 zone columns."""
    lab = scene(50)
    lab[20:50, 30:38] = VEG
    lab[20:50, 38:42] = POLE
    out = T.axis_top(lab == BUILDING, lab)
    assert out["hidden_by"] == {"pole": 0.1, "vegetation": 0.2}
    assert out["share_vegetation_above"] == 0.2 and out["share_hidden"] == 0.3 and out["state"] == T.CLEAR


def test_roof_median_is_over_visible_columns_only():
    lab = scene(60)
    lab[:60, 30:50] = BUILDING                       # 20 zone columns cut at the frame top, 20 with the roof at 60
    out = T.axis_top(lab == BUILDING, lab)
    assert out["top_row_median"] == 60.0 and out["top_row_median_all"] == 30.0
    assert out["share_cut"] == 0.5 and out["share_top_visible"] == 0.5


def test_frame_touch_gate():
    """An earlier rule says "not tilted enough" when at least 0.30 of the building columns touch
    the frame top, before reading any band. Half a cut axis is therefore NOT_CLEAR, even with the other half visible."""
    assert config.TRUNCATION_AXIS["frame_top_column_frac"] == 0.30
    lab = scene(60)
    lab[:60, 30:50] = BUILDING                       # 20 of 40 cut, 20 visible
    out = T.axis_top(lab == BUILDING, lab)
    assert out["share_touch"] == 0.5 and out["state"] == T.NOT_CLEAR and out["reason"] == "frame_touch"
    assert T.verdict((lab == BUILDING).astype(np.uint8), lab, combine="axis").verdict == T.TRUNCATED
    lab = scene(60)
    lab[:60, 30:42] = BUILDING                       # 12 of 40 = 0.30 exactly: the edge is inclusive
    assert T.axis_top(lab == BUILDING, lab)["reason"] == "frame_touch"
    lab = scene(60)
    lab[:60, 30:41] = BUILDING                       # 11 of 40 = 0.275: the gate passes, 29 visible columns decide
    out = T.axis_top(lab == BUILDING, lab)
    assert out["share_touch"] == 0.275 and out["state"] == T.CLEAR and out["reason"] == "top_visible"
    lab = scene(60)
    lab[:60, 30:42] = BUILDING
    lab[:, 50:70] = SKY                              # 12 cut of 20 building columns = 0.60: denominator is building
    out = T.axis_top(lab == BUILDING, lab)           # columns, not zone columns (12 / 40 would be 0.30 too, so 0.6
    assert out["share_touch"] == 0.6 and out["share_cut"] == 0.3   # is the value that tells them apart)
    lab = scene(60)
    lab[:60, 30:42] = BUILDING
    lab[:20, 30:42] = SKY                            # the same 12 columns topped at row 20: well below the frame top
    assert T.axis_top(lab == BUILDING, lab)["share_touch"] == 0.0
    lab[:2, 30:42] = SKY
    lab[2:20, 30:42] = BUILDING                      # topped at row 2, within the 3 px tolerance: cut
    assert T.axis_top(lab == BUILDING, lab)["reason"] == "frame_touch"
    lab = scene(60)
    lab[:60, 30:42] = BUILDING                       # 12 cut (0.30) and 16 under a crown (0.40): the gate comes
    lab[30:60, 42:58] = VEG                          # first, as in the earlier classify_top
    out = T.axis_top(lab == BUILDING, lab)
    assert out["share_hidden"] == 0.4 and out["reason"] == "frame_touch" and out["state"] == T.NOT_CLEAR


def test_axis_no_building_threshold_is_inclusive():
    c_x = (W - 1) / 2
    cols = [c for c in range(W) if abs(c - c_x) <= T.AXIS_HALF]
    half_cols = cols[: int(np.ceil(len(cols) * config.TRUNCATION_AXIS["min_share"]))]
    lab = np.full((H, W), SKY, np.int64)
    lab[10:, half_cols[0]:half_cols[-1] + 1] = BUILDING
    assert T.axis_top(lab == BUILDING, lab)["state"] == T.CLEAR
    lab[10:, half_cols[-1]] = SKY
    assert T.axis_top(lab == BUILDING, lab)["state"] == T.NO_BUILDING


def test_cap_row_rows_above_are_absent():
    lab = scene(0)
    assert T.axis_top(lab == BUILDING, lab, cap_row=0)["state"] == T.NOT_CLEAR
    lab2 = lab.copy()
    lab2[:30] = SKY
    lab2[5:10, :] = BUILDING                         # a strip above the cap must be ignored
    out = T.axis_top(lab2 == BUILDING, lab2, cap_row=12)
    assert out["state"] == T.CLEAR and out["top_row_median"] == 30.0 and out["cap_row"] == 12
    lab3 = scene(12)
    assert T.axis_top(lab3 == BUILDING, lab3, cap_row=12)["state"] == T.NOT_CLEAR   # top at the cap row: cut
    lab4 = scene(30, above=VEG, crown=10)            # rows 0..19 sky, 20..29 vegetation, top at 30
    assert T.axis_top(lab4 == BUILDING, lab4)["state"] == T.CLEAR                    # band 0..29: sky 20 of 30
    assert T.axis_top(lab4 == BUILDING, lab4, cap_row=20)["state"] == T.OCCLUDED     # band clipped: vegetation only


def test_axis_input_checks():
    lab = scene(10)
    with pytest.raises(ValueError):
        T.axis_top(lab[:50] == BUILDING, lab)
    with pytest.raises(ValueError):
        T.axis_top(lab == BUILDING, lab, cap_row=H)
    with pytest.raises(ValueError):
        T.axis_top(lab == BUILDING, lab, cap_row=12.9)
    with pytest.raises(ValueError):
        T.axis_top(lab == BUILDING, lab.astype(float))
    assert T.axis_top(lab == BUILDING, lab, cap_row=12.0)["cap_row"] == 12
    assert T.axis_top(lab == BUILDING, lab, cap_row=np.float32(12.0))["cap_row"] == 12
    with pytest.raises(ValueError):
        T.axis_top(lab == BUILDING, lab, cap_row=np.float32(12.5))


# --------------------------------------------------------------------------- combine
def test_combine_modes():
    lab = scene(10)
    blob = rect(0, 90, 20, 80)                       # whole rule: truncated
    assert T.verdict(blob, lab, combine="whole").verdict == T.TRUNCATED
    assert T.verdict(blob, lab, combine="axis").verdict == T.COMPLETE
    assert T.verdict(blob, lab, combine="both").verdict == T.TRUNCATED
    low = rect(10, 90, 20, 80)
    assert T.verdict(low, lab, combine="both").verdict == T.COMPLETE
    road = np.full((H, W), SKY, np.int64)
    assert T.verdict(low, road, combine="both").verdict == T.NO_FACADE
    assert T.verdict(low, road, combine="axis").verdict == T.NO_FACADE
    crown = scene(50, above=VEG, crown=30)
    blob = (crown == BUILDING).astype(np.uint8)
    assert T.verdict(blob, crown, combine="axis").verdict == T.OCCLUDED
    assert T.verdict(blob, crown, combine="both").verdict == T.OCCLUDED
    assert T.verdict(blob, crown, combine="whole").verdict == T.COMPLETE
    cut = scene(0)
    assert T.verdict((cut == BUILDING).astype(np.uint8), cut, combine="axis").verdict == T.TRUNCATED


def test_no_facade_keeps_a_firing_whole_rule_visible():
    road = np.full((H, W), SKY, np.int64)            # a gap at the axis, the building cut on the left
    v = T.verdict(rect(0, 90, 15, 45), road, combine="both")
    assert v.verdict == T.NO_FACADE and v.whole["truncated"] is True


def test_axis_mask_is_used_when_given():
    lab = scene(10)
    central = np.zeros((H, W), bool)                 # separator found no central building at the axis
    v = T.verdict(rect(10, 90, 20, 80), lab, axis_mask=central, combine="axis")
    assert v.verdict == T.NO_FACADE and v.axis["mask"] == "separator_central"
    assert T.verdict(rect(10, 90, 20, 80), lab, combine="axis").axis["mask"] == "label_building"


def test_default_is_width_and_whole_stays_reachable():
    assert config.TRUNCATION_COMBINE == "width"
    with pytest.raises(ValueError):
        T.verdict(rect(0, 90, 20, 80))                     # the default needs the separator and the label map
    v = T.verdict(rect(0, 90, 20, 80), combine="whole")
    assert v.combine == "whole" and v.axis == {}
    assert v.version == config.TRUNCATION_VERSION and v.params["whole"] == dict(P)


def test_bad_mode_missing_label_map_and_size():
    with pytest.raises(ValueError):
        T.verdict(rect(0, 90, 20, 80), combine="any")
    with pytest.raises(ValueError):
        T.verdict(rect(0, 90, 20, 80), combine="axis")
    with pytest.raises(ValueError):                  # an axis mask is never ignored in silence
        T.verdict(rect(0, 90, 20, 80), axis_mask=np.ones((H, W), bool), combine="whole")
    with pytest.raises(ValueError):                  # main blob and label map of different size
        T.verdict(rect(0, 45, 10, 40, 50, 50), scene(10), combine="both")


# --------------------------------------------------------------------------- whole width reader
WP = config.TRUNCATION_WIDTH


def wscene(top=30, c0=20, c1=80):
    """Sky everywhere, the target building in columns c0 to c1 - 1 from row ``top`` down; mask = the target."""
    lab = np.full((H, W), SKY, np.int64)
    lab[top:, c0:c1] = BUILDING
    return (lab == BUILDING), lab


def column(r_b, above=POLE):
    """One column: ``above`` over rows 0 to r_b - 1, building from r_b down."""
    col = np.full(H, above, np.int64)
    col[r_b:] = BUILDING
    return col


def test_width_parameters_share_the_axis_tolerance():
    assert WP["frame_top_tol_px"] == config.TRUNCATION_AXIS["frame_top_tol_px"] == 3
    assert (WP["sky_adjacent_px"], WP["side_edge_cols"], WP["cut_columns_min"], WP["min_share"]) == (8, 2, 1, 0.50)


def test_width_column_state():
    s = T.width_column_state
    assert s(column(3, SKY), 3, 0) == T.CUT                       # row 3 is cut
    assert s(column(4, SKY), 4, 0) == T.W_SKY
    col = column(40)
    col[31] = SKY                                                  # 9th row above the top: inside the window
    assert s(col, 40, 0) == T.W_SKY
    col = column(40)
    col[30] = SKY                                                  # 10th row above: outside
    assert s(col, 40, 0) == T.HIDDEN_OTHER
    assert s(column(40, VEG), 40, 0) == T.HIDDEN_VEG
    col = column(40, SKY)
    col[39] = VEG                                                  # sky in the window wins over the class above
    assert s(col, 40, 0) == T.W_SKY
    col = column(40)
    col[0:40] = BUILDING                                           # building above up to the frame top
    assert s(col, 40, 0) == T.BLD_TO_TOP
    col = column(40, SKY)
    col[4:40] = BUILDING                                           # run ends at row 4: row 3 is the frame top
    assert s(col, 40, 0) == T.BLD_TO_TOP
    col[4] = SKY                                                   # run ends at row 5, sky at row 4
    col[0:4] = POLE
    assert s(col, 40, 0) == T.STACK_FRAMED
    col = column(40)
    col[20:40] = BUILDING                                          # run ends at row 20, r = 19
    col[11] = SKY                                                  # rows 11 to 19 are the window
    assert s(col, 40, 0) == T.STACK_FRAMED
    col[11], col[10] = POLE, SKY
    assert s(col, 40, 0) == T.HIDDEN_BLD
    assert s(column(13, SKY), 13, 10) == T.CUT                    # the cap shifts the frame top
    assert s(column(14, SKY), 14, 10) == T.W_SKY
    col = column(40, SKY)
    col[12:40] = BUILDING                                          # run reaches the cap row + 2 -> to the top
    assert s(col, 40, 10) == T.BLD_TO_TOP
    assert s(column(5, SKY), 5, 0, dict(WP, frame_top_tol_px=5)) == T.CUT


def test_width_top_framed_cut_and_runs():
    m, lab = wscene()
    r = T.width_top(m, lab)
    assert (r["state"], r["reason"], r["label"]) == (T.CLEAR, "top_visible", "Y")
    assert r["n_cols"] == r["n_counted"] == 60 and r["framed_share"] == 1.0 and r["top_row_median"] == 30.0
    assert set(r["counts"]) == set(T.WIDTH_STATES) and r["counts"][T.W_SKY] == 60
    for c in (20, 50, 79):                                         # one cut column anywhere, sides included
        m2, lab2 = wscene()
        lab2[:30, c] = BUILDING
        m2[:30, c] = True
        r = T.width_top(m2, lab2)
        assert (r["state"], r["reason"], r["label"], r["counts"][T.CUT]) == (T.NOT_CLEAR, "frame_touch", "N", 1)
    for (a, z), want in {(45, 50): "N", (20, 25): "Y", (22, 27): "Y", (23, 28): "N",
                         (75, 80): "Y", (73, 78): "Y", (72, 77): "N"}.items():
        m2, lab2 = wscene()
        lab2[:30, a:z] = BUILDING                                  # building above the mask top, up to the frame
        r = T.width_top(m2, lab2)
        assert r["label"] == want, (a, z, r)
        if want == "N":
            assert r["reason"] == "building_to_top" and r["counts"][T.BLD_TO_TOP] == z - a
        else:
            assert r["counts"][T.NEIGHBOUR] == z - a and r["n_counted"] == 60 - (z - a)


def test_width_top_share_edge_and_denominator():
    m, lab = wscene()
    lab[10:30, 20:50] = VEG                                        # 30 of 60 hidden: 0.50 framed, inclusive
    assert T.width_top(m, lab)["state"] == T.CLEAR
    lab[10:30, 50] = VEG                                           # 31 hidden
    r = T.width_top(m, lab)
    assert (r["state"], r["reason"], r["label"], r["framed_share"]) == (T.OCCLUDED, "hidden", "O", round(29 / 60, 3))
    m, lab = wscene()
    lab[:30, 20:25] = BUILDING                                     # neighbour, 5 columns out of the count
    lab[10:30, 25:52] = VEG                                        # 27 hidden of 55 counted: 28 / 55 framed
    r = T.width_top(m, lab)
    assert r["n_counted"] == 55 and r["framed_share"] == round(28 / 55, 3) and r["state"] == T.CLEAR


def test_width_top_stack_two_runs_and_roof_row():
    m, lab = wscene()
    lab[15:30, 20:80] = BUILDING                                   # a stack over the target, ending in sky at row 14
    r = T.width_top(m, lab)
    assert r["counts"][T.STACK_FRAMED] == 60 and r["label"] == "Y" and r["top_row_median"] is None
    m, lab = wscene()
    lab[:30, 20:25] = BUILDING                                     # a side run and a separate interior run
    lab[:30, 45:50] = BUILDING
    r = T.width_top(m, lab)
    assert r["label"] == "N" and r["counts"][T.NEIGHBOUR] == 5 and r["counts"][T.BLD_TO_TOP] == 5
    m, lab = wscene()
    lab[:30, 20:50] = BUILDING                                     # half the mask cut: roof row from the sky half only
    m = lab == BUILDING
    r = T.width_top(m, lab)
    assert r["counts"][T.CUT] == 30 and r["top_row_median"] == 30.0
    col = column(15)
    col[:10] = SKY                                                 # sky only above the cap row
    assert T.width_column_state(col, 15, 10) == T.HIDDEN_OTHER
    assert T.width_column_state(col, 15, 0) == T.W_SKY


def test_width_top_33_seams():
    """Edge cases of the whole width reader."""
    col = column(40)
    col[8] = SKY                                                   # sky only above the cap row
    col[16:40] = BUILDING                                          # run ends at row 16, r = 15
    assert T.width_column_state(col, 40, 10) == T.HIDDEN_BLD       # stack window clipped at the cap
    assert T.width_column_state(col, 40, 0) == T.STACK_FRAMED
    m, lab = wscene()
    m[2:6, 5] = True                                               # a mask column above the cap only
    lab[2:6, 5] = BUILDING
    r = T.width_top(m, lab, cap_row=10)
    assert (r["label"], r["n_cols"], r["counts"][T.CUT]) == ("Y", 60, 0)
    m, lab = wscene()
    lab[:30, 20:25] = BUILDING                                     # a side run, then a run one column further in
    lab[:30, 26:31] = BUILDING
    r = T.width_top(m, lab)
    assert (r["label"], r["reason"], r["counts"][T.NEIGHBOUR], r["counts"][T.BLD_TO_TOP]) == \
        ("N", "building_to_top", 5, 5)
    m, lab = wscene()
    lab[:30, 45:50] = BUILDING                                     # interior run to the top and one cut column
    lab[:30, 60] = BUILDING
    m[:30, 60] = True
    assert T.width_top(m, lab)["reason"] == "frame_touch"          # a cut column outranks a run to the top
    lab = np.full((H, W), BUILDING, np.int64)
    lab[0] = SKY
    m = np.zeros((H, W), bool)
    m[99] = True                                                   # every column runs to the top, one side run
    r = T.width_top(m, lab)
    assert (r["counts"][T.NEIGHBOUR], r["n_counted"], r["framed_share"], r["state"]) == (100, 0, 0.0, T.OCCLUDED)


def test_width_top_cap_empty_and_input_checks():
    m, lab = wscene(top=12)
    assert T.width_top(m, lab)["label"] == "Y"
    assert T.width_top(m, lab, cap_row=10)["label"] == "N"          # 12 <= 10 + 3
    m2, _ = wscene(top=5)
    assert T.width_top(m2, lab, cap_row=10)["counts"][T.CUT] == 60  # rows above the cap are absent
    r = T.width_top(np.zeros((H, W), bool), lab)
    assert (r["state"], r["reason"], r["label"], r["n_cols"]) == (T.NO_BUILDING, "no_building", None, 0)
    with pytest.raises(ValueError):
        T.width_top(m.astype(float) * 0.7, lab)
    with pytest.raises(ValueError):
        T.width_top(m, lab.astype(float))
    with pytest.raises(ValueError):
        T.width_top(m[:50], lab)
    with pytest.raises(ValueError):
        T.width_top(m, lab, cap_row=2.5)


def test_width_combine_mode():
    m, lab = wscene()
    blob = m.astype(np.uint8)
    v = T.verdict(blob, lab, axis_mask=m, combine="width")
    assert v.verdict == T.COMPLETE and v.width == T.width_top(m, lab) and v.params["width"] == dict(WP)
    lab2 = lab.copy()
    lab2[:30, 50] = BUILDING
    m2 = lab2 == BUILDING
    assert T.verdict(m2.astype(np.uint8), lab2, axis_mask=m2, combine="width").verdict == T.TRUNCATED
    assert T.verdict(m2.astype(np.uint8), lab2, axis_mask=m2, combine="axis").verdict == T.COMPLETE
    lab3 = lab.copy()
    lab3[10:30, 20:60] = VEG
    assert T.verdict(blob, lab3, axis_mask=m, combine="width").verdict == T.OCCLUDED
    assert T.verdict(blob, lab, axis_mask=np.zeros((H, W), bool), combine="width").verdict == T.NO_FACADE
    assert T.verdict(blob, lab, axis_mask=m, combine="both").width["label"] == "Y"   # reported in every mode
    assert T.verdict(blob, lab, combine="axis").width == {}
    with pytest.raises(ValueError):
        T.verdict(blob, lab, combine="width")
    with pytest.raises(ValueError):
        T.verdict(blob, axis_mask=m, combine="width")


def test_self_check_exit_zero():
    from ofs3.truncation.__main__ import main
    assert main([]) == 0


# --------------------------------------------------------------------------- pipeline seam


def test_pipeline_verdict_frame_is_the_width_route(monkeypatch):
    """The seam gives the answer of the width reader on the central mask and the label map, without any model."""
    from types import SimpleNamespace

    from ofs3 import pipeline
    lab = scene(10)
    central = lab == BUILDING
    monkeypatch.setattr(pipeline.segmentation, "segment", lambda image, model: lab)
    got = pipeline.verdict_frame(np.zeros((H, W, 3), np.uint8), SimpleNamespace(central=central), dict(segmentation=None))
    want = T.verdict(central, label_map=lab, axis_mask=central, combine="width")
    assert got.combine == "width" and got.verdict == want.verdict and got.width == want.width
