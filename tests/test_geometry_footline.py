"""Offline tests of module 3, the wall foot row of a levelled tile (``geometry/footline.py``).

Interface under test: ``footline.geometry``, ``column_feet``, ``fit_line``, ``guard``, ``detect_from_labels``,
``detect_from_image``, ``level_tile``, ``LevelTile``, ``FootResult`` and the four rejection codes.

The first eleven tests are the eleven tests of an earlier implementation, ported to pytest with the same fixtures and
expected values. Their expected values are the ones recorded for that implementation (B1 80.003, slope 0.05027, the guard
table), not re-derived here. The test
``test_before_earlier_raw_border_fails_on_the_car`` and ``test_after_module_3_passes_...`` are the before/after test of
the car fixture: the before is the real per column border function of the earlier draft detector, frozen below. The ``level_tile`` tests render a tilted crop from known angles with ``camera.pixel_to_ray``,
level it, and measure the horizon. Every fixture is synthetic; no real image, id or coordinate appears here.
"""
import numpy as np
import pytest

from ofs3.geometry import camera as cam
from ofs3.geometry import footline as fl
from ofs3.geometry import tilt
from ofs3.segmentation.labels import CITYSCAPES_LABELS

NAMES = list(CITYSCAPES_LABELS)
B, S, CAR, SKY, VEG, ROAD = (NAMES.index(n) for n in ("building", "sidewalk", "car", "sky", "vegetation", "road"))
C = 319.5
ZERO = np.zeros((640, 640), np.uint8)


def wall(a_axis, slope, size=640):
    """Building above the foot line y = a_axis + slope (c - c_x), sidewalk below, sky above the horizon."""
    c_y, c_x, _ = fl.geometry(size, size)
    lab = np.full((size, size), SKY, np.int8)
    foot = c_y + a_axis + slope * (np.arange(size) - c_x)
    rows = np.arange(size)[:, None]
    lab[(rows > c_y) & (rows < foot[None, :])] = B
    lab[rows >= foot[None, :]] = S
    return lab


def test_earlier_draft_trunk_and_car():
    """Earlier detector (2026-10-02): B1 80.003, slope 0.05027, car 0 accepted, trunk 13 accepted and 0 inliers."""
    lab = np.full((640, 640), SKY, np.int8)
    foot = C + 80 + 0.05 * (np.arange(640) - C)
    rows = np.arange(640)[:, None]
    lab[rows < foot[None, :]] = B
    lab[rows >= foot[None, :]] = S
    lab[400:448, 250:263] = B
    lab[370:440, 380:431] = CAR
    r = fl.detect_from_labels(lab, NAMES, ZERO, use_guard=False)
    trunk, car = (r.cols >= 250) & (r.cols <= 262), (r.cols >= 380) & (r.cols <= 430)
    assert r.record["B1"] == 80.003 and r.record["slope"] == 0.05027, r.record
    assert int(r.accepted[car].sum()) == 0 and int(r.accepted[trunk].sum()) == 13
    assert int(r.inlier[trunk].sum()) == 0
    assert np.all(r.accepted[r.inlier]) and not r.inlier[car].any() and int(r.inlier.sum()) == r.record["inliers"]
    assert r.ok


def test_recorded_foot_line_guards():
    """Earlier draft guards: G1/G2 and the recorded B1, slope, inliers per case."""
    def synthetic(a_axis, psi_deg, cols_on=None):
        b = -(a_axis / 320.0) * np.tan(np.radians(psi_deg))
        lab = wall(a_axis, b)
        if cols_on is not None:
            off = np.ones(640, bool)
            off[cols_on[0]:cols_on[1] + 1] = False
            rows = np.arange(640)[:, None]
            foot = C + a_axis + b * (np.arange(640) - C)
            lab[:, off] = np.where(rows >= foot[None, :], S, VEG)[:, off]
        return lab
    psi_s12 = float(np.degrees(np.arctan(0.181 * 320.0 / 80)))
    want = dict(a_horizontal=((80, 0.0, None), 80.0, 0.0, 320, True, True, None),
                b_s12_shape=((80, psi_s12, (392, 479)), 80.156, -0.18238, 88, False, False, fl.AXIS_NOT_BRACKETED),
                c_psi15=((80, 15.0, None), 80.0, -0.06698, 320, True, True, None),
                d_psi30=((80, 30.0, None), 80.0, -0.14441, 320, True, False, fl.SLOPE_OUT_OF_BOUND))
    for k, (args, b1, slope, n, g1, g2, rej) in want.items():
        r = fl.detect_from_labels(synthetic(*args), NAMES, ZERO)
        got = (r.record["B1"], r.record["slope"], r.record["inliers"], r.record["G1"], r.record["G2"], r.rejection)
        assert got == (b1, slope, n, g1, g2, rej), (k, got)


def test_no_ground_contact():
    """A building that reaches the image bottom everywhere: no column on ground, no row."""
    lab = np.full((640, 640), B, np.int8)
    r = fl.detect_from_labels(lab, NAMES, ZERO)
    assert r.row is None and r.rejection == fl.NO_GROUND_CONTACT and r.record["reasons"] == {"tile_bottom": 320}
    lab[600:, 319] = S
    r = fl.detect_from_labels(lab, NAMES, ZERO)
    assert r.record["n_accepted"] == 1 and r.rejection == fl.NO_GROUND_CONTACT, (r.record, r.rejection)


def test_too_few_inliers():
    """Only 30 columns of wall on the sidewalk: below min_inliers 40, so no row."""
    lab = wall(80, 0.0)
    lab[:, :300] = SKY
    lab[:, 330:] = SKY
    r = fl.detect_from_labels(lab, NAMES, ZERO)
    assert r.record["n_accepted"] == 30 and r.row is None and r.rejection == fl.TOO_FEW_INLIERS


def test_road_counts_as_ground_and_mask():
    """Road under the wall is ground (Yan and Huang 2022, p.12); the ground mask is the road/sidewalk/terrain pixels."""
    lab = wall(60, 0.0)
    lab[lab == S] = ROAD
    lab[5, 5] = ROAD
    r = fl.detect_from_labels(lab, NAMES, ZERO)
    assert r.record["B1"] == 60.0 and r.ok and r.ground_mask.sum() == (lab == ROAD).sum()


def test_other_tile_size():
    """A 1024 px FOV 90 tile: c = 511.5 and F = 512; a straight foot at 120 rows comes back at 120."""
    c_y, c_x, f = fl.geometry(1024, 1024)
    assert (c_y, c_x) == (511.5, 511.5) and abs(f - 512.0) < 1e-9
    r = fl.detect_from_labels(wall(120, 0.0, 1024), NAMES, np.zeros((1024, 1024), np.uint8))
    assert r.record["B1"] == 120.0 and r.ok and r.record["span"] == [352.0, 671.0]


def test_from_image_with_injected_segmenter():
    """``detect_from_image`` hands the segmenter's map and id2label to the rule (no network in this test)."""
    lab = wall(80, 0.0)
    r, labels = fl.detect_from_image(np.zeros((640, 640, 3), np.uint8),
                                     segmenter=lambda img: (lab, dict(enumerate(NAMES))))
    assert labels is lab and r.record["B1"] == 80.0 and r.ok
    assert "zone" in r.record, "detect_from_image must run detect with the zone check, not the earlier rule without it"


def test_g2_standard_error_term_is_pinned():
    """G2 is |b| - k_se * se_b <= bound with k_se 3. Two lines with the same residuals: slope
    bound + 2.5 se_b passes at k_se 3 and would fail at k_se 2; slope bound + 3.5 se_b fails at k_se 3 and would pass at
    k_se 4. Kills the mutants K_SE 3 -> 2, K_SE 3 -> 4 and "se_b ignored"."""
    c_x, focal, a = 319.5, 320.0, 100.0
    x = np.arange(-50, 50, dtype=float)
    r = np.where(np.arange(x.size) % 2 == 0, 1.0, -1.0)
    sxx = float(np.sum((x - x.mean()) ** 2))
    se_b = float(np.sqrt(np.sum(r ** 2) / (x.size - 2) / sxx))
    bound = a / focal * np.tan(np.radians(20.0))
    for k, expect in ((2.5, True), (3.5, False)):
        b = bound + k * se_b
        g = fl.guard(x + c_x, a + b * x + r, a, b, c_x, focal)
        assert g["G2"] is expect and g["G1"], (k, g)


def test_exactly_min_inliers_is_accepted():
    """40 contact columns (300 to 339, around the axis 319.5), every other column a building down to the tile bottom:
    40 inliers is not "fewer than min_inliers" (the earlier draft rule is ``< min_inliers``). Kills the mutant ``<=``."""
    lab = wall(80, 0.0)
    c_y = 319.5
    keep = np.zeros(640, bool)
    keep[300:340] = True
    lab[int(c_y) + 1:, ~keep] = B
    r = fl.detect_from_labels(lab, NAMES, ZERO)
    assert r.record["inliers"] == 40 and r.ok and r.record["B1"] == 80.0, (r.rejection, r.record)


def test_edge_variant_with_real_grey():
    """Label border at 80 rows (r_b = 399); grey step between rows 402 and 403, 3 rows lower, inside edge_half 4:
    B1e = 402 + 0.5 - 319.5 = 83. Fails if edge_half shrinks below 3 or the 0.5 border offset changes."""
    grey = np.full((640, 640), 200, np.uint8)
    grey[403:] = 40
    r = fl.detect_from_labels(wall(80, 0.0), NAMES, grey)
    assert r.record["B1"] == 80.0 and r.record["B1e"] == 83.0 and r.record["B1e_inliers"] == 320, r.record


def test_field_of_view_enters_the_guard():
    """Same labels, slope -0.0673 at a = 80: at FOV 60 (F = 320 / tan 30 deg = 554.26) the bound is
    80 / 554.26 * tan 20 deg = 0.0525 and G2 fails; at FOV 90 (F = 320) the bound is 0.0910 and G2 passes."""
    lab = wall(80, -0.0673)
    r60 = fl.detect_from_labels(lab, NAMES, ZERO, fov_deg=60.0)
    r90 = fl.detect_from_labels(lab, NAMES, ZERO, fov_deg=90.0)
    assert r60.rejection == fl.SLOPE_OUT_OF_BOUND and abs(r60.record["bound"] - 0.05253) < 1e-4, r60.record
    assert r90.ok and r90.record["bound"] == 0.09099, r90.record


def test_uint8_labels_and_narrow_tile():
    """A uint8 map whose building reaches the bottom wrapped the sentinel to 255 (IndexError); a 300 px wide tile asked
    for columns beyond the image. Both run; the narrow tile uses its 300 columns."""
    r = fl.detect_from_labels(np.full((640, 640), B, np.uint8), NAMES, ZERO)
    assert r.rejection == fl.NO_GROUND_CONTACT and r.record["reasons"] == {"tile_bottom": 320}
    lab = wall(80, 0.0)[:, :300]
    r = fl.detect_from_labels(lab, NAMES, np.zeros((640, 300), np.uint8))
    assert r.record["n_cols"] == 300 and r.record["B1"] == 80.0 and r.ok, r.record


def test_missing_class_and_grey_shape():
    """A label list without 'terrain' and a grey of another shape are refused with a message, not deep in the rule."""
    for bad in (dict(label_names=[n for n in NAMES if n != "terrain"], grey=ZERO),
                dict(label_names=NAMES, grey=np.zeros((10, 10), np.uint8))):
        with pytest.raises(ValueError, match="terrain|shape"):
            fl.detect_from_labels(wall(80, 0.0), **bad)
    r = fl.detect_from_labels(wall(80, 0.0), NAMES)
    assert r.record["B1e"] is None and r.record["B1e_inliers"] is None and r.ok


# ------------------------------------------------------------------------------------- criterion 2, before / after
# The "before" is the real earlier code: the per column border function ``column_feet`` of an earlier draft detector
# (2026-10-02, the draft that this module replaces), frozen here verbatim with the constants it reads and its label ids, so the test needs no file
# outside this repository. Its raw label border at the axis is the median of ``y_c`` over the columns 315 to 324 (the
# draft's own check did it over the accepted columns; "ungated" below is the same median over every column that has a
# building pixel, the bottom of the building mask at the axis). The measured output
# was recorded on 2026-10-02 with the detector frozen below.
class _EarlierDraft:
    """Frozen copy of the earlier draft detector's ``column_feet`` (verbatim body) and the module constants it reads."""
    C_Y = C_X = 319.5                # horizon row and axis column of a level 640 px tile (pixel centres at integers)
    W = 160
    BUILDING = [NAMES.index(n) for n in ["building"]]
    GROUND_ALL = [NAMES.index(n) for n in ["road", "sidewalk", "terrain"]]

    @classmethod
    def column_feet(cls, lab, w=None, ground=None):
        """``(cols, y_c, accepted, reason)`` over the window |c - 319.5| <= w; reason is the label id under the lowest
        building pixel, -1 where the building reaches the tile bottom, -2 where there is no building below the horizon."""
        w = cls.W if w is None else w
        ground = cls.GROUND_ALL if ground is None else ground
        C_X, C_Y, BUILDING = cls.C_X, cls.C_Y, cls.BUILDING
        h = lab.shape[0]
        cols = np.arange(int(np.ceil(C_X - w)), int(np.floor(C_X + w)) + 1)
        sub = lab[:, cols]
        isb = np.isin(sub, BUILDING) & (np.arange(h) > C_Y)[:, None]
        has = isb.any(axis=0)
        r_b = h - 1 - np.argmax(isb[::-1], axis=0)
        under = np.where(r_b + 1 < h, sub[np.minimum(r_b + 1, h - 1), np.arange(len(cols))], -1)
        reason = np.where(has, under, -2)
        accepted = has & np.isin(reason, ground)
        return cols, (r_b + 0.5) - C_Y, accepted, reason


def _earlier_draft():
    return _EarlierDraft


def _earlier_axis_border(mod, lab, gated):
    """Median y_c of the earlier draft ``column_feet`` over the axis columns 315 to 324; None where no column qualifies."""
    cols, y_c, acc, _ = mod.column_feet(lab.astype(np.int64))
    m = (cols >= 315) & (cols <= 324)
    if gated:
        m &= acc
    return float(np.median(y_c[m])) if m.any() else None


def _check_foot_row(row, truth=80.0):
    """The criterion every rule must meet on the car fixture: a row within half a row of the true foot."""
    assert row is not None, "no row"
    assert abs(row - truth) < 0.5, "row %.2f, the foot is at %.2f" % (row, truth)


def _car_fixture():
    lab = wall(80, 0.0)
    lab[350:431, 200:441] = CAR
    return lab


def test_before_earlier_raw_border_fails_on_the_car():
    """BEFORE: the earlier draft border at the axis, run on the car fixture, is wrong or absent. Ungated it reads the top of the
    car, 30 rows instead of 80 (a silent wrong row); gated by the ground check (the draft's own check) it has no column."""
    mod = _earlier_draft()
    lab = _car_fixture()
    raw = _earlier_axis_border(mod, lab, gated=False)
    assert abs(raw - 30.0) < 0.5, raw
    with pytest.raises(AssertionError, match=r"row 30\.00, the foot is at 80\.00"):
        _check_foot_row(raw)
    assert _earlier_axis_border(mod, lab, gated=True) is None
    with pytest.raises(AssertionError, match="no row"):
        _check_foot_row(None)


def test_after_module_3_passes_the_same_check_on_the_car():
    """AFTER: the same fixture and the same check; the module ignores the car columns and returns the foot behind it."""
    r = fl.detect_from_labels(_car_fixture(), NAMES, ZERO)
    _check_foot_row(r.row)
    assert r.ok and r.record["n_accepted"] == 79 and r.record["reasons"] == {"car": 241}
    assert not r.inlier[(r.cols >= 200) & (r.cols <= 440)].any()


def test_car_over_the_ground_storey_never_a_silent_row():
    """The car hides every column of the window: a named rejection, row None, never the car top or the image bottom."""
    lab = wall(80, 0.0)
    lab[350:431, 100:541] = CAR
    r = fl.detect_from_labels(lab, NAMES, ZERO)
    assert r.row is None and not r.ok and r.rejection == fl.NO_GROUND_CONTACT, (r.row, r.rejection)


def test_default_segmenter_is_module_2_on_cpu_offline(monkeypatch):
    """Without a segmenter ``detect_from_image`` loads module 2 with ``device="cpu", offline=True`` and calls ``segment``
    on the RGB image with that model (no weights in this test)."""
    from ofs3.segmentation import model as seg
    lab = wall(80, 0.0).astype(np.int64)
    seen = {}
    sentinel = object()

    def fake_load(*a, **k):
        seen["load"] = (a, k)
        return sentinel

    def fake_segment(rgb, model=None, *a, **k):
        seen["first_pixel"] = rgb[0, 0].tolist()
        seen["model"] = model
        return lab

    monkeypatch.setattr(seg, "load", fake_load)
    monkeypatch.setattr(seg, "segment", fake_segment)
    img = np.zeros((640, 640, 3), np.uint8)
    img[0, 0] = (10, 20, 30)                                            # BGR
    r, labels = fl.detect_from_image(img)
    assert seen["load"] == ((), {"device": "cpu", "offline": True}) and seen["model"] is sentinel
    assert seen["first_pixel"] == [30, 20, 10] and labels is lab and r.ok and r.record["B1"] == 80.0


# ----------------------------------------------------------------------------- the band without a source
def test_band_without_source_is_the_tile_bottom():
    """The wall reaches a band of rows with no source pixel that the network labelled road. Without ``valid`` the module
    reads the band edge as a ground contact: a silent row (599.5 - 319.5 = 280). With ``valid`` the band is the tile
    bottom: every column has no ground contact, a named rejection and the reason ``tile_bottom``."""
    lab = np.full((640, 640), SKY, np.int8)
    lab[320:600] = B
    lab[600:] = ROAD
    valid = np.ones((640, 640), bool)
    valid[600:] = False
    silent = fl.detect_from_labels(lab, NAMES, ZERO, use_guard=False)
    assert silent.ok and abs(silent.row - 280.0) < 0.5, (silent.row, silent.rejection)
    r = fl.detect_from_labels(lab, NAMES, ZERO, valid=valid)
    assert r.row is None and r.rejection == fl.NO_GROUND_CONTACT and r.record["reasons"] == {"tile_bottom": 320}
    assert not r.ground_mask[600:].any()
    r_all = fl.detect_from_labels(lab, NAMES, ZERO, valid=np.ones((640, 640), bool), use_guard=False)
    assert r_all.row == silent.row


def test_band_without_source_hides_building_labelled_pixels():
    """A band pixel labelled building is not a building: the real foot above the band is still found."""
    lab = wall(80, 0.0)
    lab[600:] = B
    valid = np.ones((640, 640), bool)
    valid[600:] = False
    r = fl.detect_from_labels(lab, NAMES, ZERO, valid=valid)
    _check_foot_row(r.row)


def test_valid_shape_is_checked():
    with pytest.raises(ValueError, match="valid"):
        fl.detect_from_labels(wall(80, 0.0), NAMES, valid=np.ones((10, 10), bool))


# -------------------------------------------------------------------------------------------- level_tile
FOV, SIZE = 90.0, 640


def _render(pitch, roll, offset):
    """Sky (255) above the true horizon, ground (0) below, seen by a crop at the given pose (pixel centres)."""
    idx = np.arange(SIZE) + 0.5
    xs, ys = np.meshgrid(idx, idx)
    d = cam.pixel_to_ray(xs, ys, SIZE, FOV, 0.0, pitch, roll, offset)
    img = np.where(d[..., 2] > 0.0, 255, 0).astype(np.uint8)
    return np.repeat(img[..., None], 3, axis=2)


def _horizon_rows(tile):
    """Sub-pixel horizon (corner coordinate, 320 on a level tile) as the sky fraction of each column; mean over the
    left and the right third of the central columns."""
    sky = tile[..., 0].astype(np.float64) / 255.0
    per_col = sky.sum(axis=0)
    return float(per_col[100:200].mean()), float(per_col[440:540].mean())


def _measured(offset, roll, heading=0.0):
    return tilt.TiltEstimate(verdict="MEASURED", pitch_offset_deg=offset, roll_deg=roll, heading_deg=heading)


@pytest.mark.parametrize("pitch,roll,offset", [(0.0, 0.5, 1.0), (25.0, -0.6, -0.7), (25.0, 1.0, 1.0)])
def test_level_tile_horizon_at_the_centre(pitch, roll, offset):
    """A crop rendered with a known pitch offset and roll comes back with the horizon at the centre (320 in corner
    coordinates) within 0.5 px, on both sides of the tile (a wrong roll sign tilts it by about 2 * roll * 340 / 57 px)."""
    img = _render(pitch, roll, offset)
    camera = dict(width_px=SIZE, fov_deg=FOV, heading_deg=0.0, pitch_deg=pitch)
    out = fl.level_tile(img, camera, _measured(offset, roll))
    assert out.ok and out.image.shape == img.shape and out.fov_deg == FOV
    left, right = _horizon_rows(out.image)
    assert abs(left - 320.0) < 0.5 and abs(right - 320.0) < 0.5, (left, right)
    raw_left, raw_right = _horizon_rows(img)
    assert max(abs(raw_left - 320.0), abs(raw_right - 320.0)) > 2.0 or pitch != 0.0     # the unlevelled crop is off


def test_level_tile_matrix_maps_pixel_indices_through_the_rays():
    """The matrix handed to the warp sends the index of a source pixel to the index of the pixel its ray hits in the
    level tile (rays of ``camera``, corner = index + 0.5): checks the half pixel convention, which a horizon test at
    0.5 px tolerance cannot."""
    import cv2
    pitch, roll, offset = 25.0, 0.5, 1.0
    camera = dict(width_px=SIZE, fov_deg=FOV, heading_deg=0.0, pitch_deg=pitch)
    out = fl.level_tile(_render(pitch, roll, offset), camera, _measured(offset, roll))
    pts = np.array([[[10.0, 20.0]], [[320.0, 300.0]], [[600.0, 500.0]]], dtype=np.float64)    # (column, row) indices
    got = cv2.perspectiveTransform(pts, out.homography)[:, 0, :]
    d = cam.pixel_to_ray(pts[:, 0, 0] + 0.5, pts[:, 0, 1] + 0.5, SIZE, FOV, 0.0, pitch, roll, offset)
    x, y, _ = cam.ray_to_pixel(d, SIZE, FOV, 0.0, 0.0)
    assert np.allclose(got, np.stack([x - 0.5, y - 0.5], axis=1), atol=1e-6), (got, x, y)


def test_level_tile_without_tilt_is_not_level():
    """Control: the same crop levelled with a zero tilt keeps the horizon off the centre, so the test above measures."""
    img = _render(0.0, 1.0, 1.0)
    camera = dict(width_px=SIZE, fov_deg=FOV, heading_deg=0.0, pitch_deg=0.0)
    out = fl.level_tile(img, camera, _measured(0.0, 0.0))
    left, right = _horizon_rows(out.image)
    assert abs(left - right) > 4.0 or abs(left - 320.0) > 4.0


def test_level_tile_valid_mask():
    """``valid`` is True everywhere for a zero tilt and False on a band at the bottom for a positive pitch offset (the
    horizon moves up the tile, the rows below the source frame have no source); a valid pixel is a fully sampled one (the mixed pixels of the border are invalid)."""
    camera = dict(width_px=SIZE, fov_deg=FOV, heading_deg=0.0, pitch_deg=0.0)
    flat = fl.level_tile(_render(0.0, 0.0, 0.0), camera, _measured(0.0, 0.0))
    assert flat.valid.shape == (SIZE, SIZE) and flat.valid.all()
    tilted = fl.level_tile(np.full((SIZE, SIZE, 3), 200, np.uint8), camera, _measured(1.0, 0.5))
    inv = ~tilted.valid
    assert inv.any() and not inv[100:300, 100:540].any() and tilted.valid[320, 320]
    assert (tilted.image[tilted.valid] == 200).all() and (tilted.image[inv] == 0).any()   # valid = fully sampled
    assert inv[-1, 320] and inv[:, 320].sum() < 20                       # a thin band at the bottom


def test_level_tile_refuses_unmeasured_tilt():
    img = _render(0.0, 0.0, 0.0)
    camera = dict(width_px=SIZE, fov_deg=FOV, heading_deg=0.0, pitch_deg=0.0)
    out = fl.level_tile(img, camera, tilt.TiltEstimate(verdict="NOT_MEASURABLE", heading_deg=0.0))
    assert not out.ok and out.image is None and out.rejection == fl.TILT_NOT_MEASURED


def test_level_tile_input_errors():
    img = _render(0.0, 0.0, 0.0)
    camera = dict(width_px=SIZE, fov_deg=FOV, heading_deg=0.0, pitch_deg=0.0)
    with pytest.raises(ValueError, match="square"):
        fl.level_tile(img[:, :500], camera, _measured(0.0, 0.0))
    with pytest.raises(ValueError, match="width"):
        fl.level_tile(img, dict(camera, width_px=512), _measured(0.0, 0.0))
    with pytest.raises(ValueError, match="heading"):
        fl.level_tile(img, camera, _measured(0.0, 0.0, heading=90.0))


def test_level_tile_then_foot_end_to_end_on_a_rendered_wall():
    """A rendered pitch-0 scene with a wall foot 80 rows below the horizon, tilted by (offset 1.0, roll 0.5), levelled,
    then segmented by an oracle (the true wall is the brightness) and measured: the foot comes back within 1.5 rows."""
    lvl = wall(80, 0.0)
    brightness = np.where(lvl == B, 180, np.where(lvl == S, 90, 255)).astype(np.uint8)
    # forward render: for each pixel of the tilted crop, the level-tile pixel its ray hits
    idx = np.arange(SIZE) + 0.5
    xs, ys = np.meshgrid(idx, idx)
    d = cam.pixel_to_ray(xs, ys, SIZE, FOV, 0.0, 0.0, 0.5, 1.0)
    u, v, _ = cam.ray_to_pixel(d, SIZE, FOV, 0.0, 0.0)
    ui = np.clip(np.round(u - 0.5).astype(int), 0, SIZE - 1)
    vi = np.clip(np.round(v - 0.5).astype(int), 0, SIZE - 1)
    crop = np.repeat(brightness[vi, ui][..., None], 3, axis=2)
    camera = dict(width_px=SIZE, fov_deg=FOV, heading_deg=0.0, pitch_deg=0.0)
    out = fl.level_tile(crop, camera, _measured(1.0, 0.5))
    g = out.image[..., 0]                                               # bilinear mix: nearest class by threshold
    segmented = np.where(g < 112, S, np.where(g < 218, B, SKY)).astype(np.int8)
    r = fl.detect_from_labels(segmented, NAMES, fov_deg=out.fov_deg)
    assert r.ok and abs(r.row - 80.0) < 1.5, (r.row, r.rejection)



# ------------------------------------------------------------------------------------------------ default configuration
# Ported from earlier draft tests, same fixtures and expected values, R off only (the refit is not moved): the axis
# support tests (builders ``paint`` and ``chord``; its G3 tests cover code that ``detect`` never executes and are not
# ported), the zone support tests (G3z; the ``refit=True`` halves and the count checks are dropped with the code they
# exercise) and the default configuration tests.
WALL, PERSON, POLE, TERRAIN = (NAMES.index(n) for n in ("wall", "person", "pole", "terrain"))
ROWS = np.arange(640)[:, None]
RR = ROWS[:, 0]
LEFT, RIGHT, RECESS = np.arange(176, 311), np.arange(384, 471), np.arange(311, 384)
AXIS_OFF, AXIS_CORE, AXIS_UNSUP = fl.AXIS_OFF_LINE, fl.AXIS_CORE_OFF_LINE, fl.AXIS_UNSUPPORTED


def paint(foot_rows, cols, lab=None):
    """Building from the horizon down to foot_rows[c], sidewalk below."""
    lab = np.full((640, 640), SKY, np.int8) if lab is None else lab
    foot = np.zeros(640)
    foot[cols] = C + np.asarray(foot_rows, float)
    sub = ROWS >= foot[None, :]
    for c in cols:
        lab[(RR > C) & ~sub[:, c], c] = B
        lab[sub[:, c], c] = S
    return lab


def chord(on_left, on_right, recess_cols, recess_row=60.0):
    """Line y = 80 - 0.05 (c - 319.5) on two column ranges, a recess between."""
    lab = np.full((640, 640), VEG, np.int8)
    ln = lambda c: 80 - 0.05 * (np.asarray(c) - C)        # noqa: E731
    for cols in (on_left, on_right):
        paint(ln(cols), cols, lab)
    paint(np.full(len(recess_cols), recess_row), recess_cols, lab)
    return lab


def line(c):
    return 80 - 0.05 * (np.asarray(c, float) - C)


def stack(lab, cols, layers, below):
    """Per column from the horizon down, each (label, end_row) layer, then ``below``."""
    for c in cols:
        top = C
        for lb, end in layers:
            e = C + (end(c) if callable(end) else end)
            lab[(RR > top) & (RR < e), c] = lb
            top = e
        lab[RR >= top, c] = below
    return lab


def facade(cols, lab):
    return stack(lab, cols, [(B, line)], S)


def _veg():
    return np.full((640, 640), VEG, np.int8)


def recess_sidewalk_floor():
    return chord(LEFT, RIGHT, RECESS)


def recess_wall_floor():
    return stack(chord(LEFT, RIGHT, np.arange(0)), RECESS, [(B, 60.0)], WALL)


def recess_person_feet_below_line(feet=70.0):
    return stack(chord(LEFT, RIGHT, np.arange(0)), RECESS, [(B, 45.0), (PERSON, feet)], S)


def recess_person_feet_on_line():
    return stack(chord(LEFT, RIGHT, np.arange(0)), RECESS, [(B, 45.0), (PERSON, line)], S)


def recess_car_past_axis():
    return stack(recess_sidewalk_floor(), np.arange(320, 384), [(B, 40.0), (CAR, 100.0)], ROAD)


def recess_around_axis():
    return chord(np.arange(176, 305), np.arange(324, 471), np.arange(305, 324))


def recess_foot_below_line():
    return chord(np.arange(160, 300), np.arange(340, 480), np.arange(300, 340), recess_row=90.0)


def car_over_zone_one_gap():
    lab = chord(np.r_[160:300, 338:339, 340:480], np.arange(0), np.arange(339, 340), recess_row=70.0)
    return stack(lab, np.arange(300, 338), [(B, 30.0), (CAR, 100.0)], ROAD)


def five_column_recess_on_line():
    return stack(facade(np.r_[160:317, 322:480], _veg()), np.arange(317, 322), [(B, 70.0)], S)


def car_in_front_of_facade():
    return stack(facade(np.r_[160:305, 335:480], _veg()), np.arange(305, 335), [(B, 30.0), (CAR, 100.0)], ROAD)


def person_in_front_of_facade():
    return stack(facade(np.r_[160:310, 330:480], _veg()), np.arange(310, 330), [(B, 20.0), (PERSON, 95.0)], S)


def wall_floor_over_zone():
    return stack(facade(np.r_[160:300, 340:480], _veg()), np.arange(300, 340), [(B, 70.0), (WALL, 95.0)], S)


ZONE_CASES = [("recess_sidewalk_floor", recess_sidewalk_floor, AXIS_OFF),
              ("recess_wall_floor", recess_wall_floor, AXIS_OFF),
              ("recess_person_feet_below_line", recess_person_feet_below_line, AXIS_OFF),
              ("recess_person_feet_on_line", recess_person_feet_on_line, None),
              ("recess_car_past_axis", recess_car_past_axis, AXIS_CORE),
              ("recess_around_axis", recess_around_axis, AXIS_CORE),
              ("recess_foot_below_line", recess_foot_below_line, AXIS_OFF),
              ("car_over_zone_one_gap", car_over_zone_one_gap, AXIS_UNSUP),
              ("five_column_recess_on_line", five_column_recess_on_line, None),
              ("car_in_front_of_facade", car_in_front_of_facade, None),
              ("person_in_front_of_facade", person_in_front_of_facade, None),
              ("wall_floor_over_zone", wall_floor_over_zone, AXIS_OFF)]


@pytest.mark.parametrize("name,build,verdict", ZONE_CASES, ids=[c[0] for c in ZONE_CASES])
def test_g3z_verdicts_of_recorded_cases(name, build, verdict):
    """G1 and G2 pass on every case (the recess and control cases); ``detect`` gives the
    predicted G3z verdict, and the least-squares row is the one ``detect_from_labels`` gives (G3z never moves B1)."""
    lab = build()
    base = fl.detect_from_labels(lab, NAMES, ZERO)
    assert base.record["G1"] and base.record["G2"], (name, base.record)
    r = fl.detect(lab, NAMES, ZERO)
    assert r.rejection == verdict, (name, r.rejection, r.record.get("zone"))
    assert r.record["B1"] == base.record["B1"] and r.row == base.row, name


def test_g3z_fields():
    """recess_wall_floor: 29 floor columns off (311-339), one run that contains 319 and 320, so core 29. recess_car_past_axis: 9 accepted off, the car
    columns unknown (contact at row 100, below the line), core 9."""
    z = fl.detect(recess_wall_floor(), NAMES, ZERO).record["zone"]
    assert z["n_in"] == 11 and z["n_off"] == 29 and z["n_off_floor"] == 29 and z["core"] == 29, z
    assert z["states"] == "+" * 11 + "-" * 29 and z["zone"] == [300, 339], z
    z = fl.detect(recess_car_past_axis(), NAMES, ZERO).record["zone"]
    assert z["states"] == "+" * 11 + "-" * 9 + "." * 20 and z["core"] == 9 and z["n_off_floor"] == 0, z


def test_m_ev_boundary():
    """recess_car_past_axis core is 9: rejected at m_ev 9, passes at m_ev 10 (n_in 11 >= 10, n_off 9 < 10)."""
    assert fl.detect(recess_car_past_axis(), NAMES, ZERO, m_ev=9).rejection == AXIS_CORE
    assert fl.detect(recess_car_past_axis(), NAMES, ZERO, m_ev=10).ok


def test_zone_boundaries():
    """Tie 20/20: R-a fires, not R-b. A 10-column recess 309-318 one column short of the axis: core 0, passes. A
    7-column bleed 316-322 at the axis: below m_ev, passes. A wall floor 3,5 rows above the line is more than BAND
    above it (off, 29 columns, rejected); 2,5 rows is within the band (unknown, passes)."""
    tie = chord(np.r_[160:320, 340:480], np.arange(0), np.arange(320, 340))
    assert fl.detect(tie, NAMES, ZERO).rejection == AXIS_OFF
    short = chord(np.r_[160:309, 319:480], np.arange(0), np.arange(309, 319))
    z = fl.detect(short, NAMES, ZERO).record["zone"]
    assert z["core"] == 0 and z["n_off"] == 10 and z["rejection"] is None, z
    bleed = stack(facade(np.r_[160:316, 323:480], _veg()), np.arange(316, 323), [(B, 70.0)], S)
    z = fl.detect(bleed, NAMES, ZERO).record["zone"]
    assert z["core"] == 7 and z["rejection"] is None, z
    for lift, verdict, n_off in ((3.5, AXIS_OFF, 29), (2.5, None, 0)):
        lab = stack(chord(LEFT, RIGHT, np.arange(0)), RECESS, [(B, lambda c, d=lift: line(c) - d)], WALL)
        z = fl.detect(lab, NAMES, ZERO).record["zone"]
        assert z["rejection"] == verdict and z["n_off_floor"] == n_off, (lift, z)


def test_occluded_axis():
    """A pole or the edge of a car on the axis column does not switch R-b off."""
    a5p = stack(recess_around_axis(), np.arange(319, 321), [(B, 30.0), (POLE, 110.0)], S)
    a4p = stack(recess_car_past_axis(), np.arange(319, 320), [(B, 30.0), (POLE, 110.0)], S)
    car319 = stack(recess_sidewalk_floor(), np.arange(319, 384), [(B, 40.0), (CAR, 100.0)], ROAD)
    car319_312 = stack(chord(np.arange(176, 312), RIGHT, np.arange(312, 384)), np.arange(319, 384),
                       [(B, 40.0), (CAR, 100.0)], ROAD)
    gap = stack(facade(np.arange(160, 480), _veg()), np.r_[306:309, 316:322], [(B, 86.0)], S)
    gap = stack(gap, np.arange(309, 316), [(B, 30.0), (POLE, 110.0)], S)
    for name, lab, want in (("recess_around_axis+pole", a5p, (21, 17, 17, AXIS_CORE)), ("recess_car_past_axis+pole", a4p, (11, 8, 8, AXIS_CORE)),
                            ("car from 319", car319, (11, 8, 8, AXIS_CORE)),
                            ("recess from 312, car from 319", car319_312, (12, 7, 7, None)),
                            ("OFF axis, unknown gap", gap, (24, 9, 6, None))):
        z = fl.detect(lab, NAMES, ZERO).record["zone"]
        assert (z["n_in"], z["n_off"], z["core"], z["rejection"]) == want, (name, z)


def test_window_labels_and_floor_kw():
    """Window narrower than the zone, half wider than the window, a label set without ``wall`` (a ValueError that names
    it), a zone column with no floor row (unknown), ``band`` and ``ground`` reaching the floor test, an OFF run that
    starts at the left zone edge."""
    r = fl.detect(five_column_recess_on_line(), NAMES, ZERO, window=15, min_inliers=10)
    assert r.ok and r.record["zone"]["zone"] == [305, 334] and r.record["zone"]["n_off"] == 5, r.record["zone"]
    r = fl.detect(five_column_recess_on_line(), NAMES, ZERO, half=200)
    assert r.ok and r.record["zone"]["zone"] == [160, 479], r.record["zone"]
    with pytest.raises(ValueError, match="wall"):
        fl.detect(five_column_recess_on_line(), [("wal" if n == "wall" else n) for n in NAMES], ZERO)
    veg = stack(facade(np.arange(160, 480), _veg()), np.arange(310, 330), [(B, 50.0)], VEG)
    z = fl.detect(veg, NAMES, ZERO).record["zone"]
    assert z["states"] == "+" * 10 + "." * 20 + "+" * 10 and z["rejection"] is None, z
    lifted = stack(chord(LEFT, RIGHT, np.arange(0)), RECESS, [(B, lambda c: line(c) - 4.5)], WALL)
    assert fl.detect(lifted, NAMES, ZERO, band=3.0).record["zone"]["rejection"] == AXIS_OFF
    assert fl.detect(lifted, NAMES, ZERO, band=5.0).record["zone"]["rejection"] is None
    road = stack(np.full((640, 640), VEG, np.int8), np.r_[176:311, 384:471], [(B, line)], ROAD)
    road = stack(road, RECESS, [(B, 60.0)], TERRAIN)
    z = fl.detect(road, NAMES, ZERO, ground=("road",)).record["zone"]
    assert z["n_off_floor"] == 0 and z["rejection"] is None, z
    left = stack(facade(np.arange(160, 480), _veg()), np.arange(290, 308), [(B, 60.0)], S)
    left = stack(left, np.arange(308, 321), [(B, 40.0), (CAR, 100.0)], ROAD)
    z = fl.detect(left, NAMES, ZERO).record["zone"]
    assert (z["n_in"], z["n_off"], z["core"], z["rejection"]) == (19, 8, 8, AXIS_CORE), z


@pytest.mark.parametrize("name,mid,top", [("shrub_over_planter_wall", VEG, WALL), ("shrub_over_terrain_bed", VEG, TERRAIN), ("person_over_planter_wall", PERSON, WALL)])
def test_known_false_rejections_planter_cases(name, mid, top):
    """Stated limit: a straight facade whose foot is hidden over the whole zone by
    a shrub or person in front of a planter, raised bed or low wall. The first floor row is 6 rows above the line: 40
    floor columns, rejected, where the base rule alone (``half=None``) accepts. These assert the FALSE rejection."""
    lab = stack(facade(np.arange(160, 480), _veg()), np.arange(300, 340), [(B, 70.0), (mid, 74.0), (top, 83.0)], S)
    assert fl.detect(lab, NAMES, ZERO, half=None).ok
    z = fl.detect(lab, NAMES, ZERO).record["zone"]
    assert z["rejection"] == AXIS_OFF and z["n_off_floor"] == 40, (name, z)


def test_half_none_is_detect_from_labels_and_guard_rejection_untouched():
    """half=None skips G3z and the blocks; a G2 rejection (wall turned 30 degrees) carries no zone record."""
    lab = recess_wall_floor()
    off = fl.detect(lab, NAMES, ZERO, half=None)
    assert off.record == fl.detect_from_labels(lab, NAMES, ZERO).record and off.ok
    b = -(80 / 320.0) * np.tan(np.radians(30.0))
    r = fl.detect(paint(80 + b * (np.arange(640) - C), np.arange(640)), NAMES, ZERO)
    assert r.rejection == fl.SLOPE_OUT_OF_BOUND and not any(k in r.record for k in ("zone", "floor_shadow", "ls_band"))


def test_detect_adds_only_three_keys_to_the_base_record():
    """The default configuration records ``zone``, ``floor_shadow``, ``ls_band`` after the verdict and nothing else."""
    for _, build, _ in ZONE_CASES:
        lab = build()
        r = fl.detect(lab, NAMES, ZERO)
        base = fl.detect_from_labels(lab, NAMES, ZERO)
        assert {k: v for k, v in r.record.items() if k not in ("zone", "floor_shadow", "ls_band")} == base.record


def test_rules_reproduce_g3z():
    """``rules`` on the ON states gives the G3z rejection of every zone case."""
    for name, build, verdict in ZONE_CASES:
        lab = build()
        r = fl.detect(lab, NAMES, ZERO)
        c_y, c_x, _ = fl.geometry(*lab.shape)
        cols, states, _ = fl.zone_states(lab, NAMES, r, c_y, c_x)
        assert fl.rules(cols, states, c_x) == r.record["zone"]["rejection"] == verdict, name


def test_floor_shadow_partial_cover_recess():
    """recess_wall_floor (recess floor labelled ``wall``, 11 in / 29 floor): ON rejects axis_off_line; with the floor test OFF the 29
    columns read UNKNOWN and the zone is accepted. This is the error the floor test exists for."""
    s = fl.detect(recess_wall_floor(), NAMES, ZERO).record["floor_shadow"]
    assert s == dict(rejection=None, n_off_floor=29, agrees=False), s


def test_floor_shadow_full_cover_cases():
    """Planter cases shrub_over_planter_wall, shrub_over_terrain_bed, person_over_planter_wall and wall_floor_over_zone over the whole zone: ON axis_off_line, OFF n_in 0 < 8, axis_unsupported."""
    shrub_over_planter_wall = stack(facade(np.arange(160, 480), _veg()), np.arange(300, 340), [(B, 70.0), (VEG, 74.0), (WALL, 83.0)], S)
    shrub_over_terrain_bed = stack(facade(np.arange(160, 480), _veg()), np.arange(300, 340), [(B, 70.0), (VEG, 74.0), (TERRAIN, 83.0)], S)
    person_over_planter_wall = stack(facade(np.arange(160, 480), _veg()), np.arange(300, 340), [(B, 70.0), (PERSON, 74.0), (WALL, 83.0)], S)
    for name, lab in (("shrub_over_planter_wall", shrub_over_planter_wall), ("shrub_over_terrain_bed", shrub_over_terrain_bed), ("person_over_planter_wall", person_over_planter_wall), ("wall_floor_over_zone", wall_floor_over_zone())):
        r = fl.detect(lab, NAMES, ZERO)
        assert r.rejection == AXIS_OFF, (name, r.rejection)
        assert r.record["floor_shadow"] == dict(rejection=AXIS_UNSUP, n_off_floor=40, agrees=False), name


def test_floor_shadow_agrees_without_floor_columns():
    for build in (five_column_recess_on_line, car_in_front_of_facade, person_in_front_of_facade, recess_car_past_axis, recess_around_axis):
        s = fl.detect(build(), NAMES, ZERO).record["floor_shadow"]
        assert s["n_off_floor"] == 0 and s["agrees"], (build.__name__, s)


def test_floor_test_makes_recess_verdict_label_invariant():
    """recess_sidewalk_floor and recess_wall_floor are the same recess, floor labelled ``sidewalk`` or ``wall``. With the floor test ON both are
    rejected; OFF rejects the sidewalk one and accepts the wall one."""
    on1, on2 = fl.detect(recess_sidewalk_floor(), NAMES, ZERO), fl.detect(recess_wall_floor(), NAMES, ZERO)
    assert on1.rejection == on2.rejection == AXIS_OFF
    assert on1.record["floor_shadow"] == dict(rejection=AXIS_OFF, n_off_floor=0, agrees=True)
    assert on2.record["floor_shadow"] == dict(rejection=None, n_off_floor=29, agrees=False)


def test_ls_band_on_the_five_column_recess_and_in_range():
    """five_column_recess_on_line: straight facade, 5 recess columns 10 rows above the line: 35 inliers within the band, the 5 not."""
    rec = fl.detect(five_column_recess_on_line(), NAMES, ZERO).record
    assert rec["ls_band"] == dict(n_ls_band=35, n_accepted=40) and rec["zone"]["n_in"] == 35
    for _, build, _ in ZONE_CASES:
        rec = fl.detect(build(), NAMES, ZERO).record
        if "ls_band" in rec:
            assert 0 <= rec["ls_band"]["n_ls_band"] <= rec["ls_band"]["n_accepted"]


def test_ls_band_mask_columns():
    """On the facade the mask covers 300-339, all 40 accepted and near; an 8-column ``wall`` strip at 316-323 removes 8."""
    lab = facade(np.arange(160, 480), _veg())
    cols, acc, near = fl.ls_band_mask(fl.detect(lab, NAMES, ZERO), C)
    assert cols.tolist() == list(range(300, 340)) and acc.sum() == 40 and near.sum() == 40
    lab[:, 316:324] = VEG
    lab = stack(lab, np.arange(316, 324), [(B, 70.0)], WALL)
    cols, acc, near = fl.ls_band_mask(fl.detect(lab, NAMES, ZERO), C)
    assert acc.sum() == 32 and near.sum() == 32 and not acc[16:24].any()


COLS, CX = np.arange(300, 340), 319.5


def test_rules_boundaries():
    """Pure state strings at each m_ev = 8 boundary of R-a, R-b, R-c."""
    assert fl.rules(COLS, "-" * 8 + "+" * 8 + "." * 24, CX) == AXIS_OFF
    assert fl.rules(COLS, "-" * 7 + "+" * 33, CX) is None
    assert fl.rules(COLS, "+" * 12 + "-" * 8 + "+" * 20, CX) == AXIS_CORE
    assert fl.rules(COLS, "+" * 13 + "-" * 7 + "+" * 20, CX) is None
    assert fl.rules(COLS, "+" * 8 + "." * 32, CX) is None
    assert fl.rules(COLS, "+" * 7 + "." * 33, CX) == AXIS_UNSUP


def test_ls_band_synthetic():
    """A column exactly at the band is in, half a row past it is out, a non-accepted column on the line is out; slope
    0.25, so a sign error moves the edge columns 9.75 rows."""
    from types import SimpleNamespace
    acc = np.ones(40, bool)
    acc[2] = False
    y = 80.0 + 0.25 * (COLS - CX)
    y[0] += 3.0
    y[1] += 3.5
    res = SimpleNamespace(cols=COLS, accepted=acc, y_c=y, row=80.0, record=dict(slope=0.25))
    assert fl.ls_band(res, CX) == dict(n_ls_band=38, n_accepted=39)


def test_band_and_m_ev_kw_reach_the_blocks():
    """band = 12 puts the five_column_recess_on_line recess (10 rows above the line) within the band; m_ev = 12 on car_in_front_of_facade (n_in 10) rejects
    axis_unsupported and the shadow agrees."""
    assert fl.detect(five_column_recess_on_line(), NAMES, ZERO, band=12.0).record["ls_band"] == dict(n_ls_band=40, n_accepted=40)
    r = fl.detect(car_in_front_of_facade(), NAMES, ZERO, m_ev=12)
    s = r.record["floor_shadow"]
    assert r.record["zone"]["rejection"] == AXIS_UNSUP and s["rejection"] == AXIS_UNSUP and s["agrees"], s


def test_shadow_follows_ground_kw():
    """Facade on road, 16-column recess 312-327 whose floor is sidewalk, detected with ground=("road",): no floor column,
    the shadow uses the same ground, agrees True."""
    lab = stack(np.full((640, 640), VEG, np.int8), np.r_[160:312, 328:480], [(B, line)], ROAD)
    lab = stack(lab, np.arange(312, 328), [(B, 60.0)], S)
    r = fl.detect(lab, NAMES, ZERO, ground=("road",))
    z = r.record["zone"]
    assert (z["rejection"], z["n_in"], z["n_off"], z["n_off_floor"]) == (None, 24, 0, 0), z
    assert z["states"] == "+" * 12 + "." * 16 + "+" * 12
    assert r.record["floor_shadow"] == dict(rejection=None, n_off_floor=0, agrees=True)


def test_detect_valid_mask_is_applied_once_to_rule_and_zone():
    """Before/after of the validity mask for ``detect``: invalid pixels are the tile bottom for the rule and the
    zone test alike. recess_wall_floor with its recess floor (wall) marked invalid has no ground contact there: the 29 floor columns
    become unknown, ``floor_shadow`` agrees with the verdict and no floor column is reported."""
    lab = recess_wall_floor()
    valid = np.ones(lab.shape, bool)
    valid[:, 311:340] &= lab[:, 311:340] != WALL
    r = fl.detect(lab, NAMES, ZERO, valid=valid)
    z = r.record["zone"]
    assert z["n_off_floor"] == 0 and z["states"] == "+" * 11 + "." * 29, z
    ref = fl.detect(np.where(valid, lab, -1), NAMES, ZERO)
    assert ref.record == r.record and ref.rejection == r.rejection
