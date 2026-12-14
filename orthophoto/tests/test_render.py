"""Synthetic tests of ``ofs3.orthophoto.render``: painted images, masks and owners, no Street View image.

The bit equivalence against the studied implementation, on synthetic and on stored inputs, is a separate script.
"""
import hashlib
import math
import os
import sys

import cv2
import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import extent as ex  # noqa: E402
from ofs3 import config  # noqa: E402
from ofs3.orthophoto import render as rd  # noqa: E402

IDS = rd.IDS


def _const(h, w, v):
    return np.full((h, w, 3), v, np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# Window union and watermark suppression
# ---------------------------------------------------------------------------------------------------------------------

def test_main_union_precedence():
    """Five pixels: clean in both (FOV 30 wins), clean in FOV 90 only, watermark in both (FOV 30, flagged), watermark in
    FOV 90 only (FOV 90, flagged), covered by neither."""
    ok30 = np.array([[True, False, True, False, False]])
    wm30 = np.array([[False, False, True, False, False]])
    ok90 = np.array([[True, True, True, True, False]])
    wm90 = np.array([[False, False, True, True, False]])
    u = rd.main_union(_const(1, 5, 30), ok30, wm30, _const(1, 5, 90), ok90, wm90)
    assert u["tag"].tolist() == [[30, 90, 30, 90, 0]]
    assert u["img"][..., 0].tolist() == [[30, 90, 30, 90, 0]]
    assert u["wm"].tolist() == [[False, False, True, True, False]]
    assert u["valid"].tolist() == [[True, True, True, True, False]]


def test_main_union_clean_fov90_beats_watermark_fov30():
    u = rd.main_union(_const(1, 1, 30), np.array([[True]]), np.array([[True]]), _const(1, 1, 90), np.array([[True]]),
                      np.array([[False]]))
    assert u["tag"].tolist() == [[90]] and not u["wm"].any()


def test_suppress_watermark_drops_only_where_another_station_is_clean():
    """Pixel 0: station 0 watermark, station 1 clean: dropped. Pixel 1: station 0 watermark, station 1 watermark too: both
    kept. Pixel 2: station 0 watermark, station 1 invalid: kept."""
    valid = np.array([[[True, True, True]], [[True, True, False]]])
    wm = np.array([[[True, True, True]], [[False, True, False]]])
    vn, kept, dropped = rd.suppress_watermark(valid, wm)
    assert dropped[0].tolist() == [[True, False, False]] and not dropped[1].any()
    assert kept[0].tolist() == [[False, True, True]] and kept[1].tolist() == [[False, True, False]]
    assert vn[0].tolist() == [[False, True, True]]


def test_watermark_void_is_a_pixel_every_station_shows_as_watermark():
    valid = np.array([[[True, True]], [[True, False]]])
    wm = np.array([[[True, True]], [[True, False]]])
    vn, _, _ = rd.suppress_watermark(valid, wm)
    vo, void = rd.watermark_void(vn, wm)
    assert void.tolist() == [[True, True]] and not vo.any()


# ---------------------------------------------------------------------------------------------------------------------
# Gain compensation
# ---------------------------------------------------------------------------------------------------------------------

def test_identical_overlaps_give_unit_gains():
    imgs = [_const(4, 4, 120), _const(4, 4, 120)]
    g = rd.gains(imgs, np.ones((2, 4, 4), bool))["g"]
    assert np.allclose(g, 1.0, atol=1e-12)


def test_gains_solve_the_closed_form_of_eq_29():
    """Two stations, overlap means a and b over N pixels: the system of the docstring solved by hand."""
    a, b, n = 100.0, 140.0, 16
    res = rd.gains([_const(4, 4, a), _const(4, 4, b)], np.ones((2, 4, 4), bool))
    sn2, sg2 = rd.SIGMA_N ** 2, rd.SIGMA_G ** 2
    A = np.array([[n * (2 * a * a / sn2 + 1 / sg2), -2 * n * a * b / sn2],
                  [-2 * n * b * a / sn2, n * (2 * b * b / sn2 + 1 / sg2)]])
    g = np.linalg.solve(A, np.array([n / sg2, n / sg2]))
    assert np.allclose(res["g"], g, rtol=0, atol=1e-12) and res["N"][0, 1] == n
    assert abs(g[0] * a - g[1] * b) < abs(a - b)


def test_station_without_overlap_keeps_gain_one_and_alerts(capsys):
    valid = np.zeros((2, 2, 4), bool)
    valid[0, :, :2] = True
    valid[1, :, 2:] = True
    g = rd.gains([_const(2, 4, 50), _const(2, 4, 200)], valid)["g"]
    assert g.tolist() == [1.0, 1.0] and "[FALLBACK ALERT]" in capsys.readouterr().out


def test_gains_exclude_leaves_the_overlap():
    valid = np.ones((2, 2, 4), bool)
    exc = np.zeros((2, 2, 4), bool)
    exc[1, :, :3] = True
    res = rd.gains([_const(2, 4, 50), _const(2, 4, 60)], valid, exclude=exc)
    assert res["N"][0, 1] == 2


def test_apply_gains_rounds_and_clips():
    out = rd.apply_gains([_const(1, 2, 200), _const(1, 2, 3)], [1.5, 0.5])
    assert out[0][0, 0, 0] == 255 and out[1][0, 0, 0] == 2 and out[0].dtype == np.uint8


# ---------------------------------------------------------------------------------------------------------------------
# Multiband blend
# ---------------------------------------------------------------------------------------------------------------------

def test_band_sigmas_follow_eq_36_37():
    assert rd._band_sigmas() == [5.0] + [math.sqrt(2 * k + 1) * 5.0 for k in range(1, 5)]
    assert rd._band_sigmas()[-1] == 15.0


def _two_halves(h=40, w=400, v0=100, v1=180):
    """Two constant stations, owner split at the middle column; the cascaded weight blur has an effective sigma of
    5 sqrt(1 + 3 + 5 + 7 + 9) = 25 px, so the outer 5 columns lie 8 effective sigmas from the seam."""
    imgs = [_const(h, w, v0), _const(h, w, v1)]
    valid = np.ones((2, h, w), bool)
    owner = np.zeros((h, w), np.int32)
    owner[:, w // 2:] = 1
    return imgs, valid, owner


def test_equal_images_recombine_into_themselves():
    imgs, valid, owner = _two_halves(v0=137, v1=137)
    mb = rd.multiband(imgs, valid, owner)
    assert (mb["image"] == 137).all() and mb["fallback_pixels"] == 0


def test_blend_keeps_the_owner_far_from_the_seam_and_mixes_near_it():
    imgs, valid, owner = _two_halves()
    mb = rd.multiband(imgs, valid, owner)
    assert (mb["image"][:, :5] == 100).all() and (mb["image"][:, -5:] == 180).all()
    assert mb["mix"][:, 199].all() and not mb["mix"][:, 0].any()
    assert 100 < int(mb["image"][20, 200, 0]) < 180


def test_blend_never_takes_a_station_where_it_is_invalid():
    """Station 1 is invalid on the left half: the left half is station 0's value exactly."""
    imgs, valid, owner = _two_halves()
    valid[1, :, :200] = False
    mb = rd.multiband(imgs, valid, owner)
    assert (mb["image"][:, :195] == 100).all()


def test_no_owner_keeps_the_owner_less_pixel():
    imgs, valid, owner = _two_halves()
    owner[:, :10] = -1
    mb = rd.multiband(imgs, valid, owner)
    assert (mb["image"][:, :10] == 0).all() and not mb["mix"][:, :10].any()


def test_ghost_rule_returns_the_owner_pixel_alone():
    imgs, valid, owner = _two_halves()
    occ = np.zeros((2, 40, 400), bool)
    occ[1, :, 190:210] = True
    mb = rd.multiband(imgs, valid, owner, occ=occ)
    own = rd.mosaic_from_owner(imgs, owner)
    assert mb["ghost"][:, 190:210].any()
    assert np.array_equal(mb["image"][mb["ghost"]], own[mb["ghost"]]) and not (mb["mix"] & mb["ghost"]).any()


def test_masked_cells_enter_no_band_and_come_out_zero():
    imgs, valid, owner = _two_halves()
    masked = np.zeros((40, 400), bool)
    masked[10:20, 20:30] = True
    shown = np.where(masked, -1, owner).astype(np.int32)
    mb = rd.multiband(imgs, valid, shown, masked=masked)
    assert (mb["image"][masked] == 0).all() and (mb["image"][:5, :5] == 100).all()


def test_exclude_removes_a_non_owner_occluder_but_never_the_owner():
    """Station 1 shows an occluder on the left half, which station 0 owns: the left half stays station 0's value, even
    next to the seam. Station 0's occluder on its own pixels does not remove its pixels."""
    imgs, valid, owner = _two_halves()
    exc = np.zeros((2, 40, 400), bool)
    exc[1, :, :200] = True
    exc[0, :, :200] = True
    mb = rd.multiband(imgs, valid, owner, exclude=exc)
    assert (mb["image"][:, :195] == 100).all() and mb["fallback_pixels"] == 0


# ---------------------------------------------------------------------------------------------------------------------
# hatch, transient masks, disagreement
# ---------------------------------------------------------------------------------------------------------------------

def test_hatch_pattern_and_tones():
    img = np.zeros((8, 8, 3), np.uint8)
    masked = np.zeros((8, 8), bool)
    masked[:, :4] = True
    rd.paint_hatch(img, masked)
    assert img[0, 0].tolist() == [80] * 3 and img[0, 3].tolist() == [80] * 3 and img[0, 4].tolist() == [0] * 3
    assert img[0, 2].tolist() == [80] * 3 and img[2, 2].tolist() == [200] * 3 and img[1, 3].tolist() == [200] * 3
    assert set(np.unique(img[masked])) == {80, 200}


def test_transient_masks_dilate_vehicles_not_vegetation():
    labels = np.full((1, 41, 41), IDS["building"], np.int16)
    labels[0, 20, 20] = IDS["car"]
    labels[0, 0, 0] = IDS["vegetation"]
    m = rd.transient_masks(labels, np.ones((1, 41, 41), bool))
    assert int(m.sum()) == 33 * 33 and m[0, 4, 4] and not m[0, 3, 20]


def test_transient_masks_ignore_invalid_pixels():
    labels = np.full((1, 5, 5), IDS["person"], np.int16)
    assert not rd.transient_masks(labels, np.zeros((1, 5, 5), bool)).any()


def test_disagreement_masks_flag_a_station_far_from_the_owner():
    imgs, valid, owner = _two_halves(v0=100, v1=180)
    owner[:] = 0
    d = rd.disagreement_masks(imgs, valid, owner)
    assert d[1].all() and not d[0].any()
    imgs2, _, _ = _two_halves(v0=100, v1=110)
    assert not rd.disagreement_masks(imgs2, valid, owner).any()


# ---------------------------------------------------------------------------------------------------------------------
# doubled
# ---------------------------------------------------------------------------------------------------------------------

def _texture(h, w, seed=0):
    rng = np.random.default_rng(seed)
    import cv2
    t = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 2.0)
    t = (255 * (t - t.min()) / (t.max() - t.min())).astype(np.uint8)
    return np.repeat(t[..., None], 3, axis=2)


def test_doubled_finds_a_shifted_pair_and_not_an_aligned_one():
    base = _texture(96, 160)
    shifted = np.roll(base, 3, axis=1)
    valid = np.ones((2, 96, 160), bool)
    owner = np.zeros((96, 160), np.int32)
    owner[:, 80:] = 1
    mix = np.ones((96, 160), bool)
    a = rd.doubled([base, base], valid, owner, mix)
    b = rd.doubled([base, shifted], valid, owner, mix)
    assert a["n_measured"] > 0 and a["n_doubled_cells"] == 0 and a["pixels"] == 0
    assert b["n_doubled_cells"] > 0 and b["median_misregistration_px"] == pytest.approx(3.0, abs=0.2)


def test_doubled_with_one_owner_measures_nothing():
    base = _texture(64, 64)
    r = rd.doubled([base], np.ones((1, 64, 64), bool), np.zeros((64, 64), np.int32), np.ones((64, 64), bool))
    assert r["n_cells"] == 0 and r["median_misregistration_px"] is None


# ---------------------------------------------------------------------------------------------------------------------
# Crop
# ---------------------------------------------------------------------------------------------------------------------

def _facade(H=200, W=120, top=60, r1=180):
    labels = np.full((2, H, W), IDS["sky"], np.int16)
    labels[:, top:, :] = IDS["building"]
    valid = np.ones((2, H, W), bool)
    return labels, valid


def test_crop_rows_from_the_extent_cornice_and_the_foot_row():
    labels, valid = _facade()
    image = _const(200, 120, 77)
    cr = rd.crop(image, valid, labels, (0, 180), 10.0)
    assert cr["cornice"] == ex.cornice_row(labels[0], valid[0])[0] == 60
    assert cr["rows"] == (20, 180) and cr["cols"] == (0, 120) and cr["image"].shape == (160, 120, 3)
    assert cr["building_above_crop"] == 0


def test_crop_paints_unseen_pixels_neutral_and_keeps_masked_apart():
    labels, valid = _facade()
    valid[:, 100:120, 50:60] = False
    masked = np.zeros((200, 120), bool)
    masked[150:160, 0:10] = True
    cr = rd.crop(_const(200, 120, 77), valid, labels, (0, 180), 10.0, masked=masked)
    assert int(cr["neutral"].sum()) == 200 and set(np.unique(cr["image"][cr["neutral"]])) == set(rd.HATCH_NO_SOURCE_TONES)
    assert cr["masked_px"] == 100 and not (cr["masked"] & cr["neutral"]).any()


def _spy_extent(monkeypatch):
    """extent_rule replaced by a stub whose cornice and columns name the validity it was given."""
    seen = []

    def rule(labels, valid, r1, ppm, cornice=None, gap_m=None):
        seen.append(valid)
        n = int(valid.sum())
        return dict(cornice=n % 7, extent_cols=(0, n), runs=[], n_clean=0, no_evidence_share=0.0)

    monkeypatch.setattr(rd.extent, "extent_rule", rule)
    return seen


def test_crop_facade_cols_read_valid_columns_and_the_cornice_reads_valid(monkeypatch):
    valid = np.ones((2, 20, 30), bool)
    fov30 = np.zeros((2, 20, 30), bool)
    fov30[:, :, :10] = True
    seen = _spy_extent(monkeypatch)
    res = rd.crop(np.zeros((20, 30, 3), np.uint8), valid, np.zeros((2, 20, 30), np.uint8), (0, 20), 10.0, valid_columns=fov30)
    assert res["cornice"] == int(valid.sum()) % 7
    assert res["facade_cols"] == [0, int(fov30.sum())]
    assert len(seen) == 2


def test_crop_without_valid_columns_reads_valid_once(monkeypatch):
    valid = np.ones((2, 20, 30), bool)
    seen = _spy_extent(monkeypatch)
    res = rd.crop(np.zeros((20, 30, 3), np.uint8), valid, np.zeros((2, 20, 30), np.uint8), (0, 20), 10.0)
    assert res["facade_cols"] == [0, int(valid.sum())]
    assert len(seen) == 1


def test_crop_columns_are_the_valid_union_inside_the_rows():
    labels, valid = _facade()
    valid[:, :, :15] = False
    valid[0, :10, 15:30] = True
    cr = rd.crop(_const(200, 120, 1), valid, labels, (0, 180), 10.0)
    assert cr["cols"] == (15, 120)


def test_crop_counts_building_cut_above_the_top_row():
    labels, valid = _facade()
    cr = rd.crop(_const(200, 120, 1), valid, labels, (0, 180), 10.0, margin_top_px=0)
    assert cr["rows"][0] == 60 and cr["building_above_crop"] == 0
    labels[0, 10:20, 0:5] = IDS["building"]
    cr = rd.crop(_const(200, 120, 1), valid, labels, (0, 180), 10.0)
    assert cr["building_above_crop"] == 50


def test_crop_with_no_valid_pixel_alerts(capsys):
    labels, valid = _facade()
    valid[:] = False
    valid[:, 199, 0] = True
    cr = rd.crop(_const(200, 120, 1), valid, labels, (0, 180), 10.0)
    assert cr["image"] is None and "[FALLBACK ALERT]" in capsys.readouterr().out


def test_crop_and_extent_margins_are_two_constants():
    assert rd.CROP_MARGIN_TOP_PX == ex.CORNICE_MARGIN_PX == 40


# ---------------------------------------------------------------------------------------------------------------------
# Edges found by the mutants (mutation testing)
# ---------------------------------------------------------------------------------------------------------------------

def test_watermark_void_is_false_where_no_station_is_valid():
    valid = np.zeros((1, 1, 2), bool)
    valid[0, 0, 0] = True
    wm = np.zeros((1, 1, 2), bool)
    _, void = rd.watermark_void(valid, wm)
    assert void.tolist() == [[False, False]]


def test_gain_constants_are_the_sources_values():
    assert (rd.SIGMA_N, rd.SIGMA_G, rd.N_BANDS, rd.BAND_SIGMA_PX) == (10.0, 0.1, 5, 5.0)


def test_masked_cells_do_not_bleed_into_their_neighbours():
    """One station, its masked cells painted 255 in the image: the blend around them reads 100 exactly."""
    img = _const(60, 60, 100)
    img[25:35, 25:35] = 255
    masked = np.zeros((60, 60), bool)
    masked[25:35, 25:35] = True
    owner = np.where(masked, -1, 0).astype(np.int32)
    mb = rd.multiband([img], np.ones((1, 60, 60), bool), owner, masked=masked)
    assert (mb["image"][~masked] == 100).all()


def test_an_invalid_station_contributes_no_band_where_its_weight_reaches():
    """Station 1 is invalid, and black as a warped window is, on the left half that station 0 owns: the left half is
    station 0's value even where station 1's blurred weight reaches across the seam."""
    imgs, valid, owner = _two_halves()
    imgs[1][:, :200] = 0
    valid[1, :, :200] = False
    mb = rd.multiband(imgs, valid, owner)
    assert (mb["image"][:, :195] == 100).all()


def test_building_above_the_crop_counts_valid_pixels_only():
    labels, valid = _facade()
    labels[0, 10:20, 0:5] = IDS["building"]
    valid[0, 10:15, 0:5] = False
    cr = rd.crop(_const(200, 120, 1), valid, labels, (0, 180), 10.0)
    assert cr["building_above_crop"] == 25


def test_masked_cells_leave_the_validity_of_every_station_at_a_seam():
    """Two equal stations, station 0 painted 255 on masked cells next to the seam: with the masked cells out of every
    validity both normalised low passes stay 100, so the blend around them reads 100 exactly."""
    imgs, valid, owner = _two_halves(v0=100, v1=100)
    imgs[0][:, 190:200] = 255
    masked = np.zeros(owner.shape, bool)
    masked[:, 190:200] = True
    shown = np.where(masked, -1, owner).astype(np.int32)
    mb = rd.multiband(imgs, valid, shown, masked=masked)
    assert (mb["image"][~masked] == 100).all()


# ---------------------------------------------------------------------------------------------------------------------
# prepare and finish: the product order of polish_case
# ---------------------------------------------------------------------------------------------------------------------

def _prep_inputs(h=20, w=30):
    img30, img90 = _const(h, w, 50), _const(h, w, 90)
    ok30 = np.zeros((h, w), bool)
    ok30[:, 10:] = True
    ok90 = np.ones((h, w), bool)
    wm30 = np.zeros((h, w), bool)
    wm90 = np.zeros((2, h, w), bool)
    imgs30 = [img30, _const(h, w, 70)]
    valid_old = np.stack([ok30, np.ones((h, w), bool)])
    labels = np.full((2, h, w), IDS["building"], np.int16)
    return img30, ok30, wm30, img90, ok90, wm90, imgs30, valid_old, labels


def test_prepare_without_fov90_labels_keeps_window_zero_fov30_and_alerts(capsys):
    a = _prep_inputs()
    pr = rd.prepare(*a)
    assert "[FALLBACK ALERT]" in capsys.readouterr().out
    assert pr["f5_applied"] is False and (pr["valid"][0] == a[1]).all() and (pr["imgs"][0] == a[0]).all()
    assert (pr["tag"][:, :10] == 0).all() and (pr["tag"][:, 10:] == 30).all()


def test_prepare_with_fov90_labels_fills_from_fov90_and_swaps_its_labels():
    a = _prep_inputs()
    l0 = np.full(a[1].shape, IDS["sky"], np.int16)
    pr = rd.prepare(*a, labels0_fov90=l0)
    assert pr["f5_applied"] is True and pr["valid"][0].all()
    assert (pr["imgs"][0][:, :10] == 90).all() and (pr["imgs"][0][:, 10:] == 50).all()
    assert (pr["labels"][0][:, :10] == IDS["sky"]).all() and (pr["labels"][0][:, 10:] == IDS["building"]).all()
    assert (a[8][0] == IDS["building"]).all()


def test_prepare_drops_a_watermark_another_station_covers_and_voids_one_nobody_does():
    a = list(_prep_inputs())
    a[2] = np.zeros(a[1].shape, bool)
    a[2][0, 15] = True
    a[5] = np.zeros((2,) + a[1].shape, bool)
    a[5][1, 0, 15] = True
    a[2][0, 20] = True
    pr = rd.prepare(*a)
    assert pr["kept"][0, 0, 15] and pr["kept"][1, 0, 15] and not pr["dropped"][:, 0, 15].any()
    assert pr["wm_void"][0, 15] and not pr["valid_new"][:, 0, 15].any()
    assert pr["dropped"][0, 0, 20] and pr["valid_new"][1, 0, 20] and not pr["wm_void"][0, 20]


def test_finish_hatches_void_and_masked_cells():
    h, w = 40, 60
    imgs = [_const(h, w, 100)]
    valid = np.ones((1, h, w), bool)
    labels = np.full((1, h, w), IDS["building"], np.int16)
    masked = np.zeros((h, w), bool)
    masked[20:24, 20:24] = True
    owner = np.where(masked, -1, 0).astype(np.int32)
    void = np.zeros((h, w), bool)
    void[5, 5] = True
    fi = rd.finish(imgs, valid, labels, owner, masked, None, void, (0, 40), 10.0)
    assert set(np.unique(fi["image_window"][5, 5])) <= set(rd.HATCH_NO_SOURCE_TONES)
    assert set(np.unique(fi["image_window"][masked])) <= set(rd.HATCH_TONES)
    assert fi["crop"]["masked_px"] == 16
    r0, c0 = fi["crop"]["rows"][0], fi["crop"]["cols"][0]
    assert set(np.unique(fi["crop"]["image"][20 - r0:24 - r0, 20 - c0:24 - c0])) <= set(rd.HATCH_TONES)
    assert not fi["crop"]["neutral"][fi["crop"]["masked"]].any()



# render.crop takes the extent at gap_m, the product GAP_M by default.
# Measured on a stored composition: at the product 1.75 m and at the studied 6 m only facade_cols differs
# (studied [0, 1261], product [359, 1261]); every other field and the image are equal. Stored data in the folders named by
# OFS3_S05_COMPOSE_DIR and OFS3_ORACLE_DIR, skipped where they are not set or the files are absent.
_S05_DIR = os.environ.get("OFS3_S05_COMPOSE_DIR", "")
_ORACLE_DIR = os.environ.get("OFS3_ORACLE_DIR", "")
_S05_NPZ = os.path.join(_S05_DIR, "S05_fov30.npz")
_S05_JSON = os.path.join(_S05_DIR, "S05_fov30.json")
_S05_ORACLE = os.path.join(_ORACLE_DIR, "S05.npz")


@pytest.mark.skipif(not all(os.path.exists(p) for p in (_S05_NPZ, _S05_JSON, _S05_ORACLE)),
                    reason="OFS3_S05_COMPOSE_DIR or OFS3_ORACLE_DIR unset, or the stored S05 files absent")
def test_crop_at_product_and_studied_gap_differs_only_in_facade_cols_on_s05():
    import json
    with np.load(_S05_NPZ) as z:
        labels, y0 = np.array(z["labels"]), int(z["y0"])
    with np.load(_S05_ORACLE) as o:
        valid, img = np.array(o["fov30_valid"]), np.array(o["fov30_images"][0])
    with open(_S05_JSON, encoding="utf-8") as f:
        rec = json.load(f)
    ye, yb = rec["band_rows_px"]
    band = (int(round(ye - y0)), int(round(yb - y0)))
    masked = np.zeros(valid.shape[1:], bool)
    a = rd.crop(img, valid, labels, band, rec["px_per_m"], masked=masked, gap_m=ex.GAP_M)
    b = rd.crop(img, valid, labels, band, rec["px_per_m"], masked=masked, gap_m=ex.STUDIED_GAP_M)
    assert ex.GAP_M != ex.STUDIED_GAP_M
    assert set(a) == set(b)
    differ = [k for k in a if not np.array_equal(np.asarray(a[k]), np.asarray(b[k]))]
    assert differ == ["facade_cols"]
    assert list(b["facade_cols"]) == [0, 1261] and list(a["facade_cols"]) == [359, 1261]


# ---------------------------------------------------------------------------------------------------------------------
# Product writer (the thesis): the new functions against the studied ones on synthetic inputs, and the
# window union split of the stored oracle.
# ---------------------------------------------------------------------------------------------------------------------
# Output of the studied ``canvas_watermark_flags`` and ``fov30_watermark_mask`` of an earlier implementation
# on ``_fake_canvas`` and ``_tiles30_grid`` below, recorded from the studied code and not from this
# package: the port stays bound to the studied result with no study code on disk. (flagged pixels, sha256 of ``_digest``)
_STUDIED_FLAGS = (12145, "9b431409e033861719a98d4a85ef05c5e2f0a2def685d33e2f18de9c052b74db")
# The second window holds the whole tile grid and crosses the 1024 row strip: raising the low valid margin by 1 px moves
# 566 covered pixels there and none in the first. Only the difference of the two headings counts, so both calls of the
# test have the same output.
_STUDIED_FOV30 = {(-200, 200, -300, 60): ((122, "9b7b0891eedd58aaea137b07e4fd43b57c1a75d42ed3651c44ee68835d8fe7b1"),
                                         (143434, "40fcde83116257c3dbc948d7d52bed5518013cd033646cb4169ebbd6958c37f4")),
                  (-700, 700, -900, 500): ((4164, "8bf646a4268d28b693201bd6da5fde49b1fb2432e6ab260632fce76f244ae0c4"),
                                           (239416, "713e88366f7c4f47777b05bed94b9d4dabce7e3d4417166cd99e09fcd7b83507"))}


def _digest(a):
    """sha256 of an array's dtype, shape and bytes."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(("%s %s" % (a.dtype.str, a.shape)).encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def test_watermark_constants_are_the_studied_ones():
    assert rd.TILE_PX == 640 and rd.WM_ROWS == 28
    assert rd.WM_EDGE_ROW == 611.5
    assert rd.WM90_COLS == (67.5, 578.5)
    assert rd.PRODUCT_MARGINS == (0, 8)


class _Canvas:
    """The four fields of ``canvas.Orthophoto`` that ``canvas_watermark_flags`` reads."""

    def __init__(self, source_index, per_crop, x_min, y_min, f):
        self.source_index, self.per_crop, self.x_min, self.y_min, self.px_per_unit_z = source_index, per_crop, x_min, y_min, f


def _fake_canvas():
    """Two tiles on a 700 x 700 canvas: tile 0 the identity shifted by (-30, -20), tile 1 a homography with a small
    perspective, each owning half of the canvas; the logo boxes of both fall inside it."""
    h0 = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    h1 = np.array([[0.98, 0.01, 12.0], [-0.02, 1.01, -8.0], [1e-5, -2e-5, 1.0]])
    src = np.full((700, 700), -1, np.int16)
    src[:, :350] = 0
    src[:, 350:690] = 1
    return _Canvas(src, [dict(homography=h0.tolist()), dict(homography=h1.tolist())], -30, -20, 320.0)


def test_canvas_watermark_flags_flags_only_the_logo_boxes():
    o = _fake_canvas()
    flag = rd.canvas_watermark_flags(o)
    # tile 0 pixel (u, v) is tile (u - 30, v - 20): logo box rows > 611.5, cols < 67.5
    assert flag[640, 60] == 255 and flag[640, 120] == 0 and flag[600, 60] == 0
    assert flag[:, 690:].max() == 0


def test_canvas_watermark_flags_refuses_a_canvas_of_another_focal():
    o = _fake_canvas()
    o.px_per_unit_z = 1194.0
    with pytest.raises(ValueError):
        rd.canvas_watermark_flags(o)


def test_canvas_watermark_flags_equals_the_studied_function():
    flag = rd.canvas_watermark_flags(_fake_canvas())
    assert (int((flag == 255).sum()), _digest(flag)) == _STUDIED_FLAGS


def _tiles30_grid():
    """A 3 x 3 grid of FOV 30 tile poses about heading 0, the form ``canvas.main_window`` takes (yaw, pitch); the masks
    read no pixel, so no image is attached."""
    return [dict(yaw=float(y), pitch=float(p), heading_ref=0.0) for p in (-10.0, 10.0, 30.0) for y in (-20.0, 0.0, 20.0)]


def test_fov30_watermark_mask_equals_the_studied_function(monkeypatch):
    """The digests are those of the studied function, whose FOV 30 tiles have the principal point at 320: pinned off here
    (``PRINCIPAL_POINT_INDEX_CENTRE`` is True on disk)."""
    monkeypatch.setattr(config, "PRINCIPAL_POINT_INDEX_CENTRE", False)
    for win, (studied_wm, studied_cov) in _STUDIED_FOV30.items():
        for heading_ref, heading_station in ((0.0, 3.5), (10.0, 13.5)):
            v_wm, v_cov = rd.fov30_watermark_mask(_tiles30_grid(), heading_ref, heading_station, win)
            assert (int(v_wm.sum()), _digest(v_wm)) == studied_wm
            assert (int(v_cov.sum()), _digest(v_cov)) == studied_cov
            assert not v_wm[~v_cov].any()


def test_identity_check_passes_on_its_own_mosaic_and_fails_on_a_changed_pixel():
    imgs = [_const(4, 6, 10), _const(4, 6, 200)]
    valid = np.ones((2, 4, 6), bool)
    owner_oa = np.zeros((4, 6), np.int32)
    owner_oa[:, 3:] = 1
    arrays = dict(names=["main", "minus_t"], window=(-3, 3, -2, 2), feet=np.array([0.0, 2.0]),
                  warped=list(zip(imgs, valid)))
    saved = dict(names=np.array(["main", "minus_t"]), x0=-3, y0=-2, feet=np.array([0.0, 2.0]), valid=valid,
                 owner_oa=owner_oa, mosaic_oa=rd.mosaic_from_owner(imgs, owner_oa))
    assert rd.identity_check(saved, arrays)["ok"]
    saved["mosaic_oa"] = saved["mosaic_oa"].copy()
    saved["mosaic_oa"][0, 0, 0] = 11
    out = rd.identity_check(saved, arrays)
    assert not out["ok"] and out["mosaic_differing_pixels"] == 1


def test_find_fov90_labels_takes_the_matching_candidate_and_names_the_refused(tmp_path):
    names = ["main", "minus_t"]
    valid90 = np.ones((2, 3, 4), bool)
    lab30 = np.zeros((2, 3, 4), np.int16)
    lab30[1] = IDS["building"]
    good = lab30.copy()
    good[0] = IDS["sky"]
    common = dict(names=np.array(names), x0=-2, y0=-1, feet=np.array([0.0, 1.5]))
    np.savez(tmp_path / "X01_zbad_fov90.npz", labels=good, valid=~valid90, **common)
    np.savez(tmp_path / "X01_good_fov90.npz", labels=good, valid=valid90, **common)
    arrays = dict(names=names, window=(-2, 2, -1, 2), feet=np.array([0.0, 1.5]))
    out = rd.find_fov90_labels("X01", dict(labels=lab30), arrays, valid90, [str(tmp_path / "*.npz")])
    assert out["path"].endswith("X01_good_fov90.npz")
    assert [r for _, r in out["tried"]] == ["validity differs from the FOV 90 re-warp"]
    assert np.array_equal(out["labels0"], good[0])
    none = rd.find_fov90_labels("X02", dict(labels=lab30), arrays, valid90, [str(tmp_path / "*.npz")])
    assert none["path"] is None and none["labels0"] is None


_S14_ORACLE = os.path.join(_ORACLE_DIR, "S14.npz")


@pytest.mark.skipif(not os.path.exists(_S14_ORACLE), reason="OFS3_ORACLE_DIR unset, or the stored S14 oracle absent")
def test_f5_split_of_s14_is_amendment_2():
    """On the stored oracle, tag 90 of window 0 is 63 928 px,
    57 634 FOV 90 beyond the FOV 30 coverage, 5 223 FOV 30 watermark replaced by clean FOV 90, 1 071 watermark only."""
    with np.load(_S14_ORACLE) as z:
        img90, ok90, img30, ok30 = z["fov90_images"][0], z["fov90_valid"][0], z["fov30_images"][0], z["fov30_valid"][0]
        wm90, wm30 = z["wm90"][0], z["wm30"]
    u = rd.main_union(img30, ok30, wm30, img90, ok90, wm90)
    t90 = u["tag"] == 90
    clean90 = ok90 & ~wm90
    assert int(t90.sum()) == 63928
    assert int((t90 & ~ok30 & clean90).sum()) == 57634
    assert int((t90 & ok30 & wm30 & clean90).sum()) == 5223
    assert int((t90 & ~clean90).sum()) == 1071


def _toy_stage(monkeypatch):
    """Two stations on a painted 120 x 160 canvas whose bottom right corner is a logo box of tile 0, identity poses: the
    canvas call of ``product`` is replaced by this canvas, the FOV 30 mask by a painted one. Returns the stage arrays."""
    from ofs3.orthophoto import warp as wp
    H, W = 120, 160
    rng = np.random.default_rng(5)
    base = rng.integers(40, 200, (H, W, 3)).astype(np.uint8)
    src = np.zeros((H, W), np.int16)
    hom = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    hom[1, 2] = -(640 - H)    # tile to canvas: canvas row v is tile row v + 520, so canvas rows above 91.5 are logo rows 612..
    canvas_obj = _Canvas(src, [dict(homography=hom.tolist())], 0, 0, 320.0)
    canvas_obj.image = base
    uc, v0 = W / 2.0, H / 2.0
    monkeypatch.setattr(rd.canvas, "station_canvas", lambda tiles, heading: (canvas_obj, uc, v0))
    win = (-60, 60, -50, 50)
    poses = {"main": dict(a=1.0, b=0.0, c=0.0), "minus_t": dict(a=1.0, b=-6.0, c=0.0)}
    warped = []
    for r in ("main", "minus_t"):
        p = poses[r]
        warped.append(wp.warp_to_main(base, src >= 0, p["a"], p["b"], p["c"], uc, v0, *win))
    ok30 = warped[0][1].copy()
    ok30[:, :20] = False
    wm30 = np.zeros_like(ok30)
    wm30[90:, 30:50] = True
    monkeypatch.setattr(rd, "fov30_watermark_mask", lambda *a, **k: (wm30, ok30))
    arrays = dict(names=["main", "minus_t"], poses=poses, feet=np.array([0.0, 6.0]), window=win, ye=-40.0, yb=45.0,
                  ppm=8.0, d_img_m=40.0, warped=[(warped[0][0], ok30), warped[1]], warped90_main=warped[0])
    labels = np.full((2, 100, 120), IDS["building"], np.int16)
    labels[:, :8] = IDS["sky"]
    return arrays, labels, ok30


def test_product_runs_the_studied_order_on_a_toy_and_its_record_round_trips(monkeypatch):
    import json as _json
    arrays, labels, ok30 = _toy_stage(monkeypatch)
    tiles = {"main": [("t/main_p0.jpg", 0.0)], "minus_t": [("t/minus_p0.jpg", 0.0)]}
    tiles30 = [dict(yaw=0.0, pitch=0.0, heading_ref=0.0)]
    res = rd.product(arrays, tiles, 0.0, tiles30, 0.0, labels, labels0_fov90=labels[0])
    tag = res["prep"]["tag"]
    assert int((tag == 90).sum()) > 0 and not (tag[:, 20:][ok30[:, 20:] & ~res["wm30"][:, 20:]] == 90).any()
    assert res["wm90"][0].any() and res["finish"]["image_window"].dtype == np.uint8
    rec, npz = rd.product_record("TOY", res, arrays, tiles, tiles30, 0.0, 0.0, f5_source="toy")
    back = _json.loads(_json.dumps(rec))
    assert back == rec
    assert back["poses"]["minus_t"]["b"] == -6.0 and back["gains"] == {n: float(g) for n, g in zip(res["names"], res["gres"]["g"])}
    assert rec["f5"]["tag90_px"] == int((tag == 90).sum()) and rec["f5"]["fov90_main_tiles"] == ["main_p0.jpg"]
    assert rec["window"]["band_rows"] == [10, 95]
    assert npz["labels0"].dtype == np.int16 and np.array_equal(npz["labels0"], labels)


def test_product_shows_trees_and_hatches_only_vehicles_and_people(monkeypatch):
    """The product composes with PRODUCT_MASK_CLASSES = "vehicles_people" and its record says so."""
    arrays, labels, _ = _toy_stage(monkeypatch)
    seen = []
    real = rd.owner.compose_arrays
    monkeypatch.setattr(rd.owner, "compose_arrays", lambda *a, **k: seen.append(k.get("mask_classes")) or real(*a, **k))
    tiles = {"main": [("t/main_p0.jpg", 0.0)], "minus_t": [("t/minus_p0.jpg", 0.0)]}
    tiles30 = [dict(yaw=0.0, pitch=0.0, heading_ref=0.0)]
    res = rd.product(arrays, tiles, 0.0, tiles30, 0.0, labels, labels0_fov90=labels[0])
    rec, _ = rd.product_record("TOY", res, arrays, tiles, tiles30, 0.0, 0.0, f5_source="toy")
    assert rd.PRODUCT_MASK_CLASSES == "vehicles_people" and seen == ["vehicles_people"]
    assert rec["flags"]["mask_classes"] == "vehicles_people"


def test_product_refuses_a_stage_that_does_not_reproduce_the_stored_mosaic(monkeypatch):
    arrays, labels, _ = _toy_stage(monkeypatch)
    imgs = [a for a, _ in arrays["warped"]]
    valid = np.stack([b for _, b in arrays["warped"]])
    owner_oa = np.zeros(valid.shape[1:], np.int32)
    saved = dict(names=np.array(arrays["names"]), x0=-60, y0=-50, feet=arrays["feet"], valid=valid, owner_oa=owner_oa,
                 mosaic_oa=rd.mosaic_from_owner(imgs, owner_oa) + 1)
    with pytest.raises(RuntimeError):
        rd.product(arrays, {"main": [], "minus_t": []}, 0.0, [], 0.0, labels, saved=saved)


@pytest.mark.parametrize("index_centre", [False, True], ids=["principal_point_320", "principal_point_319_5"])
def test_fov30_watermark_mask_edge_is_the_pinhole_row_611_5(monkeypatch, index_centre):
    """One tile at yaw 0 and a small pitch ``p``: a window pixel on the centre column at centred row ``y`` looks along
    ``d = (0, y / 320, 1)``, the tile sees ``R_x(p)^T d`` and samples the row ``vs = F_TILE d'_y / d'_z + c`` (k_mat,
    principal point c = 320 studied, 319.5 under ``PRINCIPAL_POINT_INDEX_CENTRE``, pinned here). It is watermark exactly when
    ``vs > 611.5`` and covered while ``1 <= vs <= 638`` (VALID_MARGIN_PX 1). ``p`` is the first pitch on a 0.01 deg grid that
    puts a row in (611.5, 612.5], the half row a rule at 612 would miss."""
    monkeypatch.setattr(config, "PRINCIPAL_POINT_INDEX_CENTRE", index_centre)
    c = 319.5 if index_centre else 320.0
    win = (-10, 10, 60, 90)
    ys = np.arange(win[2], win[3], dtype=np.float64)

    def rows(p):
        d = np.stack([np.zeros_like(ys), ys / rd.canvas.CHAIN_CANVAS_FOCAL, np.ones_like(ys)])
        t = rd.canvas.rotation_x(p).T @ d
        return rd.canvas.F_TILE * t[1] / t[2] + c

    p = next(p for p in np.arange(0.0, 2.0, 0.01) if ((rows(p) > 611.5) & (rows(p) <= 612.5)).any())
    wm, cov = rd.fov30_watermark_mask([dict(yaw=0.0, pitch=float(p))], 0.0, 0.0, win)
    vs = rows(p)
    assert np.array_equal(cov[:, 10], (vs >= 1.0) & (vs <= 638.0))
    assert np.array_equal(wm[:, 10], cov[:, 10] & (vs > 611.5))
    assert ((vs > 611.5) & (vs <= 612.5) & cov[:, 10]).any()


def test_fov90_watermark_masks_refuse_a_canvas_that_does_not_rebuild_the_validity(monkeypatch):
    o = _fake_canvas()
    monkeypatch.setattr(rd.canvas, "station_canvas", lambda tiles, heading: (o, 350.0, 350.0))
    poses = {"main": dict(a=1.0, b=0.0, c=0.0)}
    win = (-40, 40, -30, 30)
    from ofs3.orthophoto import warp as wp
    _, ok = wp.warp_to_main(np.zeros((700, 700), np.uint8), o.source_index >= 0, 1.0, 0.0, 0.0, 350.0, 350.0, *win)
    m = rd.fov90_watermark_masks({"main": []}, 0.0, poses, ["main"], win, [ok])
    assert m.shape == (1, 60, 80)
    with pytest.raises(RuntimeError):
        rd.fov90_watermark_masks({"main": []}, 0.0, poses, ["main"], win, [~ok])


def test_fov90_watermark_masks_warp_the_flags_bilinearly(monkeypatch):
    """The rebuilt flag keeps the bilinear kernel, as ``warp.warp_with_flags`` does, though the image of the same station does not."""
    o = _fake_canvas()
    monkeypatch.setattr(rd.canvas, "station_canvas", lambda tiles, heading: (o, 350.0, 350.0))
    poses = {"main": dict(a=1.0, b=0.0, c=0.0)}
    win = (-40, 40, -30, 30)
    from ofs3.orthophoto import warp as wp
    _, ok = wp.warp_to_main(np.zeros((700, 700), np.uint8), o.source_index >= 0, 1.0, 0.0, 0.0, 350.0, 350.0, *win)
    calls = []
    real = cv2.warpAffine

    def spy(src, M, size, flags=0, borderValue=None):
        calls.append(flags)
        return real(src, M, size, flags=flags, borderValue=borderValue)

    monkeypatch.setattr(wp.cv2, "warpAffine", spy)
    rd.fov90_watermark_masks({"main": []}, 0.0, poses, ["main"], win, [ok])
    assert calls == [cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP]


def test_finish_hands_valid_columns_to_the_crop(monkeypatch):
    seen = {}
    real = rd.crop

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(rd, "crop", spy)
    imgs, valid, labels = [_const(40, 60, 200)], np.ones((1, 40, 60), bool), np.full((1, 40, 60), IDS["building"], np.int16)
    fov30 = valid.copy()
    fov30[:, :, :20] = False
    rd.finish(imgs, valid, labels, np.zeros((40, 60), np.int32), np.zeros((40, 60), bool), None, np.zeros((40, 60), bool),
              (0, 40), 10.0, valid_columns=fov30)
    assert seen["valid_columns"] is fov30


def test_product_reads_the_facade_columns_on_the_validity_before_the_watermark_void(monkeypatch):
    arrays, labels, _ = _toy_stage(monkeypatch)
    seen = {}
    real = rd.finish

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(rd, "finish", spy)
    tiles = {"main": [("t/main_p0.jpg", 0.0)], "minus_t": [("t/minus_p0.jpg", 0.0)]}
    rd.product(arrays, tiles, 0.0, [dict(yaw=0.0, pitch=0.0, heading_ref=0.0)], 0.0, labels, labels0_fov90=labels[0])
    assert np.array_equal(seen["valid_columns"], np.stack([b for _, b in arrays["warped"]]))


def _blend_reach_px():
    """Support of the blend: each band blurs the weight of the band before it, and ``cv2.GaussianBlur`` cuts a float kernel at
    ``round(8 sigma + 1) | 1`` columns, so a change of owner reaches at most the sum of the five half widths."""
    return sum((int(round(8 * s + 1)) | 1) // 2 for s in rd._band_sigmas())


def test_finish_moves_only_pixels_within_the_blend_reach_of_an_owner_change():
    """Acceptance of the drawn owner: same images, two owners and masks. Identity holds beyond
    the blend reach of a changed cell, and not on every pixel whose owner is equal: the blend is not local."""
    n = 620
    rng = np.random.default_rng(11)
    imgs = [cv2.GaussianBlur(rng.integers(40, 200, (n, n, 3)).astype(np.uint8), (0, 0), 3.0) for _ in range(2)]
    imgs[1] = np.clip(imgs[1].astype(np.int16) + 30, 0, 255).astype(np.uint8)
    valid = np.ones((2, n, n), bool)
    labels = np.full((2, n, n), IDS["building"], np.int16)
    keep_owner = np.zeros((n, n), np.int32)
    keep_owner[:, n // 2:] = 1
    other_owner = keep_owner.copy()
    other_owner[295:325, 280:300] = 1
    masked = np.zeros((n, n), bool)
    void = np.zeros((n, n), bool)
    a = rd.finish(imgs, valid, labels, keep_owner, masked, None, void, (0, n), 10.0)["image_window"]
    b = rd.finish(imgs, valid, labels, other_owner, masked, None, void, (0, n), 10.0)["image_window"]
    changed = keep_owner != other_owner
    reach = _blend_reach_px()
    near = cv2.dilate(changed.astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
    differs = (a != b).any(axis=2)
    assert reach == 213
    assert not near.all()
    assert not differs[~near].any()
    assert differs[~changed].any()


def _no_source_hatch(shape, origin=(0, 0)):
    """The expected pattern written here apart from the code: the difference of the coordinates, half period, tones 80 and 200."""
    rr, cc = np.indices(shape)
    half = rd.HATCH_PERIOD_PX // 2
    return np.where(((rr + origin[0] - cc - origin[1]) // half) % 2 == 0, 80, 200).astype(np.uint8)


def test_no_source_hatch_is_the_opposite_diagonal():
    """Three statements on a facade: image, masked (one diagonal), no station sees it (the other)."""
    n = 2 * rd.HATCH_PERIOD_PX
    every = np.ones((n, n), bool)
    one = rd.paint_hatch(np.zeros((n, n, 3), np.uint8), every)[..., 0]
    other = rd.paint_hatch(np.zeros((n, n, 3), np.uint8), every, rd.HATCH_NO_SOURCE_TONES, opposite=True)[..., 0]
    assert tuple(rd.HATCH_NO_SOURCE_TONES) == (80, 200) and not hasattr(rd, "NEUTRAL_GREY")
    assert set(np.unique(one)) == set(np.unique(other)) == {80, 200}
    assert (one[1:, :-1] == one[:-1, 1:]).all()
    assert (other[1:, 1:] == other[:-1, :-1]).all()
    assert not (one[1:, 1:] == one[:-1, :-1]).all()
    assert not (other[1:, :-1] == other[:-1, 1:]).all()


def test_paint_hatch_default_stays_the_masked_pattern():
    """The masked hatch does not move: the new arguments, left out, draw today's stripe."""
    n = 40
    rr, cc = np.indices((n, n))
    half = rd.HATCH_PERIOD_PX // 2
    want = np.where(((rr + cc) // half) % 2 == 0, rd.HATCH_TONES[0], rd.HATCH_TONES[1])
    got = rd.paint_hatch(np.zeros((n, n, 3), np.uint8), np.ones((n, n), bool))
    assert (got == want[..., None]).all()


def test_finish_draws_void_and_neutral_cells_in_the_no_source_hatch():
    """Window coordinates on both sites, so a void cell reads the same in the window and in the crop, and an uncovered cell
    joins the pattern. Every other pixel stays the image; a masked cell stays the masked hatch."""
    h, w = 60, 80
    imgs = [_const(h, w, 100)]
    valid = np.ones((1, h, w), bool)
    valid[:, 30:40, 40:50] = False
    labels = np.full((1, h, w), IDS["building"], np.int16)
    masked = np.zeros((h, w), bool)
    masked[10:14, 10:14] = True
    owner = np.where(masked | ~valid[0], -1, 0).astype(np.int32)
    void = np.zeros((h, w), bool)
    void[20:23, 30:33] = True
    valid[:, void] = False
    owner[void] = -1
    fi = rd.finish(imgs, valid, labels, owner, masked, None, void, (0, 60), 10.0)
    window, cr = fi["image_window"], fi["crop"]
    hatch = _no_source_hatch((h, w))
    assert (window[void] == hatch[void][:, None]).all()
    r0, r1 = cr["rows"]
    c0, c1 = cr["cols"]
    assert c0 == 0 and c1 == w and r0 < 20 and r1 > 40
    assert (cr["image"][cr["neutral"]] == hatch[r0:r1, c0:c1][cr["neutral"]][:, None]).all()
    assert int(cr["neutral"].sum()) == 100 + 9
    assert cr["neutral"][void[r0:r1, c0:c1]].all()
    unseen = cr["neutral"] | cr["masked"]
    assert (cr["image"][~unseen] == 100).all()
    assert set(np.unique(cr["image"][cr["masked"]])) <= set(rd.HATCH_TONES)
    assert 128 not in np.unique(cr["image"])


def test_crop_hatch_reads_window_coordinates_after_the_cut():
    """The crop cuts rows and columns: the pattern keeps its window phase, so it meets the void cells of the window."""
    labels, valid = _facade()
    valid[:, 100:120, 50:60] = False
    cr = rd.crop(_const(200, 120, 77), valid, labels, (0, 180), 10.0)
    r0, r1 = cr["rows"]
    c0, c1 = cr["cols"]
    assert r0 > 0
    want = _no_source_hatch((200, 120))[r0:r1, c0:c1]
    assert (cr["image"][cr["neutral"]] == want[cr["neutral"]][:, None]).all()


def test_paint_hatch_origin_is_the_window_position_of_the_cut():
    """A row of 20 and a column of 0 hide the sign and the column. A cut at (3, 5) must read the window."""
    got = rd.paint_hatch(np.zeros((10, 12, 3), np.uint8), np.ones((10, 12), bool), rd.HATCH_NO_SOURCE_TONES, opposite=True,
                         origin=(3, 5))
    assert (got[..., 0] == _no_source_hatch((20, 30))[3:13, 5:17]).all()


def test_crop_hatch_reads_row_then_column():
    """A crop that starts at column 7 and row 18: their difference is no multiple of half a period, so a swap shows."""
    labels, valid = _facade()
    valid[:, :, :7] = False
    valid[:, 100:120, 50:60] = False
    cr = rd.crop(_const(200, 120, 77), valid, labels, (0, 180), 10.0, margin_top_px=42)
    r0, r1 = cr["rows"]
    c0, c1 = cr["cols"]
    assert (r0, c0) == (18, 7)
    want = _no_source_hatch((200, 120))[r0:r1, c0:c1]
    assert (cr["image"][cr["neutral"]] == want[cr["neutral"]][:, None]).all()


def test_crop_reports_the_no_evidence_share_of_its_column_rule():
    """The share comes from the validity the columns are read on, the one ``valid_columns`` hands in, not from ``valid``."""
    labels, valid = _facade()
    plain = rd.crop(_const(200, 120, 77), valid, labels, (0, 180), 10.0)
    assert plain["no_evidence_share"] == 0.0
    fov30 = valid.copy()
    fov30[1:, :, 60:] = False
    cr = rd.crop(_const(200, 120, 77), valid, labels, (0, 180), 10.0, valid_columns=fov30)
    assert cr["no_evidence_share"] == 0.5


def test_crop_with_no_valid_pixel_still_reports_the_share():
    labels, valid = _facade()
    valid[:] = False
    valid[:, 199, 0] = True
    cr = rd.crop(_const(200, 120, 77), valid, labels, (0, 180), 10.0)
    assert cr["image"] is None
    assert cr["no_evidence_share"] == 1.0


def test_crop_with_no_valid_pixel_reads_the_share_on_valid_columns():
    """The early return reports the same share as the main path: the one of ``valid_columns``, not of ``valid``."""
    labels, full = _facade()
    valid = np.zeros_like(full)
    valid[:, 199, 0] = True
    cr = rd.crop(_const(200, 120, 77), valid, labels, (0, 180), 10.0, valid_columns=full)
    assert cr["image"] is None
    assert cr["no_evidence_share"] == 0.0


def test_paint_outline_paints_only_the_border_band_of_the_region_in_both_tones():
    img = np.full((30, 40, 3), 120, np.uint8)
    region = np.zeros((30, 40), bool)
    region[5:25, 8:32] = True
    out = rd.paint_outline(img.copy(), region)
    t = rd.OUTLINE_THICK_PX
    assert (out[~region] == 120).all()
    assert (out[5 + t:25 - t, 8 + t:32 - t] == 120).all()
    band = region.copy()
    band[5 + t:25 - t, 8 + t:32 - t] = False
    assert set(np.unique(out[band])) == set(rd.OUTLINE_TONES)


def test_paint_outline_outlines_a_region_at_the_image_border_and_leaves_an_empty_one():
    t = rd.OUTLINE_THICK_PX
    n = 4 * t + 4
    img = np.full((n, n, 3), 120, np.uint8)
    region = np.zeros((n, n), bool)
    region[:, :2 * t + 3] = True
    out = rd.paint_outline(img.copy(), region)
    mid = slice(n // 2 - 1, n // 2 + 1)
    assert (out[:, 0] != 120).all() and (out[mid, 2 * t + 2] != 120).all() and (out[mid, t + 1] == 120).all()
    assert (rd.paint_outline(img.copy(), np.zeros((n, n), bool)) == 120).all()


def _finish_scene():
    h, w = 40, 60
    imgs = [_const(h, w, 100)]
    valid = np.ones((1, h, w), bool)
    labels = np.full((1, h, w), IDS["building"], np.int16)
    masked = np.zeros((h, w), bool)
    masked[20:24, 20:24] = True
    owner = np.where(masked, -1, 0).astype(np.int32)
    void = np.zeros((h, w), bool)
    void[5, 5] = True
    unc = np.zeros((h, w), bool)
    unc[8:18, 30:50] = True
    return imgs, valid, labels, owner, masked, void, unc


def test_finish_without_uncertain_is_unchanged_and_has_no_second_image():
    imgs, valid, labels, owner, masked, void, unc = _finish_scene()
    a = rd.finish(imgs, valid, labels, owner, masked, None, void, (0, 40), 10.0)
    b = rd.finish(imgs, valid, labels, owner, masked, None, void, (0, 40), 10.0, uncertain=np.zeros_like(unc))
    assert a["crop_hatched"] is None and b["crop_hatched"] is None
    assert np.array_equal(a["crop"]["image"], b["crop"]["image"])


def test_finish_with_uncertain_outlines_one_image_and_hatches_the_other_and_they_differ_only_inside():
    """Design decision: two versions, the photograph with a dashed outline and the area fully hatched."""
    imgs, valid, labels, owner, masked, void, unc = _finish_scene()
    base = rd.finish(imgs, valid, labels, owner, masked, None, void, (0, 40), 10.0)
    fi = rd.finish(imgs, valid, labels, owner, masked, None, void, (0, 40), 10.0, uncertain=unc)
    (r0, r1), (c0, c1) = fi["crop"]["rows"], fi["crop"]["cols"]
    cu = unc[r0:r1, c0:c1]
    out, hat = fi["crop"]["image"], fi["crop_hatched"]
    assert out.shape == hat.shape == base["crop"]["image"].shape
    assert np.array_equal(out[~cu], base["crop"]["image"][~cu]) and np.array_equal(hat[~cu], out[~cu])
    assert set(np.unique(hat[cu])) <= set(rd.HATCH_TONES)
    t = rd.OUTLINE_THICK_PX
    assert (out[8 - r0 + t:18 - r0 - t, 30 - c0 + t:50 - c0 - t] == 100).all()
    assert set(np.unique(out[8 - r0, 30 - c0:50 - c0])) == set(rd.OUTLINE_TONES)

