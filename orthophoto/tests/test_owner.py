"""Synthetic tests of ``ofs3.orthophoto.owner``: painted stations, no Street View image, no cadastral value.

Each test states the rule it checks and writes the expected owner, tier or class from the rule itself (feet, boxes, margins),
never from the function under test. The bit equality against the studied composition on the stored cases is a separate
script, because it needs the dataset.
"""
import os
import sys

import cv2
import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import owner as ow  # noqa: E402

H, W, K = 200, 600, 3
X0 = -300
FEET = np.array([-200.0, 0.0, 200.0])
BLD, VEG, CAR = ow.IDS["building"], ow.IDS["vegetation"], ow.IDS["car"]


def _tex(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (H, W, 3), dtype=np.uint8)


def _nearest_by_column():
    """Owner of rule A1 with every station valid: per column the station of the nearest foot."""
    X = X0 + np.arange(W)
    return np.argmin(np.abs(X[:, None] - FEET[None, :]), axis=1)


def _painted(who, cls=VEG, box=(50, 150, 250, 350)):
    tex = _tex()
    imgs = [tex.copy() for _ in range(K)]
    labels = np.full((K, H, W), BLD, np.int16)
    r0, r1, c0, c1 = box
    for k in who:
        imgs[k][r0:r1, c0:c1] = 128
        labels[k, r0:r1, c0:c1] = cls
    return tex, imgs, labels


# ---------------------------------------------------------------------------------------------------------------------
# Rule A1 and B1
# ---------------------------------------------------------------------------------------------------------------------

def test_nearest_foot_owner_follows_the_feet_midpoints():
    """All stations valid: column X belongs to the station whose foot is nearest; the seams are the feet midpoints."""
    valid = np.ones((K, H, W), bool)
    comp = ow.owner_nearest(valid, FEET, X0, 0)
    want = _nearest_by_column()
    X = X0 + np.arange(W)
    away = np.abs(np.abs(X[:, None] - FEET[None, :]).min(1) - np.sort(np.abs(X[:, None] - FEET[None, :]), 1)[:, 1]) > 0
    assert (comp["owner"][:, away] == want[None, away]).all()
    assert comp["seams"] == [-100.0, 100.0]
    assert comp["mosaic"] is None


def test_nearest_foot_falls_back_to_the_next_valid_station():
    """Where the nearest station is invalid the next nearest valid one owns the cell; nowhere valid gives -1."""
    valid = np.ones((K, H, W), bool)
    valid[1, :, 280:320] = False          # columns X -20 .. +19, nearest foot 0 (station 1)
    valid[:, :10, :] = False
    comp = ow.owner_nearest(valid, FEET, X0, 0)
    X = X0 + np.arange(280, 320)
    want = np.where(X < 0, 0, 2)          # foot -200 vs +200: the nearer side
    off = X != 0                          # X = 0 is a tie, A1 orders ties with the unstable argsort
    assert (comp["owner"][10:, 280:320][:, off] == want[None, off]).all()
    assert (comp["owner"][:10] == -1).all()


def test_visibility_classes_of_a_box_hidden_from_the_owner_only_or_from_all():
    """A box hidden only from the owner is RECOVERABLE; hidden from every station it is UNSEEN_ALL; elsewhere CLEAR_OWNER."""
    valid = np.ones((K, H, W), bool)
    for who, want in (([1], ow.RECOVERABLE), ([0, 1, 2], ow.UNSEEN_ALL)):
        _, _, labels = _painted(who)
        occ, bld = ow.masks(labels, valid)
        comp = ow.owner_nearest(valid, FEET, X0, 0)
        vis = ow.visibility(comp, [0, 1, 2], valid, occ, bld, FEET)
        assert (vis["cls"][50:150, 250:350] == want).all()
        assert (vis["cls"][:50] == ow.CLEAR_OWNER).all()


# ---------------------------------------------------------------------------------------------------------------------
# Rules C1, C2
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("margin", [0, 4])
def test_a_box_hidden_from_the_middle_station_is_taken_from_the_nearest_clear_neighbour(margin):
    """Box in columns X -50 .. +49 seen as tree by station 1 only: the left half goes to station 0 (foot -200), the right half
    to station 2 (foot +200), the mosaic equals the clean texture, and the owner change grows by the margin on every side."""
    tex, imgs, labels = _painted([1])
    valid = np.ones((K, H, W), bool)
    occ = np.isin(labels, ow.OCC_IDS)
    base = ow.occluder_aware([tex] * K, valid, np.zeros_like(occ), FEET, X0, 0)[1]
    mos, own, uns, _, tier = ow.occluder_aware(imgs, valid, occ, FEET, X0, margin)
    assert int((mos != tex).any(2).sum()) == 0 and int(uns.sum()) == 0
    assert (own[50:150, 250:301] == 0).all() and (own[50:150, 301:350] == 2).all()   # X = 0 ties, the stable rank gives 0
    ch = np.argwhere(own != base)
    assert ch.min(0).tolist() + ch.max(0).tolist() == [50 - margin, 250 - margin, 149 + margin, 349 + margin]
    assert (tier[50:150, 250:350] == 1).all()


def test_tier_two_is_clear_in_raw_labels_only_and_tier_three_has_no_clear_station():
    """A cell clear only outside the dilation is tier 2; a box every station labels tree is tier 3, shown from the nearest
    valid station as it is, and counted unseen."""
    tex, imgs, labels = _painted([0, 1, 2])
    valid = np.ones((K, H, W), bool)
    occ = np.isin(labels, ow.OCC_IDS)
    mos, own, uns, _, tier = ow.occluder_aware(imgs, valid, occ, FEET, X0, 4)
    assert (tier[50:150, 250:350] == 3).all() and int(uns.sum()) == 100 * 100
    assert (own[50:150, 250:350] == 1).all()
    assert (tier[46:50, 250:350] == 2).all()           # inside every dilated mask, raw clear
    assert (tier[:40] == 1).all()


def test_the_tie_column_between_two_feet_goes_to_the_lower_index_under_the_stable_rank():
    """Feet -10 and +10 (two stations) leave column X = 0 at equal distance: the stable rank gives it to station 0."""
    valid = np.ones((2, 4, 21), bool)
    own = ow.occluder_aware(None, valid, np.zeros_like(valid), np.array([-10.0, 10.0]), -10, 0)[1]
    assert (own[:, 10] == 0).all() and (own[:, :10] == 0).all() and (own[:, 11:] == 1).all()


# ---------------------------------------------------------------------------------------------------------------------
# Rule V1 and the display rule
# ---------------------------------------------------------------------------------------------------------------------

def test_keep_holds_a_vehicle_at_the_nearest_station_and_hatches_it():
    """A car seen by the middle station only: under swap the box moves to the neighbours (tier 1); under keep the cells rule
    C1 moves stay at station 1 with tier 4 and are masked; a halo cell C1 already leaves at station 1 is not touched."""
    tex, imgs, labels = _painted([1], cls=CAR)
    valid = np.ones((K, H, W), bool)
    occ = np.isin(labels, ow.OCC_IDS)
    _, own_s, _, _, tier_s = ow.occluder_aware(imgs, valid, occ, FEET, X0, 4)
    _, own_k, _, _, tier_k = ow.occluder_aware(imgs, valid, occ, FEET, X0, 4, vehicle_rule="keep", labels=labels)
    moved = own_s != 1
    in_band = np.zeros((H, W), bool)
    in_band[:, 201:401] = True                         # columns whose nearest foot is station 1 (X -100 ties to 0, X +100 to 1)
    want4 = moved & in_band
    assert (tier_k[want4] == ow.TIER_VP_KEPT).all() and (own_k[want4] == 1).all()
    assert (own_k[~want4] == own_s[~want4]).all() and (tier_k[~want4] == tier_s[~want4]).all()
    shown, masked = ow.tier3_display(own_k, tier_k, labels, valid)
    assert (masked == want4).all() and (shown[want4] == -1).all()


def test_keep_never_turns_an_all_occluded_cell_into_tier_four():
    """A car every station sees stays tier 3 (unseen by all), never tier 4."""
    tex, imgs, labels = _painted([0, 1, 2], cls=CAR)
    valid = np.ones((K, H, W), bool)
    occ = np.isin(labels, ow.OCC_IDS)
    _, _, _, _, tier = ow.occluder_aware(imgs, valid, occ, FEET, X0, 4, vehicle_rule="keep", labels=labels)
    assert (tier[50:150, 250:350] == 3).all() and not (tier == ow.TIER_VP_KEPT).any()


def test_keep_refuses_missing_inputs_and_recover_is_an_unknown_rule():
    valid = np.ones((K, 4, 4), bool)
    with pytest.raises(ValueError):
        ow.occluder_aware(None, valid, ~valid, FEET, 0, 0, vehicle_rule="keep")
    with pytest.raises(ValueError):
        ow.occluder_aware(None, valid, ~valid, FEET, 0, 0, vehicle_rule="recover", labels=np.zeros((K, 4, 4), np.int16))
    assert "recover" not in ow.VEHICLE_RULES
    with pytest.raises(ValueError):
        ow.occluder_aware(None, valid, ~valid, FEET, 0, 0, vehicle_rule="drop")
    with pytest.raises(ValueError):
        ow.tier3_display(np.zeros((4, 4), np.int32), np.zeros((4, 4), np.int8), np.zeros((K, 4, 4)), valid, "trees")


def test_display_vehicles_people_masks_only_moving_classes_at_tier_three():
    """Under "vehicles_people" a tier 3 tree is shown, a tier 3 car is masked; under "all" both are masked."""
    owner = np.zeros((2, 2), np.int32)
    tier = np.full((2, 2), 3, np.int8)
    labels = np.array([[[VEG, CAR], [BLD, CAR]]], np.int16)
    valid = np.ones((1, 2, 2), bool)
    _, m_all = ow.tier3_display(owner, tier, labels, valid, "all")
    _, m_vp = ow.tier3_display(owner, tier, labels, valid, "vehicles_people")
    assert m_all.all() and m_vp.tolist() == [[False, True], [False, True]]


# ---------------------------------------------------------------------------------------------------------------------
# Records and selection keys
# ---------------------------------------------------------------------------------------------------------------------

def test_swap_record_marks_moved_cells_and_their_obliquity():
    """Moved = tier 1 or 2 owned by a station other than the nearest valid one; obliquity atan(a |X - foot| / F)."""
    tex, imgs, labels = _painted([1])
    valid = np.ones((K, H, W), bool)
    occ = np.isin(labels, ow.OCC_IDS)
    _, own, _, _, tier = ow.occluder_aware(imgs, valid, occ, FEET, X0, 0)
    scale = np.array([0.9, 1.0, 1.1])
    r = ow.swap_record(own, tier, valid, FEET, X0, scale, 320.0, labels)
    assert (r["moved"] == (own != _nearest_by_column()[None, :])).all()
    j = 260                                            # X = -40, owner station 0 on the box
    assert r["obliq_owner_deg"][100, j] == pytest.approx(np.degrees(np.arctan(0.9 * abs(-40 + 200) / 320.0)))
    assert r["nearest_label"][100, j] == VEG
    with pytest.raises(ValueError):
        ow.swap_record(own, tier, valid, FEET[:2], X0, scale, 320.0, labels)


def test_angle3d_rank_orders_by_the_ray_tangent_and_needs_poses():
    """Station k sees (X, Y) at (aX + b, aY + c); the rank is by hypot of that point, nearest first."""
    poses = {"main": dict(a=1.0, b=0.0, c=0.0), "l": dict(a=1.0, b=150.0, c=0.0), "r": dict(a=1.0, b=-150.0, c=80.0)}
    names = ["main", "l", "r"]
    rk = ow.rank_angle3d(-200, -50, 100, 400, poses, names)
    X, Y = -200 + 30, -50 + 10                       # pixel (row 10, col 30)
    key = [np.hypot(p["a"] * X + p["b"], p["a"] * Y + p["c"]) for p in (poses[n] for n in names)]
    assert rk[10, 30].tolist() == list(np.argsort(key, kind="stable"))
    with pytest.raises(ValueError):
        ow.owner_nearest(np.ones((3, 2, 2), bool), FEET, 0, 0, select="angle3d")
    with pytest.raises(ValueError):
        ow.owner_nearest(np.ones((3, 2, 2), bool), FEET, 0, 0, select="vertical")


def test_compose_arrays_returns_every_margin_and_display_map():
    tex, imgs, labels = _painted([1])
    valid = np.ones((K, H, W), bool)
    out = ow.compose_arrays(labels, valid, FEET, X0, 0, ["minus_t", "main", "plus_t"], imgs, (0, 8))
    assert sorted(out["oa"]) == ["m0", "m8"] and sorted(out["shown"]) == ["m0", "m8"] and sorted(out["gray"]) == ["m0", "m8"]
    assert "vehicle_recover" not in out
    assert (out["oa"]["m8"][0] == tex).all()
    grown = (out["oa"]["m8"][1] != out["oa"]["m0"][1])          # the margin 8 widens the swapped box by 8 px each side
    assert np.argwhere(grown).min(0).tolist() == [42, 242]


def test_every_mosaic_pixel_comes_from_its_owner_station():
    """Distinct textures per station: under A1 and C1 the mosaic at a cell is the owner station's pixel, zero where no owner."""
    imgs = [_tex(10 + k) for k in range(K)]
    _, _, labels = _painted([1])
    valid = np.ones((K, H, W), bool)
    valid[:, :5] = False
    occ = np.isin(labels, ow.OCC_IDS)
    mos, own, _, _, _ = ow.occluder_aware(imgs, valid, occ, FEET, X0, 4)
    comp = ow.owner_nearest(valid, FEET, X0, 0, imgs)
    for m, o in ((mos, own), (comp["mosaic"], comp["owner"])):
        want = np.zeros_like(imgs[0])
        for k in range(K):
            want[o == k] = imgs[k][o == k]
        assert (m == want).all() and (m[:5] == 0).all()


def test_compose_arrays_passes_the_display_class_set_through():
    """A tier 3 tree is masked under the default "all" and shown under "vehicles_people"."""
    tex, imgs, labels = _painted([0, 1, 2])
    valid = np.ones((K, H, W), bool)
    names = ["minus_t", "main", "plus_t"]
    m_all = ow.compose_arrays(labels, valid, FEET, X0, 0, names, imgs, (0, 8))["shown"]["m8"][1]
    m_vp = ow.compose_arrays(labels, valid, FEET, X0, 0, names, imgs, (0, 8), mask_classes="vehicles_people")["shown"]["m8"][1]
    assert m_all[50:150, 250:350].all() and not m_vp.any()


def test_instance_draw_gives_a_moved_instance_its_plane_and_leaves_its_own_plane_copy_undrawn():
    """A neighbour block on the own plane at columns 120-160 whose instance moves to plane 1, where it falls at columns 40-80:
    plane 1 draws it there, and its own plane copy is left undrawn (plane -1)."""
    h, w = 60, 200
    own_map = np.zeros((h, w), np.int32)
    own_map[10:50, 120:160] = 5
    plane1 = np.zeros((h, w), np.int32)
    plane1[10:50, 40:80] = 5
    planes = {5: dict(plane=1, match=1, iou=1.0)}
    pl, inst = ow.instance_draw([own_map, plane1], planes, 0)
    assert (pl[10:50, 120:160] == -1).all() and (pl[10:50, 40:80] == 1).all() and (inst[10:50, 40:80] == 5).all()
    assert (inst[10:50, 120:160] == 0).all() and (pl[:10] == 0).all()


def test_class_contradiction_moves_a_neighbour_tree_over_a_main_wall_and_nothing_else():
    """Rule 7: neighbour k's cell goes to the main only where the main is valid, clear and building and
    k labels vegetation; k's sky stays. Expected cells written from the painted labels. Fails if any of the five
    conditions is dropped, if sky moves, or if another station's cell moves."""
    h, w = 10, 60
    B, S, V, R = ow.BUILD, ow.SKY, ow.VEG, ow.IDS["road"]
    owner = np.ones((h, w), np.int32)
    owner[:, 50:] = 2                                   # station 2 owns these, never moved for k = 1
    valid = np.ones((3, h, w), bool)
    valid[0, :, 40:45] = False                          # main invalid
    clear = np.ones((h, w), bool)
    clear[:, 45:50] = False                             # main occluder
    lm = np.full((h, w), B, np.int32)
    lm[:, 30:40] = S                                    # main sees sky: no contradiction
    lk = np.full((h, w), R, np.int32)
    lk[:, 0:10] = S
    lk[:, 10:20] = V
    lk[:, 20:30] = B                                    # neighbour sees building: no contradiction
    lk[:, 30:] = S
    new, moved = ow.class_contradiction(owner, valid, 1, lm, lk, clear)
    expect = np.zeros((h, w), bool)
    expect[:, 10:20] = True
    assert np.array_equal(moved, expect)
    assert (new[expect] == 0).all() and np.array_equal(new[~expect], owner[~expect])


# ---------------------------------------------------------------------------------------------------------------------
# The product composition: rule 3 by ZNCC, the per cell draw, rules 7 and 4. Expected values come from the rule text,
# never from the function under test.
# ---------------------------------------------------------------------------------------------------------------------
def test_gray_is_the_float64_opencv_conversion_of_a_bgr_image():
    img = _tex(1)
    g = ow.gray(img)
    assert g.dtype == np.float64 and (g == cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).all()


def test_sd_map_counts_only_the_ok_cells_of_the_patch():
    """Against a direct computation at one cell: half 2, one row of the patch outside ``ok``."""
    g = np.random.default_rng(2).random((40, 40)) * 255.0
    ok = np.ones(g.shape, bool)
    ok[18, :] = False
    got = ow.sd_map(g, ok, half=2)
    patch = g[18:23, 18:23][ok[18:23, 18:23]]
    assert got[20, 20] == pytest.approx(patch.std(), rel=1e-6)
    assert (ow.sd_map(np.full(g.shape, 7.0), ok, half=2) < 1e-6).all()


def test_score_draw_defines_textured_pairs_and_refuses_flat_or_thin_patches():
    """Same texture: ZNCC 1 and defined. A flat stretch on either side is below the variance floor. A window too small to
    hold ``min_px`` cells of the patch is not defined."""
    img = _tex(3)
    gm = ow.gray(img)
    clear = np.ones((H, W), bool)
    ok = np.ones((H, W), bool)
    z, n, dfd, m_flat, k_flat = ow.score_draw(gm, clear, img, ok)
    assert dfd[50:150, 50:550].all() and np.nanmin(z[dfd]) > 0.999
    assert (n[50:150, 50:550] == 225).all()
    flat = img.copy()
    flat[60:140, 100:300] = 90
    _, _, dfd2, _, k2 = ow.score_draw(gm, clear, flat, ok)
    assert k2[100, 200] and not dfd2[100, 200]
    _, _, dfd3, m3, _ = ow.score_draw(ow.gray(flat), clear, img, ok)
    assert m3[100, 200] and not dfd3[100, 200]
    thin = np.zeros((H, W), bool)
    thin[100:108, 100:108] = True
    _, n4, dfd4, _, _ = ow.score_draw(gm, clear, img, thin)
    assert n4[104, 104] < 113 and not dfd4.any()


def _rule3(means, counts, own=0):
    """One instance, id 5, on the whole of a 100 x 100 window, one plane per entry: ZNCC ``means[q]`` on ``counts[q]`` cells."""
    shape = (100, 100)
    maps = [np.full(shape, 5, np.int32) for _ in means]
    zs, ds = [], []
    for m, c in zip(means, counts):
        d = np.zeros(shape, bool)
        d.ravel()[:c] = True
        zs.append(np.full(shape, float(m)))
        ds.append(d)
    return ow.instance_planes_zncc(maps, zs, ds, own)[5]["plane"]


@pytest.mark.parametrize("means, counts, plane", [
    ((0.40, 0.55), (3000, 3000), 1),      # beats the own plane by more than the margin
    ((0.40, 0.45), (3000, 3000), 0),      # under the margin
    ((0.40, 0.55), (1999, 3000), 0),      # the own plane has too few defined cells
    ((0.40, 0.55), (3000, 1999), 0),      # the candidate has too few defined cells
    ((0.40, 0.55), (2000, 2000), 1),      # the limit counts on both sides
    ((0.40, 0.55, 0.70), (3000, 3000, 3000), 2),  # the best of the candidates
    ((0.40, 0.70, 0.55), (3000, 3000, 3000), 1),  # order does not hand it to a lower one
])
def test_instance_planes_zncc_rule3(means, counts, plane):
    assert _rule3(means, counts) == plane


def test_instance_planes_zncc_margin_is_inclusive_and_own_plane_is_not_plane_zero():
    assert _rule3((0.25, 0.50), (3000, 3000)) == 1
    assert _rule3((0.55, 0.40), (3000, 3000), own=1) == 0


def test_instance_planes_zncc_an_undefined_own_plane_keeps_it():
    shape = (100, 100)
    maps = [np.full(shape, 5, np.int32)] * 2
    zs = [np.full(shape, np.nan), np.full(shape, 0.9)]
    ds = [np.zeros(shape, bool), np.ones(shape, bool)]
    r = ow.instance_planes_zncc(maps, zs, ds, 0)
    assert r[5]["plane"] == 0 and r[5]["S"][0] is None


def test_instance_planes_zncc_skips_the_background_and_records_area_and_means():
    shape = (10, 10)
    m = np.zeros(shape, np.int32)
    m[:5] = 3
    r = ow.instance_planes_zncc([m], [np.full(shape, 0.5)], [np.ones(shape, bool)], 0)
    assert list(r) == [3] and r[3]["area"] == 0.5 and r[3]["match"] is None and r[3]["S"] == [0.5] and r[3]["defined"] == [50]


def test_draw_planes_takes_each_cell_from_its_plane_and_gives_left_cells_to_the_own_plane(capsys):
    a = dict(img=np.zeros((4, 4, 3), np.uint8), labels=np.zeros((4, 4), np.int16))
    b = dict(img=np.full((4, 4, 3), 9, np.uint8), labels=np.full((4, 4), 7, np.int16))
    pl = np.array([[0, 1, -1, 1]] * 4)
    out, left = ow.draw_planes([a, b], pl, 0)
    assert left == 4
    assert "[FALLBACK ALERT]" in capsys.readouterr().err
    assert (out["labels"] == np.array([[0, 7, 0, 7]] * 4)).all() and (out["img"][:, :, 0] == np.array([[0, 9, 0, 9]] * 4)).all()
    assert (a["labels"] == 0).all()


def _drawn_scene():
    """All building, all valid, owners by nearest foot: station 0 up to column 200, 1 to 400, 2 beyond. Rule 7 patch on the
    cells of station 1 with a part the rule must not touch, low score patches on the cells of station 2, which rule 4 moved
    until it left the product and which must stay with the neighbour."""
    labels = np.full((K, H, W), BLD, np.int16)
    valid = np.ones((K, H, W), bool)
    imgs = [np.full((H, W, 3), 40 * (s + 1), np.uint8) for s in range(K)]
    labels[1, 50:70, 250:270] = VEG                     # rule 7 moves this
    labels[1, 48:50, 250:270] = CAR                     # rule V1 keeps a tree beside a car, the only way one reaches rule 7
    labels[1, 61:63, 250:270] = CAR
    labels[1, 30:40, 250:270] = ow.IDS["sky"]           # sky left the rule: stays
    labels[1, 90:100, 250:270] = ow.IDS["road"]         # not a tree: stays
    labels[0, 60:70, 250:270] = VEG                     # main not clear here: stays with the neighbour
    z = {1: np.full((H, W), 0.9), 2: np.full((H, W), 0.9)}
    d = {1: np.ones((H, W), bool), 2: np.ones((H, W), bool)}
    z[2][50:70, 450:470] = 0.1                          # low and defined: stays, rule 4 is out
    z[2][90:100, 450:470] = 0.20
    z[2][120:130, 450:470] = 0.1
    d[2][120:130, 450:470] = False
    labels[0, 60:70, 450:470] = VEG
    return labels, valid, imgs, z, d


def test_compose_drawn_rule7_on_top_of_keep_and_not_keep():
    """The owner differs from ``compose_arrays(vehicle_rule="keep")``, exactly on the cells rule 7 names."""
    labels, valid, imgs, z, d = _drawn_scene()
    names = ["main", "a", "b"]
    base = ow.compose_arrays(labels, valid, FEET, X0, 0, names, imgs, (0, 8), mask_classes="all", vehicle_rule="keep")
    keep = base["oa"]["m8"][1]
    assert (keep[50:70, 250:270] == 1).all() and (keep[50:70, 450:470] == 2).all()
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, names, imgs, (0, 8), z, d)
    want = keep.copy()
    want[50:60, 250:270] = 0
    assert (r["owner"] == want).all()
    assert not (r["owner"] == keep).all()
    assert (r["moved_rule7"] == ((want != keep) & (keep == 1))).all()
    assert not r["rejected"].any()
    for s in range(K):
        assert (r["mosaic"][r["owner"] == s] == 40 * (s + 1)).all()


def test_compose_drawn_neighbour_sky_over_a_main_wall_stays_and_its_tree_goes():
    """Rule 7 keeps its vegetation branch only: the neighbour's sky over a clear main wall stays with the neighbour, the
    neighbour's tree in the same scene goes to the main. Fails if sky comes back into ``neighbour_ids`` or the tree leaves."""
    labels, valid, imgs, z, d = _drawn_scene()
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), z, d)
    assert labels[0, 35, 255] == BLD and labels[1, 35, 255] == ow.SKY
    assert r["keep"]["oa"]["m8"][1][35, 255] == 1
    assert (r["owner"][30:40, 250:270] == 1).all() and not r["moved_rule7"][30:40, 250:270].any()
    assert labels[1, 55, 255] == VEG and (r["owner"][50:60, 250:270] == 0).all()


def test_compose_drawn_a_low_defined_score_keeps_the_neighbour():
    """Rule 4 is out of the product: a defined ZNCC under the old 0.20 leaves the cell with the neighbour. Fails on the rule."""
    labels, valid, imgs, z, d = _drawn_scene()
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), z, d)
    assert d[2][55, 455] and z[2][55, 455] < 0.20
    assert (r["owner"][50:60, 450:470] == 2).all()


def test_compose_drawn_moved_cells_leave_the_mask():
    """A moved cell is hatched only if the main is an occluder there, which ``ref_ok`` excludes, so moved cells come out of
    the mask."""
    labels, valid, imgs, z, d = _drawn_scene()
    z[1][50:60, 250:270] = 0.1
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), z, d)
    assert r["moved_rule7"][55, 255] and not r["rejected"][55, 255]
    assert not r["masked"][r["moved_rule7"] | r["rejected"]].any()


def test_compose_drawn_with_no_neighbour_scores_is_keep():
    labels, valid, imgs, _, _ = _drawn_scene()
    base = ow.compose_arrays(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), mask_classes="all", vehicle_rule="keep")
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), {}, {})
    assert (r["owner"] == base["oa"]["m8"][1]).all() and (r["masked"] == base["shown"]["m8"][1]).all()


def test_instance_planes_zncc_a_tie_stays_with_the_first_candidate():
    assert _rule3((0.40, 0.60, 0.60), (3000, 3000, 3000)) == 1


def test_compose_drawn_a_neighbours_car_stays_hatched_whatever_its_score():
    """Rule V1 keeps and hatches a neighbour's car. Rule 4 sent the low score part to a clear main; with rule 4 out of the
    product no score moves it, so both parts stay with the neighbour, hatched."""
    labels, valid, imgs, z, d = _drawn_scene()
    labels[2, 20:40, 450:470] = CAR
    labels[1, 20:40, 450:470] = CAR
    z[2][20:30, 450:470] = 0.1
    names = ["main", "a", "b"]
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, names, imgs, (0, 8), z, d)
    base = ow.compose_arrays(labels, valid, FEET, X0, 0, names, imgs, (0, 8), mask_classes="all", vehicle_rule="keep")
    assert base["shown"]["m8"][1][25, 460] and base["shown"]["m8"][1][35, 460]
    assert r["owner"][25, 460] == 2 and r["masked"][25, 460]
    assert r["owner"][35, 460] == 2 and r["masked"][35, 460]


def test_compose_drawn_reads_the_largest_margin_and_the_rule_7_clear_mask():
    """Key m8 of (0, 8), not m0; rule 7 does not land on a main that is an occluder."""
    labels, valid, imgs, z, d = _drawn_scene()
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), z, d)
    assert r["owner"][65, 255] == 1 and not r["moved_rule7"][65, 255]
    base = ow.compose_arrays(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), mask_classes="all", vehicle_rule="keep")
    assert not (r["keep"]["oa"]["m8"][1] != base["oa"]["m8"][1]).any()
    assert r["masked"].shape == base["shown"]["m8"][1].shape


def test_score_draw_uses_only_cells_clear_on_the_main_side():
    """A main occluder over half the patch takes those cells out of the count."""
    img = _tex(4)
    clear = np.ones((H, W), bool)
    clear[:, :300] = False
    _, n, _, _, _ = ow.score_draw(ow.gray(img), clear, img, np.ones((H, W), bool))
    assert n[100, 280] == 0 and n[100, 305] == 225 - 15 * 2


def _speckle(amp, n=60):
    return 100.0 + amp * np.random.default_rng(7).integers(0, 2, (n, n)).astype(np.float64)


@pytest.mark.parametrize("amp_main, amp_nb, flat", [(3.0, 40.0, "main"), (40.0, 3.0, "neighbour")])
def test_score_draw_a_flat_side_is_undefined_even_when_the_two_correlate(amp_main, amp_nb, flat):
    """Same pattern on both sides, so the ZNCC is high and finite, but one side stands under the grey floor of 4. Fails if
    either side's floor is dropped."""
    gm = _speckle(amp_main)
    img = np.repeat(_speckle(amp_nb)[..., None], 3, axis=2).astype(np.uint8)
    ok = np.ones(gm.shape, bool)
    z, _, defined, m_flat, k_flat = ow.score_draw(gm, ok, img, ok)
    assert z[30, 30] > 0.9
    assert (m_flat if flat == "main" else k_flat)[30, 30] and not (k_flat if flat == "main" else m_flat)[30, 30]
    assert not defined[30, 30]


def test_instance_planes_zncc_a_gain_of_exactly_the_margin_moves_the_instance():
    maps = [np.full((100, 100), 5, np.int32) for _ in range(2)]
    zs = [np.full((100, 100), 0.25), np.full((100, 100), 0.50)]
    ds = [np.ones((100, 100), bool) for _ in range(2)]
    assert ow.instance_planes_zncc(maps, zs, ds, 0, params=dict(margin=0.25))[5]["plane"] == 1


def test_instance_planes_zncc_scores_each_plane_on_the_instance_as_drawn_on_that_plane():
    """The instance sits on the left half of the own plane and on the right half of plane 1. Plane 1 is good only where the
    instance lands on it: read through the own map it would look bad."""
    own_map, other = np.zeros((100, 100), np.int32), np.zeros((100, 100), np.int32)
    own_map[:, :50] = 5
    other[:, 50:] = 5
    z1 = np.full((100, 100), 0.1)
    z1[:, 50:] = 0.9
    ds = [np.ones((100, 100), bool) for _ in range(2)]
    assert ow.instance_planes_zncc([own_map, other], [np.full((100, 100), 0.5), z1], ds, 0)[5]["plane"] == 1


def test_compose_drawn_reads_the_largest_margin():
    """A tree on the main at station 0: the swap to a neighbour grows with the margin, so the two margins differ."""
    labels, valid, imgs, z, d = _drawn_scene()
    labels[0, 150:170, 100:120] = VEG
    base = ow.compose_arrays(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), mask_classes="all", vehicle_rule="keep")
    assert not (base["oa"]["m0"][1] == base["oa"]["m8"][1]).all()
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), {}, {})
    assert (r["owner"] == base["oa"]["m8"][1]).all()


def test_compose_drawn_shown_is_the_owner_with_minus_one_on_the_mask():
    """``render.finish`` reads the shown owner: the owner after rule 7, -1 where the cell stays hatched."""
    labels, valid, imgs, z, d = _drawn_scene()
    labels[2, 20:40, 450:470] = CAR
    labels[1, 20:40, 450:470] = CAR
    z[2][20:30, 450:470] = 0.1
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), z, d)
    assert r["masked"].any() and (r["moved_rule7"] | r["rejected"]).any()
    assert (r["shown"] == np.where(r["masked"], -1, r["owner"])).all()
    assert r["shown"].dtype == r["owner"].dtype


def test_compose_drawn_tier_follows_the_owner_on_moved_cells():
    """A moved cell goes to the main: tier 1 outside the main's dilated occluder mask, tier 2 inside, every other cell as keep."""
    labels, valid, imgs, z, d = _drawn_scene()
    names = ["main", "a", "b"]
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, names, imgs, (0, 8), z, d)
    keep_tier = r["keep"]["oa"]["m8"][4]
    moved = r["moved_rule7"] | r["rejected"]
    assert r["moved_rule7"][50, 255] and r["moved_rule7"][58, 255]
    assert r["tier"][50, 255] == 1 and r["tier"][58, 255] == 2      # the main is an occluder from row 60, margin 8
    assert (r["tier"][~moved] == keep_tier[~moved]).all()


def test_compose_drawn_with_no_neighbour_scores_keeps_the_tier():
    labels, valid, imgs, _, _ = _drawn_scene()
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), {}, {})
    assert (r["tier"] == r["keep"]["oa"]["m8"][4]).all()


def _tier3_scene():
    """``_drawn_scene`` plus a tree and a car every station sees at the same cells, both on the main's columns: tier 3."""
    labels, valid, imgs, z, d = _drawn_scene()
    labels[:, 150:160, 60:80] = VEG
    labels[:, 150:160, 100:120] = CAR
    return labels, valid, imgs, z, d


def test_compose_drawn_default_masks_every_tier_3_cell_and_has_no_uncertain_cell():
    """The studied product, unchanged by the keyword: under ``"all"`` a tree no station sees past is hatched."""
    labels, valid, imgs, z, d = _tier3_scene()
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), z, d)
    assert (r["tier"][150:160, 60:80] == 3).all() and r["masked"][150:160, 60:80].all()
    assert not r["uncertain"].any()


def test_compose_drawn_vehicles_people_shows_the_tree_as_uncertain_and_hatches_the_car():
    """Design decision: the tree is drawn from the frontal station and marked uncertain; the car stays hatched."""
    labels, valid, imgs, z, d = _tier3_scene()
    r = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), z, d, mask_classes="vehicles_people")
    assert not r["masked"][150:160, 60:80].any() and r["uncertain"][150:160, 60:80].all()
    assert (r["shown"][150:160, 60:80] == 0).all()
    assert r["masked"][150:160, 100:120].all() and not r["uncertain"][150:160, 100:120].any()
    assert not (r["uncertain"] & r["masked"]).any()
    assert not r["uncertain"][:140].any() and not r["uncertain"][170:].any()


def test_compose_drawn_vehicles_people_keeps_the_rule_7_moves_and_leaves_them_reliable():
    """The keyword does not move rule 7: the same cells move under both modes. Rule 7's ``ref_ok`` keeps moved cells off a
    main occluder, so a moved cell is neither masked nor uncertain; the branch for a moved cell over a main occluder
    mirrors the studied line and is not reachable from ``class_contradiction``."""
    labels, valid, imgs, z, d = _drawn_scene()
    r_all = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), z, d)
    r_vp = ow.compose_drawn(labels, valid, FEET, X0, 0, ["main", "a", "b"], imgs, (0, 8), z, d, mask_classes="vehicles_people")
    moved = r_vp["moved_rule7"]
    assert moved.any() and np.array_equal(moved, r_all["moved_rule7"])
    assert not r_vp["masked"][moved].any() and not r_vp["uncertain"][moved & ~np.isin(labels[0], ow.OCC_IDS)].any()
