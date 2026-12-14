"""Synthetic tests of the switches ``SIDE_FROM_FOV30`` and ``OWNER_ISLANDS_MERGE`` (``config.py``), plus
``PRINCIPAL_POINT_INDEX_CENTRE`` and ``REGISTRATION_BANDED_RANSAC``. On disk all four are True; every convention test
pins its own switch with ``_flag`` so that the first duty of each test, that the old
behaviour is reproduced with the switch off, and the second, that with it on the thing it exists for happens, hold whatever
the default on disk is.

No Street View image and no cadastral value: the tiles are synthetic arrays and the truth each test checks is written in the
test (the optical axis of a tile, the cells of an island), never read back from the function under test.
"""
import os
import sys

import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3 import config  # noqa: E402
from ofs3.orthophoto import canvas, owner as ow, pipeline, warp  # noqa: E402


def _flag(monkeypatch, **kw):
    for k, v in kw.items():
        monkeypatch.setattr(config, k, v)


# --------------------------------------------------------------------------------------------------------------------
# PRINCIPAL_POINT_INDEX_CENTRE
# --------------------------------------------------------------------------------------------------------------------

def test_switch_defaults_on_disk():
    """``OWNER_ISLANDS_MERGE`` is True on disk. On disk too: the side
    stations from FOV 30 (``SIDE_FROM_FOV30``), wired through ``run/batch.side30_of``."""
    assert config.SIDE_FROM_FOV30 is True
    assert config.OWNER_ISLANDS_MERGE is True


def test_k_mat_off_is_the_studied_matrix(monkeypatch):
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=False)
    f = canvas.F_TILE
    want = np.array([[f, 0, 320.0], [0, f, 320.0], [0, 0, 1.0]])
    assert np.array_equal(canvas.k_mat(f), want)


def test_k_mat_on_puts_the_optical_axis_on_index_319_5(monkeypatch):
    """The ray along the optical axis lands on the index coordinate of the physical centre of a 640 px tile, 319.5
    (the pixel centre of index i is at i; a 640 px tile spans index -0.5 to 639.5)."""
    f = canvas.F_TILE
    axis = np.array([0.0, 0.0, 1.0])
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=True)
    u = canvas.k_mat(f) @ axis
    assert (u[0] / u[2], u[1] / u[2]) == (319.5, 319.5)
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=False)
    u = canvas.k_mat(f) @ axis
    assert (u[0] / u[2], u[1] / u[2]) == (320.0, 320.0)


def _edge_tile():
    """A 640 px tile: 0 left of column 320, 200 from column 320 on (the step sits between index 319 and 320)."""
    img = np.zeros((canvas.SIZE_PX, canvas.SIZE_PX, 3), np.uint8)
    img[:, 320:] = 200
    return [dict(img=img, R=np.eye(3))]


def test_render_off_samples_the_tile_at_integer_index_and_on_at_the_half_pixel(monkeypatch):
    """Reference pixel X of a canvas at the tile's own focal reads tile index X + c. Off (c 320) the output column that
    reads index 320 is exactly 200 and the one before is exactly 0; on (c 319.5) the same output column reads index 319.5,
    the middle of the step."""
    x0 = y0 = -20
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=False)
    out = canvas.render(_edge_tile(), canvas.F_TILE, x0, y0, 40, 40)["rgb"]
    assert (out[:, 19] == 0).all() and (out[:, 20] == 200).all()
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=True)
    on = canvas.render(_edge_tile(), canvas.F_TILE, x0, y0, 40, 40)["rgb"]
    assert (on[:, 20] > 60).all() and (on[:, 20] < 140).all()
    assert (on[:, 25:] == 200).all() and (on[:, :15] == 0).all()


# --------------------------------------------------------------------------------------------------------------------
# SIDE_FROM_FOV30
# --------------------------------------------------------------------------------------------------------------------

def test_side30_off_never_reads_the_case(monkeypatch):
    _flag(monkeypatch, SIDE_FROM_FOV30=False)
    case = dict(tiles30_side=dict(plus_t=[dict(heading_ref=1.0)]))
    assert pipeline._side30(case, "plus_t") is None


def test_side30_on_is_chosen_only_when_tiles_exist(monkeypatch, capsys):
    _flag(monkeypatch, SIDE_FROM_FOV30=True)
    tiles = [dict(heading_ref=140.4, yaw=0.0, pitch=0.0)]
    got = pipeline._side30(dict(tiles30_side=dict(plus_t=tiles)), "plus_t")
    assert got == dict(tiles=tiles, heading_ref=140.4)
    assert "[FALLBACK ALERT]" not in capsys.readouterr().out
    for case in (dict(), dict(tiles30_side=None), dict(tiles30_side={}), dict(tiles30_side=dict(plus_t=[]))):
        assert pipeline._side30(case, "plus_t") is None
        out = capsys.readouterr().out
        assert "[FALLBACK ALERT]" in out and "plus_t" in out
    assert pipeline._side30(dict(tiles30_side=dict(minus_t=tiles)), "plus_t") is None


def _grad_tiles():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, (canvas.SIZE_PX, canvas.SIZE_PX, 3), dtype=np.uint8)
    return [dict(img=img, yaw=0.0, pitch=0.0, R=canvas.tile_rotation(0.0, 0.0), heading_ref=10.0)]


def test_warp_with_flags30_at_the_identity_pose_is_main_window_byte_for_byte():
    """Pose a 1, b 0, c 0 carries nothing: the one render must equal ``canvas.main_window`` on the same window."""
    tiles = _grad_tiles()
    win = (-60, 60, -50, 50)
    img, ok, wm = warp.warp_with_flags30(tiles, 10.0, 10.0, dict(a=1.0, b=0.0, c=0.0), win)
    ref_img, ref_ok = canvas.main_window(tiles, 10.0, 10.0, win)
    assert np.array_equal(img, ref_img) and np.array_equal(ok, ref_ok)
    assert ok.any() and not wm.any()          # the rows of the window sit far from the bottom 28 rows of the tile


def test_warp_with_flags30_carries_the_registered_similarity():
    """A window pixel (X, Y) reads the station canvas at (a X + b, a Y + c): the render at pose (a, b, c) over window
    ``win`` equals the identity render read at the carried positions. Checked on a sparse set of cells against the identity
    render of the SAME tiles at focal 320 resampled by hand (bilinear, interior cells, tolerance of the interpolation)."""
    tiles = _grad_tiles()
    # a smooth image so that a bilinear read of the identity render is a fair truth
    yy, xx = np.mgrid[0:canvas.SIZE_PX, 0:canvas.SIZE_PX]
    tiles[0]["img"] = np.stack([(xx * 0.3).astype(np.uint8), (yy * 0.3).astype(np.uint8), ((xx + yy) * 0.15).astype(np.uint8)], -1)
    a, b, c = 0.98, 12.0, -7.0
    win = (-40, 40, -30, 30)
    img, ok, _ = warp.warp_with_flags30(tiles, 10.0, 10.0, dict(a=a, b=b, c=c), win)
    big, big_ok = canvas.main_window(tiles, 10.0, 10.0, (-120, 120, -100, 100))
    checked = 0
    for j in range(5, 75, 11):
        for i in range(5, 55, 9):
            X, Y = win[0] + j, win[2] + i
            sx, sy = a * X + b - (-120), a * Y + c - (-100)
            x1, y1 = int(np.floor(sx)), int(np.floor(sy))
            fx, fy = sx - x1, sy - y1
            if not (0 <= x1 < 239 and 0 <= y1 < 199) or not big_ok[y1:y1 + 2, x1:x1 + 2].all() or not ok[i, j]:
                continue
            p = big[y1:y1 + 2, x1:x1 + 2].astype(float)
            want = (p[0, 0] * (1 - fx) * (1 - fy) + p[0, 1] * fx * (1 - fy) + p[1, 0] * (1 - fx) * fy + p[1, 1] * fx * fy)
            assert np.abs(img[i, j].astype(float) - want).max() < 3.0, (i, j)
            checked += 1
    assert checked >= 20


def test_draw_neighbour_signature_keeps_the_studied_default():
    import inspect
    assert inspect.signature(warp.draw_neighbour).parameters["side30"].default is None


# --------------------------------------------------------------------------------------------------------------------
# OWNER_ISLANDS_MERGE
# --------------------------------------------------------------------------------------------------------------------

BLD, SKY, VEG = ow.IDS["building"], ow.IDS["sky"], ow.IDS["vegetation"]
H, W = 60, 120


def _scene():
    """Station 0 owns columns 0..39 and an island (rows 20..29, columns 60..69) inside station 1's columns 40..119."""
    own = np.ones((H, W), np.int8)
    own[:, :40] = 0
    own[20:30, 60:70] = 0
    labels = np.full((2, H, W), BLD, np.int16)
    valid = np.ones((2, H, W), bool)
    return own, valid, labels


def test_merge_hands_an_enclosed_island_to_the_owner_around_it():
    own, valid, labels = _scene()
    out, merged, rec = ow.merge_owner_islands(own, valid, labels, max_cells=200, enclosure=0.9)
    assert merged.sum() == 100 and (out[20:30, 60:70] == 1).all() and (out[:, :40] == 0).all()
    assert rec["cells"] == 100 and rec["islands"] == 1
    assert rec["merged"] == [dict(frm=0, to=1, cells=100, bbox=[60, 20, 10, 10])]
    assert (own[20:30, 60:70] == 0).all()                 # the input is not touched


def test_merge_keeps_the_largest_part_and_a_part_over_the_size_limit():
    own, valid, labels = _scene()
    out, merged, rec = ow.merge_owner_islands(own, valid, labels, max_cells=99, enclosure=0.9)
    assert not merged.any() and np.array_equal(out, own) and rec["islands"] == 0


def test_merge_refuses_when_the_owner_around_is_not_valid_or_not_clear():
    own, valid, labels = _scene()
    v = valid.copy()
    v[1, 25, 65] = False
    out, merged, rec = ow.merge_owner_islands(own, v, labels, max_cells=200, enclosure=0.9)
    assert not merged.any() and rec["refused"]["not_valid"] == 1
    lab = labels.copy()
    lab[1, 25, 65] = VEG
    out, merged, rec = ow.merge_owner_islands(own, valid, lab, max_cells=200, enclosure=0.9)
    assert not merged.any() and rec["refused"]["occluder"] == 1
    lab = labels.copy()
    lab[0, 20:30, 60:70] = VEG                              # an occluder in the ISLAND owner's own view does not matter
    out, merged, rec = ow.merge_owner_islands(own, valid, lab, max_cells=200, enclosure=0.9)
    assert merged.sum() == 100


def test_merge_refuses_a_part_that_is_not_enclosed():
    """A part of station 0 that touches station 0's own region by a corner is the same 8-connected part; a part on the
    window edge with half its ring outside the window and half station 1 is below the enclosure share."""
    own = np.ones((H, W), np.int8)
    own[:, :40] = 0
    own[0:10, 70:80] = 0                                    # top edge: ring cells above the window do not exist
    own[0:10, 80:90] = -1                                   # and the cells beside it belong to nobody
    labels = np.full((2, H, W), BLD, np.int16)
    valid = np.ones((2, H, W), bool)
    out, merged, rec = ow.merge_owner_islands(own, valid, labels, max_cells=200, enclosure=0.9)
    assert not merged.any() and rec["refused"]["enclosure"] == 1


def test_merge_diagonal_contact_is_one_part():
    own, valid, labels = _scene()
    own[30, 70] = 0                                         # touches the island by its corner only
    out, merged, rec = ow.merge_owner_islands(own, valid, labels, max_cells=200, enclosure=0.9)
    assert merged.sum() == 101 and rec["islands"] == 1


def _craft_keep(monkeypatch, own, masked, tier):
    keep = dict(oa={"m8": [None, own, None, None, tier]}, shown={"m8": [None, masked]})
    monkeypatch.setattr(ow, "compose_arrays", lambda *a, **k: keep)


def _compose(islands, own, labels, valid, masked, tier):
    imgs = [np.full((H, W, 3), 40, np.uint8), np.full((H, W, 3), 80, np.uint8)]
    return ow.compose_drawn(labels, valid, np.array([0.0, 100.0]), 0, 0, ["main", "a"], imgs, (0, 8), {}, {}, islands=islands)


def test_compose_drawn_off_adds_no_key_and_equals_a_merge_with_nothing_to_merge(monkeypatch):
    own, valid, labels = _scene()
    masked = np.zeros((H, W), bool)
    tier = np.ones((H, W), np.int8)
    _craft_keep(monkeypatch, own, masked, tier)
    off = _compose(None, own, labels, valid, masked, tier)
    zero = _compose(dict(max_cells=0, enclosure=0.9), own, labels, valid, masked, tier)
    assert "islands" not in off and zero["islands"]["cells"] == 0
    for key in ("owner", "mosaic", "masked", "shown", "tier", "moved_rule7", "rejected", "uncertain"):
        assert np.array_equal(off[key], zero[key]) and off[key].dtype == zero[key].dtype, key


def test_compose_drawn_on_shows_the_new_owner_clear_and_unmasked(monkeypatch):
    own, valid, labels = _scene()
    masked = np.zeros((H, W), bool)
    masked[20:30, 60:70] = True                             # the island was hatched under its old owner
    tier = np.ones((H, W), np.int8)
    tier[20:30, 60:70] = 3
    _craft_keep(monkeypatch, own, masked, tier)
    r = _compose(dict(max_cells=200, enclosure=0.9), own, labels, valid, masked, tier)
    isl = (slice(20, 30), slice(60, 70))
    assert (r["owner"][isl] == 1).all() and (r["mosaic"][isl] == 80).all()
    assert not r["masked"][isl].any() and (r["shown"][isl] == 1).all()
    assert (r["tier"][isl] == 1).all() and not r["uncertain"][isl].any()
    assert r["islands"]["merged"][0]["cells"] == 100
    assert (r["mosaic"][:, :40] == 40).all()
    r0 = _compose(None, own, labels, valid, masked, tier)
    assert (r0["owner"][isl] == 0).all() and r0["masked"][isl].all()


def test_compose_drawn_on_gives_tier_2_inside_the_dilated_occluder_of_the_new_owner(monkeypatch):
    own, valid, labels = _scene()
    labels[1, 25, 75] = VEG                                 # a tree of station 1 at column 75: the island columns 67 to 69 lie within its 8 cell margin
    masked = np.zeros((H, W), bool)
    tier = np.ones((H, W), np.int8)
    _craft_keep(monkeypatch, own, masked, tier)
    r = _compose(dict(max_cells=200, enclosure=0.9), own, labels, valid, masked, tier)
    assert (r["owner"][20:30, 60:70] == 1).all()
    assert (r["tier"][20:30, 67:70] == 2).all() and (r["tier"][20:30, 60:67] == 1).all()      # within 8 cells of column 75, or not


# --------------------------------------------------------------------------------------------------------------------
# PRINCIPAL_POINT_INDEX_CENTRE (both FOVs)
# --------------------------------------------------------------------------------------------------------------------

def _slope_pattern(sx, sy):
    """A smooth scene seen at infinity, a function of the ray slopes (x / z, y / z) only: the same physical scene for every
    camera, whatever its focal. Spatial period about 40 to 60 px at focal 320, so the canvas resampling does not alias it."""
    return (127.0 + 45.0 * np.sin(6.5 * sx + 0.7) * np.cos(5.5 * sy + 0.3) + 35.0 * np.sin(4.0 * (sx + sy) + 1.1)
            + 25.0 * np.cos(9.0 * sx - 3.0 * sy))


def _camera_tile(fov_deg, pitch_deg=0.0):
    """640 px tile of the pattern from a camera whose optical axis is the centre of the 640 px image: the pixel centre of
    index i looks along slope ``(i - 319.5) / f`` (the pixel centre of index 0 is half a pixel from the image edge, the
    convention of ``geometry.camera``). A camera pitched UP by ``pitch_deg`` sees the ray (x, y, 1) of its own frame along
    (x, y cos p - sin p, y sin p + cos p) of the level frame (y down). The truth is written here, not read back from ``canvas``."""
    f = canvas.focal_px(canvas.SIZE_PX, fov_deg)
    i = np.arange(canvas.SIZE_PX, dtype=np.float64)
    x, y = np.meshgrid((i - 319.5) / f, (i - 319.5) / f)
    p = np.radians(pitch_deg)
    z = y * np.sin(p) + np.cos(p)
    sx, sy = x / z, (y * np.cos(p) - np.sin(p)) / z
    g = np.clip(_slope_pattern(sx, sy), 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def _shift_between(a, b, iters=6):
    """Translation ``(dx, dy)`` with ``b[x] = a[x - s]`` (content of ``a`` moved by ``+s``), by Gauss Newton on the grey levels
    (Lucas and Kanade 1981) on a smooth image, interior only. ``cv2.phaseCorrelate`` was tried first and read 0.11 px for a true
    0.5 px shift on this low frequency scene, so it cannot arbitrate a tenth of a pixel."""
    import cv2
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    s = np.zeros(2)
    m = 12
    for _ in range(iters):
        w = cv2.warpAffine(a, np.float64([[1, 0, s[0]], [0, 1, s[1]]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT)
        gx = (np.roll(w, -1, 1) - np.roll(w, 1, 1)) / 2.0
        gy = (np.roll(w, -1, 0) - np.roll(w, 1, 0)) / 2.0
        sl = (slice(m, -m), slice(m, -m))
        g = np.stack([gx[sl].ravel(), gy[sl].ravel()], axis=1)
        err = (b - w)[sl].ravel()
        s = s + np.linalg.solve(g.T @ g, -g.T @ err)
    return float(s[0]), float(s[1])


def _fov90_canvas_window(tmp_path, half, pitch_deg=0.0):
    """Grey ``(2 half) x (2 half)`` crop of the FOV 90 station canvas about its optical axis, and the centred canvas coordinate
    of its first column and row: ``(grey, x_first, y_first)``."""
    import cv2
    path = str(tmp_path / "t90.png")
    cv2.imwrite(path, _camera_tile(90.0, pitch_deg))
    o, uc, v0 = canvas.station_canvas([(path, pitch_deg)], 0.0)
    c0, r0 = int(round(uc - half)), int(round(v0 - half))
    grey = o.image[r0:r0 + 2 * half, c0:c0 + 2 * half, 0].astype(np.float64)
    return grey, c0 - uc, r0 - v0


def _fov30_window(half):
    tile = dict(img=_camera_tile(canvas.FOV_TILE_DEG), yaw=0.0, pitch=0.0, heading_ref=0.0)
    img, ok = canvas.main_window([tile], 0.0, 0.0, (-half, half, -half, half))
    assert ok.all()
    return img[:, :, 0].astype(np.float64)


def _fov30_against_fov90(tmp_path, pitch_deg=0.0):
    """Residual shift (dx, dy), in canvas px, between the FOV 90 canvas and the FOV 30 window of the same scene after the
    nominal offset of the two crops is removed: 0 when both place the same ray on the same centred coordinate."""
    half = 70
    a, xa, ya = _fov90_canvas_window(tmp_path, half, pitch_deg)
    b = _fov30_window(half)
    dx, dy = _shift_between(a, b)
    return dx - (xa - (-half)), dy - (ya - (-half))


def test_shift_estimator_reads_a_known_subpixel_shift():
    """The estimator behind the agreement test reads a known 0.5, 0.25 px shift of the FOV 30 window to 0.03 px."""
    import cv2
    a = _fov30_window(70)
    b = cv2.warpAffine(a, np.float64([[1, 0, 0.5], [0, 1, 0.25]]), (140, 140), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    dx, dy = _shift_between(a, b)
    assert abs(dx - 0.5) < 0.03 and abs(dy - 0.25) < 0.03, (dx, dy)


def test_index_centre_switch_is_on_on_disk():
    """On disk together with ``REGISTRATION_BANDED_RANSAC``."""
    assert config.PRINCIPAL_POINT_INDEX_CENTRE is True


def test_index_centre_off_is_the_studied_fov90_geometry(monkeypatch, tmp_path):
    """Off: K at 320, the horizon row the truncated integer, uc = 320 - x_min, no exact field on the Orthophoto."""
    import cv2
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=False)
    assert canvas.intrinsics(640, 640, 90.0)[0, 2] == 320.0 and canvas.intrinsics(640, 640, 90.0)[1, 2] == 320.0
    assert canvas.elevation_of_row(320.0, 640, 320.0, 28.0) == pytest.approx(28.0)
    path = str(tmp_path / "t.png")
    cv2.imwrite(path, _camera_tile(90.0))
    o, uc, v0 = canvas.station_canvas([(path, 0.0)], 0.0)
    assert uc == 320.0 - o.x_min and v0 == float(o.v0_row) == 320.0 - o.y_min and o.v0 is None


def test_index_centre_on_fov90_ray_of_index_319_5_is_the_optical_axis(monkeypatch):
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=True)
    k = canvas.intrinsics(640, 640, 90.0)
    assert (k[0, 2], k[1, 2], k[0, 0]) == (319.5, 319.5, pytest.approx(320.0))
    ray = np.linalg.inv(k) @ np.array([319.5, 319.5, 1.0])
    assert ray[0] == 0.0 and ray[1] == 0.0 and ray[2] == 1.0
    assert canvas.elevation_of_row(319.5, 640, 320.0, 28.0) == pytest.approx(28.0)
    f30 = canvas.k_mat(canvas.F_TILE)
    assert (f30[0, 2], f30[1, 2]) == (319.5, 319.5)               # the same switch moves FOV 30 as well


def test_index_centre_on_station_canvas_axis_column_and_horizon_row_are_exact_floats(monkeypatch, tmp_path):
    """The two stripes of columns 319 and 320 (rows 319 and 320) are symmetric about the optical axis 319.5, so the intensity
    centroid of the canvas column (row) profile is the axis column ``uc`` (horizon row ``v0``). Pitch 20 turns the columns
    about the axis and leaves the pair symmetric; pitch 0 is the identity for the rows. A half pixel sign error moves the
    centroid 0.5 px from ``uc`` or ``v0``."""
    import cv2
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=True)
    tile = np.full((640, 640, 3), 10, np.uint8)
    tile[100:540, 319:321] = 250
    p1 = str(tmp_path / "cols.png")
    cv2.imwrite(p1, tile)
    o, uc, v0 = canvas.station_canvas([(p1, 20.0)], 0.0)
    assert uc == 319.5 - o.x_min and isinstance(v0, float)
    g = np.clip(o.image[:, :, 0].astype(np.float64) - 16.0, 0.0, None)      # the canvas background is 16, the tile background 10
    rows = np.flatnonzero(g.sum(axis=1) > 200)
    assert rows.size > 100
    cx = (g[rows] * np.arange(g.shape[1])).sum(axis=1) / g[rows].sum(axis=1)
    assert np.abs(cx - uc).max() < 0.1
    tile = np.full((640, 640, 3), 10, np.uint8)
    tile[319:321, 100:540] = 250
    p2 = str(tmp_path / "rows.png")
    cv2.imwrite(p2, tile)
    o, uc, v0 = canvas.station_canvas([(p2, 0.0)], 0.0)
    g = np.clip(o.image[:, :, 0].astype(np.float64) - 16.0, 0.0, None)
    cy = (g.sum(axis=1) * np.arange(g.shape[0])).sum() / g.sum(axis=1).sum()
    assert v0 == 319.5 - o.y_min and abs(cy - v0) < 0.1
    assert o.v0 == v0 and o.v0_row == int(v0)                     # the exact float rides beside the truncated int


def test_index_centre_fov30_and_fov90_renders_of_one_scene_agree_below_a_tenth_of_a_pixel(monkeypatch, tmp_path):
    """A bench failure found in review: the FOV 30 render and the FOV 90 canvas of the same scene must put a ray on the
    same centred coordinate. Off, both sit at 320 and the physical centre is 319.5: the two frames disagree by the FOV 90 half
    pixel (0.5 px at focal 320) less the FOV 30 one (0.13 px). On, both at 319.5: below 0.1 px on both axes, for a level FOV 90
    tile (only ``uc`` and ``v0`` act: the pitch 0 homography is the identity whatever the principal point) and for a tile
    pitched 20 degrees up (``intrinsics`` and ``rectify`` act)."""
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=False)
    off = _fov30_against_fov90(tmp_path)
    assert max(abs(off[0]), abs(off[1])) > 0.25, off
    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=True)
    for pitch in (0.0, 20.0):
        on = _fov30_against_fov90(tmp_path, pitch)
        assert abs(on[0]) < 0.1 and abs(on[1]) < 0.1, (pitch, on)


def test_index_centre_a_sign_flip_of_the_half_pixel_fails_the_agreement(monkeypatch, tmp_path):
    """Guard of the guard: the same renders with the axis column and the horizon row on the WRONG side (320.5 - x_min, 320.5 -
    y_min, a sign flip of the half pixel in ``station_canvas``) must not pass the 0.1 px test, so that the test above sees the
    sign. (A wrong principal point inside ``intrinsics`` alone cancels against the canvas origin ``x_min`` to first order, so the
    value of ``K`` is pinned by ``test_index_centre_on_fov90_ray_of_index_319_5_is_the_optical_axis`` instead.)"""
    real_sc = canvas.station_canvas

    def flipped_sc(tiles, heading):
        o, uc, v0 = real_sc(tiles, heading)
        return o, uc + 1.0, v0 + 1.0

    _flag(monkeypatch, PRINCIPAL_POINT_INDEX_CENTRE=True)
    monkeypatch.setattr(canvas, "station_canvas", flipped_sc)
    bad = _fov30_against_fov90(tmp_path)
    assert max(abs(bad[0]), abs(bad[1])) > 0.25, bad


# --------------------------------------------------------------------------------------------------------------------
# REGISTRATION_BANDED_RANSAC
# --------------------------------------------------------------------------------------------------------------------

def _two_plane_race(n_wall=50, n_far=80, n_out=100, seed=5):
    """Correspondences of two planes between a main and a neighbour canvas: a wall inside the guided band (a 0.972,
    b 201.5, the wall values of a measured case) and a far plane OUTSIDE it (a 1.017, b 11.5, the far plane of that case) with MORE inliers, plus
    outliers. The truth is written here, not read from the function under test."""
    from ofs3.orthophoto import register as rg
    rng = np.random.default_rng(seed)

    def pts(n):
        return np.column_stack([rng.uniform(-600, 600, n), rng.uniform(-300, 300, n)])

    pw, pf, po = pts(n_wall), pts(n_far), pts(n_out)
    qw = 0.972 * pw + np.array([201.5, 0.0]) + rng.normal(0, 0.4, pw.shape)
    qf = 1.017 * pf + np.array([11.5, 0.0]) + rng.normal(0, 0.4, pf.shape)
    qo = pts(n_out)
    band = rg.guided_band(10.47772129500485, -0.13066618399206065)
    return rg, np.vstack([pw, pf, po]), np.vstack([qw, qf, qo]), band


def test_banded_ransac_is_on_on_disk():
    """On disk only together with ``PRINCIPAL_POINT_INDEX_CENTRE``."""
    assert config.REGISTRATION_BANDED_RANSAC is True
    assert config.PRINCIPAL_POINT_INDEX_CENTRE is True


def test_far_plane_is_outside_the_band_and_has_more_inliers():
    """Premise of the race: the far plane has the larger consensus and its b is outside the band, the wall is inside."""
    rg, p, q, band = _two_plane_race()
    assert band[2] <= 201.5 <= band[3] and band[0] <= 0.972 <= band[1]
    assert not (band[2] <= 11.5 <= band[3])
    far = np.linalg.norm(q - (1.017 * p + np.array([11.5, 0.0])), axis=1) < rg.RANSAC_PX
    wall = np.linalg.norm(q - (0.972 * p + np.array([201.5, 0.0])), axis=1) < rg.RANSAC_PX
    assert far.sum() > wall.sum() + 10


def test_banded_ransac_off_picks_the_plane_with_more_inliers_even_outside_the_band(monkeypatch):
    rg, p, q, band = _two_plane_race()
    _flag(monkeypatch, REGISTRATION_BANDED_RANSAC=False)
    fit = rg.ransac_abc(p, q, np.random.default_rng(0), box=band)
    assert abs(fit["b"] - 11.5) < 3.0 and fit["inliers"] >= 70


def test_banded_ransac_on_picks_the_wall_inside_the_band(monkeypatch):
    rg, p, q, band = _two_plane_race()
    _flag(monkeypatch, REGISTRATION_BANDED_RANSAC=True)
    for seed in range(5):
        fit = rg.ransac_abc(p, q, np.random.default_rng(seed), box=band)
        assert abs(fit["b"] - 201.5) < 3.0 and abs(fit["a"] - 0.972) < 0.01, (seed, fit["a"], fit["b"])
        assert band[2] <= fit["b"] <= band[3]


def test_banded_ransac_off_values_are_unchanged_by_the_band_argument(monkeypatch):
    """Switch off: the result with a band, without a band and (switch on) without a band is the same fit, array for array."""
    rg, p, q, band = _two_plane_race()
    _flag(monkeypatch, REGISTRATION_BANDED_RANSAC=False)
    a = rg.ransac_abc(p, q, np.random.default_rng(3))
    b = rg.ransac_abc(p, q, np.random.default_rng(3), box=band)
    _flag(monkeypatch, REGISTRATION_BANDED_RANSAC=True)
    c = rg.ransac_abc(p, q, np.random.default_rng(3))
    for other in (b, c):
        assert all(a[k] == other[k] for k in ("a", "b", "c", "inliers", "matches", "median_residual_px"))
        assert np.array_equal(a["P"], other["P"]) and np.array_equal(a["Q"], other["Q"])


def test_banded_ransac_returns_none_when_no_hypothesis_is_in_the_band(monkeypatch):
    """Only the far plane present: with the switch on no hypothesis is in the band, so the fit fails (None) rather than
    accepting an out of band plane."""
    rg, p, q, band = _two_plane_race(n_wall=0, n_far=60, n_out=20)
    _flag(monkeypatch, REGISTRATION_BANDED_RANSAC=True)
    assert rg.ransac_abc(p, q, np.random.default_rng(0), box=band) is None
    _flag(monkeypatch, REGISTRATION_BANDED_RANSAC=False)
    assert rg.ransac_abc(p, q, np.random.default_rng(0), box=band) is not None


def test_register_guided_hands_its_band_to_ransac_abc(monkeypatch):
    """Wiring: ``register_guided`` passes the band it was given to ``ransac_abc`` as ``box`` (the unguided ``register`` passes
    none), so the switch acts on the guided fit and only there."""
    from ofs3.orthophoto import register as rg
    rng = np.random.default_rng(2)
    n = 40
    pm = np.column_stack([rng.uniform(-500, 500, n), rng.uniform(-300, 300, n)])
    pn = 0.972 * pm + np.array([201.5, 0.0])
    des = rng.normal(size=(n, 128)).astype(np.float32)
    band = rg.guided_band(10.47772129500485, -0.13066618399206065)
    seen = []
    real = rg.ransac_abc

    def spy(p, q, r, box=None):
        seen.append(box)
        return real(p, q, r, box=box)

    monkeypatch.setattr(rg, "ransac_abc", spy)
    for sw in (False, True):
        _flag(monkeypatch, REGISTRATION_BANDED_RANSAC=sw)
        fit, _ = rg.register_guided((pm, des), (pn, des), band)
        assert fit["inliers"] >= n - 2 and abs(fit["b"] - 201.5) < 1.0
    assert seen == [band, band]
    seen.clear()
    rg.register((pm, des), (pn, des))
    assert seen == [None]
