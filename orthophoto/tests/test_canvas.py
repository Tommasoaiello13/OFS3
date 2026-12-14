"""Synthetic tests of ``ofs3.orthophoto.canvas``: no Street View image, no cadastral value.

Each test states the property it checks and the truth it checks it against (geometry written in the test, never the
module's own helper when the helper is what is under test). The byte equivalence against the studied implementation on
real tiles is a separate script, because it needs the dataset on disk.
"""
import math
import os
import sys

import cv2
import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3 import config  # noqa: E402
from ofs3.orthophoto import canvas  # noqa: E402


# ``config.PRINCIPAL_POINT_INDEX_CENTRE`` is True on disk (principal point (W - 1) / 2 in index
# coordinates). Every test whose expected value depends on the convention pins the switch with this parametrisation, so the studied
# convention (W / 2, False) and the promoted one (True) are both asserted and neither is loosened.
INDEX_CENTRE = pytest.mark.parametrize("index_centre", [False, True], ids=["studied_W_over_2", "index_centre"])


def _centre(size, index_centre):
    """Principal point, in index coordinates, of a ``size`` px tile under each convention (the truth written in the test)."""
    return (size - 1) / 2.0 if index_centre else size / 2.0


# --------------------------------------------------------------------------------------------------------------------
# FOV 90 station canvas
# --------------------------------------------------------------------------------------------------------------------

def _crop(pitch, value, size=64, fov=90.0, name=None):
    img = np.full((size, size, 3), value, np.uint8)
    return canvas.Crop(image=img, pitch_deg=pitch, fov_deg=fov, name=name or f"p{pitch}")


def test_focal_of_a_640_px_tile_at_fov_90_is_320():
    assert canvas.focal_px(640, 90.0) == pytest.approx(320.0, abs=1e-9)


def test_pitch_zero_homography_is_the_identity():
    h = canvas.homography_to_pitch_zero(640, 640, 0.0, 90.0)
    assert np.allclose(h, np.eye(3), atol=1e-12)


def test_rotation_round_trip():
    h_up = canvas.homography_to_pitch_zero(640, 640, 35.0, 90.0)
    h_down = canvas.homography_to_pitch_zero(640, 640, -35.0, 90.0)
    assert np.allclose(h_up @ h_down, np.eye(3), atol=1e-9)


@INDEX_CENTRE
def test_wall_point_lands_on_the_uniform_scale_row(monkeypatch, index_centre):
    """A wall point at height z and distance d, seen in a tile pitched up, maps to canvas row c - f z / d (H and Z,
    Example 8.13), c the principal point: H/2 studied, (H - 1)/2 under the index centre. The projection is written here from the
    pinhole model, not from the module."""
    monkeypatch.setattr(config, "PRINCIPAL_POINT_INDEX_CENTRE", index_centre)
    w = h = 640
    f = 320.0
    cx, cy = _centre(w, index_centre), _centre(h, index_centre)
    d, z, x = 9.0, 7.5, -1.2
    for pitch in (15.0, 28.0, 55.0):
        t = math.radians(pitch)
        # camera frame y down; a camera tilted up by t sees the world direction (x, -z, d) at
        y_c = -z * math.cos(t) + d * math.sin(t)
        z_c = z * math.sin(t) + d * math.cos(t)
        u_tile, v_tile = f * x / z_c + cx, f * y_c / z_c + cy
        q = canvas.homography_to_pitch_zero(w, h, pitch, 90.0) @ np.array([u_tile, v_tile, 1.0])
        assert q[0] / q[2] == pytest.approx(f * x / d + cx, abs=1e-6)
        assert q[1] / q[2] == pytest.approx(cy - f * z / d, abs=1e-6)


def test_source_resolution_values():
    """sec^2(a - p) / sec^2(a), computed by hand: a tile pointed away from the point can carry more of it."""
    assert canvas.source_resolution(0.0, 0.0) == pytest.approx(1.0)
    assert canvas.source_resolution(45.0, 45.0) == pytest.approx(0.5)
    assert canvas.source_resolution(0.0, 45.0) == pytest.approx(2.0)
    assert canvas.source_resolution(80.0, 40.0) > canvas.source_resolution(80.0, 80.0)


@INDEX_CENTRE
def test_elevation_of_row(monkeypatch, index_centre):
    """The principal point row (320 studied, 319.5 under the index centre) is the tile pitch; row 0 is atan(c / f) above it."""
    monkeypatch.setattr(config, "PRINCIPAL_POINT_INDEX_CENTRE", index_centre)
    c = _centre(640, index_centre)
    assert canvas.elevation_of_row(c, 640, 320.0, 28.0) == pytest.approx(28.0)
    assert canvas.elevation_of_row(0.0, 640, 320.0, 0.0) == pytest.approx(math.degrees(math.atan(c / 320.0)))
    assert canvas.elevation_of_row(0.0, 640, 320.0, 0.0) == pytest.approx(45.0 if not index_centre else 44.955203, abs=1e-6)   # 45 deg, then 45 deg - 0.044797 deg for the half pixel


def _covers(o, crop, applied_pitch, row, col, margin=1.5):
    """True when canvas pixel (row, col) maps back inside ``crop``, ``margin`` px from its border, below the elevation
    ceiling by ``margin`` tenths of a degree; a negative margin gives the loose test used to find borderline pixels."""
    s = crop.image.shape[0]
    h = canvas.homography_to_pitch_zero(s, s, applied_pitch, crop.fov_deg)
    shift = np.array([[1.0, 0.0, -o.x_min], [0.0, 1.0, -o.y_min], [0.0, 0.0, 1.0]])
    q = np.linalg.inv(shift @ h) @ np.array([col, row, 1.0])
    if q[2] <= 0:
        return False
    u, v = q[0] / q[2], q[1] / q[2]
    f = canvas.focal_px(s, crop.fov_deg)
    elev = applied_pitch + math.degrees(math.atan((s / 2.0 - v) / f))
    return (margin <= u <= s - 1 - margin and margin <= v <= s - 1 - margin
            and elev <= canvas.PITCH_CAP_DEG - margin / 10.0)


def test_winner_is_the_crop_with_the_most_source_resolution():
    """Agisoft Metashape 2.3 'Disabled' blending: the winner of a pixel is the covering crop with the most resolution,
    with the resolution of each crop computed here by hand from sec^2(a - p) / sec^2(a)."""
    crops = [_crop(0.0, 60), _crop(30.0, 120), _crop(60.0, 180)]
    o = canvas.rectify(crops)
    f = canvas.focal_px(64, 90.0)
    col = o.image.shape[1] // 2
    checked = 0
    for row in range(2, o.image.shape[0] - 2, 3):
        a = math.atan((o.v0_row - row) / f)
        cov = [j for j, c in enumerate(crops) if _covers(o, c, c.pitch_deg, row, col)]
        loose = [j for j, c in enumerate(crops) if _covers(o, c, c.pitch_deg, row, col, margin=-1.5)]
        if not cov or cov != loose:
            continue                              # empty, or a crop border passes near this pixel
        res = {j: (1.0 / math.cos(a - math.radians(crops[j].pitch_deg)) ** 2) * math.cos(a) ** 2 for j in cov}
        best = max(res.values())
        if sorted(res.values())[-2:][0] > best * 0.999 and len(res) > 1:
            continue                              # near tie: the strict comparison picks the first, untested here
        assert res[int(o.source_index[row, col])] == pytest.approx(best), row
        checked += 1
    assert checked > 10


def test_uncovered_pixels_keep_the_background_and_no_winner():
    o = canvas.rectify([_crop(28.0, 200)])
    # a crop pitched up warps to a keystone wider at the top, so the bottom corners of its bounding box are empty
    assert o.source_index[-1, 0] == -1 and tuple(o.image[-1, 0]) == (16, 16, 16)
    assert (o.source_index >= 0).any()


@INDEX_CENTRE
def test_horizon_row_and_canvas_top(monkeypatch, index_centre):
    """The horizon row is v0 = c - y_min (c = H/2 studied, (H - 1)/2 under the index centre, where ``o.v0`` carries the exact
    float and ``v0_row`` its truncation), and a crop at pitch 60 keeps elevations up to the 85 deg ceiling."""
    monkeypatch.setattr(config, "PRINCIPAL_POINT_INDEX_CENTRE", index_centre)
    o = canvas.rectify([_crop(0.0, 50), _crop(60.0, 90)])
    assert o.v0_row == int(_centre(64, index_centre) - o.y_min)
    assert (o.v0 is None) if not index_centre else (o.v0 == 31.5 - o.y_min)
    assert o.elevation_top_deg > 80.0
    assert o.elevation_top_deg <= canvas.PITCH_CAP_DEG + 0.5


def test_pitch_above_the_cap_raises_the_fallback_alert():
    o = canvas.rectify([_crop(0.0, 50), _crop(88.0, 90)])
    assert any("[FALLBACK ALERT]" in n for n in o.notes)
    assert [p["applied_pitch_deg"] for p in o.per_crop] == [0.0, canvas.PITCH_CAP_DEG]


def test_downward_tile_is_dropped_today():
    """Witness of the ceiling mask past 90 degrees, NOT a desired behaviour: tan(ceiling - pitch) changes sign past 90 deg, so a FOV 90 tile at
    pitch -40 is dropped as if it were above the ceiling. Invert this test when the sign is corrected."""
    o = canvas.rectify([_crop(0.0, 50), _crop(-40.0, 90, name="down")])
    assert any("down: entirely above the elevation ceiling" in n for n in o.notes)
    assert [p["name"] for p in o.per_crop] == ["p0.0"]


def test_tile_edge_fringe_wins_without_mask_erosion():
    """Witness of the dark line at a tile edge: two uniform tiles of grey 200 at pitch 0 and 28. LANCZOS4 blends each tile edge with the
    black border while the nearest neighbour mask counts it covered, so with the studied default (``mask_erode_px=0``)
    some covered canvas pixels are far darker than any source pixel."""
    o = canvas.rectify([_crop(0.0, 200), _crop(28.0, 200)])
    g = o.image[..., 0][o.source_index >= 0]
    assert int((g < 150).sum()) > 0


@INDEX_CENTRE
def test_mask_erosion_removes_the_dark_line(monkeypatch, index_centre):
    """With the product value ``MASK_ERODE_PX`` (4 canvas px, not the kernel support) the dark line is gone, and
    fewer pixels are covered (the border rows lost where no other tile overlaps).

    The floor of what is left depends on the sub pixel phase of the pitch 28 tile edge against the canvas grid (Lanczos
    overshoot of the white to black border, the same at erosion 4 and at erosion 8): studied convention (W / 2) 190, index
    centre 180 on these 64 px tiles (measured 2026-11-18; a sweep of the principal point from 0 to 1 px on the
    studied code gives 169 to 191 with no monotone trend, and the index centre sits on that curve). The dark line itself
    (100 without erosion, 161 to 163 at erosion 1) is far below both floors, so the test still separates the two."""
    monkeypatch.setattr(config, "PRINCIPAL_POINT_INDEX_CENTRE", index_centre)
    o0 = canvas.rectify([_crop(0.0, 200), _crop(28.0, 200)])
    o4 = canvas.rectify([_crop(0.0, 200), _crop(28.0, 200)], mask_erode_px=canvas.MASK_ERODE_PX)
    g = o4.image[..., 0][o4.source_index >= 0]
    assert canvas.MASK_ERODE_PX == 4
    assert int(o0.image[..., 0][o0.source_index >= 0].min()) < 150
    assert int(g.min()) >= (180 if index_centre else 190)
    assert (o4.source_index >= 0).sum() < (o0.source_index >= 0).sum()


def test_station_canvas_bounds_the_tile_edge_ringing_on_real_pixels(tmp_path):
    """Real pixels through the product entry point: uniform tiles of grey 200 at the product pitches, written to disk and read
    by ``station_canvas``. The dark line is gone and what stays of the kernel is bounded: from 70 and 252 without the erosion
    to 190 and 229 at 128 px; 191 and 228 at 640 px. The upper bound pins the ringing, it does not excuse it."""
    tiles = []
    for pitch in (0.0, 28.0, 55.0):
        p = tmp_path / f"p{pitch}.png"
        cv2.imwrite(str(p), np.full((128, 128, 3), 200, np.uint8))
        tiles.append((str(p), pitch))
    o = canvas.station_canvas(tiles, 0.0)[0]
    g = o.image[..., 0][o.source_index >= 0]
    assert int(g.min()) >= 185
    assert int(g.max()) <= 232


def test_mask_erosion_default_is_zero_and_keeps_the_studied_canvas():
    """The default of ``rectify`` must stay the studied behaviour: 0 and an explicit 0 give the same bytes."""
    import inspect
    assert inspect.signature(canvas.rectify).parameters["mask_erode_px"].default == 0
    crops = [_crop(0.0, 120), _crop(28.0, 200)]
    a, b = canvas.rectify(crops), canvas.rectify(crops, mask_erode_px=0)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.source_index, b.source_index)


def test_station_canvas_passes_the_product_erosion(tmp_path, monkeypatch):
    """The product chain reaches ``rectify`` through ``station_canvas``, so the fix of the dark line holds only if this call
    passes ``MASK_ERODE_PX``; a direct ``rectify`` keeps the studied default (see the default test above)."""
    path = str(tmp_path / "tile.png")
    assert cv2.imwrite(path, np.full((64, 64, 3), 120, np.uint8))
    seen = {}

    class Stop(Exception):
        pass

    def spy(crops, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(canvas, "rectify", spy)
    with pytest.raises(Stop):
        canvas.station_canvas([(path, 0.0)], 0.0)
    assert seen.get("mask_erode_px") == canvas.MASK_ERODE_PX == 4


def test_station_canvas_raises_on_a_missing_tile(tmp_path):
    with pytest.raises(FileNotFoundError):
        canvas.station_canvas([(str(tmp_path / "missing.jpg"), 0.0)], 0.0)


@INDEX_CENTRE
def test_station_canvas_returns_the_optical_axis_column(monkeypatch, tmp_path, index_centre):
    import cv2
    monkeypatch.setattr(config, "PRINCIPAL_POINT_INDEX_CENTRE", index_centre)
    c = _centre(640, index_centre)
    p = tmp_path / "t.png"
    cv2.imwrite(str(p), np.full((640, 640, 3), 100, np.uint8))
    o, uc, v0 = canvas.station_canvas([(str(p), 0.0)], 88.33)
    assert uc == pytest.approx(c - o.x_min) and v0 == pytest.approx(c - o.y_min)
    assert uc == pytest.approx(c)              # a single pitch 0 tile is its own canvas
    assert (o.v0 is None and v0 == o.v0_row) if not index_centre else (o.v0 == v0 and o.v0_row == int(v0))


@INDEX_CENTRE
def test_station_canvas_axis_column_is_where_the_tile_centre_lands(monkeypatch, tmp_path, index_centre):
    """With a pitched tile the canvas widens (x_min < 0); ``uc`` must be the column where the centre of the pitch 0
    tile lands, found here from a marker in the image, not from ``x_min``. The marker sits on the horizon, below the
    bottom (+10 deg) of the pitch 55 tile, so the winner rule cannot cover it: at a shared elevation any pitched tile
    out-resolves the pitch 0 one (sec^2(p) > 1).

    The marker centre is index 319.5 in both conventions. Studied: ``uc`` is a corner coordinate (320 - x_min), so the marker
    centroid is ``uc - 0.5``. Index centre: ``uc`` is already an index coordinate (319.5 - x_min), the centroid is ``uc``."""
    import cv2
    monkeypatch.setattr(config, "PRINCIPAL_POINT_INDEX_CENTRE", index_centre)
    half = 0.0 if index_centre else 0.5
    base = np.zeros((640, 640, 3), np.uint8)
    base[310:330, 310:330] = 255                     # pixels 310..329, centre 319.5
    p0, p1 = tmp_path / "p0.png", tmp_path / "p55.png"
    cv2.imwrite(str(p0), base)
    cv2.imwrite(str(p1), np.zeros((640, 640, 3), np.uint8))
    o, uc, v0 = canvas.station_canvas([(str(p0), 0.0), (str(p1), 55.0)], 0.0)
    assert o.x_min < 0
    # centroid in a 60 px window around the brightest pixel; the uncovered background (16) never enters it
    g = o.image[..., 0].astype(np.float64)
    r, c = np.unravel_index(int(np.argmax(g)), g.shape)
    win = g[r - 30:r + 30, c - 30:c + 30]
    ys, xs = np.mgrid[r - 30:r + 30, c - 30:c + 30]
    cx, cy = (win * xs).sum() / win.sum(), (win * ys).sum() / win.sum()
    assert cx == pytest.approx(uc - half, abs=0.25)
    assert cy == pytest.approx(v0 - half, abs=0.25)


# --------------------------------------------------------------------------------------------------------------------
# FOV 30 grid
# --------------------------------------------------------------------------------------------------------------------

def _blob_tile(yaw, pitch, half=20):
    img = np.zeros((canvas.SIZE_PX, canvas.SIZE_PX, 3), np.uint8)
    c = canvas.SIZE_PX // 2
    img[c - half:c + half, c - half:c + half] = 255
    return dict(img=img, yaw=yaw, pitch=pitch, R=canvas.tile_rotation(yaw, pitch))


def _centroid(img):
    g = img[..., 0].astype(np.float64)
    ys, xs = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    return float((g * xs).sum() / g.sum()), float((g * ys).sum() / g.sum())


def test_heading_sign_a_tile_turned_right_lands_right():
    """A tile turned right by 20 deg has its centre at reference column f tan(20), positive (heading clockwise)."""
    f = canvas.F_TILE
    x_expect = f * math.tan(math.radians(20.0))
    x0, y0, w, h = int(x_expect) - 200, -200, 400, 400
    res = canvas.render([_blob_tile(20.0, 0.0)], f, x0, y0, w, h)
    cx, cy = _centroid(res["rgb"])
    # the blob spans tile pixels 300..339, centre 319.5, i.e. half a pixel left of the principal point
    assert x0 + cx == pytest.approx(x_expect - 0.5, abs=1.5)
    assert y0 + cy == pytest.approx(-0.5, abs=0.5)


def test_a_tile_pitched_up_lands_above_the_horizon():
    f = canvas.F_TILE
    y_expect = -f * math.tan(math.radians(10.0))
    res = canvas.render([_blob_tile(0.0, 10.0)], f, -200, int(y_expect) - 200, 400, 400)
    _cx, cy = _centroid(res["rgb"])
    assert int(y_expect) - 200 + cy == pytest.approx(y_expect - 0.5, abs=1.5)


def test_watermark_rows_are_a_last_resort():
    """Tile B (pitch 10) covers elevation -4,4 deg with its bottom logo rows, where tile A (pitch 0) covers it in its
    interior. Without the penalty B carries more source pixels there and would win; with it A wins."""
    f = canvas.F_TILE
    a = dict(img=np.full((640, 640, 3), 50, np.uint8), R=canvas.tile_rotation(0.0, 0.0))
    b = dict(img=np.full((640, 640, 3), 200, np.uint8), R=canvas.tile_rotation(0.0, 10.0))
    row_b = 626.0                                            # inside B's last WM_ROWS rows
    elev = 10.0 + math.degrees(math.atan((320.0 - row_b) / f))
    y_ref = -f * math.tan(math.radians(elev))
    res = canvas.render([a, b], f, -5, int(round(y_ref)) - 2, 10, 5)
    assert (res["win"][2] == 0).all()
    old = canvas.WM_PENALTY
    try:
        canvas.WM_PENALTY = 1.0
        res2 = canvas.render([a, b], f, -5, int(round(y_ref)) - 2, 10, 5)
    finally:
        canvas.WM_PENALTY = old
    assert (res2["win"][2] == 1).all()


def test_more_than_127_tiles_is_refused():
    with pytest.raises(ValueError):
        canvas.render([{}] * 128, 320.0, 0, 0, 4, 4)


def test_strips_do_not_change_the_canvas():
    """The canvas is built in strips of ``STRIP`` rows to bound memory; the strip size must not change one pixel."""
    tiles = [_blob_tile(0.0, 0.0, half=200), _blob_tile(0.0, 20.0, half=200)]
    full = canvas.render(tiles, 320.0, -150, -200, 300, 300)
    old = canvas.STRIP
    try:
        canvas.STRIP = 37
        cut = canvas.render(tiles, 320.0, -150, -200, 300, 300)
    finally:
        canvas.STRIP = old
    for k in ("rgb", "win", "dens"):
        assert np.array_equal(full[k], cut[k]), k


def test_no_tile_means_no_winner():
    res = canvas.render([_blob_tile(0.0, 0.0)], 320.0, 5000, 5000, 4, 4)
    assert (res["win"] == -1).all() and (res["dens"] == 0).all()


def test_rotation_to_the_station_frame_wraps_the_heading():
    t = [dict(yaw=0.0, pitch=5.0)]
    r = canvas.rotated_to_station(t, 359.0, 1.0)[0]["R"]
    assert np.allclose(r, canvas.tile_rotation(-2.0, 5.0))
    r = canvas.rotated_to_station(t, 1.0, 359.0)[0]["R"]
    assert np.allclose(r, canvas.tile_rotation(2.0, 5.0))
    r = canvas.rotated_to_station(t, 0.0, 180.0)[0]["R"]
    assert np.allclose(r, canvas.tile_rotation(-180.0, 5.0))


def test_main_window_at_focal_320_is_the_plain_render():
    tiles = [_blob_tile(0.0, 0.0)]
    win = (-60, 60, -40, 40)
    img, ok = canvas.main_window(tiles, 90.0, 90.0, win)
    res = canvas.render(canvas.rotated_to_station(tiles, 90.0, 90.0), 320.0, -60, -40, 120, 80)
    assert np.array_equal(img, res["rgb"]) and np.array_equal(ok, res["win"] >= 0)


def test_display_window_shows_the_same_place_as_main_window():
    """Native index i of the display window must sit where index (i + 0.5) / s - 0.5 of the focal 320 window sits: the
    blob centroid of the two windows agrees under that map (the half pixel origin of ``_window_render``)."""
    tiles = [_blob_tile(3.0, 2.0, half=60)]
    win = (-60, 60, -50, 50)
    m, _ = canvas.main_window(tiles, 0.0, 0.0, win)
    d, _ = canvas.display_window(tiles, 0.0, 0.0, win)
    s = canvas.F_TILE / canvas.CHAIN_CANVAS_FOCAL
    assert d.shape[:2] == (int(round(100 * s)), int(round(120 * s)))
    mx, my = _centroid(m)
    dx, dy = _centroid(d)
    assert (dx + 0.5) / s - 0.5 == pytest.approx(mx, abs=0.25)
    assert (dy + 0.5) / s - 0.5 == pytest.approx(my, abs=0.25)


def test_pitch_above_the_cap_prints_the_fallback_alert(capsys):
    o = canvas.rectify([_crop(0.0, 50), _crop(canvas.PITCH_CAP_DEG + 1.0, 120)])
    assert "[FALLBACK ALERT]" in capsys.readouterr().err
    assert any(n.startswith("[FALLBACK ALERT]") for n in o.notes)


def _logo_cell(order):
    """Tile at pitch 28 (grey 200) and tile at pitch 0 (grey 50), both 640 px at FOV 90. Canvas cell of row 630, column 320 of the pitch 28
    tile: inside its logo rows, inside the pitch 0 tile too, and the pitch 28 tile carries more source pixels there. ``order`` gives the
    list order of the two crops, so the assertion cannot depend on which tile is written first."""
    clean = canvas.Crop(image=np.full((640, 640, 3), 50, np.uint8), pitch_deg=0.0, name="clean")
    logo = canvas.Crop(image=np.full((640, 640, 3), 200, np.uint8), pitch_deg=28.0, name="logo")
    return ([clean, logo], 0, 1) if order == "clean first" else ([logo, clean], 1, 0)


def _cell_of(o, i_logo):
    q = np.array(o.per_crop[i_logo]["homography"]) @ np.array([320.0, 630.0, 1.0])
    return int(round(q[1] / q[2])) - o.y_min, int(round(q[0] / q[2])) - o.x_min


@pytest.mark.parametrize("order", ["clean first", "logo first"])
def test_logo_pixel_never_beats_a_clean_sample(order):
    crops, i_clean, i_logo = _logo_cell(order)
    studied = canvas.rectify(crops)
    r, c = _cell_of(studied, i_logo)
    assert studied.source_index[r, c] == i_logo        # the defect: more source pixels, so the logo row wins
    fixed = canvas.rectify(crops, wm_penalty=canvas.WM_PENALTY)
    assert fixed.source_index[r, c] == i_clean
    assert tuple(fixed.image[r, c]) == (50, 50, 50)


def test_logo_row_stays_where_no_other_tile_covers():
    one = canvas.Crop(image=np.full((640, 640, 3), 200, np.uint8), pitch_deg=28.0, name="logo")
    o = canvas.rectify([one], wm_penalty=canvas.WM_PENALTY)
    r, c = _cell_of(o, 0)
    assert o.source_index[r, c] == 0


def test_default_keeps_the_studied_bytes_and_station_canvas_passes_the_penalty(tmp_path):
    crops, _, i_logo = _logo_cell("clean first")
    assert canvas.logo_weight(np.eye(3), 640, 640, (640, 640), 1.0) == 1.0
    tiles = []
    for c in crops:
        name = str(tmp_path / (c.name + ".png"))
        cv2.imwrite(name, c.image)
        tiles.append((name, c.pitch_deg))
    o = canvas.station_canvas(tiles, 0.0)[0]
    r, c = _cell_of(o, i_logo)
    assert o.source_index[r, c] == 0


@pytest.mark.parametrize("row,marked", [(611, False), (612, True), (639, True)])
def test_logo_weight_marks_the_rows_render_flags(row, marked):
    """A row by row map of a 640 px tile onto itself, so a canvas row is a source row: 612 is the first row of ``render.WM_EDGE_ROW`` 611,5."""
    w = canvas.logo_weight(np.eye(3), 640, 640, (640, 640), 0.5)
    assert bool(w[row, 10] == 0.5) is marked
