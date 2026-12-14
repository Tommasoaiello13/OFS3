"""Synthetic tests of ``ofs3.orthophoto.warp``: no Street View image, no cadastral value.

Each test states the property it checks and the truth it checks it against: the expected value is written from the
similarity ``x_n = a x_m + b``, ``y_n = a y_m + c`` in the test, never taken from the helper under test. The bit
equivalence against the studied implementation on real canvases is a separate script, because it needs the dataset.
"""
import inspect
import os
import sys

import cv2
import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import warp as wp  # noqa: E402

A, B, C = 0.97, 160.0, -3.0
UC, V0 = 200.0, 150.0
H, W = 300, 400


def _ramp(axis):
    """Float32 canvas whose value is its column (axis 1) or its row (axis 0), slope 1 per px."""
    return np.tile(np.arange(W, dtype=np.float32), (H, 1)) if axis == 1 else \
        np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))


# ---------------------------------------------------------------------------------------------------------------------
# The inverse map
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("axis", [0, 1])
def test_each_window_pixel_reads_the_canvas_where_the_similarity_sends_it(axis):
    """Window pixel (i, j) at X = x0 + j, Y = y0 + i must carry the canvas value at col = a X + b + uc (axis 1) or
    row = a Y + c + v0 (axis 0). OpenCV quantises the sampling position to 1/32 px (INTER_BITS = 5), so a bilinear
    sample of a linear ramp is exact within half of that step, 1/64 px."""
    x0, x1, y0, y1 = -150, -60, -100, 100
    out, ok = wp.warp_to_main(_ramp(axis), np.ones((H, W), bool), A, B, C, UC, V0, x0, x1, y0, y1)
    jj, ii = np.meshgrid(np.arange(x1 - x0), np.arange(y1 - y0))
    want = A * (x0 + jj) + B + UC if axis == 1 else A * (y0 + ii) + C + V0
    inside = ok & (want >= 1) & (want <= (W if axis == 1 else H) - 2)
    assert inside.sum() > 1000
    assert np.abs(out[inside] - want[inside]).max() <= 1.0 / 64.0 + 1e-6


def test_a_white_square_lands_at_the_inverse_similarity():
    """A 21 x 21 square at canvas point (xc, yc) must appear at ((xc - b) / a, (yc - c) / a) in the main frame (the
    centroid within 0.5 px), the check of the studied module's synthetic control."""
    x0, x1, y0, y1 = -400, 80, -170, 170
    xc, yc = 40.0, -60.0
    sq = np.zeros((H, W), np.float32)
    r, q = int(yc + V0), int(xc + UC)
    sq[r - 10:r + 11, q - 10:q + 11] = 1.0
    out, _ = wp.warp_to_main(sq, np.ones((H, W), bool), A, B, C, UC, V0, x0, x1, y0, y1)
    ii, jj = np.mgrid[0:out.shape[0], 0:out.shape[1]]
    s = float(out.sum())
    cx, cy = x0 + float((jj * out).sum() / s), y0 + float((ii * out).sum() / s)
    assert np.hypot(cx - (xc - B) / A, cy - (yc - C) / A) <= 0.5


def test_forward_then_inverse_pose_returns_the_ramp():
    """Through (a, b, c) and back through (1/a, -b/a, -c/a) the interior of the ramp comes back within 0.5 px."""
    x0, x1, y0, y1 = -400, 80, -170, 170
    ramp = _ramp(1)
    fwd, ok = wp.warp_to_main(ramp, np.ones((H, W), bool), A, B, C, UC, V0, x0, x1, y0, y1)
    back, ok_back = wp.warp_to_main(fwd, ok, 1.0 / A, -B / A, -C / A, -x0, -y0, -UC, W - UC, -V0, H - V0)
    m = 3
    inner = ok_back[m:-m, m:-m]
    assert inner.sum() > 10000
    assert np.abs(back[m:-m, m:-m] - ramp[m:-m, m:-m])[inner].max() <= 0.5


def test_identity_pose_is_the_plain_crop_of_the_canvas():
    """Main has the identity pose: its window is the canvas rows v0 + y0 .. v0 + y1 and columns uc + x0 .. uc + x1,
    byte for byte, for an integer uc and v0."""
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    x0, x1, y0, y1 = -120, 90, -80, 60
    out, ok = wp.warp_to_main(img, np.ones((H, W), bool), 1.0, 0.0, 0.0, UC, V0, x0, x1, y0, y1)
    crop = img[int(V0 + y0):int(V0 + y1), int(UC + x0):int(UC + x1)]
    assert np.array_equal(out, crop) and ok.all()


def test_validity_is_resampled_by_nearest_neighbour_and_outside_is_zero():
    """A validity mask with a hard edge stays a hard edge (nearest neighbour, never a blend), and window pixels mapped
    outside the canvas are invalid with image value 0."""
    img = np.full((H, W, 3), 200, np.uint8)
    valid = np.zeros((H, W), bool)
    valid[:, :W // 2] = True
    out, ok = wp.warp_to_main(img, valid, 1.0, 0.5, 0.0, UC, V0, -300, 300, -50, 50)
    edge = W // 2 - UC - 0.5            # window x where the source column crosses the edge
    X = -300 + np.arange(600)
    assert ok.dtype == bool
    assert ok[:, (X < edge - 1) & (X >= -UC)].all() and not ok[:, X > edge + 1].any()
    far = X + 0.5 + UC > W + 1          # mapped beyond the canvas and its bilinear neighbour
    assert (out[:, far] == 0).all() and not ok[:, far].any()


# ---------------------------------------------------------------------------------------------------------------------
# Feet, window, stations
# ---------------------------------------------------------------------------------------------------------------------

def test_feet_are_where_each_optical_axis_lands():
    """The foot of a station is the main frame column X with x_n = a X + b = 0, i.e. -b / a; main is the identity."""
    fits = {"minus_t": dict(a=0.966, b=-217.6, c=-1.2), "plus_t": dict(a=1.0692, b=313.2, c=2.0)}
    poses, feet = wp.poses_and_feet(fits, ["main", "minus_t", "plus_t"])
    assert poses["main"] == dict(a=1.0, b=0.0, c=0.0)
    for k, r in enumerate(["minus_t", "plus_t"], start=1):
        assert poses[r]["a"] * feet[k] + poses[r]["b"] == pytest.approx(0.0, abs=1e-9)
    assert feet[0] == 0.0


def test_window_columns_reach_F_beyond_the_outer_feet_and_rows_widen_by_ten_percent():
    """Columns: floor(min foot - 320), ceil(max foot + 320). Rows: the band widened by 10 % of its height each side."""
    x0, x1, y0, y1 = wp.window_of(np.array([0.0, 225.3, -292.9]), -432.8, 60.8)
    assert (x0, x1) == (int(np.floor(-292.9 - 320.0)), int(np.ceil(225.3 + 320.0)))
    band = 60.8 + 432.8
    assert (y0, y1) == (int(np.floor(-432.8 - 0.1 * band)), int(np.ceil(60.8 + 0.1 * band)))


def test_warp_all_keeps_the_order_of_names_and_holds_one_canvas_at_a_time(monkeypatch):
    """The windows come back in the order of ``names``, each from its own tiles and pose, and no two canvases are
    alive together (a canvas is released before the next one is built)."""
    alive, peak, seen = [0], [0], []

    class _O:
        def __init__(self, tag):
            self.image = np.full((H, W, 3), tag, np.uint8)
            self.source_index = np.zeros((H, W), np.int32)
            alive[0] += 1
            peak[0] = max(peak[0], alive[0])

        def __del__(self):
            alive[0] -= 1

    def fake_canvas(tiles, heading):
        seen.append(tiles[0][0])
        return _O(int(tiles[0][0])), UC, V0

    monkeypatch.setattr(wp, "station_canvas", fake_canvas)
    tiles = {"main": [("10", 0)], "minus_t": [("20", 0)], "plus_t": [("30", 0)]}
    poses = {"main": wp.IDENTITY, "minus_t": dict(a=1.0, b=5.0, c=0.0), "plus_t": dict(a=1.0, b=-5.0, c=0.0)}
    out = wp.warp_all(tiles, 0.0, poses, ["main", "plus_t", "minus_t"], (-50, 50, -40, 40))
    assert seen == ["10", "30", "20"]
    assert [int(img[10, 10, 0]) for img, _ in out] == [10, 30, 20]
    assert peak[0] == 1


def test_narrow_main_replaces_only_the_main_window(monkeypatch):
    """The FOV 30 render replaces window 0 (main, identity pose) and leaves every neighbour window untouched."""
    sentinel = (np.zeros((2, 2, 3), np.uint8), np.ones((2, 2), bool))
    monkeypatch.setattr(wp, "main_window", lambda *a, **k: sentinel)
    warped = [("m", "mv"), ("n1", "v1"), ("n2", "v2")]
    out = wp.with_narrow_main(warped, ["main", "minus_t", "plus_t"], [], 0.0, 0.0, (0, 2, 0, 2))
    assert out[0] is sentinel and out[1:] == warped[1:] and warped[0] == ("m", "mv")
    with pytest.raises(ValueError):
        wp.with_narrow_main(warped, ["minus_t", "main"], [], 0.0, 0.0, (0, 2, 0, 2))


def _stage_fakes(monkeypatch, kept, d_main=12.5):
    """Stand ins for the canvas, the features, the registration and the warp of ``warp.stage``; they record what stage
    hands them and count the canvases alive."""
    calls = dict(rows=[], reg=None, warp=None, alive=0, peak=0)

    class _C:
        def __init__(self):
            calls["alive"] += 1
            calls["peak"] = max(calls["peak"], calls["alive"])

        def __del__(self):
            calls["alive"] -= 1

    def fake_canvas(tiles, heading):
        return _C(), UC, V0

    def fake_features(cv, rows):
        calls["rows"].append(tuple(rows))
        return (np.zeros((3, 2)), np.zeros((3, 128), np.float32))

    sides = {"minus_t": dict(used="wall", wall=dict(a=np.float64(1.1), b=-220.0, c=3.0, P=np.ones((4, 2)))),
             "plus_t": dict(used="wall", wall=dict(a=0.9, b=180.0, c=-2.0, P=np.ones((4, 2))))}

    def fake_register(feats, stations, heading):
        calls["reg"] = (sorted(feats), stations, heading)
        return dict(sides=sides, kept=list(kept), rejected=[], d_main_m=d_main if kept else None)

    def fake_warp_all(tiles, heading, poses, names, win, log=None):
        calls["warp"] = (names, poses, win)
        return [(np.zeros((2, 2, 3), np.uint8), np.ones((2, 2), bool)) for _ in names]

    monkeypatch.setattr(wp, "station_canvas", fake_canvas)
    monkeypatch.setattr(wp.register, "features", fake_features)
    monkeypatch.setattr(wp.register, "register_station", fake_register)
    monkeypatch.setattr(wp, "warp_all", fake_warp_all)
    tiles = {"main": [("m.jpg", 0.0)], "plus_t": [("p.jpg", 0.0)], "minus_t": [("n.jpg", 0.0)]}
    stations = {r: dict(lat=48.0, lon=2.0) for r in tiles}
    return calls, tiles, stations


def test_stage_reads_features_on_the_given_rows_and_builds_the_window_from_the_registered_poses(monkeypatch):
    """Default feature rows are ``register.WINDOW_ROWS``; poses and feet follow the kept sides in ``NEIGHBOURS`` order;
    a callable band receives the registered image distance, ``F / d`` and the window columns; the window is ``window_of``
    of those feet;
    one canvas alive at a time; arrays are dropped from the JSON record and named."""
    calls, tiles, stations = _stage_fakes(monkeypatch, kept=["plus_t", "minus_t"])
    got = {}

    def band(d_img, ppm, cols):
        got["args"] = (d_img, ppm, cols)
        return -10.0 * ppm, 2.5 * ppm

    rec, arr = wp.stage(tiles, 30.0, stations, band)
    assert calls["rows"] == [tuple(wp.register.WINDOW_ROWS)] * 3
    assert calls["peak"] == 1
    assert calls["reg"] == (["main", "minus_t", "plus_t"], stations, 30.0)
    assert arr["names"] == ["main", "minus_t", "plus_t"] == calls["warp"][0]
    feet = [0.0, 220.0 / 1.1, -180.0 / 0.9]
    assert got["args"] == (12.5, wp.F / 12.5, wp.window_of(feet, 0.0, 0.0)[:2])
    np.testing.assert_allclose(arr["feet"], feet)
    assert tuple(arr["window"]) == wp.window_of(feet, -10.0 * wp.F / 12.5, 2.5 * wp.F / 12.5) == calls["warp"][2]
    assert rec["status"] == "OK" and rec["main_source"] == "fov90" and rec["feature_rows_source"] == "register.WINDOW_ROWS"
    assert rec["registration"]["sides"]["minus_t"]["wall"]["_dropped"] == ["P"]
    assert type(rec["registration"]["sides"]["minus_t"]["wall"]["a"]) is float
    rec2, _ = wp.stage(tiles, 30.0, stations, (-400.0, 50.0), feature_rows=(-1000, 0))
    assert calls["rows"][-1] == (-1000, 0) and rec2["feature_rows_source"] == "given" and rec2["row_band_source"] == "given"


def test_stage_stops_with_no_neighbour_and_returns_no_arrays(monkeypatch):
    """No kept side: status NO NEIGHBOUR, no arrays, no warp."""
    calls, tiles, stations = _stage_fakes(monkeypatch, kept=[])
    rec, arr = wp.stage(tiles, 0.0, stations, (-400.0, 50.0))
    assert arr is None and rec["status"] == "NO NEIGHBOUR" and calls["warp"] is None
    with pytest.raises(ValueError):
        wp.stage(tiles, 0.0, stations, (-400.0, 50.0), tiles30=[("x", 0.0)])


def test_no_public_function_takes_a_cadastral_argument():
    """No distance, eaves height, camera height, footprint or survey argument in any public function."""
    banned = {"d", "d_m", "d_reg", "he", "He", "h", "s_m", "st", "registry", "camera_height"}
    for name, fn in inspect.getmembers(wp, inspect.isfunction):
        if fn.__module__ == wp.__name__ and not name.startswith("_"):
            assert not banned & set(inspect.signature(fn).parameters), name


def test_the_warp_uses_opencv_inverse_maps_with_the_documented_flags(monkeypatch):
    """The image is sampled bilinearly and the validity by nearest neighbour, both as inverse maps with border 0."""
    calls = []
    real = cv2.warpAffine

    def spy(src, M, size, flags=0, borderValue=None):
        calls.append((flags, borderValue))
        return real(src, M, size, flags=flags, borderValue=borderValue)

    monkeypatch.setattr(wp.cv2, "warpAffine", spy)
    wp.warp_to_main(np.zeros((H, W, 3), np.uint8), np.ones((H, W), bool), 1.0, 0.0, 0.0, UC, V0, 0, 10, 0, 10)
    assert calls == [(cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, 0), (cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, 0)]


def _spy_kernels(monkeypatch):
    """The ``flags`` of every ``cv2.warpAffine`` call, in order."""
    calls = []
    real = cv2.warpAffine

    def spy(src, M, size, flags=0, borderValue=None):
        calls.append(flags)
        return real(src, M, size, flags=flags, borderValue=borderValue)

    monkeypatch.setattr(wp.cv2, "warpAffine", spy)
    return calls


def test_warp_station_resamples_the_image_by_the_image_kernel_and_the_validity_by_nearest(monkeypatch):
    """By spy: on an identity pose LANCZOS4 and bilinear give the same bytes, so no value test sees the kernel."""
    img, mask = np.full((20, 20, 3), 50, np.uint8), np.ones((20, 20), bool)
    _flag_stubs(monkeypatch, img, mask)
    calls = _spy_kernels(monkeypatch)
    wp.warp_station([], 0.0, wp.IDENTITY, (0, 20, 0, 20))
    assert wp.IMAGE_INTERPOLATION == cv2.INTER_LANCZOS4
    assert calls == [cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP]


def test_warp_with_flags_gives_the_image_kernel_to_the_image_and_keeps_the_flags_bilinear(monkeypatch):
    """A flag warped by a ringing kernel would change which pixels are flagged; the image and the flag calls differ."""
    img, mask = np.full((20, 20, 3), 50, np.uint8), np.ones((20, 20), bool)
    _flag_stubs(monkeypatch, img, mask)
    calls = _spy_kernels(monkeypatch)
    wp.warp_with_flags([], 0.0, wp.IDENTITY, (0, 20, 0, 20), lambda o: np.zeros((20, 20), np.uint8))
    near = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
    assert calls == [cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, near, cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, near]


def test_pose_on_plane_is_exact_on_the_own_plane_and_follows_the_plane_model():
    """At the own depth the fitted pose comes back unchanged; at another depth a and b follow a = Z/(Z-fwd), b = F ds/(Z-fwd)."""
    F, ds, fwd, z0 = 320.0, -10.0, 0.3, 7.72
    pose = dict(a=z0 / (z0 - fwd), b=F * ds / (z0 - fwd), c=6.0)
    assert wp.pose_on_plane(pose, z0, z0) == pose
    p = wp.pose_on_plane(pose, z0, 16.55)
    assert abs(p["a"] - 16.55 / (16.55 - fwd)) < 1e-12 and abs(p["b"] - F * ds / (16.55 - fwd)) < 1e-9 and p["c"] == 6.0
    import pytest
    with pytest.raises(ValueError):
        wp.pose_on_plane(dict(a=2.0, b=1.0, c=0.0), 4.0, 1.0)


def test_resample_on_plane_is_the_identity_on_the_same_pose_and_shifts_with_b():
    f = np.arange(20 * 30, dtype=np.int32).reshape(20, 30)
    pose = dict(a=1.0, b=-5.0, c=0.0)
    assert (wp.resample_on_plane(f, pose, pose, -10, -4) == f).all()
    g = wp.resample_on_plane(f, pose, dict(a=1.0, b=-2.0, c=0.0), -10, -4)
    assert (g[:, :27] == f[:, 3:]).all() and (g[:, 27:] == 0).all()


def test_resample_on_plane_divides_by_the_own_scale_rounds_to_nearest_and_fills():
    """Own scale 2 with new scale 1 halves the coordinates on both axes: cell (3, 3) reads ``rint(1.5) = 2``, which a
    floor would read as 1 and a missing scale on rows as 3. Cells carried outside the window get ``fill``."""
    f = np.arange(30 * 40, dtype=np.int32).reshape(30, 40)
    g = wp.resample_on_plane(f, dict(a=2.0, b=0.0, c=0.0), dict(a=1.0, b=0.0, c=0.0), 0, 0)
    assert g[3, 3] == f[2, 2]
    g = wp.resample_on_plane(f, dict(a=1.0, b=0.0, c=0.0), dict(a=1.0, b=5.0, c=0.0), 0, 0, fill=-7)
    assert (g[:, 35:] == -7).all() and (g[:, :35] == f[:, 5:]).all()


def test_stage_names_the_callable_band_and_warps_only_the_kept_sides(monkeypatch):
    """A callable band is recorded as such; a side register did not keep gets no pose and no warp."""
    calls, tiles, stations = _stage_fakes(monkeypatch, kept=["plus_t"])
    rec, arr = wp.stage(tiles, 30.0, stations, lambda d, ppm, cols: (-400.0, 50.0))
    assert rec["row_band_source"] == "callable"
    assert arr["names"] == ["main", "plus_t"] == calls["warp"][0] and sorted(arr["poses"]) == ["main", "plus_t"]


def test_stage_with_fov30_swaps_the_main_window_and_keeps_the_fov90_one(monkeypatch):
    """With ``tiles30`` the first window is the FOV 30 one, the FOV 90 main is returned beside it, the record says so."""
    calls, tiles, stations = _stage_fakes(monkeypatch, kept=["plus_t"])
    narrow = (np.ones((2, 2, 3), np.uint8), np.ones((2, 2), bool))
    monkeypatch.setattr(wp, "main_window", lambda t30, ref, heading, win: narrow)
    rec, arr = wp.stage(tiles, 30.0, stations, (-400.0, 50.0), tiles30=[("x", 0.0)], heading_ref30=31.0)
    assert rec["main_source"] == "fov30"
    assert arr["warped"][0] is narrow
    assert arr["warped90_main"] is not None and (arr["warped90_main"][0] == 0).all()
    assert len(arr["warped"]) == 2 and arr["warped"][1] is not narrow


# ---------------------------------------------------------------------------------------------------------------------
# The planar stage of the composition.
# ---------------------------------------------------------------------------------------------------------------------
def test_to_window_reads_the_field_through_the_pose_and_fills_zero():
    """With a 2, b 3, c -1, centre (10, 5): window cell (0, 0) at x0 2, y0 4 reads canvas column 2 * 2 + 3 + 10 = 17, row
    2 * 4 - 1 + 5 = 12; the last columns fall off the canvas."""
    f = np.arange(1, 40 * 60 + 1, dtype=np.int32).reshape(40, 60)
    g = wp.to_window(f, dict(a=2.0, b=3.0, c=-1.0), 10, 5, (2, 32, 4, 12))
    assert g.shape == (8, 30) and g.dtype == np.int32
    assert g[0, 0] == f[12, 17] and g[1, 3] == f[14, 23]
    assert g[0, 29] == 0


def _flag_stubs(monkeypatch, img, mask):
    class O:
        image = img
        source_index = np.where(mask, 0, -1)
    monkeypatch.setattr(wp, "station_canvas", lambda t, h: (O(), 0.0, 0.0))
    return O


def test_warp_with_flags_carries_the_flags_with_the_same_warp_and_keeps_them_inside_valid(monkeypatch):
    img = np.full((20, 20, 3), 50, np.uint8)
    mask = np.ones((20, 20), bool)
    mask[:, 15:] = False
    _flag_stubs(monkeypatch, img, mask)
    flag = np.zeros((20, 20), np.uint8)
    flag[5:8, :] = 255
    im, ok, wm = wp.warp_with_flags([], 0.0, wp.IDENTITY, (0, 20, 0, 20), lambda o: flag)
    assert (ok == mask).all() and (wm == ((flag > 0) & mask)).all() and (im[ok] == 50).all()


def test_draw_neighbour_takes_an_instance_to_the_plane_that_scores_and_the_rest_stays(monkeypatch):
    """Two planes, own 0. Instance 1 scores 0.9 on plane 1 against 0.3 on plane 0; instance 2 scores the same on both. The
    drawing reads plane 1 on instance 1 only, and its labels follow."""
    H_, W_ = 120, 200
    win = (0, W_, 0, H_)
    planes = [10.0, 20.0]
    canvas = np.zeros((H_, W_), np.int32)
    canvas[:, 20:90] = 1
    canvas[:, 110:180] = 2
    imgs = {1.0: np.full((H_, W_, 3), 10, np.uint8), 0.5: np.full((H_, W_, 3), 200, np.uint8)}

    def fake_warp(tiles, heading, p, w, flags):
        return imgs[p["a"]].copy(), np.ones((H_, W_), bool), np.zeros((H_, W_), bool)

    def fake_score(gm, clear, img, ok, params=None):
        plane1 = int(img[0, 0, 0]) == 200
        z = np.full((H_, W_), 0.5)
        z[:, 20:90] = 0.9 if plane1 else 0.3
        return z, None, np.ones((H_, W_), bool), None, None

    monkeypatch.setattr(wp, "warp_with_flags", fake_warp)
    monkeypatch.setattr(wp, "pose_on_plane", lambda pose, z0, z: dict(a=1.0 if z == z0 else 0.5, b=0.0, c=0.0))
    monkeypatch.setattr(wp, "to_window", lambda f, p, uc, v0, w: canvas)
    monkeypatch.setattr(wp, "resample_on_plane", lambda f, p0, p1, x0, y0: np.full(f.shape, 7, f.dtype))
    monkeypatch.setattr(wp.owner, "score_draw", fake_score)
    labels = np.zeros((H_, W_), np.int16)
    f, rec = wp.draw_neighbour([], 0.0, dict(a=1.0, b=0.0, c=0.0), 10.0, planes, labels, (canvas, 0, 0), lambda im: im, lambda o: None,
                               None, None, win)
    assert rec["own_plane"] == 0 and rec["instance_planes"][1]["plane"] == 1 and rec["instance_planes"][2]["plane"] == 0
    assert (f["img"][:, 50, 0] == 200).all() and (f["img"][:, 150, 0] == 10).all() and (f["img"][:, 5, 0] == 10).all()
    assert (f["labels"][:, 50] == 7).all() and (f["labels"][:, 150] == 0).all()
    assert (f["z"][:, 50] == 0.9).all() and (f["z"][:, 150] == 0.5).all()
    assert (f["own_img"] == 10).all()


def test_draw_neighbour_without_a_plane_depth_stays_on_its_pose(monkeypatch, capsys):
    H_, W_ = 40, 60
    seen = []

    def fake_warp(tiles, heading, p, w, flags):
        seen.append(p)
        return np.zeros((H_, W_, 3), np.uint8), np.ones((H_, W_), bool), np.zeros((H_, W_), bool)

    monkeypatch.setattr(wp, "warp_with_flags", fake_warp)
    monkeypatch.setattr(wp, "to_window", lambda f, p, uc, v0, w: np.zeros((H_, W_), np.int32))
    pose = dict(a=1.1, b=2.0, c=3.0)
    gm = np.zeros((H_, W_))
    f, rec = wp.draw_neighbour([], 0.0, pose, None, [10.0, 20.0], np.zeros((H_, W_), np.int16), (np.zeros((H_, W_)), 0, 0),
                               lambda im: im, lambda o: None, gm, np.ones((H_, W_), bool), (0, W_, 0, H_))
    assert seen == [pose] and rec["own_plane"] == 0 and rec["poses"] == [pose]
    assert "[FALLBACK ALERT]" in capsys.readouterr().err


def _instance_fakes(monkeypatch, labs, source):
    """Two identity tiles with labels ``labs`` and the winner map ``source``, on a canvas of the tile size."""
    h, w = source.shape

    class O:
        source_index = source
        x_min, y_min = 0, 0
        per_crop = [dict(name="a.jpg", homography=np.eye(3).tolist()), dict(name="b.jpg", homography=np.eye(3).tolist())]

    monkeypatch.setattr(wp, "station_canvas", lambda t, hd: (O(), 7.0, 9.0))
    tiles = [("x/a.jpg", 0.0), ("x/b.jpg", 30.0)]
    return tiles, lambda p, pitch: labs[0 if p.endswith("a.jpg") else 1]


def test_station_instances_links_tiles_by_iou_at_the_limit_and_keeps_others_apart(monkeypatch):
    """Instance 1 of tile a and 2 of tile b overlap exactly, one id on the canvas. Instance 3 of tile b overlaps nothing."""
    h, w = 30, 40
    a, b = np.zeros((h, w), np.int32), np.zeros((h, w), np.int32)
    a[5:15, 5:15] = 1
    b[5:15, 5:15] = 2
    b[20:25, 20:30] = 3
    src = np.zeros((h, w), np.int32)
    src[:, 10:] = 1
    tiles, fn = _instance_fakes(monkeypatch, [a, b], src)
    comp, uc, v0, rec = wp.station_instances(tiles, 0.0, fn)
    assert uc == 7.0 and v0 == 9.0 and rec["instances"] == 2 and rec["tiles"] == 2 and len(rec["links"]) == 1
    assert comp[10, 7] == comp[10, 12] > 0
    assert comp[22, 25] > 0 and comp[22, 25] != comp[10, 7]
    assert set(np.unique(comp)) == {0, 1, 2}


def test_station_instances_does_not_link_under_the_iou_limit(monkeypatch):
    """IoU 1/3: same place, half the instance."""
    h, w = 30, 40
    a, b = np.zeros((h, w), np.int32), np.zeros((h, w), np.int32)
    a[5:15, 5:15] = 1
    b[5:15, 5:10] = 1
    b[5:15, 15:20] = 1
    src = np.zeros((h, w), np.int32)
    src[:, 10:] = 1
    tiles, fn = _instance_fakes(monkeypatch, [a, b], src)
    comp, _, _, rec = wp.station_instances(tiles, 0.0, fn)
    assert rec["links"] == [] and rec["instances"] == 2
    assert comp[10, 7] != comp[10, 17] and comp[10, 7] > 0 and comp[10, 17] > 0


def test_draw_neighbour_scores_the_gained_draw_on_clear_unflagged_cells_and_resamples_labels_for_other_planes(monkeypatch):
    """Own plane is the second depth here. The score sees the gain, the mask without watermark and occluder cells, and on
    the other plane the resampled labels; the own plane reads the labels as given."""
    H_, W_ = 20, 30
    seen = []

    def fake_warp(tiles, heading, p, w, flags):
        wm = np.zeros((H_, W_), bool)
        wm[0, 0] = True
        return np.full((H_, W_, 3), 10, np.uint8), np.ones((H_, W_), bool), wm

    def fake_score(gm, clear, img, ok, params=None):
        seen.append((int(img[1, 1, 0]), ok.copy()))
        return np.zeros((H_, W_)), None, np.zeros((H_, W_), bool), None, None

    labels = np.zeros((H_, W_), np.int16)
    labels[2, 2] = wp.owner.OCC_IDS[0]
    resampled = np.zeros((H_, W_), np.int16)
    resampled[3, 3] = wp.owner.OCC_IDS[0]
    monkeypatch.setattr(wp, "warp_with_flags", fake_warp)
    monkeypatch.setattr(wp, "pose_on_plane", lambda pose, z0, z: dict(a=z / z0, b=0.0, c=0.0))
    monkeypatch.setattr(wp, "to_window", lambda f, p, uc, v0, w: np.zeros((H_, W_), np.int32))
    monkeypatch.setattr(wp, "resample_on_plane", lambda f, p0, p1, x0, y0: resampled)
    monkeypatch.setattr(wp.owner, "score_draw", fake_score)
    f, rec = wp.draw_neighbour([], 0.0, dict(a=1.0, b=0.0, c=0.0), 20.0, [10.0, 20.0], labels, (None, 0, 0), lambda im: im * 2,
                               lambda o: None, None, None, (0, W_, 0, H_))
    assert rec["own_plane"] == 1 and len(seen) == 2 and seen[0][0] == 20
    assert not seen[0][1][0, 0] and not seen[1][1][0, 0]
    assert seen[0][1][2, 2] and not seen[0][1][3, 3]
    assert not seen[1][1][2, 2] and seen[1][1][3, 3]


def test_station_instances_applies_the_canvas_shift_and_links_at_exactly_the_limit(monkeypatch):
    """A canvas shifted by x_min 5, y_min -2 moves the tile ids by -5 columns and +2 rows. IoU exactly 0.5 links."""
    h, w = 30, 40
    a, b = np.zeros((h, w), np.int32), np.zeros((h, w), np.int32)
    a[5:15, 10:20] = 1
    b[5:15, 10:15] = 2
    src = np.zeros((h, w), np.int32)
    tiles, fn = _instance_fakes(monkeypatch, [a, b], src)
    canvas_obj = wp.station_canvas(None, None)[0]
    canvas_obj.__class__.x_min, canvas_obj.__class__.y_min = 5, -2
    comp, _, _, rec = wp.station_instances(tiles, 0.0, fn)
    assert len(rec["links"]) == 1 and rec["instances"] == 1
    assert comp[7, 5] == 1 and comp[6, 5] == 0 and comp[7, 4] == 0 and comp[7, 14] == 1 and comp[7, 15] == 0


def test_station_instances_composites_by_the_winner_map(monkeypatch):
    """Cells the second tile wins read the second tile, also where the first one has an instance."""
    h, w = 30, 40
    a, b = np.zeros((h, w), np.int32), np.zeros((h, w), np.int32)
    a[5:15, 5:15] = 1
    src = np.zeros((h, w), np.int32)
    src[:, 10:] = 1
    tiles, fn = _instance_fakes(monkeypatch, [a, b], src)
    comp, _, _, _ = wp.station_instances(tiles, 0.0, fn)
    assert comp[10, 7] == 1 and comp[10, 12] == 0


def test_station_instances_measures_the_iou_only_on_the_cells_both_tiles_cover(monkeypatch):
    """Tile b sits 20 columns to the right, so it sees only the part of instance 1 from column 20. On the shared cells the two
    instances are identical, so they link; over the whole of instance 1 the IoU would be 1/3 and they would stay apart."""
    h, w = 30, 40
    a, b = np.zeros((h, w), np.int32), np.zeros((h, w), np.int32)
    a[5:15, 0:30] = 1
    b[5:15, 0:10] = 2
    src = np.zeros((h, w), np.int32)
    tiles, fn = _instance_fakes(monkeypatch, [a, b], src)
    canvas_obj = wp.station_canvas(None, None)[0]
    canvas_obj.per_crop[1]["homography"] = [[1.0, 0.0, 20.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    _, _, _, rec = wp.station_instances(tiles, 0.0, fn)
    assert len(rec["links"]) == 1 and rec["links"][0][2] == 1.0 and rec["instances"] == 1


def _chained_side():
    return dict(used="chained", parent="minus_t", chained=dict(a=1.0, b=-700.0, c=1.0, d_main_m=12.6, inliers=30))


def test_stage_with_no_chained_key_never_reaches_the_chain_and_adds_no_key(monkeypatch):
    calls, tiles, stations = _stage_fakes(monkeypatch, kept=["plus_t", "minus_t"])

    def no_chain(*a, **k):
        raise AssertionError("chain reached with no key")

    monkeypatch.setattr(wp.register, "register_chained", no_chain)
    rec, arr = wp.stage(tiles, 30.0, stations, (0.0, 10.0))
    assert arr["names"] == ["main", "minus_t", "plus_t"]
    assert "chained" not in rec["registration"] and "chained_skipped" not in rec["registration"]


def test_stage_runs_a_chained_role_after_the_direct_ones_and_keeps_the_band_on_the_direct_feet(monkeypatch):
    calls, tiles, stations = _stage_fakes(monkeypatch, kept=["plus_t", "minus_t"])
    tiles["far"] = [("f.jpg", 0.0)]
    stations["far"] = dict(lat=48.0, lon=2.0)
    seen = {}

    def fake_chain(reg, feats, st, heading, chained):
        seen["chain"] = (sorted(feats), chained)
        reg["sides"]["far"] = _chained_side()
        reg["chained"], reg["chained_skipped"] = ["far"], {}
        return reg

    def band(d_img, ppm, cols):
        seen["cols"], seen["d"] = cols, d_img
        return -10.0, 2.5

    monkeypatch.setattr(wp.register, "register_chained", fake_chain)
    rec, arr = wp.stage(tiles, 30.0, stations, band, chained=dict(far="minus_t"))
    assert seen["chain"] == (["far", "main", "minus_t", "plus_t"], dict(far="minus_t"))
    assert arr["names"] == ["main", "minus_t", "plus_t", "far"]
    assert arr["d_img_m"] == 12.5 == seen["d"]
    feet = arr["feet"]
    assert seen["cols"] == wp.window_of(feet[:3], 0.0, 0.0)[:2]
    assert arr["window"][1] == wp.window_of(feet, 0.0, 0.0)[1] > seen["cols"][1]
    assert rec["roles_not_registered"] == []
    assert calls["peak"] == 1


def test_stage_lists_a_tile_role_that_nothing_registers(monkeypatch):
    calls, tiles, stations = _stage_fakes(monkeypatch, kept=["plus_t"])
    tiles["far"] = [("f.jpg", 0.0)]
    rec, arr = wp.stage(tiles, 30.0, stations, (0.0, 10.0))
    assert rec["roles_not_registered"] == ["far"] and "far" not in arr["names"]


def test_a_chained_role_goes_through_poses_and_feet_and_grade_with_a_fourth_station():
    from ofs3.orthophoto import grade
    fits = dict(minus_t=dict(a=1.1, b=-220.0, c=3.0), plus_t=dict(a=0.9, b=180.0, c=-2.0), far=_chained_side()["chained"])
    names = ["main", "minus_t", "plus_t", "far"]
    poses, feet = wp.poses_and_feet(fits, names)
    assert len(feet) == 4 and feet[3] == pytest.approx(700.0)
    q = grade.station_quality(names, dict(minus_t=dict(cls="WALL", inliers=90), plus_t=dict(cls="WALL", inliers=90), far=dict(cls="WALL chained", inliers=90)))
    assert q["far"] == "weak" and q["minus_t"] == "direct"
