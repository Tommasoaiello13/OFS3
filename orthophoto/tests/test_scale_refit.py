"""Tests of the gated side pose refit (``warp.side_field``, ``warp.scale_refit``).

Synthetic, no network, no stored frames. A smooth random texture ``f(X, Y)`` is defined analytically on the main frame;
the main window is ``f`` on the window grid. A side station whose TRUE pose is ``T_t`` (``x = a_x X + b``,
``y = a Y + c``) drawn with a pose ``T_p`` shows ``W(X) = f(T_t^-1(T_p(X)))``, so the content of main at ``X`` appears in
the drawn side at ``T_p^-1(T_t(X))``: the displacement (side minus main) is ``d_x = (a_x_t / a_x_p - 1) X + (b_t - b_p) / a_x_p``
and ``d_y = (a_t / a_p - 1) Y + (c_t - c_p) / a_p``. Run with the package on PYTHONPATH."""
import copy
import json

import numpy as np
import pytest
from scipy import ndimage

from ofs3 import config
from ofs3.orthophoto import warp

WIN = (-800, 800, -500, 700)          # x0, x1, y0, y1: 1600 x 1200 px
X0, X1, Y0, Y1 = WIN
COARSE = 8.0                           # px of the window per cell of the noise field
OFFSET = 1300.0                        # keeps every sampled coordinate inside the noise field


def _axis_terms(pose):
    """``(a_x, k)`` of a synthetic pose: the column scale (``a`` when the pose is a similarity) and the shear, 0 here.
    Test helper only: the release pose is a similarity and carries neither."""
    return float(pose.get("a_x", pose["a"])), float(pose.get("k", 0.0))


def _noise(seed, size=420):
    rng = np.random.default_rng(seed)
    n = ndimage.gaussian_filter(rng.normal(size=(size, size)), 1.2)
    return (n - n.min()) / (n.max() - n.min())


NOISE = _noise(1)


def _sample(noise, X, Y):
    v = ndimage.map_coordinates(noise, [(Y + OFFSET) / COARSE, (X + OFFSET) / COARSE], order=3, mode="mirror")
    g = np.clip(v * 255.0, 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def _grid():
    X = np.arange(X0, X1, dtype=np.float64)
    Y = np.arange(Y0, Y1, dtype=np.float64)
    return np.meshgrid(X, Y)


def main_window(noise=NOISE):
    X, Y = _grid()
    return _sample(noise, X, Y), np.ones(X.shape, bool)


def renderer(truth, noise=NOISE):
    """``render(pose)``: the side drawn on ``WIN`` with ``pose`` when its true pose is ``truth``."""
    atx, at = _axis_terms(truth)[0], truth["a"]

    def render(p):
        apx, _ = _axis_terms(p)
        X, Y = _grid()
        xs, ys = apx * X + p["b"], p["a"] * Y + p["c"]           # station canvas point the pose reads
        Xm, Ym = (xs - truth["b"]) / atx, (ys - truth["c"]) / at  # main point the true pose puts there
        return _sample(noise, Xm, Ym), np.ones(X.shape, bool)
    return render


def expected_d(truth, p, X, Y):
    atx, apx = _axis_terms(truth)[0], _axis_terms(p)[0]
    return (atx / apx - 1.0) * X + (truth["b"] - p["b"]) / apx, (truth["a"] / p["a"] - 1.0) * Y + (truth["c"] - p["c"]) / p["a"]


# ------------------------------------------------------------------------------------------------------------- side_field
@pytest.mark.parametrize("db, dc", [(20.0, 0.0), (-32.0, 12.0), (0.0, -40.0)])
def test_side_field_recovers_the_sign_and_size_of_a_pure_shift(db, dc):
    p = dict(a=1.0, b=0.0, c=0.0)
    truth = dict(a=1.0, b=db, c=dc)
    f = warp.side_field(main_window(), renderer(truth)(p), WIN)
    assert len(f) >= 100
    assert np.median(f[:, 2]) == pytest.approx(db, abs=0.05) and np.median(f[:, 3]) == pytest.approx(dc, abs=0.05)
    assert (np.abs(f[:, 2] - db) <= 4.0).mean() > 0.95


def test_side_field_recovers_a_scale_field_block_by_block():
    p = dict(a=1.0, b=0.0, c=0.0)
    truth = dict(a=1.04, b=10.0, c=-6.0)
    f = warp.side_field(main_window(), renderer(truth)(p), WIN)
    ex, ey = expected_d(truth, p, f[:, 0], f[:, 1])
    assert len(f) >= 100
    assert np.median(np.abs(f[:, 2] - ex)) <= 4.0 and np.median(np.abs(f[:, 3] - ey)) <= 4.0
    assert np.sign(np.polyfit(f[:, 0], f[:, 2], 1)[0]) == np.sign(truth["a"] / p["a"] - 1.0)


def test_side_field_block_centres_lie_on_the_grid_and_inside_the_window():
    f = warp.side_field(main_window(), main_window(), WIN)
    j = (f[:, 0] - X0) / warp.FIELD_DOWN - warp.FIELD_BLOCK / 2.0
    i = (f[:, 1] - Y0) / warp.FIELD_DOWN - warp.FIELD_BLOCK / 2.0
    assert np.allclose((j - warp.FIELD_SEARCH) % warp.FIELD_STEP, 0) and np.allclose((i - warp.FIELD_SEARCH) % warp.FIELD_STEP, 0)
    assert (f[:, 0] >= X0).all() and (f[:, 0] < X1).all() and (f[:, 1] >= Y0).all() and (f[:, 1] < Y1).all()
    assert np.abs(f[:, 2:]).max() < 0.2          # sub pixel peak: zero within the interpolation error


def test_side_field_mask_is_read_row_then_column():
    m = np.zeros((Y1 - Y0, X1 - X0), bool)
    m[:, : (X1 - X0) // 2] = True                                   # left half only (wide, short: a transposed read differs)
    f = warp.side_field(main_window(), main_window(), WIN, m)
    assert len(f) > 0 and (f[:, 0] < (X0 + X1) / 2.0).all()


def test_side_field_small_window_and_empty_mask_give_an_empty_n_by_4():
    small = (0, 200, 0, 200)
    img = np.zeros((200, 200, 3), np.uint8)
    assert warp.side_field((img, np.ones((200, 200), bool)), (img, np.ones((200, 200), bool)), small).shape == (0, 4)
    m = np.zeros((Y1 - Y0, X1 - X0), bool)
    assert warp.side_field(main_window(), main_window(), WIN, m).shape == (0, 4)


# ------------------------------------------------------------------------------------------------------------ scale_refit
def _refit(truth, p, mask=None, noise_side=None):
    render = renderer(truth, noise_side if noise_side is not None else NOISE)
    if noise_side is not None:
        base = renderer(truth)
        render = lambda q: renderer(truth, noise_side)(q)            # an unrelated image whatever the pose
        del base
    before = copy.deepcopy(p)
    new, rec = warp.scale_refit(render, p, main_window(), WIN, mask, None)
    assert p == before                                               # the given pose is never mutated
    json.dumps(rec)                                                  # the record is JSON serialisable
    return new, rec


def test_scale_refit_one_scale_returns_the_true_pose_within_one_percent():
    truth = dict(a=1.0, b=50.0, c=-20.0)
    p = dict(a=0.95, b=48.0, c=-16.0)                                # 5.3 % short on both axes
    new, rec = _refit(truth, p)
    assert rec["applied"] and rec["blocks_common"] >= config.REFIT_MIN_BLOCKS, rec
    assert "a_x" not in new and "k" not in new
    assert new["a"] == pytest.approx(truth["a"], rel=0.01)
    assert new["b"] == pytest.approx(truth["b"], abs=4.0) and new["c"] == pytest.approx(truth["c"], abs=4.0)


def test_scale_refit_refuses_when_the_two_axes_disagree():
    """A side whose columns ask for another scale than its rows (a turned wall, an alias, a depth step) is left as
    registered: the field cannot tell the three apart."""
    truth = dict(a=0.99, a_x=1.04, b=30.0, c=8.0)
    p = dict(a=1.0, b=28.0, c=8.0)
    new, rec = _refit(truth, p)
    assert not rec["applied"] and rec["reason"] == "the two axes ask for different scales", rec
    assert new == p and "a_x" not in new


def test_scale_refit_refuses_too_few_blocks():
    m = np.zeros((Y1 - Y0, X1 - X0), bool)
    m[200:400, 300:600] = True
    new, rec = _refit(dict(a=1.0, b=50.0, c=-20.0), dict(a=0.95, b=48.0, c=-16.0), mask=m)
    assert not rec["applied"] and rec["reason"].startswith("fewer than"), rec
    assert rec["blocks"] < config.REFIT_MIN_BLOCKS


def test_scale_refit_refuses_pure_noise():
    new, rec = _refit(dict(a=1.0, b=0.0, c=0.0), dict(a=0.95, b=0.0, c=0.0), noise_side=_noise(7))
    assert not rec["applied"], rec
    assert new == dict(a=0.95, b=0.0, c=0.0)
    assert rec["reason"].startswith("fewer than"), rec


def test_scale_refit_refuses_a_scale_beyond_the_range():
    truth = dict(a=1.0, b=0.0, c=0.0)
    p = dict(a=1.0 / 1.18, b=0.0, c=0.0)                             # 18 % short, the band ends at 15 %
    new, rec = _refit(truth, p)
    assert not rec["applied"], rec
    assert rec["reason"].startswith(("scale change outside", "the two axes ask")), rec
    assert new == p


def test_scale_refit_refuses_a_scale_below_the_range():
    truth = dict(a=1.0, b=40.0, c=0.0)
    p = dict(a=0.99, b=40.0, c=0.0)
    new, rec = _refit(truth, p)
    assert not rec["applied"] and rec["reason"].startswith("scale change outside"), rec


def _render_on(win, truth, noise=NOISE):
    x0, x1, y0, y1 = win

    def render(p):
        X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
        xs, ys = _axis_terms(p)[0] * X + p["b"], p["a"] * Y + p["c"]
        Xm, Ym = (xs - truth["b"]) / _axis_terms(truth)[0], (ys - truth["c"]) / truth["a"]
        return _sample(noise, Xm, Ym), np.ones(X.shape, bool)
    return render


def test_side_field_on_a_window_not_divisible_by_four():
    win = (-801, 802, -500, 701)                                     # 1603 x 1201 px: resize factor is not exactly 4
    ident = dict(a=1.0, b=0.0, c=0.0)
    main = _render_on(win, ident)(ident)
    p = dict(a=1.0, b=0.0, c=0.0)
    truth = dict(a=1.04, b=10.0, c=-6.0)
    f = warp.side_field(main, _render_on(win, truth)(p), win)
    ex, ey = expected_d(truth, p, f[:, 0], f[:, 1])
    assert len(f) >= 100
    assert np.median(np.abs(f[:, 2] - ex)) <= 4.0 and np.median(np.abs(f[:, 3] - ey)) <= 4.0
    new, rec = warp.scale_refit(_render_on(win, dict(a=1.0, b=50.0, c=-20.0)), dict(a=0.95, b=48.0, c=-16.0), main, win)
    assert rec["applied"] and new["a"] == pytest.approx(1.0, rel=0.01), rec


def test_scale_refit_redraw_gate_refuses_when_the_redrawn_side_does_not_improve():
    truth = dict(a=1.0, b=50.0, c=-20.0)
    p = dict(a=0.95, b=48.0, c=-16.0)
    first = renderer(truth)(p)
    new, rec = warp.scale_refit(lambda q: first, p, main_window(), WIN)    # the redraw ignores the new pose
    assert not rec["applied"] and rec["reason"].startswith("the redrawn side"), rec
    assert rec["median_px_after"] == rec["median_px_before"] and new is p
    json.dumps(rec)


def test_scale_refit_on_a_flat_side_gives_no_nan_and_refuses():
    flat = (np.full((Y1 - Y0, X1 - X0, 3), 128, np.uint8), np.ones((Y1 - Y0, X1 - X0), bool))
    f = warp.side_field(main_window(), flat, WIN)
    assert np.isfinite(f).all()
    new, rec = warp.scale_refit(lambda q: flat, dict(a=1.0, b=0.0, c=0.0), main_window(), WIN)
    assert not rec["applied"] and rec["reason"].startswith("fewer than"), rec


