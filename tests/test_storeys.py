"""``storeys.reader``: a known storey count comes back at several densities, and each way of not knowing abstains with its code.

Synthetic facades only; rows and columns in the reader's own units. No real case is touched.
"""
import json
import os
import sys

import cv2
import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.storeys import reader as S  # noqa: E402


def facade(n, pitch_m, ppm, width_m=30.0, noise=6.0, seed=1, top=80):
    """Wall with ``n`` window rows, the first starting half a pitch under the cornice. Returns (BGR, cornice row, foot row, x0)."""
    rng = np.random.default_rng(seed)
    H = int(top + (n + 0.2) * pitch_m * ppm) + 40
    W = int(width_m * ppm)
    g = np.full((H, W), 150.0)
    for i in range(n):
        y0 = int(top + (0.5 + i) * pitch_m * ppm)
        y1 = int(y0 + 1.5 * ppm)
        for x_m in np.arange(0.5, width_m, 3.0):
            g[y0:y1, int(x_m * ppm):int((x_m + 1.6) * ppm)] = 60.0
    g += rng.normal(0, noise, g.shape)
    foot = top + (n + 0.2) * pitch_m * ppm
    return np.repeat(g[:, :, None], 3, axis=2), top, foot, -W // 2


def read(m, ok, top, foot, x0, ppm, building=None, **kw):
    return S.read(m, ok, ok if building is None else building, ppm, x0, 0, top, foot, **kw)


@pytest.mark.parametrize("n,pitch,ppm", [(10, 2.6, 16.684), (7, 3.2, 35.0), (5, 3.3, 28.0), (6, 2.9, 41.0)])
def test_count_comes_back(n, pitch, ppm):
    m, top, foot, x0 = facade(n, pitch, ppm)
    r = read(m, np.ones(m.shape[:2], bool), top, foot, x0, ppm)
    assert r["abstain"] is None and r["n"] == n
    assert r["pitch_m"] == pytest.approx(pitch, abs=0.1)


@pytest.mark.parametrize("period_px", [47.0, 52.5])
def test_pitch_of_a_comb_within_half_a_pixel(period_px):
    # The acceptance of the original reader: combs of 47.0 and 52.5 rows at the density of a measured case, within 0.5 px.
    ppm = S.REF_PPM
    rng = np.random.default_rng(3)
    H, W = 800, int(30 * ppm)
    g = np.full((H, W), 150.0)
    for r in np.arange(38, 760, period_px):
        g[int(r):int(r + 14), :] = 60.0
    g = g + 20 * np.arange(H)[:, None] / H + rng.normal(0, 6, g.shape)
    m = np.repeat(g[:, :, None], 3, axis=2)
    r = read(m, np.ones((H, W), bool), 10, 790, -W // 2, ppm)
    assert r["pitch_px"] == pytest.approx(period_px, abs=0.5)


def test_a_window_row_lost_is_not_a_storey_lost():
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    y = int(top + (3.5 * pitch + 0.75) * ppm)
    half = int(0.9 * ppm)
    m[y - half:y + half] = 150.0
    r = read(m, np.ones(m.shape[:2], bool), top, foot, x0, ppm)
    assert r["abstain"] is None and r["n"] == n


def test_hidden_ground_abstains():
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    ok = np.ones(m.shape[:2], bool)
    seen = ok.copy()
    seen[int(foot - 2.2 * pitch * ppm):] = False
    r = S.read(m, seen, ok, ppm, x0, 0, top, foot)
    assert r["n"] is None and r["abstain"] == "ground_unseen"


def test_ground_unseen_does_not_depend_on_the_reach():
    # The lowest window row stays visible, so its minimum is near the foot, but most rows under 1.5 pitches are not seen.
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    ok = np.ones(m.shape[:2], bool)
    seen = ok.copy()
    seen[int(foot - 0.5 * pitch * ppm):] = False
    seen[int(foot - 1.5 * pitch * ppm):int(foot - 1.2 * pitch * ppm)] = False
    r = S.read(m, seen, ok, ppm, x0, 0, top, foot)
    assert r["reach_p"] <= S.GROUND_REACH_P
    assert r["n"] is None and r["abstain"] == "ground_unseen"


def test_blank_wall_abstains():
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    blank = np.random.default_rng(2).normal(150, 6, m.shape)
    r = read(blank, np.ones(m.shape[:2], bool), top, foot, x0, ppm)
    assert r["n"] is None and r["abstain"] == "no_consensus"


def test_nothing_measured_abstains():
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    r = read(m, np.zeros(m.shape[:2], bool), top, foot, x0, ppm)
    assert r["n"] is None and r["abstain"] == "no_consensus"


def carriage_door(ppm=35.0):
    """A facade whose ground level has no dark row: seen, and no minimum near the foot."""
    n, pitch = 7, 3.2
    m, top, foot, x0 = facade(n, pitch, ppm)
    m[int(foot - 2.2 * pitch * ppm):] = np.random.default_rng(4).normal(150, 6, m[int(foot - 2.2 * pitch * ppm):].shape)
    return m, top, foot, x0, ppm, n


def test_ground_level_added_on_an_observed_foot():
    m, top, foot, x0, ppm, n = carriage_door()
    r = read(m, np.ones(m.shape[:2], bool), top, foot, x0, ppm)
    assert r["abstain"] is None and r.get("ground_level_added") is True
    assert r["n"] == r["n_with_ground"] == r["n_minima"] + 1


def test_foot_from_the_formula_never_adds_a_level():
    m, top, foot, x0, ppm, n = carriage_door()
    r = read(m, np.ones(m.shape[:2], bool), top, foot, x0, ppm, foot_source="F h / d_img")
    assert r["n"] is None and r["abstain"] == "foot_fallback"
    assert r["n_with_ground"] == r["n_minima"] + 1


def test_cornice_on_the_canvas_top_abstains_and_keeps_the_lower_bound():
    n, pitch, ppm = 7, 3.2, 35.0
    m, _, foot, x0 = facade(n, pitch, ppm, top=0)
    r = read(m, np.ones(m.shape[:2], bool), 0, foot, x0, ppm)
    assert r["n"] is None and r["abstain"] == "cornice_at_canvas_top"
    assert r["n_minima"] >= 1


def test_measured_is_r1_and_r2_only():
    cm = np.array([[0, 1, 2, 3, 4]], np.int8)
    assert S.measured_cells(cm).tolist() == [[False, True, True, False, False]]


def test_axis_half_width_changes_the_bands():
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    ok = np.ones(m.shape[:2], bool)
    narrow, wide = read(m, ok, top, foot, x0, ppm, axis_half_m=4.0), read(m, ok, top, foot, x0, ppm, axis_half_m=8.0)
    assert narrow["bands_tried"] < wide["bands_tried"]


def write_product(path, n=7, pitch=3.2, ppm=35.0, foot_source="footline", top_crop=20, status="OK"):
    m, top, foot, x0 = facade(n, pitch, ppm)
    H, W = m.shape[:2]
    foot_row, c0, c1 = int(round(foot)), 10, W - 10
    class_map = np.ones((H, W), np.int8)
    image = np.clip(m, 0, 255).astype(np.uint8)[top_crop:foot_row, c0:c1]
    path.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path / "orthophoto.png"), image)
    np.savez_compressed(path / "product.npz", class_map=class_map, class_map_image=class_map[top_crop:foot_row, c0:c1],
                        building=np.ones((H, W), bool), ppm=np.float64(ppm), window=np.array([x0, x0 + W, 0, H], np.int64),
                        crop_rows=np.array([top_crop, foot_row], np.int64), crop_cols=np.array([c0, c1], np.int64))
    rec = dict(status=status, image=True, foot_source=foot_source, cornice_row=top, grade=dict(band_rows_local=[top, foot_row]))
    (path / "run_record.json").write_text(json.dumps(rec), encoding="utf-8")
    return n


def test_read_product_round_trip(tmp_path):
    n = write_product(tmp_path)
    r = S.read_product(tmp_path)
    assert r["abstain"] is None and r["n"] == n


def test_read_product_of_a_refused_case(tmp_path):
    (tmp_path / "run_record.json").write_text(json.dumps(dict(status="NO NEIGHBOUR")), encoding="utf-8")
    r = S.read_product(tmp_path)
    assert r["n"] is None and r["abstain"] == "no_product"


def test_lowest_storey_masked_abstains():
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    ok = np.ones(m.shape[:2], bool)
    seen = ok.copy()
    seen[int(foot - pitch * ppm):] = False
    r = S.read(m, seen, ok, ppm, x0, 0, top, foot)
    assert r["n"] is None and r["abstain"] == "ground_unseen"


def test_band_of_r0_at_the_foot_abstains():
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    class_map = np.ones(m.shape[:2], np.int8)
    class_map[int(foot - 1.2 * pitch * ppm):] = 0
    ok = np.ones(m.shape[:2], bool)
    r = S.read(m, S.measured_cells(class_map), ok, ppm, x0, 0, top, foot)
    assert r["n"] is None and r["abstain"] == "ground_unseen"


def test_storey_masked_in_mid_facade_is_counted_through_the_gap():
    # A mask away from the foot leaves a spacing of two pitches, the case of a missing row.
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    ok = np.ones(m.shape[:2], bool)
    seen = ok.copy()
    y = int(top + (3.5 * pitch + 0.75) * ppm)
    half = int(0.5 * pitch * ppm)
    seen[y - half:y + half] = False
    r = S.read(m, seen, ok, ppm, x0, 0, top, foot)
    assert r["abstain"] is None and r["n"] == n


def test_the_shadow_of_the_cornice_is_not_a_storey():
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    m[int(top + 0.2 * pitch * ppm):int(top + 0.3 * pitch * ppm)] = 60.0
    r = read(m, np.ones(m.shape[:2], bool), top, foot, x0, ppm)
    assert r["abstain"] is None and r["n"] == n
    assert r["n_minima_raw"] == n + 1


def test_band_is_chosen_among_those_that_see_the_foot():
    # The left bands keep their lowest window row in a slit of an otherwise hidden foot: nearest to the foot, and under half seen.
    # The right bands have a blank ground level and see all of it, so they reach less and answer.
    n, pitch, ppm = 7, 3.2, 35.0
    m, top, foot, x0 = facade(n, pitch, ppm)
    H, W = m.shape[:2]
    left = W // 2 - int(ppm)
    right = W // 2 + int(ppm)
    last = int(top + (n - 0.5) * pitch * ppm)
    m[last - 5:int(last + 1.5 * ppm) + 5, right:] = np.random.default_rng(5).normal(150, 6, (int(last + 1.5 * ppm) + 5 - last + 5, W - right, 3))
    ok = np.ones((H, W), bool)
    seen = ok.copy()
    seen[int(foot - 1.5 * pitch * ppm):int(foot) + 1, :left] = False
    seen[int(foot - 0.85 * pitch * ppm):int(foot - 0.15 * pitch * ppm), :left] = True
    r = S.read(m, seen, ok, ppm, x0, 0, top, foot)
    assert r["abstain"] is None and r["n"] == n
    assert r["band_x_m"] > 0 and r["seen_near_foot"] >= S.MIN_ROW_FRACTION


def test_bands_reach_both_limits_of_the_axis():
    """(ax - lo) / step falls to 2.9999999999999996 on some densities, and floor then drops the band at the limit."""
    bands = S.band_columns(19.38, -584, 1142)
    assert [b[0] for b in bands] == [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]


def test_r_is_never_above_one_on_a_sparse_band():
    """The normaliser divides by the valid pair share, which on few pairs lifts r past what a correlation can be."""
    rng = np.random.default_rng(1)
    for _ in range(4000):
        z = np.full(120, np.nan)
        idx = rng.choice(120, size=int(rng.integers(8, 30)), replace=False)
        z[idx] = rng.normal(size=idx.size)
        assert S.autocorr_pitch(z, 10, 40)[1] <= 1.0
