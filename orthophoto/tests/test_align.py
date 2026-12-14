"""Tests of ofs3.orthophoto.align on synthetic textures (no stored data)."""
import os
import sys

import cv2
import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import align  # noqa: E402
from ofs3.segmentation.labels import CITYSCAPES_LABELS  # noqa: E402

H, W = 256, 384
BUILDING = CITYSCAPES_LABELS.index("building")
SKY = CITYSCAPES_LABELS.index("sky")


def texture(seed=0, h=H, w=W):
    """Smoothed random texture, uint8 BGR: unique at every shift (no repeated pattern)."""
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 2.0)
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return np.dstack([g, g, g])


def pair(img_b, img_a=None, valid=None, labels=None):
    img_a = texture() if img_a is None else img_a
    g = align.to_gray(np.stack([img_a, img_b]), "BGR")
    v = np.ones((2, H, W), bool) if valid is None else valid
    return g, v, labels


def remap_x(img, shift):
    mx = np.tile((np.arange(W, dtype=np.float32) - shift.astype(np.float32))[None], (H, 1))
    my = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_to_gray_orders_differ_only_by_channel_weights():
    im = texture()
    im[..., 0] = 0
    assert not np.array_equal(align.to_gray(im[None], "BGR"), align.to_gray(im[None], "RGB"))
    with pytest.raises(KeyError):
        align.to_gray(im[None], "HSV")


@pytest.mark.parametrize("s", [0, 2, 5, 10])
def test_known_shift_reads_s_with_phase_and_ncc_same_sign(s):
    a = texture()
    g, v, _ = pair(np.roll(a, s, axis=1), a)
    R = align.patch_offsets(g, v, (0, H))
    ag = R[R[:, 11] == align.AGREED]
    assert len(ag) >= 0.9 * (R[:, 11] != align.UNCHECKED).sum() > 0
    assert np.all(np.abs(ag[:, 4] - s) < 0.6) and np.all(np.abs(ag[:, 5]) < 0.6)
    assert np.all(ag[:, 8] == s) and np.all(ag[:, 9] == 0)


def test_linear_plane_change_reads_the_shift_at_the_patch_centre():
    a = texture(1)
    sh = np.linspace(0.0, 8.0, W)
    g, v, _ = pair(remap_x(a, sh), a)
    R = align.patch_offsets(g, v, (0, H))
    ag = R[R[:, 11] == align.AGREED]
    truth = sh[(ag[:, 2] + align.PATCH_PX / 2).astype(int)]
    assert len(ag) > 0 and np.abs(ag[:, 4] - truth).max() < 1.0


def test_repeated_pattern_is_ambiguous_not_agreed():
    tile = texture(2, 64, 24)
    a = np.tile(tile, (H // 64, W // 24, 1))
    g, v, _ = pair(np.roll(a, 3, axis=1), a)
    R = align.patch_offsets(g, v, (0, H))
    chk = R[R[:, 11] != align.UNCHECKED]
    assert len(chk) > 0 and np.all(chk[:, 10] >= align.PEAK_RATIO_MAX)
    assert np.all(chk[:, 11] == align.AMBIGUOUS)


def test_unique_texture_has_a_low_peak_ratio():
    a = texture(3)
    g, v, _ = pair(np.roll(a, 4, axis=1), a)
    R = align.patch_offsets(g, v, (0, H))
    chk = R[R[:, 11] != align.UNCHECKED]
    assert np.median(chk[:, 10]) < 0.7


def test_patch_whose_search_leaves_the_image_is_unchecked():
    a = texture(4)
    g, v, _ = pair(np.roll(a, 2, axis=1), a)
    R = align.patch_offsets(g, v, (0, H))
    edge = (R[:, 2] < align.SEARCH_PX) | (R[:, 3] < align.SEARCH_PX) \
        | (R[:, 2] + align.PATCH_PX + align.SEARCH_PX > W) | (R[:, 3] + align.PATCH_PX + align.SEARCH_PX > H)
    assert edge.any() and np.all(R[edge, 11] == align.UNCHECKED) and np.all(np.isnan(R[edge, 8]))
    assert np.all(R[~edge, 11] != align.UNCHECKED)


def test_ncc_shift_none_when_peak_on_search_edge():
    a = texture(5)
    b = np.roll(a, align.SEARCH_PX, axis=1)
    g = align.to_gray(np.stack([a, b]), "BGR")
    assert align.ncc_shift(g[0], g[1], 96, 96) is None


def test_disagreement_over_agree_px_is_ambiguous(monkeypatch):
    a = texture(6)
    g, v, _ = pair(np.roll(a, 2, axis=1), a)
    monkeypatch.setattr(align, "ncc_shift", lambda ga, gb, x, y: (2.0 + align.AGREE_PX + 0.2, 0.0, 0.1))
    R = align.patch_offsets(g, v, (0, H))
    assert len(R) and np.all(R[:, 11] == align.AMBIGUOUS)
    monkeypatch.setattr(align, "ncc_shift", lambda ga, gb, x, y: (2.0 + align.AGREE_PX - 0.6, 0.0, 0.1))
    assert np.all(align.patch_offsets(g, v, (0, H))[:, 11] == align.AGREED)


def test_response_floor_drops_weak_matches():
    a = texture(7)
    b = texture(8)
    g, v, _ = pair(b, a)
    R = align.patch_offsets(g, v, (0, H))
    assert np.all(R[:, 7] >= align.MIN_RESP)
    assert align.MIN_RESP == 0.10


def test_validity_texture_and_label_exclusion():
    a = texture(9)
    g, v, _ = pair(np.roll(a, 2, axis=1), a)
    n_all = len(align.patch_offsets(g, v, (0, H)))
    v2 = v.copy()
    v2[1, :, : W // 2] = False
    assert len(align.patch_offsets(g, v2, (0, H))) < n_all
    flat = g.copy()
    flat[:, :, : W // 2] = 100.0
    assert len(align.patch_offsets(flat, v, (0, H))) < n_all
    lab = np.full((2, H, W), BUILDING, np.int64)
    lab[0, :, : W // 2] = SKY
    R = align.patch_offsets(g, v, (0, H), labels=lab)
    assert len(R) < n_all and np.all(R[:, 2] + align.PATCH_PX > W // 2)


def test_rows_and_cols_bound_the_grid():
    a = texture(10)
    g, v, _ = pair(np.roll(a, 2, axis=1), a)
    R = align.patch_offsets(g, v, (40, 200), cols=(50, 300))
    assert R[:, 3].min() >= 40 and (R[:, 3] + align.PATCH_PX).max() <= 200
    assert R[:, 2].min() >= 50 and (R[:, 2] + align.PATCH_PX - 1).max() <= 300


def test_repeatable_bit_for_bit():
    a = texture(11)
    g, v, _ = pair(np.roll(a, 3, axis=1), a)
    R1, R2 = align.patch_offsets(g, v, (0, H)), align.patch_offsets(g, v, (0, H))
    assert np.array_equal(np.nan_to_num(R1, nan=-9), np.nan_to_num(R2, nan=-9))


def test_summary_and_alignment_split_ground_and_shares():
    assert align.summary(np.zeros(0), 10.0)["n"] == 0
    s = align.summary(np.array([1.0, 2.0, 4.0, 8.0]), 10.0)
    assert s["share_over_px"] == 0.5 and s["p50_m"] == 0.3
    a = texture(12)
    g, v, _ = pair(np.roll(a, 2, axis=1), a)
    out, R = align.alignment(g, v, (0, H), 20.0, return_rows=True)
    assert out["ground_from_row"] == H - align.GROUND_M * 20.0
    tot = out["wall"]["patches"] + out["ground"]["patches"]
    assert tot == len(R)
    for k in ("wall", "ground"):
        o = out[k]
        if o["patches"]:
            assert abs(o["agreed_share"] + o["ambiguous_share"] + o["unchecked_share"] - 1) < 1e-3
            assert o["n"] == int(round(o["agreed_share"] * o["patches"]))
    assert out["wall"]["p50_px"] is not None and abs(out["wall"]["p50_px"] - 2) < 0.6


def test_constants_pinned():
    assert (align.GROUND_M, align.OVER_PX, align.AGREE_PX, align.PEAK_RATIO_MAX) == (4.0, 3.0, 1.5, 0.9)


@pytest.mark.parametrize("ratio,agreed", [(0.95, False), (0.89, True), (0.5, True)])
def test_peak_ratio_decides_between_agreeing_shifts(monkeypatch, ratio, agreed):
    a = texture(13)
    g, v, _ = pair(np.roll(a, 2, axis=1), a)
    monkeypatch.setattr(align, "ncc_shift", lambda ga, gb, x, y: (2.0, 0.0, ratio))
    R = align.patch_offsets(g, v, (0, H))
    assert len(R) and np.all(R[:, 11] == (align.AGREED if agreed else align.AMBIGUOUS))


def test_broad_peak_is_not_read_as_a_second_peak():
    rng = np.random.default_rng(15)        # sigma 10: the flank 4 px from the peak is 0.97 of the peak
    gr = cv2.GaussianBlur(rng.uniform(0, 255, (H, W)).astype(np.float32), (0, 0), 10.0)
    gr = cv2.normalize(gr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    a = np.dstack([gr, gr, gr])
    g = align.to_gray(np.stack([a, np.roll(a, 4, axis=1)]), "BGR")
    out = align.ncc_shift(g[0], g[1], 128, 96)
    assert out is not None and out[:2] == (4.0, 0.0) and out[2] < 0.5


def test_search_leaving_the_right_and_bottom_edge_is_unchecked():
    a = texture(15)
    g = align.to_gray(np.stack([a, np.roll(a, 2, axis=1)]), "BGR")
    assert align.ncc_shift(g[0], g[1], W - align.PATCH_PX - align.SEARCH_PX + 1, 96) is None
    assert align.ncc_shift(g[0], g[1], 96, H - align.PATCH_PX - align.SEARCH_PX + 1) is None
    assert align.ncc_shift(g[0], g[1], W - align.PATCH_PX - align.SEARCH_PX, 96) is not None


def test_exclusion_and_texture_are_checked_on_station_b_too(monkeypatch):
    monkeypatch.setattr(align, "MIN_RESP", 0.0)
    a = texture(16)
    g, v, _ = pair(np.roll(a, 2, axis=1), a)
    n_all = len(align.patch_offsets(g, v, (0, H)))
    lab = np.full((2, H, W), BUILDING, np.int64)
    lab[1, :, : W // 2] = SKY
    assert len(align.patch_offsets(g, v, (0, H), labels=lab)) < n_all
    flat = g.copy()
    flat[1, :, : W // 2] = 100.0 + np.random.default_rng(18).normal(0, 2.0, (H, W // 2))   # std 2 < MIN_STD
    Rf = align.patch_offsets(flat, v, (0, H))
    assert len(Rf) < n_all and not np.any(Rf[:, 2] + align.PATCH_PX <= W // 2)


def test_ground_split_uses_the_patch_centre():
    a = texture(17)
    g, v, _ = pair(np.roll(a, 2, axis=1), a)
    ppm = 19.0                      # split row 180: the last patch row has top 160 and centre 192
    out, R = align.alignment(g, v, (0, H), ppm, return_rows=True)
    split = H - align.GROUND_M * ppm
    assert out["ground"]["patches"] == int(((R[:, 3] + align.PATCH_PX / 2) > split).sum())
    assert out["ground"]["patches"] != int((R[:, 3] > split).sum())


def test_summary_values():
    s = align.summary(np.array([1.0, 3.0, 3.0, 5.0]), 4.0)
    assert s["share_over_px"] == 0.25
    assert s["p90_m"] == round(float(np.percentile([1.0, 3.0, 3.0, 5.0], 90)) / 4.0, 3)
    assert s["p50_px"] == 3.0 and s["p50_m"] == 0.75
