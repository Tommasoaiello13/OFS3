"""Synthetic tests of ``ofs3.orthophoto.labels``: painted windows, a stand-in for the network, no checkpoint.

Each test states what the port must do to the input of the network. The equality against the labels of the studied chain
is a separate script, because it needs the dataset and the checkpoint.
"""
import hashlib
import os
import sys

import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import labels as L  # noqa: E402


class Recorder:
    """Stands for ``segmentation.segment``: keeps what the network would receive, answers with the red plane over 50."""

    def __init__(self):
        self.calls = []

    def __call__(self, rgb, model, input_height):
        self.calls.append((rgb.copy(), model, input_height))
        return (rgb[..., 0].astype(np.int64) // 50).copy()


@pytest.fixture
def rec(monkeypatch):
    r = Recorder()
    monkeypatch.setattr(L.segmentation, "segment", r)
    return r


def window():
    img = np.zeros((4, 6, 3), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 10, 20, 200  # BGR: red plane is the brightest
    ok = np.ones((4, 6), bool)
    ok[0, :2] = False
    return img, ok


def test_invalid_pixels_are_zero_for_the_network(rec):
    img, ok = window()
    L.window_labels(img, ok, "m", 1024)
    rgb = rec.calls[0][0]
    assert (rgb[~ok] == 0).all()
    assert (rgb[ok] != 0).all()


def test_network_receives_rgb_not_bgr(rec):
    img, ok = window()
    L.window_labels(img, ok, "m", 1024)
    assert rec.calls[0][0][3, 3].tolist() == [200, 20, 10]


def test_the_caller_window_is_not_touched(rec):
    img, ok = window()
    before = img.copy()
    L.window_labels(img, ok, "m", 1024)
    assert np.array_equal(img, before)


def test_type_and_shape_are_those_of_the_composer(rec):
    img, ok = window()
    lab = L.labels_of([(img, ok), (img, ok), (img, ok)], model="m")
    assert lab.shape == (3, 4, 6) and lab.dtype == np.int16


def test_windows_keep_station_order(rec):
    a, ok = window()
    b = a.copy()
    b[..., 2] = 100
    lab = L.labels_of([(a, ok), (b, ok)], model="m")
    assert lab[0, 3, 3] == 4 and lab[1, 3, 3] == 2


def test_model_and_input_height_reach_the_network(rec):
    img, ok = window()
    L.labels_of([(img, ok)], model="m", input_height=512)
    assert rec.calls[0][1:] == ("m", 512)


def test_default_is_the_input_height_of_the_studied_chain(rec):
    img, ok = window()
    L.labels_of([(img, ok)], model="m")
    assert rec.calls[0][2] == 1024


def test_no_model_given_loads_once(rec, monkeypatch):
    n = []
    monkeypatch.setattr(L.segmentation, "load", lambda: n.append(1) or "loaded")
    img, ok = window()
    L.labels_of([(img, ok), (img, ok)])
    assert n == [1] and [c[1] for c in rec.calls] == ["loaded", "loaded"]


def test_shape_mismatch_is_refused(rec):
    img, _ = window()
    with pytest.raises(ValueError):
        L.window_labels(img, np.ones((3, 6), bool), "m", 1024)
    assert rec.calls == []


def striped_window(h, w):
    """RGB window whose red plane names the column, so a label says which column it came from."""
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = (np.arange(w) % 251)[None]
    return rgb


class ColumnRecorder(Recorder):
    def __call__(self, rgb, model, input_height):
        self.calls.append((rgb.copy(), model, input_height))
        return rgb[..., 0].astype(np.int64).copy()


@pytest.fixture
def col(monkeypatch):
    r = ColumnRecorder()
    monkeypatch.setattr(L.segmentation, "segment", r)
    return r


def test_strips_tile_every_column_from_the_right_place(col):
    rgb = striped_window(4, 1300)
    out = L.strip_labels(rgb, "m", 4, 576)
    assert np.array_equal(out, rgb[..., 0])


def test_strip_input_width_never_exceeds_the_limit(col):
    L.strip_labels(striped_window(4, 1300), "m", 4, 576)
    assert max(c[0].shape[1] for c in col.calls) <= 576 and len(col.calls) > 1


def test_context_is_kept_each_side_of_an_inner_strip(col):
    L.strip_labels(striped_window(4, 1300), "m", 4, 576)
    assert col.calls[0][0].shape[1] == 512
    assert col.calls[1][0][0, 0, 0] == (448 - 64) % 251


def test_input_px_scale_with_the_window_height(col):
    L.strip_labels(striped_window(512, 1300), "m", 1024, 576)
    assert max(c[0].shape[1] for c in col.calls) == 288


def test_a_window_that_fits_is_one_forward(col):
    L.strip_labels(striped_window(4, 576), "m", 4, 576)
    assert len(col.calls) == 1


def test_whole_window_is_the_default(col):
    img, ok = window()
    L.labels_of([(img, ok)], model="m")
    assert len(col.calls) == 1 and col.calls[0][0].shape[:2] == img.shape[:2]


def test_strip_form_zeroes_invalid_pixels_first(col):
    img = np.full((4, 1300, 3), 90, np.uint8)
    ok = np.ones((4, 1300), bool)
    ok[:, 700] = False
    out = L.window_labels(img, ok, "m", 4, 576)
    assert out.dtype == np.int16 and (out[:, 700] == 0).all() and (out[:, 699] == 90).all()


# Strip cuts and labels of the study loop on real window shapes, recorded once from that loop, never from this code: the input
# window and the stand-in network below go in, the digest pins dtype, shape, cuts and bytes. A rounding of the strip width passes
# every test above, and one stored case has 576 / k = 311.67, so the shapes carry a non integer scale.
STRIP_DIGESTS = {
    (554, 1282): "b8e78bdb86258719e73dd6d9c3e1d9267d5e8844403b62435aa980293216ac34",
    (773, 1267): "bb790195643b43c3e66e59884dce8bd3d78d7034e32ab36c23bb851ee43c0a32",
    (600, 2024): "70686a54877ca61dee0fca73f94022e22319c2d43ade4a41e5fb89f6e67a3bc7",
    (700, 2000): "8ea9a1afae6367367a94d108b42cb59c06ac660436f4f252bd03ebcb4bf4bb34",
    (1024, 3456): "c0921ac9369ab084370c810a5155416a4f1c6c59c069e537f335c4a041d5afe8",
    (512, 1300): "5dd99c28adfe4e8c2b53ee70e2754e9eb7767f69e8dad586f44b136076d2b835",
    (640, 900): "f5535ded86ef93e525144fd3644ebc72ade030f17e4fee343b83cc9f90fae027",
    (1282, 1282): "dac7402495354c4537d14c2b756fac77354a249e417caafec23c8e31a00e3b1d",
    (576, 1729): "a5d28556e6a42341af4d74e6cd80d4948e000702109594d96b488b69d0fe0c7b",
    (1024, 577): "e7fea021fde05f73f178103d64d9e2baecd1b85fb28e0b66bbe8bb2b565e4866",
    (333, 1000): "383d056552923cf6ee491e95cfee3bd20a7d567da7ac82c3f2ef526673746404",
}


def _columns(h, w):
    """Window whose first two channels encode the absolute column, so a stand-in network can label by column."""
    col = np.tile(np.arange(w, dtype=np.int64), (h, 1))
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 0], img[:, :, 1] = (col % 256).astype(np.uint8), (col // 256).astype(np.uint8)
    return img


def _decode(a):
    return a[..., 0].astype(np.int64) + 256 * a[..., 1].astype(np.int64)


@pytest.mark.parametrize("h,w", sorted(STRIP_DIGESTS))
def test_strip_cuts_equal_the_recorded_loop(h, w, monkeypatch):
    img = _columns(h, w)
    cuts = []

    def net(rgb, model, seg_h):
        cuts.append((int(_decode(rgb)[0, 0]), int(_decode(rgb)[0, -1])))
        return _decode(rgb)

    monkeypatch.setattr(L.segmentation, "segment", net)
    out = np.ascontiguousarray(L.strip_labels(img, "m", 1024, 576))
    digest = hashlib.sha256(("%s %s %r" % (out.dtype.str, out.shape, cuts)).encode("ascii"))
    digest.update(out.tobytes())
    assert digest.hexdigest() == STRIP_DIGESTS[(h, w)]


def test_labels_of_with_a_strip_width_cuts_the_window_in_strips(rec):
    """The strip form reaches the network from the public call, for the stored cases; the whole window is one forward."""
    img, ok = np.full((4, 1300, 3), 90, np.uint8), np.ones((4, 1300), bool)
    out = L.labels_of([(img, ok)], "m", 4, strip_width_in=576)
    assert len(rec.calls) > 1 and max(c[0].shape[1] for c in rec.calls) <= 576
    assert out.shape == (1, 4, 1300) and out.dtype == np.int16
