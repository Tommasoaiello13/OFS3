"""Offline tests of the score path of the central building separator: ``separation.model.predict_instances``.

The network is replaced by a stub that returns fixed class and mask logits, so no weights, no network and no image are
needed (torch is). The expected values are computed independently in numpy: the class softmax, a bilinear upsampling
with half pixel centres (the ``align_corners=False`` convention of PyTorch), the binary mask (logit above 0), the mean
sigmoid inside it, and the keep rule. The decision pieces are tested in ``test_separation.py``; the end to end parity
with the stored predictions on the design frames needs the weights and is the GPU script described in
the thesis.
"""
import numpy as np
import pytest

from ofs3 import separation as S
from ofs3.separation import model as M

torch = pytest.importorskip("torch")


def _bilinear_half_pixel(a, out_h, out_w):
    """Bilinear upsampling of a 2D array with half pixel centres, source coordinates clamped at 0 (PyTorch
    ``interpolate(mode="bilinear", align_corners=False)``)."""
    in_h, in_w = a.shape

    def axis(n_out, n_in):
        src = np.maximum((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0.0)
        i0 = np.minimum(np.floor(src).astype(int), n_in - 1)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, src - i0

    y0, y1, wy = axis(out_h, in_h)
    x0, x1, wx = axis(out_w, in_w)
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return top * (1 - wy)[:, None] + bot * wy[:, None]


class _Out:
    def __init__(self, cls, msk):
        self.class_queries_logits = torch.from_numpy(cls)[None]
        self.masks_queries_logits = torch.from_numpy(msk)[None]


class _StubNet:
    """Records the pixel values it is given and returns fixed logits."""

    def __init__(self, cls, msk):
        self.cls, self.msk, self.seen = cls, msk, None

    def __call__(self, pixel_values):
        self.seen = pixel_values.detach().cpu().numpy()
        return _Out(self.cls, self.msk)


def _models(net):
    mean, std = M.normalisation()
    return {"instances": net, "mean": torch.from_numpy(mean).view(3, 1, 1),
            "std": torch.from_numpy(std).view(3, 1, 1), "device": "cpu"}


def _fixture():
    rng = np.random.default_rng(20261029)
    # four queries on a 4 x 4 logit grid, two classes (0 = building, 1 = no object)
    cls = np.array([[4.0, -2.0],      # confident building
                    [-2.0, 4.0],      # confident no object: score small, must be dropped
                    [1.0, 0.0],       # medium
                    [3.0, -1.0]], np.float32)  # building, but an empty mask: must be dropped
    msk = rng.normal(0.0, 3.0, (4, 4, 4)).astype(np.float32)
    msk[0] = np.abs(msk[0]) + 0.5
    msk[0, :, 0] = -4.0           # left column off: the binary mask is not the whole frame
    msk[3] = -5.0
    return cls, msk


def _expected(cls, msk, h, w):
    e = np.exp(cls - cls.max(1, keepdims=True))
    p = (e / e.sum(1, keepdims=True))[:, 0]
    scores, masks = [], []
    for q in range(cls.shape[0]):
        up = _bilinear_half_pixel(msk[q].astype(np.float64), h, w)
        b = up > 0
        ms = (1.0 / (1.0 + np.exp(-up)) * b).sum() / (b.sum() + 1e-6)
        s = p[q] * ms
        if s >= S.KEEP_THRESHOLD - 1e-9 and b.any():
            scores.append(s)
            masks.append(b)
    return np.asarray(scores), np.asarray(masks)


def test_scores_and_masks_match_an_independent_computation():
    cls, msk = _fixture()
    rgb = np.random.default_rng(1).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    sc, mk = M.predict_instances(rgb, _models(_StubNet(cls, msk)))
    esc, emk = _expected(cls, msk, 16, 16)
    assert sc.dtype == np.float32 and mk.dtype == bool
    assert sc.shape == esc.shape and mk.shape == emk.shape
    assert np.allclose(sc, esc, atol=1e-5)
    assert np.array_equal(mk, emk)


def test_class_zero_is_building_and_low_or_empty_queries_are_dropped():
    cls, msk = _fixture()
    sc, mk = M.predict_instances(np.zeros((16, 16, 3), np.uint8), _models(_StubNet(cls, msk)))
    assert len(sc) == 2, "the no object query and the empty mask query are dropped"
    assert sc[0] > 0.9 and sc[0] > sc[1]


def test_upsampling_uses_half_pixel_centres():
    # a step between logit columns: half pixel centres put the zero crossing elsewhere than corner alignment does
    cls = np.array([[5.0, -5.0]], np.float32)
    msk = np.array([[[-1.0, 3.0], [-1.0, 3.0]]], np.float32)
    sc, mk = M.predict_instances(np.zeros((8, 8, 3), np.uint8), _models(_StubNet(cls, msk)))
    expected = _bilinear_half_pixel(msk[0].astype(np.float64), 8, 8) > 0
    assert np.array_equal(mk[0], expected)
    assert mk[0, 0].tolist() == [False, False, False, True, True, True, True, True]


def test_the_network_receives_the_normalised_frame():
    cls, msk = _fixture()
    net = _StubNet(cls, msk)
    rgb = np.random.default_rng(2).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    M.predict_instances(rgb, _models(net))
    mean, std = M.normalisation()
    expected = ((rgb.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]
    assert net.seen.shape == (1, 3, 16, 16)
    assert np.allclose(net.seen, expected, atol=1e-6)


def test_central_label_names_the_band_instance_even_when_silent():
    # one instance reaches the band but covers less than half of its building pixels: silent, whole mask returned,
    # and central_label still names that instance
    on = np.zeros((10, 640), bool)
    on[:, 300:340] = True
    inst = np.zeros((10, 640), bool)
    inst[:, 300:310] = True
    d = S.decide(np.array([0.99], np.float32), inst[None], on)
    assert d.silent and d.arm == "no cut"
    assert np.array_equal(d.central, on)
    assert d.central_label == 1
