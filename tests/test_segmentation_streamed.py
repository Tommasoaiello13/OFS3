"""Tests of ``model.building_probability_streamed`` against ``model.building_probability``.

The streamed function exists for canvases whose full 19 channel resize the device refuses. It must return what
``building_probability`` returns within the contract its docstring states, so every test compares the two on the same
network output. Needs torch and OpenCV, no weights and no network: the network is a fake that returns fixed logits.
"""
import types

import numpy as np
import pytest

from ofs3 import config
from ofs3.segmentation import model as seg
from ofs3.segmentation.labels import BUILDING, CITYSCAPES_LABELS
from ofs3.segmentation.postprocess import building_mask_tuned

torch = pytest.importorskip("torch")

PROB_TOLERANCE = 1e-5   # the bound of the contract
CHANNEL_TOLERANCE = 1e-6


class _Inputs(dict):
    def to(self, device):
        return self


class _Processor:
    def __call__(self, images, return_tensors):
        return _Inputs()


def _model(cls, masks):
    net = lambda **kw: types.SimpleNamespace(class_queries_logits=cls, masks_queries_logits=masks)  # noqa: E731
    return seg.SegModel(_Processor(), net, dict(enumerate(CITYSCAPES_LABELS)), "cpu", "rev", "id")


def _random_logits(seed, queries=100, side=96):
    """Mask2Former shaped logits with a spatial structure, so that the probability crosses the threshold in the image:
    a third of the queries are building and sit where one smooth random field is positive, the others where it is
    negative, each query with its own noise."""
    g = torch.Generator().manual_seed(seed)
    cls = torch.randn(1, queries, 20, generator=g) * 3.0
    cls[0, ::3, BUILDING] += 12.0
    field = torch.randn(1, 1, 6, 6, generator=g) * 8.0
    masks = -field + torch.randn(1, queries, 6, 6, generator=g)
    masks[0, ::3] = field[0, 0] + torch.randn(1, masks[0, ::3].shape[0], 6, 6, generator=g)[0]
    masks = torch.nn.functional.interpolate(masks, size=(side, side), mode="bilinear", align_corners=False)
    return cls, masks


def _image(height, width):
    return np.zeros((height, width, 3), dtype=np.uint8)


@pytest.mark.parametrize("size", [(17, 23), (61, 47), (200, 333), (384, 384), (1000, 1400)])
def test_each_channel_resized_alone_equals_its_slice_of_the_full_resize(size):
    """The premise of the function: bilinear resize treats channels independently."""
    x = torch.rand(1, 19, 24, 24, generator=torch.Generator().manual_seed(size[0]))
    whole = torch.nn.functional.interpolate(x, size=size, mode="bilinear", align_corners=False)
    for c in range(x.shape[1]):
        alone = torch.nn.functional.interpolate(x[:, c:c + 1], size=size, mode="bilinear", align_corners=False)
        assert float((alone[0, 0] - whole[0, c]).abs().max()) <= CHANNEL_TOLERANCE


@pytest.mark.parametrize("seed,size", [(0, (120, 90)), (1, (90, 120)), (2, (384, 384)), (3, (700, 1000)), (4, (47, 61))])
def test_streamed_equals_building_probability_within_the_contract(seed, size):
    cls, masks = _random_logits(seed)
    m = _model(cls, masks)
    old = seg.building_probability(_image(*size), model=m)
    new = seg.building_probability_streamed(_image(*size), model=m)
    assert new.shape == old.shape == size and new.dtype == old.dtype == np.float32
    assert float(np.abs(new - old).max()) <= PROB_TOLERANCE
    t = config.SEG_CHAIN["t"]
    assert ((old >= t) != (new >= t)).sum() == 0
    assert 0 < (old >= t).sum() < old.size   # the threshold falls inside the image, so the line above says something
    assert (building_mask_tuned(old) != building_mask_tuned(new)).sum() == 0


def test_streamed_is_sensitive_to_every_channel_of_the_sum():
    """Each class that competes with the building changes the normalisation: raising any single class lowers the share.
    A channel missing from the sum shows up here even where the random logits leave it small."""
    cls, masks = _random_logits(5, queries=20)
    base = seg.building_probability_streamed(_image(40, 40), model=_model(cls, masks))
    for c in range(19):
        if c == BUILDING:
            continue
        lifted = cls.clone()
        lifted[0, :, c] += 10.0
        m = _model(lifted, masks)
        new = seg.building_probability_streamed(_image(40, 40), model=m)
        old = seg.building_probability(_image(40, 40), model=m)
        assert float(np.abs(new - old).max()) <= PROB_TOLERANCE
        assert float(np.abs(new - base).max()) > 1e-3


def test_streamed_keeps_the_zero_guard_of_the_normalisation():
    """All scores exactly zero: the clamp returns 0, a division without it returns NaN."""
    cls = torch.full((1, 2, 20), 0.0)
    masks = torch.full((1, 2, 8, 8), -500.0)
    m = _model(cls, masks)
    new = seg.building_probability_streamed(_image(10, 10), model=m)
    assert not np.isnan(new).any() and float(new.max()) == 0.0
    assert np.array_equal(new, seg.building_probability(_image(10, 10), model=m))


def test_streamed_keeps_the_guard_at_its_value_on_tiny_scores():
    """A sum of about 1e-7 stays a true division: a larger guard would shrink the share towards zero."""
    cls = torch.full((1, 2, 20), 0.0)
    cls[0, 0, BUILDING] = 20.0
    masks = torch.full((1, 2, 8, 8), -16.0)
    m = _model(cls, masks)
    new = seg.building_probability_streamed(_image(10, 10), model=m)
    assert float(np.abs(new - seg.building_probability(_image(10, 10), model=m)).max()) <= PROB_TOLERANCE
    assert float(new.min()) > 0.4


def test_streamed_never_builds_the_full_size_stack(monkeypatch):
    """The reason the function exists: no interpolation output holds more than one channel at the image size."""
    cls, masks = _random_logits(6)
    real = torch.nn.functional.interpolate
    seen = []

    def spy(x, size=None, **kw):
        out = real(x, size=size, **kw)
        seen.append(tuple(out.shape))
        return out

    monkeypatch.setattr(torch.nn.functional, "interpolate", spy)
    seg.building_probability_streamed(_image(500, 700), model=_model(cls, masks))
    full = [s for s in seen if s[-2:] == (500, 700)]
    assert len(full) == 19 and all(s[1] == 1 for s in full)


def test_streamed_rejects_any_input_height_but_none():
    m = _model(*_random_logits(7))
    for ih in (1024, 384, 0):
        with pytest.raises(ValueError, match="tuned"):
            seg.building_probability_streamed(_image(10, 10), model=m, input_height=ih)
