"""Entry point: ``python -m ofs3.segmentation`` runs the offline self check of module 2.

The check uses a fake backend (no weights, no network). With ``--with-weights`` it also loads the pinned checkpoint from
the local cache only and segments one synthetic image, printing the shape, the device and the revision."""
import contextlib
import sys
import types

import numpy as np

from . import model as seg
from .labels import BUILDING, CITYSCAPES_LABELS


class _Tensor:
    """Just enough of a torch tensor for the post-processing step of the fake backend."""

    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Inputs(dict):
    def to(self, device):
        return self


class _FakeProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, images=None, size=None, return_tensors=None):
        self.calls.append({"size": size})
        h, w = (size["height"], size["width"]) if size else (384, 384)
        return _Inputs(pixel_values=np.zeros((1, 3, h, w), dtype=np.float32))

    def post_process_semantic_segmentation(self, outputs, target_sizes):
        h, w = target_sizes[0]
        labels = np.zeros((h, w), dtype=np.int64)
        labels[:, w // 2:] = BUILDING
        return [_Tensor(labels)]


def _fake_model():
    net = lambda **inputs: None  # noqa: E731 - the fake network returns nothing; the fake processor ignores it
    return seg.SegModel(_FakeProcessor(), net, dict(enumerate(CITYSCAPES_LABELS)), "cpu", "fake", "fake")


def _with_torch_stub():
    """The self check needs ``torch.no_grad`` only; use a stub when torch is not installed."""
    try:
        import torch  # noqa: F401
        return False
    except ImportError:
        stub = types.ModuleType("torch")
        stub.no_grad = contextlib.nullcontext
        sys.modules["torch"] = stub
        return True


def self_check(with_weights=False):
    stubbed = _with_torch_stub()
    checks = []

    names = dict(enumerate(CITYSCAPES_LABELS))
    seg.check_labels(names)
    swapped = dict(names)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    try:
        seg.check_labels(swapped)
        raise SystemExit("FAIL: a swapped label order passed")
    except ValueError:
        checks.append("label order mismatch raises")

    try:
        seg.check_loading_info({"missing_keys": ["backbone.x"]}, "fake")
        raise SystemExit("FAIL: missing keys passed")
    except ValueError:
        checks.append("missing keys raise")

    assert seg.input_width(640, 640, 1024) == 1024
    assert seg.input_width(844, 228, 1024) == int(round(1024 * 228 / 844 / 32.0)) * 32
    checks.append("input width rounds to a multiple of 32")

    m = _fake_model()
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    out = seg.segment(img, model=m)
    assert out.shape == (48, 64) and out.dtype == np.int64 and m.processor.calls[-1]["size"] == {"height": 1024, "width": 1376}
    seg.segment(img, model=m, input_height=None)
    assert m.processor.calls[-1]["size"] is None
    checks.append("segment: shape, dtype, both settings (fake backend)")

    try:
        import cv2  # noqa: F401
    except ImportError:
        checks.append("chain checks skipped: OpenCV not installed")
    else:
        from .postprocess import apply_chain, building_mask, largest_component
        assert int(building_mask(out).sum()) == 48 * 32
        prob = np.zeros((40, 40), dtype=np.float32)
        prob[5:20, 5:20] = 0.9
        prob[10, 10] = 0.0
        prob[30:32, 30:32] = 0.9
        got = apply_chain(prob, t=0.8, k_open=0, k_close=3, min_area_ratio=0.01)
        assert got[10, 10] == 1 and got[30, 30] == 0
        two = np.zeros((10, 10), dtype=np.uint8)
        two[1:4, 1:4] = 1
        two[7:9, 7:9] = 1
        assert int(largest_component(two).sum()) == 9
        checks.append("chain: threshold, closing, small component, largest component")

    for c in checks:
        print("OK  ", c)

    if with_weights:
        sm = seg.load(offline=True)
        rgb = np.random.RandomState(0).randint(0, 255, (192, 256, 3), dtype=np.uint8)
        lab = seg.segment(rgb, model=sm)
        print("weights: labels shape %s dtype %s device %s revision %s" % (lab.shape, lab.dtype, sm.device, sm.revision))
    if stubbed:
        sys.modules.pop("torch", None)
    print("segmentation self check passed")


if __name__ == "__main__":
    self_check(with_weights="--with-weights" in sys.argv[1:])
    sys.exit(0)
