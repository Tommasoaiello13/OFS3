"""Offline tests of module 2 (segmentation): loader checks, the two input settings, shapes, wiring from module 1a.

No weights and no network. Everything runs against a fake processor and a fake network; torch, transformers and OpenCV
are not needed except where a test says so with ``importorskip``.
"""
import contextlib
import io
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

from ofs3 import config
from ofs3.segmentation import model as seg
from ofs3.segmentation.labels import BUILDING, CITYSCAPES_LABELS

ROOT = Path(__file__).resolve().parent.parent.parent  # the folder that contains the package directory


class _Tensor:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Inputs(dict):
    def to(self, device):
        self["device"] = device
        return self


class FakeProcessor:
    """Records the keyword arguments of every call and returns pixel values of the requested shape."""

    def __init__(self):
        self.calls = []

    def __call__(self, images=None, size=None, return_tensors=None):
        self.calls.append({"images": images, "size": size, "return_tensors": return_tensors})
        h, w = (size["height"], size["width"]) if size else (384, 384)
        return _Inputs(pixel_values=np.zeros((1, 3, h, w), dtype=np.float32))

    def post_process_semantic_segmentation(self, outputs, target_sizes):
        h, w = target_sizes[0]
        labels = np.zeros((h, w), dtype=np.int64)
        labels[:, w // 2:] = BUILDING
        return [_Tensor(labels)]


@pytest.fixture
def fake_torch(monkeypatch):
    stub = types.ModuleType("torch")
    stub.no_grad = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", stub)


@pytest.fixture
def fake():
    return seg.SegModel(FakeProcessor(), lambda **kw: None, dict(enumerate(CITYSCAPES_LABELS)), "cpu", "rev", "id")


# --- labels --------------------------------------------------------------------------------------------------------
def test_cityscapes_labels():
    assert len(CITYSCAPES_LABELS) == 19 and len(set(CITYSCAPES_LABELS)) == 19
    assert CITYSCAPES_LABELS[BUILDING] == "building" and BUILDING == 2


def test_label_order_mismatch_raises():
    names = dict(enumerate(CITYSCAPES_LABELS))
    seg.check_labels(names)
    names[0], names[1] = names[1], names[0]
    with pytest.raises(ValueError):
        seg.check_labels(names)


def test_mismatched_keys_and_error_msgs_raise_but_unexpected_keys_do_not():
    seg.check_loading_info({"missing_keys": [], "unexpected_keys": ["x", "y"], "mismatched_keys": [], "error_msgs": []}, "m")
    with pytest.raises(ValueError):
        seg.check_loading_info({"mismatched_keys": [("w", (1,), (2,))]}, "m")
    with pytest.raises(ValueError):
        seg.check_loading_info({"error_msgs": ["boom"]}, "m")


def test_missing_keys_raise():
    seg.check_loading_info({"missing_keys": [], "unexpected_keys": ["x"]}, "m")
    with pytest.raises(ValueError):
        seg.check_loading_info({"missing_keys": ["backbone.layer.0"]}, "m")


# --- the loader against stub torch and transformers modules, in a subprocess ------------------------------------------
STUB_TRANSFORMERS = textwrap.dedent('''
    import os
    FLAGS_AT_IMPORT = (os.environ.get("HF_HUB_OFFLINE"), os.environ.get("TRANSFORMERS_OFFLINE"))
    CALLS = []
    LOCAL_ONLY = []

    class _Cfg:
        def __init__(self):
            names = %(names)r
            self.id2label = {str(i): n for i, n in enumerate(names)}

    class _Model:
        config = _Cfg()
        def to(self, device):
            self.device = device
            return self
        def eval(self):
            return self

    class AutoImageProcessor:
        @classmethod
        def from_pretrained(cls, model_id, revision=None, local_files_only=False):
            CALLS.append(("processor", model_id, revision))
            LOCAL_ONLY.append(("processor", local_files_only))
            return cls()

    class Mask2FormerForUniversalSegmentation:
        @classmethod
        def from_pretrained(cls, model_id, revision=None, output_loading_info=False, local_files_only=False):
            CALLS.append(("model", model_id, revision, output_loading_info))
            LOCAL_ONLY.append(("model", local_files_only))
            return _Model(), %(info)r
''')
STUB_TORCH = textwrap.dedent('''
    import contextlib
    class cuda:
        @staticmethod
        def is_available():
            return False
    no_grad = contextlib.nullcontext
    class device:
        def __init__(self, spec):
            kind, _, idx = str(spec).partition(":")
            self.type, self.index = kind, (int(idx) if idx else None)
        def __str__(self):
            return self.type if self.index is None else "%s:%d" % (self.type, self.index)
''')
DRIVER = textwrap.dedent('''
    import os, sys
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(k, None)
    from ofs3.segmentation import model as seg
    offline = sys.argv[1] == "1"
    try:
        m = seg.load(offline=offline)
    except ValueError as exc:
        print("VALUEERROR", str(exc)[:60])
        sys.exit(0)
    import transformers
    again = seg.load(offline=offline)
    print("LOADED", transformers.FLAGS_AT_IMPORT, transformers.CALLS, m.device, m.revision, again is m)
    seg.release()
    print("RELEASED", seg.load(offline=offline) is not m)
''')


DRIVER_IMPORT_FIRST = textwrap.dedent('''
    import os
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(k, None)
    import transformers
    from ofs3.segmentation import model as seg
    seg.load(offline=True)
    print("LOCAL", transformers.LOCAL_ONLY)
''')
DRIVER_DEVICES = textwrap.dedent('''
    from ofs3.segmentation import model as seg
    a = seg.load(device="cuda")
    b = seg.load(device="cuda:0")
    c = seg.load(device="cpu")
    print("DEVICES", a is b, a.device, c.device, len(seg._cache))
''')


def _run_loader(tmp_path, offline, missing=(), swap=False, info=None, driver=DRIVER, args=None):
    names = list(CITYSCAPES_LABELS)
    if swap:
        names[0], names[1] = names[1], names[0]
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    info = info if info is not None else {"missing_keys": list(missing)}
    (stubs / "transformers.py").write_text(STUB_TRANSFORMERS % {"names": names, "info": info})
    (stubs / "torch.py").write_text(STUB_TORCH)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(stubs), str(ROOT)])
    args = args if args is not None else ["1" if offline else "0"]
    done = subprocess.run([sys.executable, "-c", driver] + args, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_loader_offline_flags_set_before_transformers_import(tmp_path):
    out = _run_loader(tmp_path, offline=True)
    assert "LOADED ('1', '1')" in out, out


def test_loader_online_does_not_set_offline_flags_and_pins_the_revision(tmp_path):
    out = _run_loader(tmp_path, offline=False)
    assert "LOADED (None, None)" in out, out
    rev = config.SEG_REVISION
    assert "('processor', %r, %r)" % (config.SEG_MODEL_ID, rev) in out
    assert "('model', %r, %r, True)" % (config.SEG_MODEL_ID, rev) in out
    assert "cpu %s True" % rev in out  # second load is the cached object
    assert "RELEASED True" in out  # release() drops it


def test_loader_raises_on_missing_keys(tmp_path):
    assert "VALUEERROR" in _run_loader(tmp_path, offline=True, missing=["backbone.x"])


def test_loader_offline_passes_local_files_only_to_both_calls_even_if_transformers_is_imported_first(tmp_path):
    out = _run_loader(tmp_path, offline=True, driver=DRIVER_IMPORT_FIRST, args=[])
    assert "LOCAL [('processor', True), ('model', True)]" in out, out


def test_loader_online_does_not_force_local_files_only(tmp_path):
    out = _run_loader(tmp_path, offline=False, driver=DRIVER + "\nprint('LOCAL', transformers.LOCAL_ONLY)\n")
    assert "LOCAL [('processor', False), ('model', False)" in out, out


def test_cuda_and_cuda_0_share_one_cache_entry(tmp_path):
    out = _run_loader(tmp_path, offline=False, driver=DRIVER_DEVICES, args=[])
    assert "DEVICES True cuda:0 cpu 2" in out, out


def test_canonical_device_with_real_torch():
    torch = pytest.importorskip("torch")
    assert seg._canonical_device(torch, "cuda") == seg._canonical_device(torch, "cuda:0") == "cuda:0"
    assert seg._canonical_device(torch, "cpu") == "cpu"


def test_loader_raises_on_mismatched_keys(tmp_path):
    info = {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": [("head.weight", (1, 2), (3, 4))]}
    assert "VALUEERROR" in _run_loader(tmp_path, offline=True, info=info)


def test_loader_raises_on_loading_errors(tmp_path):
    info = {"missing_keys": [], "error_msgs": ["size mismatch for x"]}
    assert "VALUEERROR" in _run_loader(tmp_path, offline=True, info=info)


def test_loader_tolerates_unexpected_keys(tmp_path):
    info = {"missing_keys": [], "unexpected_keys": ["a", "b"], "mismatched_keys": [], "error_msgs": []}
    assert "LOADED" in _run_loader(tmp_path, offline=True, info=info)


def test_loader_raises_on_label_order_mismatch(tmp_path):
    assert "VALUEERROR" in _run_loader(tmp_path, offline=True, swap=True)


# --- input settings ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("h, w, expected", [(640, 640, 1024), (844, 228, int(round(1024 * 228 / 844 / 32.0)) * 32)])
def test_width_rounds_to_a_multiple_of_32(h, w, expected):
    got = seg.input_width(h, w, 1024)
    assert got == expected and got % 32 == 0


def test_square_frame_goes_in_at_1024_by_1024(fake_torch, fake):
    PIL = pytest.importorskip("PIL.Image")
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    seg.segment(img, model=fake)
    call = fake.processor.calls[-1]
    assert call["size"] == {"height": 1024, "width": 1024} and call["return_tensors"] == "pt"
    assert isinstance(call["images"], PIL.Image)


def test_tall_frame_width_follows_the_aspect(fake_torch, fake):
    pytest.importorskip("PIL")
    seg.segment(np.zeros((844, 228, 3), dtype=np.uint8), model=fake)
    assert fake.processor.calls[-1]["size"] == {"height": 1024, "width": seg.input_width(844, 228, 1024)}


def test_input_height_none_passes_no_size_and_a_numpy_array(fake_torch, fake):
    img = np.zeros((30, 50, 3), dtype=np.uint8)
    seg.segment(img, model=fake, input_height=None)
    call = fake.processor.calls[-1]
    assert call["size"] is None and isinstance(call["images"], np.ndarray)


def _coloured_image():
    img = np.zeros((16, 24, 3), dtype=np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 200, 100, 10  # R, G, B all different, so any channel swap is visible
    return img


def test_pil_path_hands_the_processor_rgb_not_bgr(fake_torch, fake):
    pytest.importorskip("PIL")
    seg.segment(_coloured_image(), model=fake)
    got = np.asarray(fake.processor.calls[-1]["images"])
    assert got.shape == (16, 24, 3) and tuple(got[0, 0]) == (200, 100, 10)


def test_numpy_path_hands_the_processor_rgb_not_bgr(fake_torch, fake):
    seg.segment(_coloured_image(), model=fake, input_height=None)
    got = fake.processor.calls[-1]["images"]
    assert tuple(got[0, 0]) == (200, 100, 10) and np.array_equal(got, _coloured_image())


def test_segment_output_shape_and_dtype(fake_torch, fake):
    pytest.importorskip("PIL")
    for ih in (config.SEG_INPUT_HEIGHT, None):
        out = seg.segment(np.zeros((48, 64, 3), dtype=np.uint8), model=fake, input_height=ih)
        assert out.shape == (48, 64) and out.dtype == np.int64


def test_segment_rejects_a_bad_image(fake_torch, fake):
    with pytest.raises(ValueError):
        seg.segment(np.zeros((10, 10), dtype=np.uint8), model=fake)
    with pytest.raises(ValueError):
        seg.segment(np.zeros((10, 10, 3), dtype=np.float32), model=fake)


def test_module_1a_jpeg_frame_feeds_segment(fake_torch, fake):
    """A 640 x 640 Street View frame as module 1a writes it (JPEG), decoded by Pillow to RGB, is a valid input."""
    Image = pytest.importorskip("PIL.Image")
    rgb = np.random.RandomState(0).randint(0, 255, (640, 640, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG")
    buf.seek(0)
    decoded = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
    assert decoded.shape == (640, 640, 3)
    out = seg.segment(decoded, model=fake)
    assert out.shape == (640, 640) and out.dtype == np.int64
    assert fake.processor.calls[-1]["size"] == {"height": 1024, "width": 1024}


# --- building probability (needs torch) -----------------------------------------------------------------------------
def test_building_probability_aggregation():
    torch = pytest.importorskip("torch")
    q, c = 2, 19
    cls = torch.full((1, q, c + 1), -20.0)
    cls[0, 0, BUILDING] = 20.0   # query 0 is a building
    cls[0, 1, 10] = 20.0         # query 1 is sky
    masks = torch.full((1, q, 8, 8), -20.0)
    masks[0, 0, :, :4] = 20.0    # building on the left half
    masks[0, 1, :, 4:] = 20.0    # sky on the right half
    net = lambda **kw: types.SimpleNamespace(class_queries_logits=cls, masks_queries_logits=masks)  # noqa: E731
    m = seg.SegModel(FakeProcessor(), net, dict(enumerate(CITYSCAPES_LABELS)), "cpu", "rev", "id")
    prob = seg.building_probability(np.zeros((20, 30, 3), dtype=np.uint8), model=m)
    assert prob.shape == (20, 30) and prob.dtype == np.float32
    assert prob[:, :5].min() > 0.99 and prob[:, -5:].max() < 0.01
    assert m.processor.calls[-1]["size"] is None  # default is the processor default setting


def test_building_probability_rejects_any_input_height_but_none(fake_torch, fake):
    for ih in (1024, 384, 0):
        with pytest.raises(ValueError, match="tuned"):
            seg.building_probability(np.zeros((10, 10, 3), dtype=np.uint8), model=fake, input_height=ih)
    assert not fake.processor.calls  # refused before any forward pass


def test_seg_measured_with_records_the_three_versions():
    assert set(config.SEG_MEASURED_WITH) == {"torch", "transformers", "opencv"}


def test_config_constants():
    assert config.SEG_MODEL_ID.endswith("swin-small-cityscapes-semantic") and len(config.SEG_REVISION) == 40
    assert config.SEG_CHAIN == {"t": 0.80, "k_open": 0, "k_close": 9, "min_area_ratio": 0.008}
    assert (config.SEG_INPUT_HEIGHT, config.SEG_SIZE_MULTIPLE, config.SEG_PROB_GRID) == (1024, 32, 384)


def test_free_commit_mb_is_a_number_or_none():
    v = seg.free_commit_mb()
    assert v is None or v > 0
