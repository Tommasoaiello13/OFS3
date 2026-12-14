"""One loader for the segmentation checkpoint, and the two forward settings built on it.

Two settings, each reproducing its source as it ran:

* ``input_height`` an int (default 1024): the recipe of a downstream application (not part of this repository). The image goes in as a PIL image with
  ``size={"height": h, "width": w}``, ``w`` following the aspect ratio rounded to a multiple of 32.
* ``input_height=None``: the processor default recipe. The image goes in as a NumPy array with no ``size``, so the
  checkpoint's own ``preprocessor_config.json`` applies (a square 384 x 384 whatever the aspect ratio).

What it never does: fall back to another checkpoint, reach the network when ``offline=True``, threshold or clean the
label map (that is ``postprocess``), or record provenance (the caller records the setting, the device and
``model.revision`` next to its outputs).

The only module state is the cache of loaded models (``_cache``), cleared by ``release``. torch, transformers and PIL
are imported inside the functions that need them, so importing the package needs none of them.

References
  Cheng, B., Misra, I., Schwing, A. G., Kirillov, A. and Girdhar, R. (2022), "Masked-attention Mask Transformer for
    Universal Image Segmentation", CVPR 2022 (the model).
  Cordts, M. et al. (2016), "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016 (the classes).
"""
import os

import numpy as np

from .. import config
from .labels import BUILDING, CITYSCAPES_LABELS

_cache = {}


class SegModel:
    """A loaded checkpoint: everything a forward pass and a provenance record need, explicitly."""

    def __init__(self, processor, model, id2label, device, revision, model_id):
        self.processor = processor
        self.model = model
        self.id2label = id2label
        self.device = device
        self.revision = revision
        self.model_id = model_id


def _set_offline():
    """Set and assert the offline flags. Must run before ``transformers`` is imported: the flags are read at import."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


def check_labels(id2label):
    """The checkpoint's label names must equal ``CITYSCAPES_LABELS`` in order. Raises ``ValueError`` otherwise."""
    names = [id2label[i] for i in range(len(id2label))]
    if names != list(CITYSCAPES_LABELS):
        raise ValueError("label order of the checkpoint differs from CITYSCAPES_LABELS: %s" % names)


def check_loading_info(info, model_id):
    """A checkpoint that loads with random tensors must never pass: any missing key raises ``ValueError``.

    ``info`` is the dictionary ``from_pretrained(..., output_loading_info=True)`` returns next to the model.
    """
    missing = list(info.get("missing_keys", []))
    if missing:
        raise ValueError("%s: %d checkpoint keys missing, those tensors would be random, e.g. %s"
                         % (model_id, len(missing), missing[:5]))
    # A shape mismatch also leaves the tensor randomly initialised. ``unexpected_keys`` is NOT checked:
    # the default checkpoint carries harmless ones.
    mismatched = list(info.get("mismatched_keys", []))
    if mismatched:
        raise ValueError("%s: %d checkpoint tensors have a mismatched shape, those tensors would be random, e.g. %s"
                         % (model_id, len(mismatched), mismatched[:5]))
    errors = list(info.get("error_msgs", []))
    if errors:
        raise ValueError("%s: loading reported errors, e.g. %s" % (model_id, errors[:3]))


def free_commit_mb():
    """Available commit charge in MB (Windows ``GlobalMemoryStatusEx``, ``ullAvailPageFile``); ``None`` elsewhere or on
    any failure. Measures only: the floor to keep free is the caller's decision."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        s = MS()
        s.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return int(s.ullAvailPageFile / 2 ** 20)
    except Exception:
        return None


def _canonical_device(torch, device):
    """One string per physical device, so ``"cuda"`` and ``"cuda:0"`` share a cache entry."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        return "cuda:0"
    return str(d)


def load(model_id=config.SEG_MODEL_ID, revision=config.SEG_REVISION, device=None, offline=False):
    """Load the processor and the model once per (model id, revision, device) and return a ``SegModel``.

    ``offline=True`` forbids any network access (a checkpoint missing from the local cache raises); the default allows
    the first-use download of the pinned ``revision``. ``device=None`` picks cuda when available, else cpu.
    """
    if offline:
        _set_offline()
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = _canonical_device(torch, device)
    key = (model_id, revision, device)
    if key in _cache:
        return _cache[key]
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    # The env flags are read once, when the Hub client is imported; local_files_only holds even if it was imported
    # first.
    extra = {"local_files_only": True} if offline else {}
    if not offline:
        from ..acquisition import http
        http.install_hub_trust_store()   # the Hub download verifies TLS against the operating system store
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, **extra)
    model, info = Mask2FormerForUniversalSegmentation.from_pretrained(model_id, revision=revision, output_loading_info=True,
                                                                      **extra)
    check_loading_info(info, model_id)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    check_labels(id2label)
    model = model.to(device).eval()
    _cache[key] = SegModel(processor, model, id2label, device, revision, model_id)
    return _cache[key]


def release():
    """Drop every cached model and collect, for a caller that wants the memory back."""
    import gc
    _cache.clear()
    gc.collect()


def input_width(height, width, input_height):
    """Input width of the 1024 setting: ``round(input_height * W / H / 32) * 32`` (the rule of a downstream application, not part of this repository)."""
    m = config.SEG_SIZE_MULTIPLE
    return int(round(input_height * width / height / float(m))) * m


def _check_image(image_rgb):
    a = np.asarray(image_rgb)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError("image must be an HxWx3 uint8 RGB array, got shape %s dtype %s" % (a.shape, a.dtype))
    return a


def _forward(image_rgb, model, input_height):
    """Preprocess and run the network. Returns ``(outputs, (H, W))``."""
    import torch
    rgb = _check_image(image_rgb)
    hh, ww = rgb.shape[:2]
    proc = model.processor
    if input_height is None:
        inputs = proc(images=rgb, return_tensors="pt")
    else:
        from PIL import Image
        w_in = input_width(hh, ww, input_height)
        inputs = proc(images=Image.fromarray(rgb), size={"height": input_height, "width": w_in}, return_tensors="pt")
        assert tuple(inputs["pixel_values"].shape[-2:]) == (input_height, w_in), inputs["pixel_values"].shape
    inputs = inputs.to(model.device)
    with torch.no_grad():
        outputs = model.model(**inputs)
    return outputs, (hh, ww)


def segment(image_rgb, model=None, input_height=config.SEG_INPUT_HEIGHT):
    """Argmax Cityscapes label map ``(H, W)`` int64 of one HxWx3 uint8 RGB image, at the image's own size."""
    model = model if model is not None else load()
    outputs, (hh, ww) = _forward(image_rgb, model, input_height)
    labels = model.processor.post_process_semantic_segmentation(outputs, target_sizes=[(hh, ww)])[0]
    labels = labels.cpu().numpy().astype(np.int64, copy=False)
    assert labels.shape == (hh, ww), labels.shape
    return labels


def building_probability(image_rgb, model=None, input_height=None):
    """Per-pixel probability of the building class, ``(H, W)`` float32, from the query logits.

    The aggregation that the tuned post-processing chain thresholds, after the semantic inference of Mask2Former
    (Cheng et al. 2022): mask logits resized to ``SEG_PROB_GRID`` square, class softmax without the no-object class, mask sigmoid, their einsum, bilinear resize to
    the image size, L1 normalisation over the classes. It is not a function of the argmax label map.

    Only ``input_height=None`` is accepted: the chain was tuned on the processor default and no other setting is
    validated against it.
    """
    if input_height is not None:
        raise ValueError("building_probability supports input_height=None only: the tuned chain was tuned on the "
                         "processor default (384 x 384), got %r" % (input_height,))
    import torch
    model = model if model is not None else load()
    outputs, (hh, ww) = _forward(image_rgb, model, input_height)
    grid = (config.SEG_PROB_GRID, config.SEG_PROB_GRID)
    masks = torch.nn.functional.interpolate(outputs.masks_queries_logits, size=grid, mode="bilinear", align_corners=False)
    classes = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]
    segmentation = torch.einsum("bqc, bqhw -> bchw", classes, masks.sigmoid())
    resized = torch.nn.functional.interpolate(segmentation[0].unsqueeze(0), size=(hh, ww), mode="bilinear",
                                              align_corners=False)[0]
    normalised = resized / resized.sum(dim=0, keepdim=True).clamp_min(1e-12)
    return normalised[BUILDING].cpu().numpy().astype(np.float32)


def building_probability_streamed(image_rgb, model=None, input_height=None):
    """``building_probability`` for a canvas whose full size 19 channel tensor the device refuses.

    ``building_probability`` holds that tensor twice, resized and normalised, though only one channel and the sum over
    the channels are read. On a 12 GiB GPU the second one is refused on canvases of 24.7 Mpx with 8.54 GiB reported free.
    Here one channel is resized at a time, so at most four single channel tensors exist at the image size.

    Contract with ``building_probability`` on the same input: ``building_mask_tuned`` of the two is equal in every
    pixel, and their maximum absolute difference is at most 1e-5. The sum accumulates in another order, so the last
    float32 bits may differ. Everything before the resize is the same aggregation, and the same refusal of any
    ``input_height`` but None.
    """
    if input_height is not None:
        raise ValueError("building_probability_streamed supports input_height=None only: the tuned chain was tuned on the "
                         "processor default (384 x 384), got %r" % (input_height,))
    import torch
    model = model if model is not None else load()
    outputs, (hh, ww) = _forward(image_rgb, model, input_height)
    grid = (config.SEG_PROB_GRID, config.SEG_PROB_GRID)
    masks = torch.nn.functional.interpolate(outputs.masks_queries_logits, size=grid, mode="bilinear", align_corners=False)
    classes = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]
    segmentation = torch.einsum("bqc, bqhw -> bchw", classes, masks.sigmoid())
    total, share = None, None
    for c in range(segmentation.shape[1]):
        r = torch.nn.functional.interpolate(segmentation[:1, c:c + 1], size=(hh, ww), mode="bilinear",
                                            align_corners=False)[0, 0]
        if c == BUILDING:
            share = r
        total = r.clone() if total is None else total.add_(r)
        del r
    return (share / total.clamp_min(1e-12)).cpu().numpy().astype(np.float32)
