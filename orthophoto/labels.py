"""Semantic labels of the warped windows, the step between ``warp.stage`` and the composer.

The composer takes labels ``(K, H, W)`` on the warped windows (``render.prepare``, ``render.product``); this module
produces them from the images alone, so a new address needs no stored array. Mask2Former on Cityscapes classes
(Cheng et al. 2022; Cordts et al. 2016, see References),
through ``ofs3.segmentation``: the checkpoint, its pinned revision and the input recipe live there and only
there.

Ported from earlier study code kept outside this repository, with the same order of operations: invalid pixels are
zeroed before the network, BGR is converted to RGB, one forward pass runs per window, and the labels come back at the
window's own size. Two things differ: the loader here pins the checkpoint revision and picks the device, where the
earlier code ran on the CPU; a BGR window goes in through ``cv2.cvtColor`` in both, so the input bytes are the same.

``strip_width_in`` is the strip form of the earlier study, run on 15 cases at 576 input px: memory follows the strip,
not the window. The strip labels are not the whole window labels: on one tested facade they differ on 1.55 % of the
valid pixels, so which form is used is the caller's explicit choice.

What it never does: threshold or clean a label map, touch the windows it is given, or fall back to another model. Returns
are per window, so a failed forward fails the case.

References
----------
Cheng, B., Misra, I., Schwing, A. G., Kirillov, A., Girdhar, R., "Masked-attention Mask Transformer for Universal
Image Segmentation", CVPR 2022.
Cordts, M., et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.
"""
import cv2
import numpy as np

from ofs3 import config, segmentation

STRIP_OVERLAP_IN = 64
"""Network input px of context kept on each side of a strip, then discarded. Ours, from the studied run; no source."""


def strip_labels(rgb, model, input_height, strip_width_in):
    """Labels of an RGB window cut in vertical strips of network input width at most ``strip_width_in``, the same input
    height so the same resolution, each with ``STRIP_OVERLAP_IN`` input px of context on both sides; the kept centres tile
    the window. A window that fits is one forward."""
    hh, ww = rgb.shape[:2]
    k = input_height / hh
    if ww * k <= strip_width_in:
        return segmentation.segment(rgb, model, input_height)
    sw, ov = int(strip_width_in / k), int(STRIP_OVERLAP_IN / k)
    out = np.zeros((hh, ww), np.int64)
    a = 0
    while True:
        lo, hi = max(0, a - ov), min(ww, a - ov + sw)
        seg = segmentation.segment(rgb[:, lo:hi].copy(), model, input_height)
        keep_hi = ww if hi >= ww else hi - ov
        out[:, a:keep_hi] = seg[:, a - lo:keep_hi - lo]
        if keep_hi >= ww:
            return out
        a = keep_hi


def window_labels(img_bgr, valid, model, input_height, strip_width_in=None):
    """Label map ``(H, W)`` int16 of one warped window: ``img_bgr`` ``(H, W, 3)`` uint8, ``valid`` ``(H, W)`` bool.
    ``strip_width_in`` None is one forward on the whole window, an int is ``strip_labels``."""
    if img_bgr.shape[:2] != valid.shape:
        raise ValueError("window %s and validity %s differ in shape" % (img_bgr.shape[:2], valid.shape))
    panel = img_bgr.copy()
    panel[~valid] = 0
    rgb = cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)
    if strip_width_in is None:
        return segmentation.segment(rgb, model, input_height).astype(np.int16)
    return strip_labels(rgb, model, input_height, strip_width_in).astype(np.int16)


def labels_of(warped, model=None, input_height=config.SEG_INPUT_HEIGHT, strip_width_in=None, log=None):
    """Labels ``(K, H, W)`` int16 of the warped windows ``[(img_bgr, valid), ...]``, in station order.

    ``warped`` is the ``warped`` entry of ``warp.stage``. ``model`` a ``segmentation.load`` result, None loads the default
    once per process. ``input_height`` as ``segmentation.segment``; the default is the setting of the earlier chain.
    ``strip_width_in`` as ``window_labels``. The FOV 90 labels of the main station are one more call, ``window_labels`` on
    ``warped90_main``.
    """
    log = log or (lambda m: None)
    model = model if model is not None else segmentation.load()
    out = []
    for k, (img, ok) in enumerate(warped):
        out.append(window_labels(img, ok, model, input_height, strip_width_in))
        log("labels: window %d of %d, classes %s" % (k + 1, len(warped), np.unique(out[-1]).tolist()))
    return np.stack(out)
