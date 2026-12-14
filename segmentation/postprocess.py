"""Building masks from the label map or from the building probability.

``building_mask`` is the plain argmax rule. ``apply_chain`` is the tuned chain: it thresholds
the building PROBABILITY (``model.building_probability``), not the label map. ``largest_component`` reduces a mask to
its largest 4-connected component. OpenCV is imported inside the functions that use it.
"""
import numpy as np

from .. import config
from .labels import BUILDING


def building_mask(label_map):
    """uint8 {0, 1} mask of the pixels labelled building in an argmax label map."""
    return (np.asarray(label_map) == BUILDING).astype(np.uint8)


def apply_chain(prob_map, t, k_open, k_close, min_area_ratio):
    """Building probability -> threshold ``t`` (pixel kept when ``prob >= t``) -> elliptical opening ``k_open`` ->
    elliptical closing ``k_close`` (a kernel below 2 disables its step) -> drop 8-connected components smaller than
    ``min_area_ratio`` of the image area (0 keeps all). Returns a uint8 {0, 1} mask of the input size."""
    import cv2

    prob = np.asarray(prob_map, dtype=np.float32)
    mask = (prob >= float(t)).astype(np.uint8)

    if k_open and int(k_open) >= 2:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k_open), int(k_open)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if k_close and int(k_close) >= 2:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k_close), int(k_close)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if min_area_ratio and float(min_area_ratio) > 0.0:
        min_area = float(min_area_ratio) * mask.shape[0] * mask.shape[1]
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8, ltype=cv2.CV_32S)
        kept = np.zeros_like(mask)
        for label in range(1, num_labels):  # label 0 is the background
            if stats[label, cv2.CC_STAT_AREA] >= min_area:
                kept[labels == label] = 1
        mask = kept

    return mask.astype(np.uint8)


def largest_component(mask):
    """The largest 4-connected component of a binary mask as uint8 {0, 1}; all zeros when the mask is empty.

    Components are numbered in raster-scan order of their first pixel and the first of equal areas wins, which is what
    ``scipy.ndimage.label`` with its default structure followed by ``max(regions, key=area)`` gives.
    """
    import cv2

    m = (np.asarray(mask) > 0).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(m, connectivity=4)
    if num_labels <= 1:
        return np.zeros_like(m)
    areas = np.bincount(labels.ravel(), minlength=num_labels)[1:]
    return (labels == (int(np.argmax(areas)) + 1)).astype(np.uint8)


def building_mask_tuned(prob_map, params=None, largest_only=False):
    """The tuned chain (``config.SEG_CHAIN`` unless ``params`` is given), optionally reduced to the largest component.
    Always returns a uint8 mask; an empty result is all zeros, never None."""
    p = params if params is not None else config.SEG_CHAIN
    mask = apply_chain(prob_map, t=p["t"], k_open=p["k_open"], k_close=p["k_close"], min_area_ratio=p["min_area_ratio"])
    if largest_only:
        mask = largest_component(mask)
    return mask
