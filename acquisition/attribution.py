"""Google attribution zones as a mask, never as a crop (module 1a).

Why a mask and not a removal
  The Google Maps Platform EEA Terms of Service (last modified 2026-08-26), section 3.2.4, require the
  customer to display attribution and notices "including branding, logos, copyright" and not to modify,
  obscure or delete them. So the stored frame is never painted over or cropped. "Remove the Google mark"
  is implemented as EXCLUSION: ``attribution_mask`` returns the pixels every later stage (keypoints,
  registration, metrics, mosaic weights, quality filters) must ignore. A figure that shows Street View pixels
  carries the credit line stored in the sidecar ``copyright`` field; the package does not draw it on the images it
  writes (orthophotos, strips, report figures), whoever shows or shares one adds it (README, "What is not in this
  repository").

What the marks are (measured on stored 640 x 640 frames, FOV 90 and FOV 30; see ``config.ATTRIBUTION_ZONES``)
  * the "Google" logo, bottom left, fixed in every frame whatever the heading;
  * the copyright box, bottom right, text "(c) Google" in older acquisitions and "(c) 2026 Google" in newer ones.
    The mask covers the widest box seen, so it covers both strings.
  Both marks carry SIFT keypoints (Lowe 2004): the copyright text changed the keypoint counts of identical content.

Declared limit: copyright strings of third-party contributors are longer and have NOT been measured, so a
longer box may leak outside the right zone. No frame with such a string was available (two strings seen).
Sizes other than 640 x 640 are not measured: ``attribution_mask`` raises ``ValueError``, it never scales by guess.

What it never does: touch the bytes on disk.

References
  Google Maps Platform EEA Terms of Service, last modified 2026-08-26, section 3.2.4.
  Lowe, D. G., "Distinctive image features from scale-invariant keypoints", International Journal of Computer
  Vision 60(2), 2004.
"""
import numpy as np

from .. import config


def attribution_mask(width, height):
    """Boolean array (height, width), True where the Google marks are. ValueError for an unmeasured size."""
    zones = config.ATTRIBUTION_ZONES.get((int(width), int(height)))
    if zones is None:
        raise ValueError(f"attribution zones not measured for {width}x{height}; measure before use")
    mask = np.zeros((int(height), int(width)), dtype=bool)
    for r0, r1, c0, c1 in zones.values():
        mask[r0:r1, c0:c1] = True
    return mask


def zone_pixel_count(width, height):
    """Exact number of masked pixels: the union of the configured boxes (used as the test invariant)."""
    return int(attribution_mask(width, height).sum())


def support_radius_px(keypoint_size):
    """Half-width in pixels of the square that influences a SIFT descriptor of this keypoint size."""
    return config.SIFT_SUPPORT_FACTOR * float(keypoint_size)


def keypoint_touches_marks(x, y, keypoint_size, mask):
    """True when the descriptor support of a keypoint at (x, y) overlaps a masked pixel.

    A keypoint whose centre is outside the mask but whose support touches it carries part of the mark in its
    descriptor; a later stage must drop it (the margin follows the support, not a fixed 2 px).
    """
    r = support_radius_px(keypoint_size)
    h, w = mask.shape
    r0, r1 = max(0, int(np.floor(y - r))), min(h, int(np.ceil(y + r)) + 1)
    c0, c1 = max(0, int(np.floor(x - r))), min(w, int(np.ceil(x + r)) + 1)
    return bool(mask[r0:r1, c0:c1].any())
