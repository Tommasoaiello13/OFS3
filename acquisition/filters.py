"""Image-quality verdicts for a paid Street View frame (module 1a).

What it does
  Reads one decoded RGB frame and returns ``(verdict, values)`` with verdict in ``ok``, ``placeholder``,
  ``night``, ``indoor_or_uniform``. It never deletes or alters anything: the caller keeps the paid bytes and
  writes the verdict beside them.

Method (thresholds in ``config.FILTERS``)
  * grey level = Pillow's ITU-R 601-2 luma ``L`` = R * 299/1000 + G * 587/1000 + B * 114/1000, in Pillow's
    16-bit fixed-point form L = (19595 R + 38470 G + 7471 B + 0x8000) >> 16, so the numbers equal those of
    ``Image.convert("L")``;
  * placeholder: mean inside [220, 230] and std <= 5;
  * night: mean < 50;
  * indoor or uniform: std < 10, modal colour share > 0.90 and std < 5.
  * recalibration on measured data: the real "no imagery" frame (24 of 24 placeholder frames bought)
    reads std 5.02 with the attribution zones masked out, because it carries the line "Sorry, we have no
    imagery here." at the centre, so the std test alone misses it. The rule gains a second branch inside the
    mean band, modal colour share >= ``placeholder_share_min`` (0.90; measured 0.9963 on the 24 placeholders,
    at most 0.36 on 1049 other real frames). The primary detector is the API itself
    (``return_error_code=true``, HTTP 404); this filter is the second net. Pixels where ``mask`` is True (the Google marks) are ignored, because the
    marks alone lift the std of an empty frame from about 0 to about 10.

What it never does: decide that a frame is unusable. A verdict is a label.

References
  Pillow documentation, ``Image.convert``, mode "L": ITU-R 601-2 luma transform.
"""
import numpy as np

from .. import config


def to_gray(rgb):
    """Luma of an (H, W, 3) uint8 array, identical to Pillow's ``convert("L")`` (integer ITU-R 601-2)."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("expected an (H, W, 3) RGB array")
    r = arr[..., 0].astype(np.uint32)
    g = arr[..., 1].astype(np.uint32)
    b = arr[..., 2].astype(np.uint32)
    return ((19595 * r + 38470 * g + 7471 * b + 0x8000) >> 16).astype(np.uint8)


def _modal_share(rgb, keep):
    """Share of the most frequent exact colour among the kept pixels (the ``getcolors`` rule)."""
    arr = np.asarray(rgb)[..., :3]
    if keep is not None:
        pixels = arr[keep].astype(np.uint32)
    else:
        pixels = arr.reshape(-1, 3).astype(np.uint32)
    packed = (pixels[:, 0] << 16) | (pixels[:, 1] << 8) | pixels[:, 2]
    _, counts = np.unique(packed, return_counts=True)
    return float(counts.max() / packed.size)


def verdict(rgb_array, mask=None):
    """Return ``(verdict, values)``; ``values`` holds ``mean``, ``std``, ``uniform_share`` (None when the verdict did not need it) and ``pixels``."""
    f = config.FILTERS
    gray = to_gray(rgb_array)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != gray.shape:
            raise ValueError(f"mask shape {mask.shape} does not match frame shape {gray.shape}")
        keep = ~mask
        pixels = gray[keep]
    else:
        keep = None
        pixels = gray.ravel()
    if pixels.size == 0:
        raise ValueError("every pixel is masked")
    mean = float(pixels.mean())
    std = float(pixels.std())
    # The modal colour share costs a sort of every pixel (about 15 of 25 ms per frame). It decides
    # only when the mean sits in the placeholder band or the std is below the uniform bound, so it is computed
    # on demand; the verdict is identical by construction. ``uniform_share`` is None when it was not needed.
    in_band = f["placeholder_mean_min"] <= mean <= f["placeholder_mean_max"]
    share = _modal_share(rgb_array, keep) if (in_band or std < f["uniform_min_std"]) else None
    values = {"mean": mean, "std": std, "uniform_share": share, "pixels": int(pixels.size)}
    if in_band and (std <= f["placeholder_std_max"] or share >= f["placeholder_share_min"]):
        return "placeholder", values
    if mean < f["night_mean_max"]:
        return "night", values
    if std < f["uniform_min_std"] and share > f["uniform_share_min"] and std < f["uniform_std_max"]:
        return "indoor_or_uniform", values
    return "ok", values
