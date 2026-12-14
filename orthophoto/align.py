"""Alignment between stations on the composed facade: how far apart two warped stations put the same wall patch.

What it does
  Every station is warped onto the main station's wall plane (``warp``). On that plane a point of the wall lands on the
  same window pixel in every station; a point off the plane by a depth dz (a balcony front, a tree, a car) lands about
  ``ppm * B * dz / d`` pixels apart in two stations a baseline B apart at wall distance d (plane induced parallax). Where
  two stations overlap, the merged image can therefore show the front of one balcony next to the floor of another. The
  grade's cell classes (``grade``) say whether a cell was seen, not whether the stations agree on it; this module
  measures the agreement.

  For each pair of stations, on square patches of ``PATCH_PX`` px on a grid of step ``STEP_PX`` inside the band rows:
    1. the patch counts when both stations are valid on at least ``MIN_VALID`` of it, both have texture (grey standard
       deviation at least ``MIN_STD``) and, when labels are given, neither station labels more than ``EXCLUDE_MAX`` of it
       sky or vegetation (cloud texture and leaves give offsets that are not the wall's);
    2. the offset is the phase correlation shift between the two grey patches, each multiplied by a Hanning window
       before the call, kept when the response is at least ``MIN_RESP``. The window is applied by hand, as ``render``
       does: ``cv2.phaseCorrelate(a, b, window)`` multiplies the window into ``a`` and ``b`` in
       place when the transform size is already optimal, and 64 is (OpenCV 4.13 ``phasecorr.cpp``), while the patches here
       are views of one grey array, so the write would reach every overlapping patch after it. The first call equals the
       hand windowed call (checked on 5 stored facades);
    3. acceptance: the integer shift of the same patch by zero mean normalised cross correlation over ``SEARCH_PX``
       (``ncc_shift``) is the independent check. A patch is AGREED when the two shifts lie within ``AGREE_PX`` and the
       NCC surface has no second local maximum reaching ``PEAK_RATIO_MAX`` of the peak (a repeated window bay gives
       near equal peaks one bay apart, and both estimators can lock onto the wrong one); AMBIGUOUS otherwise;
       UNCHECKED when the search window leaves the image or the NCC peak lies on the search edge;
    4. a patch whose centre lies in the lowest ``GROUND_M`` of the band is a ground patch (shops, cars, people); the
       others are wall patches.
  ``alignment`` returns, for the wall patches and apart for the ground patches, the 50th and 90th percentiles of the
  offset magnitude of the AGREED patches in px and in metres, the share of them over ``OVER_PX``, and the agreed,
  ambiguous and unchecked shares of all counted patches (reported apart, never folded into the percentiles).

Validation
  On stored warps of real facades: rolls of 0, 2, 5, 10 px read
  with error p90 at most 0.33 px; a shift growing linearly from 0 to 8 px across the window (a plane at another depth
  and slant) reads within 0.67 px at every agreed patch; a step of 6 px between two halves reads right inside each
  half. ``tests/test_align.py`` holds the same checks on synthetic texture, and a tiled texture reads AMBIGUOUS.

Inputs
  The warped station images in the composition window (K, H, W, 3), their validity (K, H, W), optionally their labels
  (K, H, W) Cityscapes ids, the band rows in window rows, the pixel density ``ppm`` and optionally the facade columns.
  The stored windows are in OpenCV channel order (BGR); ``to_gray`` takes the order explicitly.

Sources
  Phase correlation: Kuglin and Hines (1975), equation 1; implementation OpenCV ``cv2.phaseCorrelate`` with
  ``cv2.createHanningWindow``. Plane induced parallax: Hartley and Zisserman (2004), section 13.3, figure 13.7.
  Cityscapes classes: Cordts et al. (2016).
  Starting point: an earlier seam measurement (patch grid, the four thresholds). It does not
  reproduce the rows of that script's first run, which passed the window to
  ``phaseCorrelate`` (item 2); the gap is not explained.

Choices that are ours, not sourced
  ``PATCH_PX = 64``, ``STEP_PX = 32``, ``MIN_VALID = 0.9``, ``MIN_STD = 4.0``, ``MIN_RESP = 0.10``, ``GROUND_M = 4.0``,
  ``OVER_PX = 3.0``, ``EXCLUDE_MAX = 0.1``, ``EXCLUDE_CLASSES``, ``SEARCH_PX = 32``, ``AGREE_PX = 1.5``,
  ``PEAK_EXCL_PX = 3``, ``PEAK_RATIO_MAX = 0.9``.

What it refuses to claim
  An offset is between two stations, not against the truth: a patch where both stations are wrong the same way reads 0.
  One shift per patch: a balcony narrower than the patch is not resolved, and an AGREED patch across a step reads one
  side. The offset says the stations disagree, not which one is right. The percentiles cover the agreed
  patches only, a median of 28 % of the counted wall patches on the 26 stored compositions; on the others the two
  estimators read different shifts or the NCC peak is not clear, so the percentiles do not describe the whole wall.

References
----------
Kuglin, C. D., Hines, D. C., "The Phase Correlation Image Alignment Method", Proc. IEEE Int. Conf. on Cybernetics and
Society, 1975, pp. 163-165.
Hartley, R., Zisserman, A., Multiple View Geometry in Computer Vision, 2nd ed., Cambridge University Press, 2004.
Cordts, M., et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.
"""
from __future__ import annotations

import cv2
import numpy as np

from ofs3.segmentation.labels import CITYSCAPES_LABELS

PATCH_PX = 64                   # patch side, px (ours)
STEP_PX = 32                    # grid step, px (ours)
MIN_VALID = 0.9                 # both stations valid on at least this share of the patch (ours)
MIN_STD = 4.0                   # grey standard deviation above this in both patches, grey levels (ours)
MIN_RESP = 0.10                 # phase correlation response at least this (ours)
SEARCH_PX = 32                  # NCC search radius around the patch, px: half the patch, the phase correlation range (ours)
AGREE_PX = 1.5                  # a patch is agreed when phase correlation and NCC shifts lie within this, px (ours)
PEAK_EXCL_PX = 3                # radius around the NCC peak left out when the second peak is sought, px (ours)
PEAK_RATIO_MAX = 0.9            # a patch is ambiguous when the second NCC peak reaches this share of the first (ours;
                                # repeated window bays give near equal peaks one bay apart)
GROUND_M = 4.0                  # patches centred in the lowest this many metres of the band are ground patches (ours)
OVER_PX = 3.0                   # an offset above this is reported as a visible disagreement, px (ours)
EXCLUDE_CLASSES = ("sky", "vegetation")     # labels that take a patch out (ours)
EXCLUDE_IDS = np.array([CITYSCAPES_LABELS.index(n) for n in EXCLUDE_CLASSES])
EXCLUDE_MAX = 0.1               # a patch leaves when either station labels more than this share EXCLUDE_CLASSES (ours)
COLUMNS = ("a", "b", "x", "y", "dx", "dy", "mag", "resp", "ncc_dx", "ncc_dy", "peak_ratio", "status")
AGREED, AMBIGUOUS, UNCHECKED = 1, 0, -1     # status codes of a patch row


def ncc_shift(gray_a, gray_b, x, y):
    """Integer shift ``(dx, dy)`` of station b's patch at ``(x, y)`` relative to station a, by zero mean normalised cross
    correlation over a search window of ``SEARCH_PX`` around the patch in station a (``cv2.matchTemplate``,
    ``TM_CCOEFF_NORMED``), with the sign convention of ``cv2.phaseCorrelate(a, b)``: content at column x in b is at
    column x - dx in a; returned as ``(dx, dy, peak_ratio)``, the ratio of the highest OTHER local maximum (a maximum
    over its ``2 * PEAK_EXCL_PX + 1`` square, farther than ``PEAK_EXCL_PX`` from the peak) to the peak: near 1 on a
    repeated pattern, low on a unique match. The flank of the main peak is not a local maximum, so a broad peak does
    not read as ambiguous. ``None`` when the search window leaves the
    image or the peak lies on its edge (the true shift may lie outside the search)."""
    P, S = PATCH_PX, SEARCH_PX
    H, W = gray_a.shape
    if y - S < 0 or x - S < 0 or y + P + S > H or x + P + S > W:
        return None
    cc = cv2.matchTemplate(gray_a[y - S:y + P + S, x - S:x + P + S], gray_b[y:y + P, x:x + P], cv2.TM_CCOEFF_NORMED)
    iy, ix = np.unravel_index(int(cc.argmax()), cc.shape)
    if ix in (0, 2 * S) or iy in (0, 2 * S):
        return None
    first = float(cc[iy, ix])
    lm = cc >= cv2.dilate(cc, np.ones((2 * PEAK_EXCL_PX + 1, 2 * PEAK_EXCL_PX + 1), np.uint8))
    lm[max(0, iy - PEAK_EXCL_PX):iy + PEAK_EXCL_PX + 1, max(0, ix - PEAK_EXCL_PX):ix + PEAK_EXCL_PX + 1] = False
    second = float(cc[lm].max()) if lm.any() else -1.0
    ratio = max(second, 0.0) / first if first > 0 else 1.0
    return float(S - ix), float(S - iy), ratio


def to_gray(images, order="BGR"):
    """``(K, H, W)`` float32 grey of ``(K, H, W, 3)`` uint8 images in channel ``order`` ``"BGR"`` or ``"RGB"``."""
    code = {"BGR": cv2.COLOR_BGR2GRAY, "RGB": cv2.COLOR_RGB2GRAY}[order]
    return np.stack([cv2.cvtColor(np.ascontiguousarray(im), code).astype(np.float32) for im in images])


def patch_offsets(gray, valid, rows, labels=None, cols=None):
    """Offsets of every counted patch of every station pair: ``(n, 12)`` float array, columns ``COLUMNS`` (station a,
    station b, patch left column, patch top row, dx, dy, magnitude, response, NCC dx, NCC dy, NCC peak ratio, status);
    the three NCC columns are NaN on an UNCHECKED row.

    ``gray`` (K, H, W) float32, ``valid`` (K, H, W) bool, ``rows = (r0, r1)`` window rows, ``labels`` (K, H, W) or
    ``None`` (no label exclusion), ``cols = (c0, c1)`` inclusive window columns or ``None`` (all). Patch tops run over
    ``range(r0, r1 - PATCH_PX, STEP_PX)`` and lefts over ``range(c0, c1 + 1 - PATCH_PX, STEP_PX)``."""
    K, H, W = valid.shape
    r0, r1 = int(rows[0]), int(rows[1])
    c0, c1 = (0, W - 1) if cols is None else (int(cols[0]), int(cols[1]))
    P = PATCH_PX
    win = cv2.createHanningWindow((P, P), cv2.CV_32F)
    excl = None if labels is None else np.isin(labels, EXCLUDE_IDS)
    out = []
    for a in range(K):
        for b in range(a + 1, K):
            both = valid[a] & valid[b]
            for y in range(r0, r1 - P, STEP_PX):
                for x in range(c0, c1 + 1 - P, STEP_PX):
                    if both[y:y + P, x:x + P].mean() < MIN_VALID:
                        continue
                    if excl is not None and (excl[a, y:y + P, x:x + P].mean() > EXCLUDE_MAX
                                             or excl[b, y:y + P, x:x + P].mean() > EXCLUDE_MAX):
                        continue
                    pa, pb = gray[a, y:y + P, x:x + P], gray[b, y:y + P, x:x + P]
                    if pa.std() < MIN_STD or pb.std() < MIN_STD:
                        continue
                    (dx, dy), resp = cv2.phaseCorrelate(pa * win, pb * win)
                    if resp < MIN_RESP:
                        continue
                    nc = ncc_shift(gray[a], gray[b], x, y)
                    if nc is None:
                        st, nc = UNCHECKED, (np.nan, np.nan, np.nan)
                    elif nc[2] < PEAK_RATIO_MAX and np.hypot(dx - nc[0], dy - nc[1]) <= AGREE_PX:
                        st = AGREED
                    else:
                        st = AMBIGUOUS
                    out.append((a, b, x, y, dx, dy, float(np.hypot(dx, dy)), resp, nc[0], nc[1], nc[2], st))
    return np.array(out, float) if out else np.zeros((0, len(COLUMNS)))


def summary(mag, ppm):
    """50th and 90th percentile of ``mag`` in px and m, and the share over ``OVER_PX``; ``None`` fields when empty."""
    if mag.size == 0:
        return dict(n=0, p50_px=None, p90_px=None, p50_m=None, p90_m=None, share_over_px=None)
    p50, p90 = (float(np.percentile(mag, q)) for q in (50, 90))
    return dict(n=int(mag.size), p50_px=round(p50, 2), p90_px=round(p90, 2), p50_m=round(p50 / ppm, 3),
                p90_m=round(p90 / ppm, 3), share_over_px=round(float((mag > OVER_PX).mean()), 4))


def alignment(gray, valid, rows, ppm, labels=None, cols=None, return_rows=False):
    """The alignment record of one composed window: ``wall`` and ``ground`` summaries (``summary``), the ground split
    row, the thresholds; with ``return_rows`` also the patch rows of ``patch_offsets``."""
    R = patch_offsets(gray, valid, rows, labels=labels, cols=cols)
    split = float(rows[1] - GROUND_M * ppm)
    ground = (R[:, 3] + PATCH_PX / 2) > split if len(R) else np.zeros(0, bool)
    out = dict(ground_from_row=round(split, 1), over_px=OVER_PX, agree_px=AGREE_PX, min_resp=MIN_RESP,
               labels_excluded=labels is not None)
    for name, sel in (("wall", ~ground), ("ground", ground)):
        st = R[sel, 11] if len(R) else np.zeros(0)
        n = int(st.size)
        out[name] = summary(R[sel][st == AGREED, 6] if len(R) else np.zeros(0), ppm)
        out[name].update(patches=n, agreed_share=round(float((st == AGREED).mean()), 4) if n else None,
                         ambiguous_share=round(float((st == AMBIGUOUS).mean()), 4) if n else None,
                         unchecked_share=round(float((st == UNCHECKED).mean()), 4) if n else None)
    return (out, R) if return_rows else out
