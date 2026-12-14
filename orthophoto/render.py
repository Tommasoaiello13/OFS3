"""render: the image of the composed facade, from the warped windows, the owner map and the masks.

What it does
  Takes the warped window of every station (main first), their validity, the owner map and the masks the owner module
  computes, and returns the facade image a reader sees:
  * ``main_union``: window 0 is the FOV 30 pixel where it is valid and clean, else the FOV 90 main pixel (window union);
  * ``suppress_watermark``: a watermark pixel of a station is dropped where another station is valid and clean (watermark suppression);
  * ``gains`` and ``apply_gains``: one gain per station so the overlaps agree in mean grey (gain compensation);
  * ``multiband``: a five band blend that keeps the owner choice and only softens the transition (multiband blend);
  * ``paint_hatch``: the masked cells painted with a two tone hatch after the blend;
  * ``doubled``: the blended pixels where the two owners are measured more than 1 px apart;
  * ``crop``: the facade rows and columns, the pixels no station sees drawn in the opposite diagonal hatch (crop).
  It invents no pixel: a pixel with no station is drawn in the no source hatch and counted, never filled from a neighbour.
  A flat mid grey reads as paint on the wall; a hatch tells a reader that no station sees the pixel.

Formulas
  Gains, Brown and Lowe (2007) eq. (27) to (29), section 6: with ``R(i, j)`` the pixels valid in both stations,
  ``N_ij = |R(i, j)|`` and ``Ibar_ij`` the mean grey of station i over ``R(i, j)``, the error
  ``e = 1/2 sum_i sum_j N_ij ((g_i Ibar_ij - g_j Ibar_ji)^2 / sigma_N^2 + (1 - g_i)^2 / sigma_g^2)`` is quadratic and is
  solved in closed form: ``A g = b`` with ``A_kk = sum_j N_kj (2 Ibar_kj^2 / sigma_N^2 + 1 / sigma_g^2)``,
  ``A_kj = -2 N_kj Ibar_kj Ibar_jk / sigma_N^2``, ``b_k = sum_j N_kj / sigma_g^2``; ``sigma_N = 10`` (I in 0..255) and
  ``sigma_g = 0.1``, the values of the source.
  Blend, Brown and Lowe (2007) section 7, eq. (31) to (38): band ``B_(k+1) = I_k - I_(k+1)``, images and weights blurred in
  cascade with ``sigma'_k = sqrt(2 k + 1) sigma``; each band is the weighted sum over the stations divided by the sum of
  the weights; five bands and ``sigma = 5`` px (figure 7 caption).

Sources
  * Brown and Lowe (2007): eq. (27) to (29), section 6, sigma_N = 10 and sigma_g = 0.1; eq. (31) to (38),
    section 7; "5 bands and sigma = 5 pixels" (figure 7 caption).
  * The method of Burt and Adelson (1983) that Brown and Lowe cite is used as they state it; the original is not
    consulted here.
  * Phase correlation for the misregistration of ``doubled``: Kuglin and Hines (1975), as named by the earlier
    implementation; the original is not consulted here.

Declared deviations from the source (as in the earlier implementation, unchanged)
  * DEVIATION 1. Brown and Lowe also start from a one hot map, the max-weight map of eq. (31), but they set its 1 where
    the image centre weight of image i is the largest; here the 1 of station k is set by the owner, ``owner == k``,
    so the owner choice (occluders, angle) is kept and only the transition is blended.
  * DEVIATION 2. The windows do not cover the whole frame: every blur of an image is a normalised convolution
    ``G(I m) / G(m)`` with ``m`` the validity of that station. Brown and Lowe's images are full rectangles.
  * DEVIATION 3. The bands are the differences plus the low pass residual blended with the last weight, so identical
    images recombine into themselves. Brown and Lowe write only the differences, eq. (35).
  * DEVIATION 4. Eq. (29) is summed over pairs i != j. The term i = j has no photometric error, but its prior term
    (1 - g_i)^2 / sigma_g^2 carries the weight N_ii, so the prior here is weaker than in the source by that weight.
    Kept as in the earlier implementation.
  * DEVIATION 5. The occluder pixels of every station (``exclude``) leave the overlap ``R(i, j)``: eq. (28) assumes both
    images show the same surface over ``R(i, j)``, which an object in front of the wall breaks. Ours, not in the source.

Constants of our own (never presented as sourced)
  ``HATCH_TONES = (80, 200)`` and ``HATCH_PERIOD_PX = 8``: the paint of a masked cell, along one diagonal, never 0 (a black
  void). ``HATCH_NO_SOURCE_TONES = (80, 200)``: the paint of a pixel no station sees, the same tones along the opposite
  diagonal, so image, masked and unseen stay three statements a reader tells apart. ``CROP_MARGIN_TOP_PX = 40``:
  rows kept above the cornice row of ``extent``; it has the value of ``extent.CORNICE_MARGIN_PX`` but is a separate
  constant. ``OCC_DILATE_PX = 16``, ``TRANSIENT_OCCLUDERS``, ``PC_PATCH_PX = 32``, ``PC_MIN_RESPONSE = 0.1``,
  ``MISREG_MAX_PX = 1``, ``MIX_WEIGHT_MIN = 0.01``, ``DISAGREE_K = 3``: ours.

Order sensitive arithmetic
  ``multiband`` accumulates float32 sums station by station and band by band; ``gains`` solves one ``np.linalg.solve`` on the
  live rows. Any reordering of those loops changes the last bit of the output; the equality with the earlier implementation
  holds for this order only. Run with one BLAS thread.

Kept in this module although not render functions, and what is left out
  The product writer below the render functions also lives here: the watermark geometry (``canvas_watermark_flags``,
  ``fov90_watermark_masks``, ``fov30_watermark_mask``, ``watermark_masks``), which rebuilds the canvases and repeats the
  warp of ``canvas`` and ``warp``; the FOV 90 label lookup on disk (``find_fov90_labels``); ``product`` and the record
  assembly ``product_record``. Left out: the seam and swap records and the frontal and reference perspective options
  of the earlier ``polish_case`` routine. The owner, the tiers and the masked cells come from ``owner``; render never
  computes them: ``product`` calls ``owner.masks`` and ``owner.compose_arrays``, ``finish`` receives the result. The product order of the earlier implementation is ``prepare`` (window union, watermark suppression, void
  watermark), the gains, the owner (caller), then ``finish`` (blend, doubled, no source hatch of the void watermark
  pixels, masked hatch, crop).

What it refuses to claim
  A blended pixel is not a measured pixel: ``mix`` and ``doubled`` say where the blend mixes two owners and where those
  owners disagree in position. A cell in the masked hatch is a cell the owner module masked. The crop's top row comes from the
  ``extent`` cornice, which on a window that starts at the building top is the window edge, not a measured cornice.

References
----------
Brown, M., Lowe, D. G., "Automatic Panoramic Image Stitching using Invariant Features", International Journal of
Computer Vision 74(1), 59-73, 2007.
Burt, P. J., Adelson, E. H., "A Multiresolution Spline with Application to Image Mosaics", ACM Transactions on
Graphics 2(4), 217-236, 1983.
Kuglin, C. D., Hines, D. C., "The Phase Correlation Image Alignment Method", Proc. IEEE Int. Conf. on Cybernetics and
Society, 1975, pp. 163-165.
Hartley, R., Zisserman, A., Multiple View Geometry in Computer Vision, 2nd ed., Cambridge University Press, 2004.
"""
from __future__ import annotations

import gc
import glob
import hashlib
import math
import os

import cv2
import numpy as np

from ofs3.segmentation.labels import CITYSCAPES_LABELS

from . import canvas, extent, owner, warp

IDS = {n: i for i, n in enumerate(CITYSCAPES_LABELS)}
BUILDING = IDS["building"]

SIGMA_N = 10.0                  # Brown and Lowe 2007 section 6: intensity error std, I in 0..255
SIGMA_G = 0.1                   # Brown and Lowe 2007 section 6: gain std
N_BANDS = 5                     # Brown and Lowe 2007 figure 7: "5 bands and sigma = 5 pixels"
BAND_SIGMA_PX = 5.0
TRANSIENT_OCCLUDERS = ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")   # ours
OCC_DILATE_PX = 16              # ours: reach of the detail bands of a person, sqrt(5^2 + 8.7^2 + 11.2^2) = 15 px, rounded up
CROP_MARGIN_TOP_PX = 40         # ours: rows kept above the cornice row
HATCH_TONES = (80, 200)         # ours: two tone hatch of a masked cell, never 0
HATCH_NO_SOURCE_TONES = (80, 200)  # ours: hatch of a pixel no station sees, drawn along the opposite diagonal
HATCH_PERIOD_PX = 8             # ours: stripe period of the hatch along the diagonal
OUTLINE_THICK_PX = 3            # ours: width of the dashed outline of an uncertain area, drawn inside it (2 px
# read as a hairline on a test picture once scaled down, so 3)
OUTLINE_DASH_PX = 6             # ours: dash length of that outline, a checker of 6 px cells
OUTLINE_TONES = HATCH_TONES     # ours: the outline uses the hatch tones, so both read as "not reliable"
DISAGREE_K = 3.0                # ours: a station disagrees with the owner above this many SIGMA_N
DISAGREE_SIGMA_PX = BAND_SIGMA_PX   # ours: sigma of the low pass of the disagreement, the finest band's
PC_PATCH_PX = 32                # ours: patch of the misregistration estimate
PC_MIN_RESPONSE = 0.1           # ours: phase correlation response under which a patch is unmeasured
MISREG_MAX_PX = 1.0             # ours: a doubled element is a mix of owners more than 1 px apart
MIX_WEIGHT_MIN = 0.01           # ours: share of the lowest band weight that makes a station part of the mix
EPS = 1e-6
TILE_PX = canvas.SIZE_PX        # 640, tile side of FOV 90 and FOV 30 tiles
WM_ROWS = canvas.WM_ROWS        # 28 bottom rows of a tile carry the provider logo 
WM_EDGE_ROW = TILE_PX - WM_ROWS - 0.5   # ours: the 28 bottom rows are indices 612..639, whose area starts at 611.5
WM90_COLS = (67.5, 578.5)       # ours, measured: logo cols 5..63 and copyright cols 583..639, 4 px margin
PRODUCT_MARGINS = (0, 8)        # owner margins of the product call, the m8 result is shown
PRODUCT_MASK_CLASSES = "vehicles_people"   # ours (the trees in front of the wall stay in the
# orthophoto, the covering vegetation must be seen): a tier 3 cell is hatched only when its owner shows a vehicle or a
# person; trees, poles, fences and signs are shown as photographed. The earlier composer's default was "all".


def alert(msg):
    """Print the mandatory fallback alert of the project rules."""
    print("[FALLBACK ALERT] render: " + msg, flush=True)


def mosaic_from_owner(imgs, owner):
    """The mosaic of an owner map: pixel ``p`` takes ``imgs[owner[p]][p]``, zero where ``owner < 0``."""
    mosaic = np.zeros_like(imgs[0])
    for k in range(len(imgs)):
        m = owner == k
        mosaic[m] = imgs[k][m]
    return mosaic


def main_union(img30, ok30, wm30, img90, ok90, wm90):
    """Window union: window 0 is the FOV 30 pixel where it is valid and not watermark, else the FOV 90 main pixel where it is valid
    and not watermark. A pixel that only a watermark row covers is taken from the FOV 30 window if that is valid, else the
    FOV 90 one, and flagged ``wm`` (``suppress_watermark`` decides whether another station replaces it).
    Returns ``dict(img, valid, wm, tag)``; ``tag`` is ``uint8`` 30, 90 or 0, the source tile of the pixel."""
    a30, a90 = ok30 & ~wm30, ok90 & ~wm90
    w30 = ok30 & wm30 & ~a30 & ~a90
    w90 = ok90 & wm90 & ~a30 & ~a90 & ~w30
    img = np.zeros_like(img90)
    tag = np.zeros(ok30.shape, np.uint8)
    for m, src, t in ((a90, img90, 90), (w90, img90, 90), (w30, img30, 30), (a30, img30, 30)):
        img[m] = src[m]
        tag[m] = t
    return dict(img=img, valid=a30 | a90 | w30 | w90, wm=w30 | w90, tag=tag)


def suppress_watermark(valid, wm):
    """Watermark suppression: a pixel of station ``k`` that is valid and watermark is made invalid when another station is valid and clean
    there; it is kept, and counted, when no other station covers it. ``valid`` and ``wm`` are ``(K, H, W)``.
    Returns ``(valid_new, kept, dropped)``."""
    wm = wm & valid
    clean = valid & ~wm
    n_clean = clean.sum(0)
    others = (n_clean[None] - clean.astype(n_clean.dtype)) > 0
    dropped = wm & others
    kept = wm & ~others
    return valid & ~dropped, kept, dropped


def watermark_void(valid_new, wm):
    """The watermark pixels with no clean source anywhere, and the validity without them: ``(valid_out, void)``. No station
    keeps them, so the caller draws them in the no source hatch after the blend (the order of the earlier implementation)."""
    clean_any = (valid_new & ~(wm & valid_new)).any(0)
    void = valid_new.any(0) & ~clean_any
    return valid_new & ~void[None], void


def gains(imgs, valid, sigma_n=SIGMA_N, sigma_g=SIGMA_G, exclude=None):
    """Gain compensation, Brown and Lowe (2007) eq. (27) to (29), closed form (module docstring).

    ``imgs`` are K warped BGR images, ``valid`` the ``(K, H, W)`` validity, ``exclude`` the optional ``(K, H, W)`` occluder
    pixels that leave ``R(i, j)`` (DEVIATION 5). A station with no overlap keeps gain 1 and a ``[FALLBACK ALERT]`` is
    printed. Returns ``dict(g (K,), N (K, K) int, I (K, K) float)``, ``I[i, j] = Ibar_ij``, NaN where ``N = 0``."""
    K = len(imgs)
    grey = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float64) for im in imgs]
    N = np.zeros((K, K), np.int64)
    I = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(i + 1, K):
            R = valid[i] & valid[j]
            if exclude is not None:
                R = R & ~exclude[i] & ~exclude[j]
            n = int(R.sum())
            N[i, j] = N[j, i] = n
            if n:
                I[i, j], I[j, i] = grey[i][R].mean(), grey[j][R].mean()
    A = np.zeros((K, K))
    b = np.zeros(K)
    for k in range(K):
        for j in range(K):
            if j == k or N[k, j] == 0:
                continue
            A[k, k] += N[k, j] * (2.0 * I[k, j] ** 2 / sigma_n ** 2 + 1.0 / sigma_g ** 2)
            A[k, j] = -2.0 * N[k, j] * I[k, j] * I[j, k] / sigma_n ** 2
            b[k] += N[k, j] / sigma_g ** 2
    g = np.ones(K)
    live = np.where(N.sum(1) > 0)[0]
    for k in range(K):
        if k not in live:
            alert("station %d overlaps no other station, gain set to 1 (no equation)" % k)
    if live.size:
        g[live] = np.linalg.solve(A[np.ix_(live, live)], b[live])
    return dict(g=g, N=N, I=I)


def apply_gains(imgs, g):
    """Each image times its gain, rounded and clipped to ``uint8``."""
    return [np.clip(np.rint(im.astype(np.float32) * float(gk)), 0, 255).astype(np.uint8) for im, gk in zip(imgs, g)]


def _blur(x, sigma):
    """Gaussian blur, zero outside the frame (``BORDER_CONSTANT``), so nothing wraps and nothing reflects."""
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)


def _band_sigmas(n_bands=N_BANDS, sigma=BAND_SIGMA_PX):
    """``sigma_1 = sigma``, then ``sigma'_k = sqrt(2 k + 1) sigma`` for k = 1..n-1 (Brown and Lowe 2007 eq. 36, 37)."""
    return [sigma] + [math.sqrt(2 * k + 1) * sigma for k in range(1, n_bands)]


def transient_masks(labels, valid, dilate=OCC_DILATE_PX):
    """Per station, the mask of the transient occluder classes ``TRANSIENT_OCCLUDERS`` on its valid pixels, dilated by a
    ``(2 dilate + 1)`` square (ours). Vegetation, poles, fences and signs do not move between views and are not in it.
    Returns ``(K, H, W)`` bool."""
    ids = np.array(sorted(IDS[n] for n in TRANSIENT_OCCLUDERS if n in IDS))
    ker = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)
    return np.stack([cv2.dilate((np.isin(labels[k], ids) & valid[k]).astype(np.uint8), ker) > 0 for k in range(len(labels))])


def paint_hatch(image, masked, tones=HATCH_TONES, period=HATCH_PERIOD_PX, opposite=False, origin=(0, 0)):
    """Paint the masked cells of a window image, in place, with a two tone diagonal hatch: ``tones[0]`` where
    ``((row + col) // (period // 2)) % 2 == 0``, else ``tones[1]``, on every channel. Called after the blend, so a hatched
    pixel is never mixed with a neighbour; rows and columns are those of the window, so the pattern is continuous across
    the crop. ``opposite`` reads ``row - col``, the other diagonal; ``origin`` is the window position of ``image[0, 0]``, for
    an image already cut from the window. Returns ``image``."""
    rr, cc = np.indices(masked.shape)
    rr, cc = rr + origin[0], cc + origin[1]
    stripe = ((rr - cc if opposite else rr + cc) // (period // 2)) % 2
    tone = np.where(stripe == 0, tones[0], tones[1]).astype(image.dtype)
    image[masked] = tone[masked][:, None]
    return image


def paint_outline(image, region, tones=OUTLINE_TONES, thick=OUTLINE_THICK_PX, dash=OUTLINE_DASH_PX, origin=(0, 0)):
    """Paint, in place, a dashed two tone outline on the border of ``region`` (ours: the area no
    station sees clear is shown as photographed, with only a dashed line on its border to say it is not reliable).
    The outline is the band of ``region`` pixels within ``thick`` px of its edge (``region`` minus its erosion by a
    ``2 thick + 1`` square), so no pixel outside ``region`` is touched; its tone is ``tones[0]`` on the even cells of a
    ``dash`` px checker on window coordinates and ``tones[1]`` on the odd ones, which reads as dashes along horizontal and
    vertical edges. A region touching the image border is outlined there too (outside counts as not region).
    ``origin`` as in ``paint_hatch``. Returns ``image``."""
    region = np.asarray(region, bool)
    if not region.any():
        return image
    padded = np.pad(region, thick, constant_values=False).astype(np.uint8)
    ker = np.ones((2 * thick + 1, 2 * thick + 1), np.uint8)
    inner = cv2.erode(padded, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0)[thick:-thick, thick:-thick].astype(bool)
    band = region & ~inner
    rr, cc = np.indices(region.shape)
    cell = ((rr + origin[0]) // dash + (cc + origin[1]) // dash) % 2
    tone = np.where(cell == 0, tones[0], tones[1]).astype(image.dtype)
    image[band] = tone[band][:, None]
    return image


def disagreement_masks(imgs, valid, owner, sigma=DISAGREE_SIGMA_PX, k_sigma=DISAGREE_K, sigma_n=SIGMA_N):
    """Per station ``k``, the pixels where the low passed disagreement of its gained image with the owner's pixel exceeds
    ``k_sigma * sigma_n``: root mean square over the channels of ``imgs[k] - owner image``, on the support where ``k`` is
    valid, an owner exists and it is not ``k``, low passed by normalised convolution. ``k_sigma`` and ``sigma`` are ours.
    The product does not switch it on (``blend_stop`` False). Returns ``(K, H, W)`` bool."""
    K = len(imgs)
    H, W = owner.shape
    own_img = mosaic_from_owner(imgs, owner).astype(np.float32)
    has = owner >= 0
    out = np.zeros((K, H, W), bool)
    for k in range(K):
        sup = valid[k] & has & (owner != k)
        d = np.sqrt(((imgs[k].astype(np.float32) - own_img) ** 2).mean(axis=2)) * sup
        den = _blur(sup.astype(np.float32), sigma)
        low = _blur(d.astype(np.float32), sigma) / np.maximum(den, EPS)
        out[k] = sup & (den > EPS) & (low > k_sigma * sigma_n)
    return out


def multiband(imgs, valid, owner, n_bands=N_BANDS, sigma=BAND_SIGMA_PX, occ=None, masked=None, exclude=None):
    """Multi-band blending, Brown and Lowe (2007) section 7, five bands and sigma = 5 px, with DEVIATIONS 1 to 3.

    ``occ`` (``(K, H, W)``, from ``transient_masks``, ours): wherever the owner or any station that contributes to the blend
    there (``MIX_WEIGHT_MIN`` of the lowest band weight) carries a transient occluder, the output is the owner's pixel alone;
    those pixels are returned in ``ghost``. ``masked`` (``(H, W)``, the owner module's masked cells; ``owner`` is then the
    shown owner, -1 on them): the masked cells leave the validity of every station and come out as 0, for ``paint_hatch``.
    ``exclude`` (``(K, H, W)``, the raw occluder pixels): a station whose own pixel is an occluder and that does not own the
    pixel leaves every band there. Where the sum of weights vanishes under an owner, the owner's pixel is kept and an
    alert is printed. Returns ``dict(image uint8, mix (H, W) bool, fallback_pixels int, ghost (H, W) bool)``.
    Order sensitive: see the module docstring."""
    if masked is not None:
        valid = valid & ~masked[None]
    if exclude is not None:
        valid = valid & ~(exclude & (owner[None] != np.arange(len(imgs))[:, None, None]))
    K = len(imgs)
    H, W = owner.shape
    sig = _band_sigmas(n_bands, sigma)
    valid_f = [valid[k].astype(np.float32) for k in range(K)]
    num = [np.zeros((H, W, 3), np.float32) for _ in range(n_bands + 1)]
    den = [np.zeros((H, W), np.float32) for _ in range(n_bands + 1)]
    wlast = []
    for k in range(K):
        mask = valid_f[k]
        low = imgs[k].astype(np.float32)
        w = (owner == k).astype(np.float32)
        for b in range(n_bands):
            mask_b = _blur(mask, sig[b])
            low_b = _blur(low * mask[..., None], sig[b]) / np.maximum(mask_b, EPS)[..., None]
            low_b = np.where((mask_b > EPS)[..., None], low_b, low)
            w = _blur(w, sig[b])
            weight = w * valid_f[k]
            num[b] += (low - low_b) * weight[..., None]
            den[b] += weight
            low, mask = low_b, mask_b
        weight = w * valid_f[k]
        num[n_bands] += low * weight[..., None]
        den[n_bands] += weight
        wlast.append(weight)
    out_f = np.zeros((H, W, 3), np.float32)
    bad = np.zeros((H, W), bool)
    for b in range(n_bands + 1):
        good = den[b] > EPS
        out_f += np.where(good[..., None], num[b] / np.maximum(den[b], EPS)[..., None], 0.0)
        bad |= ~good
    has = owner >= 0
    fallback = bad & has
    if fallback.any():
        alert("%d pixels with an owner have no blend weight in some band; the owner's pixel is kept there" % int(fallback.sum()))
    tot = np.maximum(den[n_bands], EPS)
    mix_count = sum(((wl / tot) >= MIX_WEIGHT_MIN).astype(np.int16) for wl in wlast)
    mix = (mix_count >= 2) & has
    img = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
    own_img = mosaic_from_owner(imgs, owner)
    ghost = np.zeros((H, W), bool)
    if occ is not None:
        for k in range(K):
            ghost |= ((wlast[k] / tot) >= MIX_WEIGHT_MIN) & occ[k]
        ghost &= has
        mix = mix & ~ghost
    keep = ~has | fallback | ghost
    img[keep] = own_img[keep]
    return dict(image=img, mix=mix, fallback_pixels=int(fallback.sum()), ghost=ghost)


def doubled(imgs, valid, owner, mix, patch=PC_PATCH_PX):
    """The blended pixels where two owners are measured more than ``MISREG_MAX_PX`` apart.

    The owner boundary pixels are grouped in ``patch`` square grid cells; at the centroid of a cell's boundary pixels a
    ``patch`` square is cut from the grey images of its two most frequent owners, the pixels not valid in both filled with
    the mean of the valid ones, both multiplied by a Hanning window, and ``cv2.phaseCorrelate`` returns the shift and a
    response. A patch is measured when at least half of it is valid in both and the response is at least
    ``PC_MIN_RESPONSE``; its misregistration is ``hypot(dx, dy)``. The doubled map is the part of ``mix`` in every cell
    whose misregistration exceeds ``MISREG_MAX_PX``. Returns ``dict(map, n_cells, n_measured, n_unmeasured,
    n_doubled_cells, pixels, mix_pixels, median_misregistration_px, shifts)``."""
    H, W = owner.shape
    both = np.zeros((H, W), bool)
    right = (owner[:, :-1] != owner[:, 1:]) & (owner[:, :-1] >= 0) & (owner[:, 1:] >= 0)
    down = (owner[:-1, :] != owner[1:, :]) & (owner[:-1, :] >= 0) & (owner[1:, :] >= 0)
    both[:, :-1] |= right
    both[:-1, :] |= down
    grey = {}
    win = cv2.createHanningWindow((patch, patch), cv2.CV_32F)
    dmap = np.zeros((H, W), bool)
    n_cells = n_meas = n_unmeas = n_dbl = 0
    shifts = []
    for gy in range(0, H, patch):
        for gx in range(0, W, patch):
            cell = both[gy:gy + patch, gx:gx + patch]
            if not cell.any():
                continue
            n_cells += 1
            ys, xs = np.nonzero(cell)
            cy = int(np.clip(round(gy + ys.mean()) - patch // 2, 0, max(H - patch, 0)))
            cx = int(np.clip(round(gx + xs.mean()) - patch // 2, 0, max(W - patch, 0)))
            ow = owner[cy:cy + patch, cx:cx + patch]
            ids, cnt = np.unique(ow[ow >= 0], return_counts=True)
            if ids.size < 2:
                n_unmeas += 1
                continue
            a, b = (int(i) for i in ids[np.argsort(-cnt)[:2]])
            for k in (a, b):
                if k not in grey:
                    grey[k] = cv2.cvtColor(imgs[k], cv2.COLOR_BGR2GRAY).astype(np.float32)
            m = valid[a, cy:cy + patch, cx:cx + patch] & valid[b, cy:cy + patch, cx:cx + patch]
            if m.sum() < 0.5 * patch * patch:
                n_unmeas += 1
                continue
            ga, gb = grey[a][cy:cy + patch, cx:cx + patch].copy(), grey[b][cy:cy + patch, cx:cx + patch].copy()
            ga[~m], gb[~m] = ga[m].mean(), gb[m].mean()
            (dx, dy), resp = cv2.phaseCorrelate(ga * win, gb * win)
            if resp < PC_MIN_RESPONSE:
                n_unmeas += 1
                continue
            n_meas += 1
            mis = math.hypot(dx, dy)
            shifts.append(mis)
            if mis > MISREG_MAX_PX:
                n_dbl += 1
                dmap[gy:gy + patch, gx:gx + patch] |= mix[gy:gy + patch, gx:gx + patch]
    return dict(map=dmap, n_cells=n_cells, n_measured=n_meas, n_unmeasured=n_unmeas, n_doubled_cells=n_dbl,
                pixels=int(dmap.sum()), mix_pixels=int(mix.sum()),
                median_misregistration_px=None if not shifts else round(float(np.median(shifts)), 3), shifts=shifts)


def crop(image, valid, labels, band_rows, ppm, margin_top_px=CROP_MARGIN_TOP_PX, masked=None, gap_m=None, valid_columns=None):
    """Crop a rendered window to the facade.

    Top row: the cornice row of ``extent.extent_rule`` minus ``margin_top_px``. Bottom row: the foot row ``band_rows[1]``
    (``r1 = round(yb - y0)``, ``yb = F h / d``), so the pavement below it is cut. Columns: the extent of the valid union
    inside those rows. A pixel in the crop that no station sees is drawn in the no source hatch, on window coordinates,
    and returned in ``neutral``.
    ``band_rows[0]`` is not read: the earlier call passed it to a rule that never reads it.
    Returns ``dict(image, rows (top, bottom), cols (left, right), neutral, cornice, facade_cols, building_above_crop)``,
    ``image`` None when no valid pixel is inside the rows; with ``masked`` also ``masked`` (the crop part) and
    ``masked_px``, counted apart from ``neutral``. ``no_evidence_share`` comes from the column rule. ``gap_m`` goes to ``extent.extent_rule`` (``None`` = the product
    ``extent.GAP_M``; the earlier code bridges ``extent.STUDIED_GAP_M``): it moves ``facade_cols`` only.
    ``valid_columns``: the validity ``facade_cols`` is read on, the cornice stays on ``valid``. ``GAP_M`` was swept on the
    FOV 30 validity, without the FOV 90 fill; on the fill a facade cut appears and another facade moves 6 columns, while the crop
    top must keep the earlier cornice (13 of 26 cornices move on the FOV 30 validity). ``None`` reads ``valid``."""
    H, W = valid.shape[1:]
    r1 = int(band_rows[1])
    ext = extent.extent_rule(labels, valid, r1, ppm, gap_m=gap_m)
    ext_cols = ext if valid_columns is None else extent.extent_rule(labels, valid_columns, r1, ppm, gap_m=gap_m)
    top = max(0, int(ext["cornice"]) - int(margin_top_px))
    bottom = min(H, r1)
    union = valid.any(0)
    cols = np.where(union[top:bottom].any(0))[0]
    if cols.size == 0:
        alert("no valid pixel inside the crop rows %d..%d" % (top, bottom))
        return dict(image=None, rows=(top, bottom), cols=(0, 0), neutral=None, cornice=int(ext["cornice"]),
                    facade_cols=ext_cols["extent_cols"], building_above_crop=0, no_evidence_share=ext_cols["no_evidence_share"])
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    out = image[top:bottom, c0:c1].copy()
    neutral = ~union[top:bottom, c0:c1]
    paint_hatch(out, neutral, HATCH_NO_SOURCE_TONES, opposite=True, origin=(top, c0))
    above = int(((labels[0][:top] == BUILDING) & valid[0][:top]).sum())
    res = dict(image=out, rows=(top, bottom), cols=(c0, c1), neutral=neutral, cornice=int(ext["cornice"]),
               facade_cols=None if ext_cols["extent_cols"] is None else [int(v) for v in ext_cols["extent_cols"]],
               building_above_crop=above, no_evidence_share=ext_cols["no_evidence_share"])
    if masked is not None:
        res["masked"] = masked[top:bottom, c0:c1].copy()
        res["masked_px"] = int(res["masked"].sum())
    return res


def prepare(img30, ok30, wm30, img90, ok90, wm90, imgs30, valid_old, labels, labels0_fov90=None):
    """The product order of the earlier implementation up to the gains: window union, watermark suppression, the void watermark pixels.

    ``img30, ok30`` and ``img90, ok90``: the main station's FOV 30 and FOV 90 warps; ``wm30`` ``(H, W)`` and ``wm90``
    ``(K, H, W)`` the watermark masks of the earlier implementation; ``imgs30``, ``valid_old`` the warped windows and
    validity of every station as the stage returns them (window 0 the FOV 30 main window, the other stations their FOV
    90 warps); ``labels`` the stored labels ``(K, H, W)``; ``labels0_fov90`` the main station's FOV 90
    labels on the same window, or None. With None, the window union is skipped, window 0 stays the FOV 30 window and
    ``[FALLBACK ALERT]`` is printed, as in the earlier implementation. As there, the stations other than the main one take their watermark
    from ``wm90[1:]`` with their validity ``valid_old[1:]``. Returns ``dict(imgs, valid, wm, labels, tag, valid_new,
    kept, dropped, wm_void, f5_applied)``; ``labels`` is a copy, its window 0 swapped to ``labels0_fov90`` where the
    pixel comes from the FOV 90 tile."""
    labels = np.array(labels)
    if labels0_fov90 is None:
        alert("no FOV 90 labels for the main station; F5 (FOV 90 under FOV 30) is skipped, window 0 stays FOV 30")
        union = dict(img=img30.copy(), valid=ok30.copy(), wm=wm30 & ok30, tag=np.where(ok30, 30, 0).astype(np.uint8))
    else:
        union = main_union(img30, ok30, wm30, img90, ok90, wm90[0])
        labels[0] = np.where(union["tag"][None] == 90, labels0_fov90[None], labels[0:1])[0]
    imgs = [union["img"]] + list(imgs30[1:])
    valid = np.concatenate([union["valid"][None], np.asarray(valid_old)[1:]])
    wm = np.concatenate([union["wm"][None], np.asarray(wm90)[1:]])
    valid_new, kept, dropped = suppress_watermark(valid, wm)
    valid_new, void = watermark_void(valid_new, wm)
    return dict(imgs=imgs, valid=valid, wm=wm, labels=labels, tag=union["tag"], valid_new=valid_new, kept=kept,
                dropped=dropped, wm_void=void, f5_applied=labels0_fov90 is not None)


def finish(imgs_g, valid_new, labels, owner_shown, masked, occ_sel, wm_void, band_rows, ppm, gap_m=None, valid_columns=None,
           uncertain=None):
    """The product order of the earlier implementation after the owner (``occluder_rule="mask"``,
    ``seam="geometric"``, ``blend_stop=False``, no reference perspective, no frontal step).

    ``imgs_g`` the gained windows, ``valid_new`` from ``prepare``, ``owner_shown`` and ``masked`` from the owner module,
    ``occ_sel`` the raw occluder pixels (the owner module's ``masks(labels, valid_new)[0]``: every class of
    ``owner.OCC_IDS``, whatever ``mask_classes`` the owner call used), ``wm_void`` from ``prepare``, ``band_rows`` ``(round(ye - y0), round(yb - y0))``. The blend
    runs twice, before the ghost rule and with it, and the doubled map on each; the void watermark pixels are drawn in
    the no source hatch, the masked cells hatched, then the crop. Returns ``dict(image_window, crop, mb, mb0, dbl, dbl0,
    occ_t, crop_hatched)``.

    ``uncertain`` (ours, the owner module's ``uncertain``: cells shown although no station sees them clear):
    two versions of the product, one with a dashed outline and one fully hatched as before. The
    window and ``crop["image"]`` keep the photograph inside ``uncertain`` with ``paint_outline`` on its border;
    ``crop_hatched`` is the same crop with ``uncertain`` fully hatched instead, cut with the same rows and columns and the
    same no source hatch. The two differ only inside ``uncertain``. ``None`` or empty: ``crop_hatched`` is None and the
    output is the one without this keyword."""
    valid_disp = valid_new & ~masked[None]
    occ_t = transient_masks(labels, valid_new)
    mb0 = multiband(imgs_g, valid_new, owner_shown, masked=masked, exclude=occ_sel)
    mb = multiband(imgs_g, valid_new, owner_shown, occ=occ_t, masked=masked, exclude=occ_sel)
    dbl0 = doubled(imgs_g, valid_disp, owner_shown, mb0["mix"])
    dbl = doubled(imgs_g, valid_disp, owner_shown, mb["mix"])
    paint_hatch(mb["image"], wm_void, HATCH_NO_SOURCE_TONES, opposite=True)
    paint_hatch(mb["image"], masked)
    hatched = None
    unc = None if uncertain is None else np.asarray(uncertain, bool) & ~wm_void & ~masked
    if unc is not None and unc.any():
        hatched = paint_hatch(mb["image"].copy(), unc)
        paint_outline(mb["image"], unc)
    cr = crop(mb["image"], valid_new, labels, band_rows, ppm, masked=masked, gap_m=gap_m, valid_columns=valid_columns)
    crop_hatched = None
    if hatched is not None and cr["image"] is not None:
        (top, bottom), (c0, c1) = cr["rows"], cr["cols"]
        crop_hatched = hatched[top:bottom, c0:c1].copy()
        paint_hatch(crop_hatched, cr["neutral"], HATCH_NO_SOURCE_TONES, opposite=True, origin=(top, c0))
    return dict(image_window=mb["image"], crop=cr, mb=mb, mb0=mb0, dbl=dbl, dbl0=dbl0, occ_t=occ_t, crop_hatched=crop_hatched)


# ---------------------------------------------------------------------------------------------------------------------
# Product writer: the order of the earlier implementation, on the arrays of ``warp.stage``.
# ---------------------------------------------------------------------------------------------------------------------
def identity_check(saved, arrays):
    """The stored composition is reproduced by the warped windows.

    ``saved`` holds the stored ``names``, ``x0``, ``y0``, ``feet``, ``valid``, ``owner_oa`` and ``mosaic_oa``; ``arrays``
    is the stage output (``names``, ``window``, ``feet``, ``warped``, window 0 the FOV 30 main window). True only when
    the names, ``x0``, ``y0``, ``feet`` and every validity mask equal the stored ones and the mosaic rebuilt from the
    stored owner and the warped images equals the stored mosaic byte for byte."""
    imgs = [a for a, _ in arrays["warped"]]
    valid = np.stack([b for _, b in arrays["warped"]])
    x0, _, y0, _ = arrays["window"]
    out = dict(names=[str(n) for n in saved["names"]] == list(arrays["names"]), x0=int(saved["x0"]) == int(x0),
               y0=int(saved["y0"]) == int(y0),
               feet=bool(np.array_equal(np.asarray(saved["feet"]), np.asarray(arrays["feet"]))),
               valid=bool(valid.shape == saved["valid"].shape and np.array_equal(valid, saved["valid"])))
    mos = mosaic_from_owner(imgs, saved["owner_oa"])
    ref = saved["mosaic_oa"]
    out["mosaic_equal"] = bool(mos.shape == ref.shape and np.array_equal(mos, ref))
    out["mosaic_differing_pixels"] = int((mos != ref).any(2).sum()) if mos.shape == ref.shape else -1
    out["ok"] = all(out[k] for k in ("names", "x0", "y0", "feet", "valid", "mosaic_equal"))
    return out


def canvas_watermark_flags(o):
    """``uint8`` 255 where the winning tile's source pixel of a station canvas lies in the logo boxes, else 0.

    The boxes are the rows below ``WM_EDGE_ROW`` outside the columns ``WM90_COLS``. The tile coordinate of a canvas pixel
    is ``(shift H_i)^-1 (u, v, 1)``, with ``H_i`` the tile's ``per_crop[i]["homography"]`` and ``shift`` the translation by
    ``(-x_min, -y_min)``, row and column the second and first component over the third (Hartley and Zisserman 2004,
    section 2.3). Raises ``ValueError`` when ``o`` is not a canvas of 640 px FOV 90 tiles."""
    f = canvas.focal_px(TILE_PX, canvas.STATION_FOV_DEG)
    if abs(o.px_per_unit_z - f) > 1e-6:
        raise ValueError("canvas focal %s is not that of a %d px tile at FOV %s" % (o.px_per_unit_z, TILE_PX,
                                                                                    canvas.STATION_FOV_DEG))
    src = o.source_index
    shift = np.array([[1.0, 0.0, -o.x_min], [0.0, 1.0, -o.y_min], [0.0, 0.0, 1.0]])
    flag = np.zeros(src.shape, np.uint8)
    for i, pc in enumerate(o.per_crop):
        ys, xs = np.nonzero(src == i)
        if ys.size == 0:
            continue
        hinv = np.linalg.inv(shift @ np.array(pc["homography"], np.float64))
        q = hinv @ np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(xs.size)])
        row = q[1] / q[2]
        col = q[0] / q[2]
        in_box = (row > WM_EDGE_ROW) & ((col < WM90_COLS[0]) | (col > WM90_COLS[1]))
        flag[ys, xs] = np.where(in_box, 255, 0).astype(np.uint8)
    return flag


def fov90_watermark_masks(tiles, heading, poses, names, win, valid_ref, log=None):
    """``(K, H, W)`` bool: per station, the window pixels that come from the logo boxes of a FOV 90 tile.

    Each canvas is rebuilt by ``canvas.station_canvas`` (deterministic, one at a time), its flags are warped with
    ``warp.warp_to_main`` and the station's pose, the call that warped the image, and a window pixel is flagged when
    the bilinear flag is above 0. ``valid_ref[k]`` is the validity of station ``k``'s FOV 90 window; the rebuilt validity
    must equal it, else ``RuntimeError``."""
    log = log or (lambda m: None)
    x0, x1, y0, y1 = win
    out = []
    for k, role in enumerate(names):
        o, uc, v0 = canvas.station_canvas(tiles[role], heading)
        flag = canvas_watermark_flags(o)
        p = poses[role]
        fw, ok = warp.warp_to_main(flag, o.source_index >= 0, p["a"], p["b"], p["c"], uc, v0, x0, x1, y0, y1)
        if not np.array_equal(ok, valid_ref[k]):
            raise RuntimeError("%s: the rebuilt canvas does not reproduce the validity of the warped window" % role)
        m = (fw > 0) & ok
        log("watermark %s: %d px of the window come from the bottom %d tile rows" % (role, int(m.sum()), WM_ROWS))
        out.append(m)
        o = flag = fw = None
        gc.collect()
    return np.stack(out)


def fov30_watermark_mask(tiles30, heading_ref, heading_station, win):
    """``(wm, covered)`` bool ``(H, W)`` for the FOV 30 main window at focal 320.

    The winner rule of ``canvas.render`` without the pixel remap: per pixel and tile the linear density
    ``sqrt(1 / w^3)`` (the tile homography scaled to unit determinant), scaled by ``canvas.WM_PENALTY`` where the sample
    row exceeds ``TILE_PX - WM_ROWS`` (612), the highest score wins; the pixel is watermark when the winner's sample row
    exceeds ``WM_EDGE_ROW`` (611.5). ``covered`` must equal the validity of
    ``canvas.main_window`` on the same window (checked by the caller)."""
    x0w, x1w, y0w, y1w = win
    f_out = float(canvas.CHAIN_CANVAS_FOCAL)
    W, H = int(round(x1w - x0w)), int(round(y1w - y0w))
    tiles = canvas.rotated_to_station(tiles30, heading_ref, heading_station)
    kt = canvas.k_mat(canvas.F_TILE)
    ko_inv = np.linalg.inv(np.array([[f_out, 0, 0], [0, f_out, 0], [0, 0, 1.0]]))
    wm = np.zeros((H, W), bool)
    covered = np.zeros((H, W), bool)
    for s0 in range(0, H, canvas.STRIP):
        sh = min(canvas.STRIP, H - s0)
        shift = np.array([[1, 0, float(x0w)], [0, 1, float(y0w) + s0], [0, 0, 1.0]])
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(sh, dtype=np.float64))
        best = np.zeros((sh, W), np.float32)
        wm_s = np.zeros((sh, W), bool)
        cov_s = np.zeros((sh, W), bool)
        for t in tiles:
            hct = kt @ t["R"].T @ ko_inv @ shift
            hct = hct / np.cbrt(np.linalg.det(hct))
            w = hct[2, 0] * uu + hct[2, 1] * vv + hct[2, 2]
            ok = w > 1e-9
            ws = np.where(ok, w, 1.0)
            us = (hct[0, 0] * uu + hct[0, 1] * vv + hct[0, 2]) / ws
            vs = (hct[1, 0] * uu + hct[1, 1] * vv + hct[1, 2]) / ws
            lo, hi = canvas.VALID_MARGIN_PX, canvas.SIZE_PX - 1 - canvas.VALID_MARGIN_PX
            ok &= (us >= lo) & (us <= hi) & (vs >= lo) & (vs <= hi)
            d_lin = np.where(ok, np.sqrt(np.abs(1.0 / ws ** 3)), 0).astype(np.float32)
            is_wm = vs > canvas.SIZE_PX - WM_ROWS
            score = np.where(is_wm, d_lin * canvas.WM_PENALTY, d_lin)
            take = score > best
            if not take.any():
                continue
            wm_s[take] = (vs > WM_EDGE_ROW)[take]
            cov_s[take] = True
            best[take] = score[take]
        wm[s0:s0 + sh] = wm_s
        covered[s0:s0 + sh] = cov_s
    return wm, covered


def watermark_masks(tiles, heading, tiles30, heading_ref30, arrays, log=None):
    """``(wm90, wm30)`` of a stage: ``wm90`` ``(K, H, W)`` on the FOV 90
    windows of every station, main included (its FOV 90 window is ``arrays["warped90_main"]``), and ``wm30`` ``(H, W)``
    on the FOV 30 main window. ``RuntimeError`` when the FOV 30 coverage differs from the validity of window 0."""
    log = log or (lambda m: None)
    names, win = list(arrays["names"]), arrays["window"]
    valid_ref = [arrays["warped90_main"][1]] + [b for _, b in arrays["warped"][1:]]
    wm90 = fov90_watermark_masks(tiles, heading, arrays["poses"], names, win, valid_ref, log)
    wm30, cov = fov30_watermark_mask(tiles30, heading_ref30, heading, win)
    if not np.array_equal(cov, arrays["warped"][0][1]):
        raise RuntimeError("fov30_watermark_mask: coverage differs from the validity of canvas.main_window")
    log("watermark main FOV 30: %d px of the window come from the bottom %d tile rows" % (int(wm30.sum()), WM_ROWS))
    return wm90, wm30


def find_fov90_labels(case, saved, arrays, valid90, roots):
    """The main station's FOV 90 labels, from a stored FOV 90 composition of ``case`` that matches this run.

    ``roots`` are glob patterns; ``valid90`` the ``(K, H, W)`` validity of the FOV 90 windows (window 0 the FOV 90 main
    window). A candidate matches when its names, ``x0``, ``y0``, ``feet`` and validity equal this run's and its
    ``labels[1:]`` equal the stored FOV 30 composition's. Candidates are the ``.npz`` files the patterns find whose file
    name contains ``case``, each absolute path once, in reverse path order; a name containing ``5st``, ``mosaic`` or
    ``warped``, or ``fov30`` in any letter case, is skipped without being listed in ``tried``. Returns ``dict(path, labels0, tried)``, ``path`` and ``labels0``
    None when nothing matches; ``tried`` lists each refused candidate with its reason."""
    names = list(arrays["names"])
    x0, _, y0, _ = arrays["window"]
    paths = []
    for pat in roots:
        paths += glob.glob(pat, recursive=True)
    paths = sorted({os.path.abspath(p) for p in paths if case in os.path.basename(p) and p.endswith(".npz")}, reverse=True)
    tried = []
    for p in paths:
        base = os.path.basename(p)
        if "5st" in base or "mosaic" in base or "warped" in base or "fov30" in base.lower():
            continue
        try:
            z = np.load(p)
            if "labels" not in z.files or "valid" not in z.files or "names" not in z.files:
                tried.append((p, "no labels/valid/names keys"))
                continue
            if [str(n) for n in z["names"]] != names:
                tried.append((p, "station names differ"))
                continue
            if int(z["x0"]) != int(x0) or int(z["y0"]) != int(y0):
                tried.append((p, "window origin differs"))
                continue
            if not np.array_equal(z["valid"], valid90):
                tried.append((p, "validity differs from the FOV 90 re-warp"))
                continue
            if not np.array_equal(np.asarray(z["feet"]), np.asarray(arrays["feet"])):
                tried.append((p, "feet differ"))
                continue
            lab = z["labels"]
            if not np.array_equal(lab[1:], saved["labels"][1:]):
                tried.append((p, "labels of stations 1.. differ from the FOV 30 composition"))
                continue
            return dict(path=p, labels0=np.array(lab[0]), tried=tried)
        except Exception as e:                                         # an unreadable file is a refused candidate
            tried.append((p, "unreadable: %r" % (e,)))
    return dict(path=None, labels0=None, tried=tried)


def product(arrays, tiles, heading, tiles30, heading_ref30, labels, labels0_fov90=None, saved=None, gap_m=None,
            log=None):
    """The product image of one case, in the order of the earlier implementation with its
    default flags: ``occluder_rule="mask"``, ``seam="geometric"``, and ``mask_classes=PRODUCT_MASK_CLASSES`` (the earlier
    default was ``"all"``; the trees in front of the wall are now shown, not hatched),
    ``blend_stop=False``, ``vehicle_rule="keep"``, ``select="horizontal"``, no reference perspective, no frontal step.

    ``arrays``: the output of ``warp.stage`` with the FOV 30 main (``names``, ``poses``, ``feet``, ``window``, ``ye``,
    ``yb``, ``ppm``, ``warped``, ``warped90_main``). ``tiles``, ``heading``, ``tiles30``, ``heading_ref30``: the inputs of
    that stage, used again to rebuild the watermark masks. ``labels``: the stored labels ``(K, H, W)``; ``labels0_fov90``:
    the main station's FOV 90 labels (``find_fov90_labels``), None skips the window union with ``[FALLBACK ALERT]``. ``saved``: the
    stored composition; when given, ``identity_check`` must pass before anything else runs, else ``RuntimeError``.
    ``gap_m`` goes to the crop (None = ``extent.GAP_M``; ``extent.STUDIED_GAP_M`` for the equality with the earlier code).

    Order: identity check, watermark masks, ``prepare`` (window union, watermark suppression, void), gains on the occluder free pixels (DEVIATION 5), ``owner.compose_arrays`` at margins 0 and 8 (m8 shown), ``finish`` (blend, doubled, no source
    hatch, masked hatch, crop). Returns a dict of every intermediate the record of ``product_record`` reads; nothing is written to disk."""
    log = log or (lambda m: None)
    names = list(arrays["names"])
    if names[0] != "main":
        raise ValueError("the first station must be main, got %r" % (names[0],))
    x0, x1, y0, y1 = (int(v) for v in arrays["window"])
    feet = np.asarray(arrays["feet"])
    ppm = float(arrays["ppm"])
    ident = identity_check(saved, arrays) if saved is not None else None
    if ident is not None and not ident["ok"]:
        raise RuntimeError("the stage does not reproduce the stored composition: %s" % (ident,))
    imgs30 = [a for a, _ in arrays["warped"]]
    valid_old = np.stack([b for _, b in arrays["warped"]])
    img30, ok30 = arrays["warped"][0]
    img90, ok90 = arrays["warped90_main"]
    wm90, wm30 = watermark_masks(tiles, heading, tiles30, heading_ref30, arrays, log)
    labels0 = np.array(labels)
    prep = prepare(img30, ok30, wm30, img90, ok90, wm90, imgs30, valid_old, labels0, labels0_fov90)
    valid_new, lab = prep["valid_new"], prep["labels"]
    occ_raw = owner.masks(lab, valid_new)[0]
    gres = gains(prep["imgs"], valid_new, exclude=occ_raw)
    imgs_g = apply_gains(prep["imgs"], gres["g"])
    comp = owner.compose_arrays(lab, valid_new, feet, x0, y0, names, imgs_g, PRODUCT_MARGINS, mask_classes=PRODUCT_MASK_CLASSES,
                                vehicle_rule="keep")
    mos_g, owner_oa, unseen, occ_m, tier = comp["oa"]["m8"]
    owner_shown, masked = comp["shown"]["m8"]
    band_rows = (int(round(float(arrays["ye"]) - y0)), int(round(float(arrays["yb"]) - y0)))
    fin = finish(imgs_g, valid_new, lab, owner_shown, masked, occ_raw, prep["wm_void"], band_rows, ppm, gap_m=gap_m, valid_columns=valid_old)
    log("product: window %dx%d, gains %s, masked %d px" % (x1 - x0, y1 - y0, [repr(float(g)) for g in gres["g"]],
                                                           int(masked.sum())))
    return dict(names=names, window=(x0, x1, y0, y1), band_rows=band_rows, ppm=ppm, identity=ident, wm90=wm90, wm30=wm30,
                labels0=labels0, prep=prep, occ_raw=occ_raw, gres=gres, imgs_g=imgs_g, owner_oa=owner_oa, tier=tier,
                owner_shown=owner_shown, masked=masked, finish=fin, gap_m=extent.GAP_M if gap_m is None else gap_m)


def _sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def product_record(case, res, arrays, tiles, tiles30, heading, heading_ref30, stage_record=None, f5_source=None):
    """``(record, npz)`` of one product. ``record`` is JSON safe and keeps every float at
    full precision (``json`` writes a float by its ``repr``, which reads back to the same double); ``npz`` maps a name to
    the array the record counts. ``stage_record`` is the record of ``warp.stage`` (registration, distance), carried as
    given; ``f5_source`` the path of the FOV 90 composition the main labels came from."""
    names = res["names"]
    prep, fin, cr = res["prep"], res["finish"], res["finish"]["crop"]
    tag = prep["tag"]
    here = os.path.dirname(os.path.abspath(__file__))
    rows, cols = cr["rows"], cr["cols"]
    rec = dict(
        case=case,
        flags=dict(use_mask=True, occluder_rule="mask", mask_classes=PRODUCT_MASK_CLASSES, vehicle_rule="keep",
                   seam="geometric", blend_stop=False, select="horizontal", refpersp=False, frontal=False, margins=list(PRODUCT_MARGINS)),
        constants=dict(WM_ROWS=WM_ROWS, WM_EDGE_ROW=WM_EDGE_ROW, WM90_COLS=list(WM90_COLS),
                       f_out=float(canvas.CHAIN_CANVAS_FOCAL), SIGMA_N=SIGMA_N, SIGMA_G=SIGMA_G, N_BANDS=N_BANDS,
                       BAND_SIGMA_PX=BAND_SIGMA_PX, CROP_MARGIN_TOP_PX=CROP_MARGIN_TOP_PX,
                       HATCH_NO_SOURCE_TONES=list(HATCH_NO_SOURCE_TONES)),
        code={n: _sha256(os.path.join(here, n)) for n in ("canvas.py", "register.py", "warp.py", "owner.py", "extent.py",
                                                           "grade.py", "render.py", "align.py")},
        tiles90={r: [dict(name=os.path.basename(p), folder=os.path.dirname(p), pitch_deg=float(pt)) for p, pt in tiles[r]]
                 for r in names},
        tiles30=[dict(name=os.path.basename(str(t["path"])) if "path" in t else None, yaw_deg=float(t["yaw"]),
                      pitch_deg=float(t["pitch"])) for t in tiles30],
        heading_deg=float(heading), heading_ref30_deg=float(heading_ref30),
        stage=stage_record,
        d_img_m=None if arrays.get("d_img_m") is None else float(arrays["d_img_m"]), px_per_m=float(res["ppm"]),
        names=names,
        poses={r: {k: float(arrays["poses"][r][k]) for k in ("a", "b", "c")} for r in names},
        feet_px=[float(f) for f in np.asarray(arrays["feet"])],
        window=dict(x0=res["window"][0], x1=res["window"][1], y0=res["window"][2], y1=res["window"][3],
                    ye=float(arrays["ye"]), yb=float(arrays["yb"]), band_rows=list(res["band_rows"])),
        f5=dict(applied=bool(prep["f5_applied"]), labels_source=f5_source, tag30_px=int((tag == 30).sum()),
                tag90_px=int((tag == 90).sum()), tag0_px=int((tag == 0).sum()),
                fov90_main_tiles=[os.path.basename(p) for p, _ in tiles["main"]] if int((tag == 90).sum()) else []),
        f3=dict(per_station={n: dict(in_window=int((prep["wm"][k] & prep["valid"][k]).sum()),
                                     dropped=int(prep["dropped"][k].sum()), kept=int(prep["kept"][k].sum()))
                             for k, n in enumerate(names)},
                void_px=int(prep["wm_void"].sum())),
        gains={n: float(res["gres"]["g"][k]) for k, n in enumerate(names)},
        overlap_pixels={"%s,%s" % (names[i], names[j]): int(res["gres"]["N"][i, j]) for i in range(len(names))
                        for j in range(i + 1, len(names)) if res["gres"]["N"][i, j]},
        owner=dict(vehicle_rule="keep", masked_px=int(res["masked"].sum()),
                   tier_px={str(int(t)): int((res["tier"] == t).sum()) for t in np.unique(res["tier"])},
                   gains_excluded_occluder_px=int(res["occ_raw"].sum())),
        crop=dict(rows_px_window=[int(rows[0]), int(rows[1])], cols_px_window=[int(cols[0]), int(cols[1])],
                  cornice_row_window=cr["cornice"], facade_cols_window=cr["facade_cols"], gap_m=float(res["gap_m"]),
                  masked_px=cr.get("masked_px"), neutral_px=None if cr["neutral"] is None else int(cr["neutral"].sum()),
                  building_pixels_above_crop=cr["building_above_crop"]),
    )
    npz = dict(tag=tag, valid_new=prep["valid_new"], wm=prep["wm"], dropped=prep["dropped"], kept=prep["kept"],
               wm30=res["wm30"], wm90=res["wm90"], wm_void=prep["wm_void"], labels0=res["labels0"].astype(np.int16),
               labels=prep["labels"].astype(np.int16), owner_shown=np.asarray(res["owner_shown"], np.int32),
               masked=res["masked"], tier=np.asarray(res["tier"], np.int8), image_window=fin["image_window"],
               crop_image=np.zeros((0, 0, 3), np.uint8) if cr["image"] is None else cr["image"])
    return rec, npz
