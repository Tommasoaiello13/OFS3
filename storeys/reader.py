"""Storey count of one composed facade, from the image alone, or an abstention with its reason.

Status: refuted on the stock it was tested on. Pitch in pixels only, count not claimed: see the thesis.

Pitch: the autocorrelation of the vertical profile of each column band, the median over the bands that carry a period
(r >= 0.3, at least 3 bands); the median of bands rather than the mean profile because the storey signal can live in a
minority of columns. The uncertainty of the pitch is a bootstrap over the bands (Efron 1979).

Count: the dark rows of the band that reaches the ground, one storey plus the whole number of pitches of each spacing, so a
window row lost in one band (a pier, a balcony, a mask) is not a lost storey. The count stops at ``cornice_row``, which is
not the main cornice on every facade: it can fall above an attic or on the top of a bay. No equivalence with a registry
count is claimed: BD TOPO gives maximum (dnbniv, dniv+1), with no rule on roof levels (IGN, BD TOPO v3.5, Descriptif de
contenu, class Batiment). The cornice is itself a dark row: a minimum closer to it than
``CORNICE_SHADOW_P`` pitches is its shadow, not a window row, and ``n_minima_raw`` is the count that keeps it.

Lengths are metres at a reference density of 16.684 px/m scaled by the scale of the case, so the method has no tuning per
image. ``AXIS_HALF_M`` is ours, not sourced: the frame holds several buildings, and the bands stay near the street point.

A pixel enters a profile only where the class map says measured (R1, R2) and the owner labels it building.

The reader abstains rather than guess. ``abstain``, in order of precedence:

* ``no_product``: the case was not composed, no image to read (``read_product`` only);
* ``no_consensus``: fewer than 3 bands carry a period, or none has a dark row;
* ``cornice_at_canvas_top``: the cornice row is row 0 of the window, so building reaches the top edge and any count
  is a lower bound, ``n_minima``;
* ``ground_unseen``: in no band with a dark row are half of the cells within 1.5 pitches of the foot measured, however close
  its lowest dark row is;
* ``foot_fallback``: the lowest dark row is more than 1.5 pitches above a foot computed from the distance, so a level with
  no dark row and a wrong foot cannot be told apart.

``n_minima`` is the count from the dark rows alone and ``n_with_ground`` adds the level the reader would add. The added level
is ours: a seen ground floor without a dark row is a shop front or a carriage door, a level all the same.

References
  Efron, B., "Bootstrap methods: another look at the jackknife", The Annals of Statistics 7(1), 1979.
  IGN, BD TOPO v3.5, Descriptif de contenu, class Batiment.
  ITU-R Recommendation BT.601, luma coefficients 0.299, 0.587, 0.114.
"""
import json
import warnings
from pathlib import Path

import cv2
import numpy as np

REF_PPM = 16.684                     # the reference density of every length below, px/m
GROUND_REACH_P = 1.5                 # a window centre further than this many pitches above the foot leaves a level unread
AXIS_HALF_M = 6.0                    # ours, not sourced: bands within this distance of the street axis
BAND_STEP_M = 2.0
HALF_WIDTH_M = 10 / REF_PPM
GRADIENT_M = 121 / REF_PPM
LAG_RANGE_M = (35 / REF_PPM, 65 / REF_PPM)
PERIOD_RANGE_M = (38 / REF_PPM, 62 / REF_PPM)
SMOOTH_M = 7 / REF_PPM
TOP_MARGIN_M = 9 / REF_PPM           # rows read above the cornice
MIN_ROW_SHARE = 5 / 21               # 5 valid pixels of a 21 px band
MIN_ROW_FRACTION = 0.50
MIN_CONSENSUS_BANDS = 3
R_MIN = 0.3
Z_MIN = -0.5
MERGE_P = 0.6
CORNICE_SHADOW_P = 0.4               # ours, set on one facade: a dark row this many pitches under the cornice is its shadow.
                                     # There the shadow stands 0.18 to 0.31 pitches under it, the first window row 0.85 or more
FLOOR_TOL = 1e-9                     # a quotient of 2.9999999999999996 is 3 bands, not 2
BOOT_N = 300
SEED = 20260928
MEASURED = (1, 2)                    # orthophoto/grade.py: R1 measured, R2 measured with a caveat
FOOT_OBSERVED = "footline"           # the value of ``foot_source`` when the foot was read in the image
LUMA_BGR = (0.114, 0.587, 0.299)     # ITU-R BT.601


def measured_cells(class_map):
    """The cells of a class map a profile may read."""
    return np.isin(class_map, MEASURED)


def odd(n):
    n = max(int(round(n)), 3)
    return n if n % 2 else n + 1


def detrend_standardise(P, win):
    """NaN aware: the running mean over the valid rows inside the window is removed, then the band is standardised."""
    kern = np.ones(win)
    out = np.empty_like(P)
    for i, p in enumerate(P):
        v = np.isfinite(p).astype(np.float64)
        pv = np.where(v > 0, p, 0.0)
        num = np.convolve(np.pad(pv, win // 2, mode="reflect"), kern, mode="valid")
        den = np.convolve(np.pad(v, win // 2, mode="reflect"), kern, mode="valid")
        trend = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        z = p - trend
        sd = np.nanstd(z)
        out[i] = z / sd if sd > 0 else z
    return out


def autocorr_pitch(z, lag_lo, lag_hi):
    """Peak lag of the normalised autocorrelation with a parabolic refinement, and r at the peak. Pairs with a masked member
    are dropped; the normaliser is the valid pair share of the total power."""
    v = np.isfinite(z)
    if not v.any():
        return None, 0.0
    z = np.where(v, z - np.nanmean(z), 0.0)
    denom = float((z * z).sum())
    n_v = float(v.sum())
    if denom <= 0:
        return None, 0.0
    lags = np.arange(lag_lo, min(lag_hi, len(z) - 2) + 1)
    if lags.size < 3:
        return None, 0.0
    ac = np.array([float((z[:-L] * z[L:]).sum()) / (denom * max(float((v[:-L] & v[L:]).sum()), 1.0) / n_v) for L in lags])
    ac = np.minimum(ac, 1.0)         # the pair share lifts r past 1 on few pairs; a cap keeps the estimator, not a correction of it
    k = int(np.argmax(ac))
    d = 0.0
    if 0 < k < len(ac) - 1:
        y1, y2, y3 = ac[k - 1], ac[k], ac[k + 1]
        cur = y1 - 2.0 * y2 + y3
        d = (y1 - y3) / (2.0 * cur) if cur != 0 else 0.0
    return float(lags[k] + d), float(ac[k])


def data_minima(z, rows, p, smooth, top, foot):
    """Dark rows of the smoothed band between the cornice and the foot, merged closer than ``MERGE_P`` pitches."""
    v = np.isfinite(z).astype(np.float64)
    zv = np.where(v > 0, z, 0.0)
    pad = smooth // 2
    num = np.convolve(np.pad(zv, pad, mode="reflect"), np.ones(smooth), mode="valid")
    den = np.convolve(np.pad(v, pad, mode="reflect"), np.ones(smooth), mode="valid")
    zs = np.where(den >= (smooth + 1) // 2, num / np.maximum(den, 1e-9), np.nan)
    hits = [i for i in range(1, len(rows) - 1) if np.isfinite(zs[i - 1:i + 2]).all() and zs[i] < zs[i - 1] and zs[i] <= zs[i + 1]
            and zs[i] < Z_MIN and top < rows[i] < foot]
    out = []
    for i in hits:
        if out and rows[i] - out[-1] < p * MERGE_P:
            continue
        out.append(int(rows[i]))
    return out


def rows_from_minima(minima, p):
    """Storeys spanned by the minima: one plus the whole number of pitches of each spacing."""
    return 1 + sum(int(round((b - a) / p)) for a, b in zip(minima[:-1], minima[1:]))


def band_columns(ppm, x0, width, cols=None, axis_half_m=AXIS_HALF_M):
    """Column bands ``(x_m, c0, c1)`` every ``BAND_STEP_M``: about the axis, or across ``cols`` when given."""
    half = max(int(round(HALF_WIDTH_M * ppm)), 1)
    step = BAND_STEP_M * ppm
    ax = -x0
    lo, hi = (ax - axis_half_m * ppm, ax + axis_half_m * ppm) if cols is None else cols
    n = int(np.floor((ax - lo) / step + FLOOR_TOL))
    m = int(np.floor((hi - ax) / step + FLOOR_TOL))
    out = []
    for k in range(-n, m + 1):
        c = int(round(ax + k * step))
        c0, c1 = c - half, c + half + 1
        if c0 >= 0 and c1 <= width:
            out.append((k * BAND_STEP_M, c0, c1))
    return out


def read(mosaic, measured, building, ppm, x0, y0, cornice_row, foot_row, foot_source=FOOT_OBSERVED, cols=None, axis_half_m=AXIS_HALF_M):
    """Reads one facade.

    ``mosaic`` a BGR frame; ``measured``, ``building`` boolean maps on the same frame; ``ppm`` px per metre; ``x0``, ``y0`` the
    column and row of the frame's top left pixel in coordinates whose origin is the street point (the street axis is frame
    column ``-x0``; ``y0`` is only recorded); ``cornice_row``, ``foot_row`` rows of the frame; ``foot_source`` as in the run
    record; ``cols`` (first, last) columns instead of the bands about the axis. Returns the record: ``n`` an integer and
    ``abstain`` None, or ``n`` None and ``abstain`` a code of the module docstring. No scalar confidence: ``pitch_sigma_px``,
    ``r_band`` and ``bands_used`` are the evidence, each in its own unit."""
    rng = np.random.default_rng(SEED)
    gray = mosaic @ np.array(LUMA_BGR)
    r_top = max(0, int(cornice_row - round(TOP_MARGIN_M * ppm)))
    r_bot = min(mosaic.shape[0], int(np.floor(foot_row)) + 1)
    rows = np.arange(r_top, r_bot)
    bands = band_columns(ppm, x0, mosaic.shape[1], cols, axis_half_m)
    rec = dict(ppm=ppm, x0=x0, y0=y0, cornice_row=int(cornice_row), foot_row=float(foot_row), foot_source=foot_source,
               rows=[int(r_top), int(r_bot)], bands_tried=len(bands), n_minima=None, n_with_ground=None)
    win = odd(GRADIENT_M * ppm)
    lag_lo, lag_hi = int(round(LAG_RANGE_M[0] * ppm)), int(round(LAG_RANGE_M[1] * ppm))
    per_lo, per_hi = PERIOD_RANGE_M[0] * ppm, PERIOD_RANGE_M[1] * ppm
    xs, profs, keep = [], [], []
    for xm, c0, c1 in bands:
        good = measured[r_top:r_bot, c0:c1] & building[r_top:r_bot, c0:c1]
        row_ok = good.sum(axis=1) >= max(int(round(MIN_ROW_SHARE * (c1 - c0))), 1)
        if row_ok.mean() < MIN_ROW_FRACTION:
            continue
        patch = np.where(good, gray[r_top:r_bot, c0:c1], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)     # a row with no measured cell is expected, its median is NaN
            prof = np.nanmedian(patch, axis=1)
        xs.append(float(xm))
        profs.append(np.where(row_ok & np.isfinite(prof), prof, np.nan))
        keep.append((c0, c1))
    rec["bands_kept"] = xs
    if not profs:
        return dict(rec, n=None, abstain="no_consensus", bands_used=[])
    Z = detrend_standardise(np.array(profs), win)
    per = [autocorr_pitch(z, lag_lo, lag_hi) for z in Z]
    used = [i for i, (p, r) in enumerate(per) if p is not None and r >= R_MIN and per_lo <= p <= per_hi]
    rec["bands_used"] = [xs[i] for i in used]
    if len(used) < MIN_CONSENSUS_BANDS:
        return dict(rec, n=None, abstain="no_consensus")
    pu = np.array([per[i][0] for i in used])
    p = float(np.median(pu))
    boot = np.array([float(np.median(pu[rng.integers(0, len(pu), len(pu))])) for _ in range(BOOT_N)])
    rec.update(pitch_px=round(p, 2), pitch_sigma_px=round(float(boot.std(ddof=1)), 2), pitch_m=round(p / ppm, 3),
               r_median=round(float(np.median([per[i][1] for i in used])), 3))
    smooth = odd(SMOOTH_M * ppm)
    cands = []
    for i in used:
        m = data_minima(Z[i], rows, p, smooth, cornice_row, foot_row)
        if m:
            cands.append((foot_row - m[-1], -per[i][1], i, m))
    if not cands:
        return dict(rec, n=None, abstain="no_consensus")
    near_foot = (rows > foot_row - GROUND_REACH_P * p) & (rows <= foot_row)

    def seen_of(i):
        c0, c1 = keep[i]
        return float(measured[r_top:r_bot, c0:c1][near_foot].mean()) if near_foot.any() else 0.0

    cands.sort(key=lambda t: t[:2])
    # The band that reaches the ground: among the bands that see the foot, the one whose lowest minimum is the nearest to it.
    reach, _, ib, minima = next((t for t in cands if seen_of(t[2]) >= MIN_ROW_FRACTION), cands[0])
    n_raw = rows_from_minima(minima, p)
    lowest = minima[-1]
    minima = [v for v in minima if v > cornice_row + CORNICE_SHADOW_P * p] or [lowest]
    n = rows_from_minima(minima, p)
    short = reach > GROUND_REACH_P * p
    seen = seen_of(ib)
    rec.update(band_x_m=xs[ib], minima_rows=[int(v) for v in minima], spacings_px=[int(b - a) for a, b in zip(minima[:-1], minima[1:])],
               reach_px=round(float(reach), 1), reach_p=round(float(reach / p), 2), r_band=round(per[ib][1], 3),
               seen_near_foot=round(seen, 3), n_minima=int(n), n_minima_raw=int(n_raw), n_with_ground=int(n + 1 if short else n))
    if cornice_row <= 0:
        return dict(rec, n=None, abstain="cornice_at_canvas_top")
    if seen < MIN_ROW_FRACTION:
        return dict(rec, n=None, abstain="ground_unseen")
    if short:
        if foot_source != FOOT_OBSERVED:
            return dict(rec, n=None, abstain="foot_fallback")
        n += 1
        rec["ground_level_added"] = True
    return dict(rec, n=int(n), abstain=None)


def read_product(case_dir, cols=None, axis_half_m=AXIS_HALF_M):
    """Reads the product ``orthophoto.product.save`` wrote into ``case_dir``, in the frame of the image: what a person sees is
    what is read. ``cols`` are image columns."""
    out = Path(case_dir)
    rec = json.loads((out / "run_record.json").read_text(encoding="utf-8"))
    if rec.get("status") != "OK" or not rec.get("image"):
        return dict(n=None, abstain="no_product", n_minima=None, n_with_ground=None, status=rec.get("status"))
    z = np.load(out / "product.npz", allow_pickle=False)
    image = cv2.imread(str(out / "orthophoto.png"), cv2.IMREAD_COLOR)
    top, bottom = (int(v) for v in z["crop_rows"])
    c0, c1 = (int(v) for v in z["crop_cols"])
    x0, _, y0, _ = (int(v) for v in z["window"])
    foot = int(rec["grade"]["band_rows_local"][1])
    return read(image, measured_cells(z["class_map_image"]), z["building"][top:bottom, c0:c1], float(z["ppm"]), x0 + c0, y0 + top,
                int(rec["cornice_row"]) - top, foot - top, foot_source=rec["foot_source"], cols=cols, axis_half_m=axis_half_m)
