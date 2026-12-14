"""Facade extent: where the framed building's wall ends along the plane, from the composed labels alone.

What it does
  The composition warps every station onto the main station's wall plane (``register``, ``warp``) and labels each warped
  window (Cityscapes classes). Past the building's corner a station that looks down the side street maps the sky between
  the far buildings onto the plane, and that sky lands at rows that differ from station to station, because content off
  the plane has parallax between views; a lower roof that lies ON the plane gives the same sky rows to every station
  (plane induced parallax: Hartley and Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge
  University Press, 2004: points off the plane move between views, points on it do not). The rule, on the labels only:

  1. cornice row = median, over the main station's "clean" columns (top non sky row equal to the top building row: no
     crown above the cornice), of the top building row; with no clean column, the median over every column that has a
     building pixel;
  2. tested rows = ``[min(cornice + CORNICE_MARGIN_PX, r1 - MIN_ROWS), r1)``: below the cornice a wall at the plane's
     depth is opaque, so no station sees sky there in a facade column. Per column the signal is the disagreement
     ``D = max_j s_j - min_j s_j`` of the sky share ``s_j`` over the stations that cover at least ``COVER_MIN`` of the
     tested rows; with fewer than two such stations ``D = 0`` (no evidence, the column is kept, counted and alerted);
  3. facade columns = the largest run of columns with ``D < D_MAX``, gaps of fewer than ``int(gap_m * ppm)`` columns
     bridged (two passing columns at most ``int(gap_m * ppm)`` apart stay in one run).

  The columns outside the run are the place where the module says "no building of this facade is framed here".

Inputs
  ``labels`` and ``valid`` of the composed window (station 0 is the main station), the bottom row ``r1`` of the tested
  band and the pixel density ``ppm`` of the plane. ``r1`` is a parameter of the rule, not a value this module computes:
  the earlier composition took it from the cadastre (``F h / d``); the tests paint their labels and choose their
  own ``r1``; a run with Street View images only must hand in a row read from the images (the
  callable ``row_band_from_tiles`` reads one; the opt in ``mask_band`` reads a top only). The top row of the band never enters the rule: the cornice comes from the
  labels.

Sources
  Cityscapes classes and train ids: Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding",
  CVPR 2016 (imported from ``ofs3.segmentation.labels``, never copied). Parallax of off plane points:
  Hartley and Zisserman (2004); the section is not given here.

Choices that are ours, not sourced
  ``CORNICE_MARGIN_PX = 40``, ``COVER_MIN = 0.5``, ``D_MAX = 0.15``, ``MIN_ROWS = 10``: set by hand when the rule was
  first written and never measured against an annotated building edge. ``GAP_M = 1.75``: chosen on 6 true
  gaps and 4 ambiguous spans of the 26 stored Paris facades, fixed before the sweep, in sample; the
  value ``STUDIED_GAP_M = 6.0`` of the earlier facade module is kept for the equality check against it.

What it refuses to claim
  The run is the facade of the plane the registration locked onto. It does not say that plane is the target building
  (two buildings on one plane give one run), and it says nothing about rows above the cornice.

References
----------
Cordts, M., et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.
Hartley, R., Zisserman, A., Multiple View Geometry in Computer Vision, 2nd ed., Cambridge University Press, 2004.
"""
from __future__ import annotations

import math

import numpy as np

from ofs3 import config
from ofs3.geometry import footline
from ofs3.segmentation.labels import CITYSCAPES_LABELS

from . import canvas

SKY = CITYSCAPES_LABELS.index("sky")
BUILDING = CITYSCAPES_LABELS.index("building")
assert CITYSCAPES_LABELS[SKY] == "sky" and CITYSCAPES_LABELS[BUILDING] == "building"

CORNICE_MARGIN_PX = 40          # tested rows start this far below the cornice, px (ours)
COVER_MIN = 0.5                 # a station votes in a column when valid on this share of the tested rows (ours)
D_MAX = 0.15                    # facade column: sky share disagreement below this (ours)
GAP_M = 1.75                    # gaps of non facade columns narrower than this width are bridged, m (ours, swept in sample)
STUDIED_GAP_M = 6.0             # GAP_M of the earlier facade module, pinned by the equivalence check
MIN_ROWS = 10                   # at least this many tested rows above r1, px (ours)
TOP_OPEN_SHARE = 0.05           # the window's top row counts as open above this share of non sky cells (ours)
TOP_AREA_SHARE = 0.005          # the window top is the row with this share of the window columns at or above it (ours)


def largest_run(ok, gap_px):
    """Largest run of True entries of the 1-D ``ok``, gaps of fewer than ``gap_px`` False entries bridged (two True
    indices at most ``gap_px`` apart stay in one run; ``gap_px`` 0 makes every True entry its own run).

    Returns ``((start, end), runs)`` with inclusive ends, ``(None, [])`` when no entry is True. On a tie of length the
    first run wins (``max`` keeps the first maximum)."""
    idx = np.where(ok)[0]
    if idx.size == 0:
        return None, []
    runs = []
    s = p = idx[0]
    for i in idx[1:]:
        if i - p > gap_px:
            runs.append((s, p))
            s = i
        p = i
    runs.append((s, p))
    return max(runs, key=lambda r: r[1] - r[0]), runs


def cornice_row(labels_main, valid_main):
    """``(cornice, n_clean)``: the median top building row over the main station's clean columns (step 1 of the rule),
    ``int`` of the median, truncated as in the earlier code. With no clean column the median runs over every column with
    a building pixel (``[FALLBACK ALERT]``); with no building pixel at all, ``ValueError``."""
    nonsky = (labels_main != SKY) & valid_main
    top = np.where(nonsky.any(0), nonsky.argmax(0), -1)
    bm = (labels_main == BUILDING) & valid_main
    topb = np.where(bm.any(0), bm.argmax(0), -1)
    clean = (top >= 0) & (topb >= 0) & (top == topb)
    if not (topb >= 0).any():
        raise ValueError("no building pixel on the main station inside the window")
    if not clean.any():
        print("[FALLBACK ALERT] extent.cornice_row: no clean column, median over every column with a building pixel",
              flush=True)
    cornice = int(np.median(topb[clean])) if clean.any() else int(np.median(topb[topb >= 0]))
    return cornice, int(clean.sum())


def row_band_from_tiles(tiles, label_names, h=None, fov_deg=90.0):
    """The wall band without the registry, as the callable ``row_band`` of ``warp.stage``.

    ``tiles`` the main station's FOV 90 tiles as ``[(labels (H, W), pitch_deg), ...]``, one of them at pitch 0;
    ``label_names`` the label names in id order; ``h`` the camera height, ``config.CAMERA_HEIGHT_M`` when None.
    Both returned rows are canvas rows about the horizon, negative up (top) and positive down (foot).
    Top row: from the building pixels of the tiles carried to the canvas, rotation as ``canvas.py`` with the principal
    point at the pixel centre convention ``(W - 1) / 2`` (that of ``config.PRINCIPAL_POINT_INDEX_CENTRE``, applied here
    whatever the switch), the pixels past
    ``canvas.PITCH_CAP_DEG`` or behind the camera left out, the highest row of each canvas column, then the row with
    ``TOP_AREA_SHARE`` of the window columns at or above it. A canvas column depends on the elevation (``x = F x' / Z``),
    so a tile corner lands outside the window: only columns ``x0 <= x < x1`` count when the caller gives them, and a
    building no window cell shows does not set the window height. The top bounds the window only; no height comes from it.
    Foot row: ``footline.detect`` on the raw pitch 0 tile, or ``F h / d_img`` with ``[FALLBACK ALERT]`` when it refuses.
    The raw tile is not levelled: the window frame is not either (``canvas.py`` applies the nominal pitch only), and the
    accuracy promoted for the footline on levelled tiles (``ofs3/README.md``) is not claimed here.
    Returns ``f(d_img_m, ppm, cols=None) -> (top, foot)`` with ``f.record`` naming the foot and the top, for
    ``warp.stage``; ``cols`` is ``(x0, x1)`` in canvas columns about the main axis, None counts every column."""
    level = [lab for lab, p in tiles if float(p) == 0.0]
    if not level:
        raise ValueError("row_band_from_tiles needs a tile at pitch 0")
    names = list(label_names)
    building = names.index("building")
    F = canvas.focal_px(level[0].shape[1], fov_deg)
    cap = math.tan(math.radians(canvas.PITCH_CAP_DEG))
    rows_all, cols_all = [], []
    for lab, pitch in tiles:
        s, c = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
        H = lab.shape[0]
        y = (np.arange(H) - H / 2.0 + 0.5)[:, None]
        x = (np.arange(lab.shape[1]) - lab.shape[1] / 2.0 + 0.5)[None, :]
        Y, Z = y * c - F * s, y * s + F * c
        tan_el = np.where(Z > 1e-9, -Y / np.maximum(Z, 1e-9), np.inf)
        ok = (lab == building) & (tan_el <= cap)
        if ok.any():
            rows_all.append((-F * np.broadcast_to(tan_el, lab.shape))[ok])
            cols_all.append(np.round((F * x / Z)[ok]).astype(np.int64))
    if not rows_all:
        raise ValueError("no building pixel on the main tiles")
    rows_all, cols_all = np.concatenate(rows_all), np.concatenate(cols_all)
    res = footline.detect(level[0], names, fov_deg=fov_deg)
    h = config.CAMERA_HEIGHT_M if h is None else float(h)
    record = dict(foot_ok=bool(res.ok), foot_rejection=res.rejection, foot_row=res.row if res.ok else None, h_m=h)

    def top_row(cols):
        """The window top on columns ``cols``; ValueError when no building pixel falls inside them."""
        x0, x1 = (int(cols_all.min()), int(cols_all.max()) + 1) if cols is None else (int(cols[0]), int(cols[1]))
        inside = (cols_all >= x0) & (cols_all < x1)
        if not inside.any():
            raise ValueError("no building pixel inside the window columns %d..%d" % (x0, x1))
        highest = np.full(x1 - x0, np.inf)
        np.minimum.at(highest, cols_all[inside] - x0, rows_all[inside])
        filled = np.sort(highest[np.isfinite(highest)])
        k = min(int(math.ceil(TOP_AREA_SHARE * (x1 - x0))), filled.size)
        record.update(top=float(filled[k - 1]), top_pixel=float(filled[0]), top_cols=[x0, x1], top_k=k)
        return record["top"]

    def row_band(d_img_m, ppm, cols=None):
        top = top_row(cols)
        if record["foot_ok"]:
            record["foot_source"] = "footline"
            return top, float(record["foot_row"])
        record["foot_source"] = "F h / d_img"
        print("[FALLBACK ALERT] extent.row_band_from_tiles: footline refused (%s), foot row F h / d_img with h %.3f m"
              % (record["foot_rejection"], h), flush=True)
        return top, F * h / float(d_img_m)

    row_band.record = record
    return row_band


def window_top_open(labels_main, valid_main):
    """Does the window's top row end on sky? ``dict(share, open)``: ``share`` the non sky share of the main station's
    valid cells on row 0, ``open`` True above ``TOP_OPEN_SHARE`` or when row 0 has no valid cell. Open says the rows
    above the window may still hold wall (a roof, or a tree in front of one); it moves no row of the product."""
    v = valid_main[0]
    if not v.any():
        return dict(share=None, open=True)
    share = float((labels_main[0][v] != SKY).mean())
    return dict(share=share, open=bool(share > TOP_OPEN_SHARE))


def extent_rule(labels, valid, r1, ppm, cornice=None, gap_m=None):
    """The three step rule of the module docstring.

    ``labels (n_st, H, W)`` int and ``valid (n_st, H, W)`` bool of the composed window, station 0 the main station;
    ``r1`` the bottom tested row (exclusive) in window rows; ``ppm`` pixels per metre on the plane; ``cornice`` a given
    cornice row (``n_clean`` is then -1); ``gap_m`` the bridge width in metres, ``GAP_M`` when ``None``. Returns a dict with ``cornice``, ``n_clean``, ``rows_tested``, ``n_rows``,
    ``D``, ``sky``, ``cov``, ``extent_cols`` (inclusive, ``None`` when no column passes), ``runs``, ``no_evidence_cols``
    and ``no_evidence_share`` (columns with fewer than two voting stations, ``D = 0`` by rule)."""
    if r1 < MIN_ROWS:
        raise ValueError("band bottom %d is above MIN_ROWS %d: the tested rows would start before the window" % (r1, MIN_ROWS))
    n_st, H, W = labels.shape
    if cornice is None:
        cornice, n_clean = cornice_row(labels[0], valid[0])
    else:
        n_clean = -1
    rs = min(cornice + CORNICE_MARGIN_PX, r1 - MIN_ROWS)
    n_rows = r1 - rs
    sky = np.zeros((n_st, W))
    cov = np.zeros((n_st, W))
    for j in range(n_st):
        v = valid[j][rs:r1]
        cov[j] = v.mean(0)
        sky[j] = ((labels[j][rs:r1] == SKY) & v).sum(0) / np.maximum(v.sum(0), 1)
    good = cov >= COVER_MIN
    n_good = good.sum(0)
    smax = np.where(good, sky, -np.inf).max(0)
    smin = np.where(good, sky, np.inf).min(0)
    D = np.where(n_good >= 2, smax - smin, 0.0)
    no_evidence = int((n_good < 2).sum())
    if no_evidence:
        print("[FALLBACK ALERT] extent.extent_rule: %d of %d columns have fewer than two voting stations, kept with D 0"
              % (no_evidence, W), flush=True)
    best, runs = largest_run(D < D_MAX, int((GAP_M if gap_m is None else gap_m) * ppm))
    return dict(cornice=cornice, n_clean=n_clean, rows_tested=[rs, r1], n_rows=n_rows, D=D, sky=sky, cov=cov,
                extent_cols=best, runs=runs, no_evidence_cols=no_evidence, no_evidence_share=round(no_evidence / W, 4))


def facade_extent(labels, valid, r1, ppm, x0, y0, gap_m=None):
    """The extent of one composed window in metres on the plane, main foot at 0.

    ``x0``, ``y0`` are the window's first column and row in main frame pixels (``x = col + x0`` about the main optical
    axis, ``y = row + y0`` about the horizon). Returns the rule's dict plus ``window_m``, ``extent_m``, ``cut_left_m``,
    ``cut_right_m``, ``runs_m``, ``n_runs``, ``cornice_row`` (main frame), ``D_max`` and ``framed`` (``False`` when no column passes:
    no building of this facade is framed in the window)."""
    r = extent_rule(labels, valid, r1, ppm, gap_m=gap_m)
    W = labels.shape[2]
    xs = (np.arange(W) + x0) / ppm
    out = dict(r, cornice_row=r["cornice"] + y0, window_m=[round(float(xs[0]), 2), round(float(xs[-1]), 2)],
               D_max=round(float(r["D"].max()), 3), n_runs=len(r["runs"]),
               runs_m=[[round(float(xs[a]), 1), round(float(xs[b]), 1)] for a, b in r["runs"]])
    if r["extent_cols"] is None:
        return dict(out, framed=False, extent_m=None, cut_left_m=None, cut_right_m=None)
    c0, c1 = r["extent_cols"]
    return dict(out, framed=True, extent_m=[round(float(xs[c0]), 2), round(float(xs[c1]), 2)],
                cut_left_m=round(float(xs[c0] - xs[0]), 2), cut_right_m=round(float(xs[-1] - xs[c1]), 2))


def mask_band(mask, uc, v0, col_half):
    """Opt in, not the default of any module: the top row of the facade band read from a building mask instead
    of the registry eaves, ``(ye_mask, top, c0, c1)``.

    ``mask`` the boolean building mask of one station canvas (rows from the top), ``uc`` the canvas column of the
    feature axis, ``v0`` the canvas row of the horizon, ``col_half`` the half width of the feature columns
    (``register.COL_HALF``). Per column of ``[uc - col_half, uc + col_half)`` the first mask row from the top
    (``top``, -1 where the column has none); ``ye_mask`` is the median over the columns that have one, minus ``v0``
    (rows about the horizon, negative up), or ``None`` when no column has a mask pixel. Definition fixed before the
    first run; the measurement against the registry band is reported in the accompanying thesis. A mask top on a farther, taller building or on a tree crown labelled building
    lies above the real cornice; the median does not remove that."""
    H, W = mask.shape
    c0, c1 = int(max(0, uc - col_half)), int(min(W, uc + col_half))
    sub = mask[:, c0:c1]
    has = sub.any(0)
    top = np.where(has, sub.argmax(0), -1)
    good = top >= 0
    ye_mask = float(np.median(top[good]) - v0) if good.any() else None
    return ye_mask, top, c0, c1
