"""Station warp: every station canvas mapped into the main station's frame by its registered similarity.

What it does
  ``register`` relates a neighbour canvas to the main canvas by the similarity

      x_n = a x_m + b,    y_n = a y_m + c

  in centred canvas coordinates (``x = col - uc``, ``y = row - v0``, focal ``F`` = 320 px). This module resamples the
  neighbour canvas on a window of the main frame: main window pixel (row ``i``, column ``j``) sits at ``X = x0 + j``,
  ``Y = y0 + i`` and reads the neighbour canvas at column ``a X + b + uc``, row ``a Y + c + v0``. That is the affine map

      M = [[a, 0, a x0 + b + uc],
           [0, a, a y0 + c + v0]]

  applied as an inverse map (``cv2.warpAffine`` with ``WARP_INVERSE_MAP``: destination ``(i, j)`` takes the source at
  ``M (j, i, 1)``), a station image by ``IMAGE_INTERPOLATION``, a flag image bilinearly, the validity mask by nearest
  neighbour, zero outside the canvas. On pitch 0
  canvases of a planar wall the similarity is the planar homography of two pinhole views reduced by the pitch
  rectification (Hartley and Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press,
  2004, section 8.4.2 for the rotation homography, chapter 13 for the homography a plane induces between two views); a
  wall point therefore lands on the same main window pixel from every station, and the window is an orthophoto of the
  wall at ``F / d`` px per metre.

  The foot of a station is the main frame column its optical axis maps to, ``x_n = 0``: ``X = -b / a``. The window
  columns span ``[min foot - F, max foot + F]``: a pitch 0 canvas covers ``+- F`` px of wall about its own axis.

Inputs
  The station tiles (through ``canvas.station_canvas``), the capture heading, the poses ``(a, b, c)`` that ``register``
  fits, and the window ``(x0, x1, y0, y1)``. The window rows ``(y0, y1)`` are an argument: this module never computes
  them. They never come from a cadastral band (distance and eaves height), which never enters
  this package; at run time ``pipeline`` passes the case's ``row_band`` or, without one, the band
  ``extent.row_band_from_tiles`` reads on the main station's labelled tiles.

What it refuses to claim
  The similarity is the same for every row: two stations at different depths from the wall see a row above 45 deg
  stretched differently, and the warp does not correct it. Nor does it say the plane it
  aligns is the target building: that is ``register``'s plane and ``owner``'s choice.

Choices that are ours, not sourced
  * ``COL_MARGIN_PX = F``: the window reaches ``F`` px beyond the outer feet, the half width of a pitch 0 canvas.
  * ``ROW_MARGIN = 0.10``: the window rows extend the given row band by this share of its height on each side.
  * ``IMAGE_INTERPOLATION = cv2.INTER_LANCZOS4``: a station image is resampled over 8 x 8 cells, because the bilinear
    warp cost 22 to 30 % of the 1 px band on the measured walls. The flags stay bilinear, so that a window pixel with a
    share of a flagged cell of 3 / 1024 or more stays flagged (a smaller one rounds to zero), and the validity stays nearest.
  * One canvas at a time: a canvas is built, warped and released before the next one (in an earlier run, five
    stations held together reached the memory floor with 4 437 MB free).

References
----------
Hartley, R., Zisserman, A., Multiple View Geometry in Computer Vision, 2nd ed., Cambridge University Press, 2004.
"""
from __future__ import annotations

import gc
import hashlib
import math
import os
import time

import cv2
import numpy as np

from . import owner, register
from .canvas import CHAIN_CANVAS_FOCAL, SIZE_PX, WM_ROWS, main_window, render as render30, rotated_to_station, station_canvas

F = CHAIN_CANVAS_FOCAL          # focal of every station canvas, px (a 640 px tile at FOV 90)
COL_MARGIN_PX = F               # window columns beyond the outer feet, px (ours, see the module docstring)
ROW_MARGIN = 0.10               # window rows beyond the given row band, share of the band (ours)
IMAGE_INTERPOLATION = cv2.INTER_LANCZOS4    # kernel of a station image warp (ours, see the module docstring)
IDENTITY = dict(a=1.0, b=0.0, c=0.0)


def poses_and_feet(fits, names, refit=None):
    """Poses ``{role: dict(a, b, c)}`` (main the identity) and the feet ``-b / a`` in px, in the order of ``names``.

    ``fits`` maps every role of ``names[1:]`` to a fit with ``a``, ``b``, ``c`` (``register``'s output). ``refit``
    ``{role: dict(a, b, c)}``: poses of ``scale_refit`` accepted by its gate, which replace the fit of their role."""
    poses = {"main": dict(IDENTITY)}
    for r in names[1:]:
        src = (refit or {}).get(r, fits[r])
        poses[r] = dict(a=float(src["a"]), b=float(src["b"]), c=float(src["c"]))
    feet = np.array([-poses[r]["b"] / poses[r]["a"] for r in names])
    return poses, feet


def pose_on_plane(pose, z_own, z):
    """The pose of a neighbour on another wall plane, at depth ``z`` from the main camera, from its own fitted pose
    ``(a, b, c)`` on the plane at ``z_own`` (the model of the ``register`` module docstring: ``a = Z / (Z - fwd)``,
    ``b = F ds / (Z - fwd)``). ``fwd = z_own (1 - 1 / a)`` and ``F ds = b (z_own - fwd)`` are read from the fit, then
    ``a(z) = z / (z - fwd)``, ``b(z) = F ds / (z - fwd)``; ``c`` is held. At ``z = z_own`` the own pose is returned
    unchanged. Reading ``fwd`` from the fitted scale rather than the panorama metadata, and holding ``c``, are our choices.
    Raises ``ValueError`` when ``z`` or ``z_own`` is not beyond ``fwd`` (never when ``z == z_own``)."""
    if z == z_own:
        return dict(a=float(pose["a"]), b=float(pose["b"]), c=float(pose["c"]))
    fwd = z_own * (1.0 - 1.0 / pose["a"])
    if z <= fwd or z_own <= fwd:
        raise ValueError("plane depth %.3f m not beyond the forward offset %.3f m" % (min(z, z_own), fwd))
    fds = pose["b"] * (z_own - fwd)
    return dict(a=float(z / (z - fwd)), b=float(fds / (z - fwd)), c=float(pose["c"]))


def resample_on_plane(field, pose_own, pose_new, x0, y0, fill=0):
    """A per cell field of one station (labels, instance ids) warped in the window on its own plane, carried to the same
    window warped on another plane, by nearest neighbour. Cell ``(X, Y)`` of the new warp reads the station at
    ``x_n = a_new X + b_new``; the own warp holds that station point at ``X' = (x_n - b_own) / a_own`` (rows alike with
    ``c``). Cells whose ``X'`` or ``Y'`` falls outside the window get ``fill``. ``x0``, ``y0`` are the window origin
    in main frame px. Exact for label maps up to the nearest neighbour rounding; used where re-running a model per
    plane is not needed."""
    H, W = field.shape[:2]
    X = np.arange(W, dtype=np.float64) + x0
    Y = np.arange(H, dtype=np.float64) + y0
    Xs = (pose_new["a"] * X + pose_new["b"] - pose_own["b"]) / pose_own["a"]
    Ys = (pose_new["a"] * Y + pose_new["c"] - pose_own["c"]) / pose_own["a"]
    ci = np.rint(Xs - x0).astype(np.int64)
    ri = np.rint(Ys - y0).astype(np.int64)
    okc, okr = (ci >= 0) & (ci < W), (ri >= 0) & (ri < H)
    out = np.full_like(field, fill)
    out[np.ix_(okr, okc)] = field[np.ix_(ri[okr], ci[okc])]
    return out


def window_of(feet, row_top, row_bottom):
    """Window ``(x0, x1, y0, y1)`` in main frame px: columns ``[min foot - F, max foot + F]`` (floor, ceil), rows the
    given band ``[row_top, row_bottom]`` widened by ``ROW_MARGIN`` of its height on each side (floor, ceil)."""
    band = row_bottom - row_top
    x0, x1 = int(math.floor(min(feet) - COL_MARGIN_PX)), int(math.ceil(max(feet) + COL_MARGIN_PX))
    y0, y1 = int(math.floor(row_top - ROW_MARGIN * band)), int(math.ceil(row_bottom + ROW_MARGIN * band))
    return x0, x1, y0, y1


def warp_to_main(img, valid, a, b, c, uc, v0, x0, x1, y0, y1, interpolation=cv2.INTER_LINEAR):
    """Warp a station canvas (centred ``x = col - uc``, ``y = row - v0``) into the main frame window
    ``[x0, x1) x [y0, y1)`` through ``x_n = a x_m + b``, ``y_n = a y_m + c``. Returns ``(image, valid)`` of the
    window: the image by ``interpolation``, the validity by nearest neighbour, both zero outside the canvas."""
    w, h = int(x1 - x0), int(y1 - y0)
    M = np.array([[a, 0.0, a * x0 + b + uc], [0.0, a, a * y0 + c + v0]], np.float64)
    out = cv2.warpAffine(img, M, (w, h), flags=interpolation | cv2.WARP_INVERSE_MAP, borderValue=0)
    ok = cv2.warpAffine(valid.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                        borderValue=0) > 0
    return out, ok


def warp_station(tiles, heading, pose, win):
    """The canvas of one station built from its FOV 90 tiles, warped into ``win = (x0, x1, y0, y1)`` with ``pose``
    (``a``, ``b``, ``c``; the identity for main), then released. Returns ``(image, valid)``."""
    x0, x1, y0, y1 = win
    o, uc, v0 = station_canvas(tiles, heading)
    img, ok = warp_to_main(o.image, o.source_index >= 0, pose["a"], pose["b"], pose["c"], uc, v0, x0, x1, y0, y1,
                           interpolation=IMAGE_INTERPOLATION)
    del o
    gc.collect()
    return img, ok


def warp_all(tiles, heading, poses, names, win, log=None):
    """The warped windows ``[(image, valid), ...]`` of the stations ``names`` in that order, one canvas at a time.
    ``tiles`` maps a role to its ``[(path, pitch_deg), ...]``, ``poses`` a role to its pose; ``log`` receives one line
    per station."""
    log = log or (lambda m: None)
    out = []
    for role in names:
        p = poses[role]
        img, ok = warp_station(tiles[role], heading, p, win)
        log("warp %s: pose a %.4f b %+.1f c %+.1f, foot %+.1f px, window valid %.3f"
            % (role, p["a"], p["b"], p["c"], -p["b"] / p["a"], ok.mean()))
        out.append((img, ok))
    return out


def with_narrow_main(warped, names, tiles30, heading_ref, heading, win):
    """``warped`` with the main window replaced by the one ``canvas.main_window`` renders from the FOV 30 tiles of the
    main station, on the same window and focal (every other station, pose and window unchanged). ``names[0]`` must be
    ``"main"``, whose pose is the identity, so no warp is needed. Returns a new list."""
    if names[0] != "main":
        raise ValueError("the first station must be main, got %r" % (names[0],))
    return [main_window(tiles30, heading_ref, heading, win)] + list(warped[1:])


def _jsonable(v):
    """A register record made JSON safe without rounding: numpy scalars to Python numbers (``float`` is written by
    ``repr``), tuples to lists, arrays (the inlier point sets ``P``) dropped and named in ``_dropped``."""
    if isinstance(v, dict):
        out, dropped = {}, []
        for k, x in v.items():
            if isinstance(x, np.ndarray):
                dropped.append(str(k))
                continue
            out[str(k)] = _jsonable(x)
        if dropped:
            out["_dropped"] = dropped
        return out
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def _peak_wset_mb():
    """Peak working set of this process, MB (Windows ``PeakWorkingSetSize`` through psutil); ``None`` with a
    [FALLBACK ALERT] where the platform does not report it."""
    import psutil
    mi = psutil.Process().memory_info()
    if not hasattr(mi, "peak_wset"):
        print("[FALLBACK ALERT] warp.stage: peak working set not reported on this platform, recorded as None")
        return None
    return mi.peak_wset / 2 ** 20


# ---------------------------------------------------------------------------------------------------------------------
# The scale of a side station checked on the image (switch ``config.SIDE_SCALE_REFIT``; our method).
# ---------------------------------------------------------------------------------------------------------------------
FIELD_DOWN = 4                  # the field is measured on windows reduced by this factor (area average)
FIELD_BLOCK = 48                # block side, reduced px
FIELD_STEP = 16                 # block grid step, reduced px
FIELD_SEARCH = 40               # search half width, reduced px (160 px of the window)
FIELD_MIN_NCC = 0.45            # least peak of the normalised cross correlation of a kept block
FIELD_MIN_GAP = 0.05            # least margin of the peak over every value farther than 3 reduced px from it
FIELD_MIN_STD = 4.0             # least standard deviation of the gradient magnitude inside a block (texture)


def side_field(main, side, win, mask=None):
    """Displacement of a warped side station against the warped main station, block by block.

    ``main`` and ``side`` are ``(image, valid)`` on the window ``win``; ``mask`` (window shape, bool, ``None`` = every
    cell) says where a block may be centred: the cells main labels as building, so that the sky, the street and what
    stands in front of the wall stay out. Both windows are
    reduced by ``FIELD_DOWN``; a block of the gradient magnitude of main is searched in the side within
    ``FIELD_SEARCH`` by normalised cross correlation (``cv2.TM_CCOEFF_NORMED``). A block is kept when main sees all of
    it, the side sees at least 0.98 of the searched area, it has texture, the peak lies at least two cells inside the
    border of the search,
    reaches ``FIELD_MIN_NCC`` and beats the rest by ``FIELD_MIN_GAP``. Returns the kept blocks as rows
    ``(X, Y, dx, dy)`` in main frame px, side minus main, shape ``(n, 4)``."""
    x0, _, y0, _ = win
    h, w = main[0].shape[:2]
    hs, ws = h // FIELD_DOWN, w // FIELD_DOWN
    B, S = FIELD_BLOCK, FIELD_SEARCH
    if hs < B + 2 * S + 1 or ws < B + 2 * S + 1:
        return np.zeros((0, 4))

    def small(im):
        return cv2.resize(im, (ws, hs), interpolation=cv2.INTER_AREA)

    def grad(im):
        g = cv2.cvtColor(small(im), cv2.COLOR_BGR2GRAY).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

    g1, g2 = grad(main[0]), grad(side[0])
    v1 = small(main[1].astype(np.float32)) > 0.999
    v2 = small(side[1].astype(np.float32)) > 0.999
    out = []
    for i in range(S, hs - B - S, FIELD_STEP):
        yc = y0 + (i + B / 2.0) * FIELD_DOWN
        for j in range(S, ws - B - S, FIELD_STEP):
            if mask is not None and not mask[int((i + B / 2.0) * FIELD_DOWN), int((j + B / 2.0) * FIELD_DOWN)]:
                continue
            if not v1[i:i + B, j:j + B].all() or v2[i - S:i + B + S, j - S:j + B + S].mean() < 0.98:
                continue
            t = g1[i:i + B, j:j + B]
            if t.std() < FIELD_MIN_STD:
                continue
            r = cv2.matchTemplate(g2[i - S:i + B + S, j - S:j + B + S], t, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (px, py) = cv2.minMaxLoc(r)
            if abs(px - S) >= S - 1 or abs(py - S) >= S - 1 or peak < FIELD_MIN_NCC:
                continue
            # Sub pixel peak: the vertex of the parabola through the peak and its two neighbours, on each axis alone.
            # The peak is never on the border (test above), so both neighbours exist. Without it every displacement
            # is a whole multiple of FIELD_DOWN px and a change below one step cannot be seen.
            sx = _parabola_vertex(float(r[py, px - 1]), peak, float(r[py, px + 1]))
            sy = _parabola_vertex(float(r[py - 1, px]), peak, float(r[py + 1, px]))
            r[max(0, py - 3):py + 4, max(0, px - 3):px + 4] = -1.0
            if peak - float(r.max()) < FIELD_MIN_GAP:
                continue
            out.append((x0 + (j + B / 2.0) * FIELD_DOWN, yc, (px + sx - S) * FIELD_DOWN, (py + sy - S) * FIELD_DOWN))
    return np.array(out, np.float64).reshape(-1, 4)


def _parabola_vertex(lo, mid, hi):
    """Offset in ``[-0.5, 0.5]`` of the vertex of the parabola through ``(-1, lo)``, ``(0, mid)``, ``(1, hi)``, ``mid``
    the largest; 0 when the three values are flat."""
    den = lo - 2.0 * mid + hi
    return 0.0 if den >= 0.0 else float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5))


def _lad_line(t, y, rounds=30):
    """Least absolute deviation line ``y = u + v t`` by iterated reweighting (weights ``1 / max(|r|, 1)``), so a
    minority off the wall plane (a set back roof, a projecting shop front) does not pull the line. Returns ``(u, v)``."""
    w = np.ones(len(t))
    u = v = 0.0
    for _ in range(rounds):
        A = np.c_[np.ones(len(t)), t] * np.sqrt(w)[:, None]
        u, v = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]
        w = 1.0 / np.maximum(np.abs(y - u - v * t), 1.0)
    return float(u), float(v)


def _lad_scale(X, dx, Y, dy, rounds=40):
    """One scale for both axes: ``(p0, q0, s)`` minimising ``sum |dx - p0 - s X| + sum |dy - q0 - s Y|`` by
    iteratively reweighted least squares on the stacked rows of both axes. No per axis weight is applied: each axis
    pulls on ``s`` through the spread of its block coordinates, so the axis whose blocks spread wider weighs more."""
    n, m = len(X), len(Y)
    A = np.zeros((n + m, 3))
    A[:n, 0], A[:n, 2] = 1.0, X
    A[n:, 1], A[n:, 2] = 1.0, Y
    y = np.concatenate([dx, dy])
    w = np.ones(n + m)
    sol = np.zeros(3)
    for _ in range(rounds):
        sol = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        w = 1.0 / np.sqrt(np.maximum(np.abs(y - A @ sol), 1e-3))
    return float(sol[0]), float(sol[1]), float(sol[2])


def scale_refit(render, pose, main, win, mask=None, log=None):
    """The scale of one side station checked on the image; ``(pose, record)`` with the pose refitted or unchanged.

    The pose of ``register`` is a similarity ``x_n = a X + b``, ``y_n = a Y + c``. For a vertical wall, two cameras
    without roll and a baseline ``t = (ds, 0, fwd)``, the plane induced homography ``H = R + t n^T / d`` (Hartley and
    Zisserman 2004, Result 13.1, which writes the second term with a minus under its own sign convention for ``t`` and
    the plane; the zero pattern below does not depend on the sign) with ``n = (sin psi, 0, cos psi)`` has no Y in its
    first row, no X in its second and no Y in its third: the column of a wall point does not depend on its height. With
    ``R`` the identity (every station is drawn at the main capture heading and at pitch 0) and a wall parallel to the
    image plane (``psi = 0``) the third row carries no X either, so the displacement field of a side
    whose scale is wrong by ``s`` is ``d_x = p0 + s X``, ``d_y = q0 + s Y``, with no term of Y in ``d_x``; a shear fitted
    there would only absorb what is off the plane and lean every vertical. For ``psi != 0`` the row scale varies with X,
    the case the axis growth test of the gate is there for.

    Each axis is fitted alone for the record (``_lad_line``): ``p1`` from ``(X, d_x)``, ``q2`` from ``(Y, d_y)``.
    The scale applied is ONE for both axes, ``s`` of ``_lad_scale`` (the similarity of ``register``). The gate
    (``config.REFIT_*``, every test recorded): enough blocks, spread over both axes, ``s`` inside its band, a shift
    ``b`` that keeps its sign, and the field measured AGAIN on the side redrawn with the new pose, on the blocks
    matched both times: the median got shorter, at least ``config.REFIT_MIN_BLOCKS`` blocks were promised a gain of
    more than ``2 FIELD_DOWN`` px and their median miss from the predicted residual stays within ``2 FIELD_DOWN`` px,
    and neither axis grew by more than the resolution of the field, ``FIELD_DOWN`` px (a wall turned against the image
    plane asks two scales, which one scale cannot serve). The new pose is
    ``T'(P) = T(P + d(P))``: ``a' = a (1 + s)``, ``b' = b + a p0``, ``c' = c + a q0``, with ``p0`` and ``q0`` the
    medians of ``d_x - s X`` and ``d_y - s Y``.

    ``render(pose)`` returns the side station ``(image, valid)`` drawn on ``win`` with ``pose`` (the same renderer the
    composition draws that side with); ``main`` is the warped main window; ``mask`` as in ``side_field``."""
    from .. import config
    log = log or (lambda m: None)
    rec = dict(applied=False, pose_before=dict(pose))
    side = render(pose)
    f = side_field(main, side, win, mask)
    rec["blocks"] = int(len(f))
    if len(f) < config.REFIT_MIN_BLOCKS:
        rec["reason"] = "fewer than %d matched blocks" % config.REFIT_MIN_BLOCKS
        return pose, rec
    X, Y, dx, dy = f.T
    span = (float(np.ptp(X)), float(np.ptp(Y)))
    rec["span_px"] = [round(v, 1) for v in span]
    if min(span) < config.REFIT_MIN_SPAN_PX:
        rec["reason"] = "blocks span less than %.0f px on one axis" % config.REFIT_MIN_SPAN_PX
        return pose, rec
    _, p1 = _lad_line(X, dx)
    _, q2 = _lad_line(Y, dy)
    _, _, s = _lad_scale(X, dx, Y, dy)
    before = float(np.median(np.hypot(dx, dy)))
    rec.update(p1=round(p1, 5), q2=round(q2, 5), scale=round(s, 5), median_px_before=round(before, 2))
    # The two axes should ask for the same scale. When they do not, the wall is turned against the image plane, or the
    # blocks lock one bay away on a repeating front, or two depths share the field: this field cannot tell them apart
    # (a depth step and an alias both pass a two scale fit). ``axes_differ`` only records it (REFIT_AXES_TOL is not a
    # test); only the axis growth test after the redraw can refuse the pose on this ground.
    rec["axes_differ"] = bool(abs(p1 - q2) > config.REFIT_AXES_TOL)
    if abs(s) < config.REFIT_MIN_SCALE or abs(s) > config.REFIT_MAX_SCALE:
        rec["reason"] = "scale change outside %.2f to %.2f" % (config.REFIT_MIN_SCALE, config.REFIT_MAX_SCALE)
        return pose, rec
    p0, q0 = float(np.median(dx - s * X)), float(np.median(dy - s * Y))
    new = dict(a=pose["a"] * (1.0 + s), b=pose["b"] + pose["a"] * p0, c=pose["c"] + pose["a"] * q0)
    # b carries the depth of the wall (register.plane_of: d_n = F ds / b): a shift that reaches zero or changes
    # sign is a plane behind the camera or at infinity, never a refit.
    if new["b"] * pose["b"] <= 0.0:
        rec["reason"] = "the refitted shift changes sign"
        return pose, rec
    f2 = side_field(main, render(new), win, mask)
    # The gain is read on the blocks matched both times (same centres), so that it compares like with like: a
    # redrawn side matches other blocks too, and those say nothing about the ones that were wrong before.
    both = {(x, y): i for i, (x, y) in enumerate(zip(f[:, 0], f[:, 1]))}
    pairs = [(both[(x, y)], j) for j, (x, y) in enumerate(zip(f2[:, 0], f2[:, 1])) if (x, y) in both]
    i0, i1 = (np.array([p[k] for p in pairs], int) for k in (0, 1))
    common = len(pairs)
    before_c = float(np.median(np.hypot(dx[i0], dy[i0]))) if common else float("inf")
    after = float(np.median(np.hypot(f2[i1, 2], f2[i1, 3]))) if common else float("inf")
    rec.update(pose_after=dict(new), blocks_after=int(len(f2)), blocks_common=common,
               median_px_before_common=round(before_c, 2) if common else None,
               median_px_after=round(after, 2) if common else None)
    if common < config.REFIT_MIN_BLOCKS:
        rec["reason"] = "fewer than %d blocks matched both before and after the redraw" % config.REFIT_MIN_BLOCKS
        return pose, rec
    # The redraw must do what the fit predicted, block by block. The fit predicts the residual of every block;
    # only the blocks it promises to shorten by more than twice the resolution of the field (tol) can speak, at
    # least REFIT_MIN_BLOCKS of them, and on those the median distance between the residual measured after the
    # redraw and the predicted one must stay within that same tol.
    # A block locked one bay away on a repeating front does not follow the prediction; as a minority it cannot
    # carry the median.
    tol = 2.0 * FIELD_DOWN
    pred_x, pred_y = dx[i0] - p0 - s * X[i0], dy[i0] - q0 - s * Y[i0]
    promised = np.hypot(dx[i0], dy[i0]) - np.hypot(pred_x, pred_y) > tol
    miss = np.hypot(f2[i1, 2] - pred_x, f2[i1, 3] - pred_y)
    n_speak = int(np.sum(promised))
    miss_med = float(np.median(miss[promised])) if n_speak else float("inf")
    rec.update(blocks_promised=n_speak, blocks_shorter=int(np.sum(np.hypot(f2[i1, 2], f2[i1, 3]) < np.hypot(dx[i0], dy[i0]))),
               predicted_miss_px=round(miss_med, 2) if n_speak else None, predicted_tol_px=tol)
    # One scale serves both axes, so it must harm neither: when the columns and the rows ask for different scales
    # (a turned wall, a pitch difference) the stacked scale shortens one axis and lengthens the other. An axis
    # whose median displacement grows by more than the resolution of the field is harmed, and the pose stays.
    ax0 = (float(np.median(np.abs(dx[i0]))), float(np.median(np.abs(dy[i0]))))
    ax1 = (float(np.median(np.abs(f2[i1, 2]))), float(np.median(np.abs(f2[i1, 3]))))
    rec.update(axis_px_before=[round(v, 2) for v in ax0], axis_px_after=[round(v, 2) for v in ax1])
    if max(ax1[0] - ax0[0], ax1[1] - ax0[1]) > FIELD_DOWN:
        rec["reason"] = "the two axes ask for different scales"
        return pose, rec
    if after >= before_c or n_speak < config.REFIT_MIN_BLOCKS or miss_med > tol:
        rec["reason"] = ("the redrawn side does not follow the fitted scale (%d blocks promised, %d required; "
                         "median miss %.1f px, %.1f allowed)" % (n_speak, config.REFIT_MIN_BLOCKS, miss_med, tol))
        return pose, rec
    before = before_c
    rec["applied"] = True
    log("scale refit: a %.4f -> %.4f, b %+.1f -> %+.1f, c %+.1f -> %+.1f; field %.1f -> %.1f px on %d -> %d blocks"
        % (pose["a"], new["a"], pose["b"], new["b"], pose["c"], new["c"], before, after, common, common))
    return new, rec


def stage(tiles, heading_deg, stations, row_band, tiles30=None, heading_ref30=None, feature_rows=None, log=None, chained=None,
          d_foot_m=None, forced=None, d_max_m=None, pose_refit=None):
    """Stages 1 to 4 of the composition:
    the canvases and their SIFT features one at a time, the registration, the image distance, the poses and feet, the
    window, the warped windows, the optional FOV 30 main. Signature and returns: the code below.

    ``tiles`` ``{role: [(path, pitch_deg), ...]}`` (FOV 90; roles ``main`` and ``register.NEIGHBOURS``), ``heading_deg``
    the capture heading of the main station, ``stations`` ``{role: {"lat", "lon"}}`` from the panorama metadata (the only
    input of ``register.motion``), ``row_band`` the wall band rows ``(row_top, row_bottom)`` in main frame px, or a
    callable ``f(d_img_m, ppm, cols) -> (row_top, row_bottom)`` applied once the image distance is known, ``cols`` the
    window columns ``(x0, x1)``, half open as in ``warp_to_main``. ``feature_rows`` the
    rows the SIFT features are read on (``register.features``; ``None`` = ``register.WINDOW_ROWS``): the registration
    precedes the image distance, so it cannot read a band that needs it; which rows it reads decides which features enter. ``tiles30`` and ``heading_ref30``: the FOV 30 main tiles and their reference heading
    (``with_narrow_main``). ``chained`` ``{role: parent}``: stations registered to a kept neighbour or to a station
    chained before them, not to the main (``register.register_chained``, which sets no depth limit; the runs
    of ``run.batch`` chain up to ``run.principal.CHAIN_MAX`` = 3 stations beyond a neighbour);
    they follow the direct roles in ``names``, enter neither the image distance nor the
    columns ``row_band`` reads, and with ``None`` nothing of this runs. ``d_foot_m`` the wall distance read from the
    wall foot, for the depth bound of ``register`` (module docstring there); ``None`` = no bound. ``d_max_m`` the depth
    ceiling read from a foot below the main frame (``run.case.foot_ceiling``, see register.py); ``None`` = no ceiling. By construction: the registration is
    ``register.register_station`` (metadata guided, no cadastre), the image distance is its ``d_main_m`` (no registry
    fallback), and no wall foot stage. ``forced`` (``None`` = nothing changes): the rungs the plane check selector chose,
    ``dict(p_px, sides={role: dict(rung, ds_m, b_ref)})`` (``storeys.plane_check.forced_planes_of``); right after the direct
    registration ``register.force_station`` moves those sides to their rungs, and the chained stations are then fitted on the
    forced poses (``register.register_chained``), so the image distance, the poses, the window and the warps below all read
    the forced fits (ours). It is recorded as ``rec["forced"]`` only when given.

    ``pose_refit`` ``{role: dict(a, b, c)}``: poses that replace the registered ones (``scale_refit``, accepted by its
    gate in ``pipeline.compose_case``); the feet, the window and every warp then follow them.

    Returns ``(record, arrays)``; ``arrays`` is ``None`` and ``record["status"] == "NO NEIGHBOUR"`` when no side is kept.
    No canvas is kept: each is built, read and released before the next one."""
    t0 = time.time()
    log = log or (lambda m: None)
    if tiles30 is not None and heading_ref30 is None:
        raise ValueError("tiles30 needs heading_ref30")
    rows = register.WINDOW_ROWS if feature_rows is None else tuple(feature_rows)
    here = os.path.dirname(os.path.abspath(__file__))
    rec = dict(status=None, heading_deg=float(heading_deg),
               tiles90={r: dict(files=[os.path.basename(p) for p, _ in tiles[r]],
                                folder=os.path.dirname(os.path.abspath(tiles[r][0][0])) if tiles[r] else None,
                                pitch_deg=[float(q) for _, q in tiles[r]]) for r in tiles},
               tiles30=None if tiles30 is None else dict(count=len(tiles30), heading_ref=float(heading_ref30)),
               feature_rows=[float(v) for v in rows],
               feature_rows_source="register.WINDOW_ROWS" if feature_rows is None else "given",
               code_sha256={m: hashlib.sha256(open(os.path.join(here, m), "rb").read()).hexdigest()
                            for m in ("canvas.py", "register.py", "warp.py")})
    roles = ("main",) + tuple(register.NEIGHBOURS)
    chained = chained or {}
    rec["roles_not_registered"] = [r for r in tiles if r not in roles and r not in chained]
    feats = {}
    for role in roles + tuple(chained):
        if not tiles.get(role):
            continue
        cv = station_canvas(tiles[role], heading_deg)
        feats[role] = register.features(cv, rows)
        log("canvas %s: %d tiles, %d features" % (role, len(tiles[role]), len(feats[role][0])))
        del cv
        gc.collect()
    if "main" not in feats:
        raise ValueError("no main tiles")
    bound = register._bound(d_foot_m, d_max_m)
    reg = register.register_station(feats, stations, heading_deg, **bound)
    if forced:
        reg = register.force_station(reg, feats, forced)
        rec["forced"] = forced
    if chained:
        reg = register.register_chained(reg, feats, stations, heading_deg, chained, **bound)
    del feats
    gc.collect()
    rec["registration"] = _jsonable(reg)
    if not reg["kept"]:
        rec.update(status="NO NEIGHBOUR", seconds=time.time() - t0, peak_wset_mb=_peak_wset_mb())
        log("NO NEIGHBOUR kept by register.choose; stop")
        return rec, None
    names = ["main"] + [r for r in register.NEIGHBOURS if r in reg["kept"]]
    direct = len(names)
    names += reg.get("chained", [])
    fits = {r: reg["sides"][r][reg["sides"][r]["used"]] for r in names[1:]}
    poses, feet = poses_and_feet(fits, names, pose_refit)
    d_img = float(reg["d_main_m"])
    ppm = F / d_img
    if callable(row_band):
        ye, yb = row_band(d_img, ppm, window_of(feet[:direct], 0.0, 0.0)[:2])
        src = "callable"
    else:
        ye, yb = row_band
        src = "given"
    ye, yb = float(ye), float(yb)
    win = window_of(feet, ye, yb)
    rec.update(names=names, d_img_m=d_img, ppm=ppm, poses={r: dict(poses[r]) for r in names},
               feet_px={r: float(f) for r, f in zip(names, feet)}, window=[int(v) for v in win], ye=ye, yb=yb,
               row_band_source=src)
    log("window x %d..%d, rows %d..%d; band %.1f..%.1f (%s); d_img %.3f m"
        % (win[0], win[1], win[2], win[3], ye, yb, src, d_img))
    warped = warp_all(tiles, heading_deg, poses, names, win, log)
    warped90_main = None
    if tiles30 is not None:
        warped90_main = warped[0]
        warped = with_narrow_main(warped, names, tiles30, heading_ref30, heading_deg, win)
    rec.update(status="OK", main_source="fov90" if tiles30 is None else "fov30", seconds=time.time() - t0,
               peak_wset_mb=_peak_wset_mb())
    return rec, dict(names=names, poses=poses, feet=feet, window=win, ye=ye, yb=yb, d_img_m=d_img, ppm=ppm,
                     warped=warped, warped90_main=warped90_main)


# ---------------------------------------------------------------------------------------------------------------------
# The planar stage of the composition: every neighbour drawn on every wall plane, instance by instance. Each rule is stated in the docstring
# of its function.
# ---------------------------------------------------------------------------------------------------------------------
LINK_IOU = 0.5                  # two tiles' instances are one instance at this overlap (ours)
ID_STRIDE = 1000                # instance ids unique per tile: (tile index + 1) times this plus the tile's own id (ours)


def _find(par, i):
    """Root of ``i`` in the union find ``par``, with path halving."""
    while par[i] != i:
        par[i] = par[par[i]]
        i = par[i]
    return i


def station_instances(tiles, heading, tile_instances):
    """Instance ids of one station on its canvas: the labels of every tile carried by the rectify homographies, ids unique
    per tile, linked across tiles by IoU at or above ``LINK_IOU`` on the cells both tiles cover, composited by the winner
    map, renumbered 1 to n. ``tile_instances(path, pitch)`` returns the (H, W) instance ids of one tile, 0 for none: the
    separator stays with the caller. Returns ``(canvas ids, uc, v0, record)``."""
    o, uc, v0 = station_canvas(tiles, heading)
    hc, wc = o.source_index.shape
    shift = np.array([[1.0, 0.0, -o.x_min], [0.0, 1.0, -o.y_min], [0.0, 0.0, 1.0]])
    by_name = {os.path.basename(p): (p, pitch) for p, pitch in tiles}
    full, inside = [], []
    for t, pc in enumerate(o.per_crop):
        p, pitch = by_name[pc["name"]]
        lab = tile_instances(p, pitch)
        h = shift @ np.array(pc["homography"], np.float64)
        ids = np.where(lab > 0, lab + (t + 1) * ID_STRIDE, 0).astype(np.float32)
        full.append(cv2.warpPerspective(ids, h, (wc, hc), flags=cv2.INTER_NEAREST, borderValue=0).astype(np.int32))
        inside.append(cv2.warpPerspective(np.ones(lab.shape, np.uint8), h, (wc, hc), flags=cv2.INTER_NEAREST, borderValue=0) > 0)
    par = {}
    for f in full:
        for i in np.unique(f):
            if i > 0:
                par[int(i)] = int(i)
    links = []
    for t in range(len(full)):
        for s in range(t + 1, len(full)):
            both = inside[t] & inside[s]
            if not both.any():
                continue
            for i in [int(v) for v in np.unique(full[t][both]) if v > 0]:
                a = (full[t] == i) & both
                for j in [int(v) for v in np.unique(full[s][a]) if v > 0]:
                    b = (full[s] == j) & both
                    u = float((a | b).sum())
                    iou = float((a & b).sum()) / u if u else 0.0
                    if iou >= LINK_IOU:
                        par[_find(par, i)] = _find(par, j)
                        links.append([i, j, round(iou, 3)])
    comp = np.zeros((hc, wc), np.int32)
    for t, f in enumerate(full):
        sel = o.source_index == t
        comp[sel] = f[sel]
    lut = {i: _find(par, i) for i in par}
    roots = sorted(set(lut.values()))
    dense = {r: n + 1 for n, r in enumerate(roots)}
    flat = np.zeros(max([int(comp.max())] + list(lut)) + 1, np.int32)   # a tile can hold ids no canvas cell took
    for i, r in lut.items():
        flat[i] = dense[r]
    comp = flat[comp]
    rec = dict(tiles=len(full), links=links, instances=len(roots), labelled_share=float((comp > 0).mean()))
    del o, full, inside
    return comp, uc, v0, rec


def to_window(field, pose, uc, v0, win):
    """A canvas field of ids, nearest neighbour, into ``win = (x0, x1, y0, y1)`` through ``pose``; 0 outside the canvas."""
    x0, x1, y0, y1 = win
    m = np.array([[pose["a"], 0.0, pose["a"] * x0 + pose["b"] + uc], [0.0, pose["a"], pose["a"] * y0 + pose["c"] + v0]])
    return cv2.warpAffine(field.astype(np.float32), m, (int(x1 - x0), int(y1 - y0)),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0).astype(np.int32)


def warp_with_flags(tiles, heading, pose, win, canvas_flags):
    """As ``warp_station``, with the watermark flags carried by the same warp. ``canvas_flags(o)`` is the flag image of a
    canvas (``render.canvas_watermark_flags``, passed in because render imports this module). Returns
    ``(image, valid, watermark)``; raises ``RuntimeError`` when the two warps disagree on validity."""
    x0, x1, y0, y1 = win
    o, uc, v0 = station_canvas(tiles, heading)
    img, ok = warp_to_main(o.image, o.source_index >= 0, pose["a"], pose["b"], pose["c"], uc, v0, x0, x1, y0, y1,
                           interpolation=IMAGE_INTERPOLATION)
    flag = canvas_flags(o)
    fw, ok2 = warp_to_main(flag, o.source_index >= 0, pose["a"], pose["b"], pose["c"], uc, v0, x0, x1, y0, y1)
    if not np.array_equal(ok, ok2):
        raise RuntimeError("flag warp validity differs from the image warp validity")
    del o, flag
    return img, ok, (fw > 0) & ok


def warp_with_flags30(tiles30, heading_ref, heading, pose, win):
    """The window of a SIDE station from its FOV 30 tiles, carried to the main frame by ``pose`` in ONE render (switch
    ``config.SIDE_FROM_FOV30``; it corrects a defect seen on one stored Paris facade).

    A main window pixel ``(X, Y)`` reads the station canvas of focal ``F`` at ``(a X + b, a Y + c)``, i.e. the ray
    ``(a X + b, a Y + c, F)``, which is ``a (X + b / a, Y + c / a, F / a)``: a canvas of focal ``F / a`` whose reference
    origin is shifted by ``(b / a, c / a)``. ``canvas.render`` draws exactly that, so the tiles are sampled once, at their own
    resolution, with no second resampling of a focal 320 canvas (``main_window`` then ``warp_to_main`` would cost the sharpness
    this switch is for). Registration stays on the FOV 90 canvases: ``pose`` is the one ``register`` fitted there; the offset
    of the FOV 30 window against the FOV 90 canvas, equal for main and for the side station, cancels at their boundary. ``tiles30`` are the tile dicts of ``run.case.tiles30_of`` of that
    station, ``heading_ref`` their reference heading, ``heading`` the capture heading of the FOV 90 frames.

    Returns ``(image, valid, watermark)`` shaped like ``warp_with_flags``: valid where a tile covers the pixel, watermark where
    the winning tile's sample row lies in the bottom ``WM_ROWS`` rows (the rule of ``render.fov30_watermark_mask``)."""
    x0, x1, y0, y1 = win
    a = float(pose["a"])
    logo = np.zeros((SIZE_PX, SIZE_PX), bool)
    logo[SIZE_PX - WM_ROWS:, :] = True
    tiles = rotated_to_station(tiles30, heading_ref, heading)
    res = render30(tiles, F / a, x0 + float(pose["b"]) / a, y0 + float(pose["c"]) / a, int(x1 - x0), int(y1 - y0),
                   masks=[logo] * len(tiles))
    ok = res["win"] >= 0
    return res["rgb"], ok, res["sky"] & ok


def draw_neighbour(tiles, heading, pose, z_own, planes, labels_k, instances, gain, canvas_flags, gm, main_clear, win,
                   occ_ids=owner.OCC_IDS, params=None, side30=None):
    """One neighbour of the composition: drawn on every plane, each instance on the plane rule 3 picks.

    ``pose`` the neighbour's pose on its own plane, ``z_own`` that plane's depth, ``None`` for a neighbour with no plane
    depth, which is drawn on its pose only; ``planes`` the plane depths; ``labels_k`` its labels on the window;
    ``instances`` ``(canvas ids, uc, v0)`` from ``station_instances``; ``gain(image)`` the photometric gain of this station,
    applied for the score only, since the raw drawing is what the composition gains again; ``gm`` the main grey and
    ``main_clear`` its clear cells. Returns ``(fields, record)``: ``fields`` holds ``img``, ``ok``, ``wm``, ``labels``, ``z``,
    ``defined``, ``own_img``, ``own_ok``, ``own_wm``. ``side30`` (``dict(tiles, heading_ref)``, switch
    ``config.SIDE_FROM_FOV30``): the neighbour's pixels come from its FOV 30 tiles (``warp_with_flags30``) instead of its FOV 90
    canvas; its labels, instances and plane choice stay on the FOV 90 canvas, and ``side30["share"]`` (the caller's dict, appended
    to) receives, per plane and before the plane choice, the share of that plane's valid cells that take a FOV 30 pixel
    clear of its watermark band (the FOV 30 watermark pixels that fill where FOV 90 has nothing are not counted).
    ``None`` is the FOV 90 path."""
    if z_own is None:
        print("[FALLBACK ALERT] warp draw_neighbour: no plane depth, the neighbour stays on its pose", file=__import__("sys").stderr)
        own, pz = 0, [pose]
    else:
        own = planes.index(z_own)
        pz = [pose_on_plane(pose, z_own, z) for z in planes]
    comp, uc, v0 = instances
    x0, y0 = win[0], win[2]
    maps = [to_window(comp, p, uc, v0, win) for p in pz]
    per_plane = []
    for q, p in enumerate(pz):
        img, ok, wm = warp_with_flags(tiles, heading, p, win, canvas_flags)
        la = labels_k if q == own else resample_on_plane(labels_k, pz[own], p, x0, y0)
        z, _, dfd, _, _ = owner.score_draw(gm, main_clear, gain(img), ok & ~wm & ~np.isin(la, occ_ids), params)
        if side30 is not None:
            # Hybrid draw after the plane score (scored on FOV 90 only): a FOV 30 pixel where its tiles cover and the
            # pixel is clear of their watermark band, the FOV 90 pixel elsewhere, the FOV 30 watermark pixel only where
            # FOV 90 has nothing.
            i30, ok30, wm30 = warp_with_flags30(side30["tiles"], side30["heading_ref"], heading, p, win)
            use30 = ok30 & ~wm30
            fill30 = ok30 & ~ok
            img = np.where((use30 | fill30)[..., None], i30, img)
            wm = np.where(use30, False, np.where(ok, wm, wm30))
            ok = ok | ok30
            side30.setdefault("share", []).append(float(use30.sum()) / max(1, int(ok.sum())))
        per_plane.append(dict(img=img, ok=ok, wm=wm, labels=la, z=z, defined=dfd))
    chosen = owner.instance_planes_zncc(maps, [f["z"] for f in per_plane], [f["defined"] for f in per_plane], own, params)
    plane_drawn, _ = owner.instance_draw(maps, chosen, own)
    fields, left = owner.draw_planes(per_plane, plane_drawn, own)
    fields.update(own_img=per_plane[own]["img"], own_ok=per_plane[own]["ok"], own_wm=per_plane[own]["wm"])
    rec = dict(own_plane=own, poses=pz, left_cells=left, instance_planes=chosen,
               plane_drawn_counts=np.bincount(np.where(plane_drawn < 0, own, plane_drawn).ravel(), minlength=len(pz)).tolist())
    return fields, rec
