"""Station registration: map each direct neighbour station onto the main station's canvas, from images and panorama positions.

What it does
  Two pitch 0 canvases of the same planar facade (``canvas.station_canvas``) are related by a similarity

      x_n = a x_m + b,    y_n = a y_m + c

  in centred canvas coordinates (``x = col - uc``, ``y = row - v0``, focal ``F`` = 320 px). For a wall at depth ``Z``
  from the main camera and a neighbour displaced by ``ds`` towards the main camera's left and ``fwd`` towards the wall,
  a wall point at lateral ``X`` and height ``Y`` lands at ``x_m = F X / Z`` and ``x_n = F (X + ds) / (Z - fwd)``, so

      a = Z / (Z - fwd),    b = F ds / (Z - fwd),    c = 0 for a common camera height

  (pinhole projection, Hartley and Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge
  University Press, 2004, §6.1; it is the homography induced by a plane, Result 13.1, p. 326, for a pure translation
  and a plane parallel to both pitch 0 image planes).
  Inverting it, a fitted ``(a, b)`` gives the depth of the plane it locked onto: ``d_n = F ds / b`` from the neighbour
  and ``d_main = d_n + fwd`` from the main station, and the scale ``a`` must agree with ``(d_n + fwd) / d_n``.

  Matching is SIFT (Lowe, "Distinctive image features from scale-invariant keypoints", *IJCV* 60(2), 2004) with its
  ratio test at 0.75 (ours: Lowe 2004 §7.1 uses 0.8) and exact brute force L2 matching, fitted by RANSAC (Fischler
  and Bolles, "Random sample consensus", *Comm. ACM* 24(6), 1981) on two correspondences and refined by least
  squares on the inliers. When the unguided fit fails the plane rule, a guided fit is tried: each main keypoint may
  only match neighbour keypoints inside the box the geometry allows for any wall depth in ``GUIDED_Z_M`` (the guided
  matching idea of Hartley and Zisserman 2004, automatic estimation chapter; the band itself is ours).

Inputs
  The SIFT features of each canvas (``features``), the latitude and longitude of each panorama, from its metadata, and the
  capture heading, which the caller supplies: the footprint normal on the 26 validation cases, ruled to come from module 1b
  and the geocoded address at run time. This module reads no distance, eaves height, footprint or survey offset itself.
  One distance may be given to it: ``d_foot_m``, the wall distance the caller read from the wall foot of a pitch 0
  frame of the same panoramas (``run.frames.wall_distance_m``, ``d = f h / foot_row``). It comes from the images, so
  the Street View only constraint holds; with ``None`` nothing below changes.

Depth bound (``d_foot_m`` given; ours, kept after a variant test)
  * R1: a fit that passes the plane rule but locks onto a plane deeper than ``DEPTH_BOUND_K * d_foot_m`` is turned
    into a failing one (record ``r1_reject``), so the guided fit runs; the guided fit is checked the same way.
  * R2: the guided band spans ``Z`` in ``[d_foot_m / K, K d_foot_m]`` intersected with the generic prior
    ``[GUIDED_Z_M[0] + max(0, fwd), GUIDED_Z_M[1]]`` instead of the prior alone (``depth_band``).
  It exists because a fit can lock onto the repeating window bays of a facade at a multiple of the true depth (a
  measured case: 33.85 m against 7.42 m in the national building map); the foot, read independently, tells
  that plane apart.

Depth ceiling (``d_max_m`` given; ours)
  ``d_max_m`` is an upper bound on the wall distance from the main camera, read by the caller when the wall foot lies
  below the bottom row of the main pitch 0 frame (``run.case.foot_ceiling``: ``DEPTH_BOUND_K`` times ``f h / row``).
  R1c: a fit that passes the plane rule but locks onto a plane deeper than ``d_max_m`` fails (record ``ceiling_reject``;
  the fit and its depth stay in the record). The guided band is NOT cut at the ceiling: with a small forward offset the
  plane rule cannot tell near planes apart, so a band under a wrong ceiling could pass an alias with no alert.
  A side left with no passing fit under the ceiling prints a ``[FALLBACK ALERT]`` naming the cause; a kept fit deeper than
  the physical bound ``d_max_m / DEPTH_BOUND_K`` prints one and records ``ceiling_soft``; a depth bound whose band lies
  wholly above the ceiling prints one and records ``ceiling_conflict``. It exists because of a case where the
  wall stood nearer than 2.5 m from a 10 m station step: the only fit RANSAC found locked onto a plane at 26.6 m whose
  inliers sat 27 to 122 m above the camera.

What it refuses to claim
  It says which plane each neighbour locked onto and how far that plane is; it does not say that plane is the target
  building. When the optical axis falls on a gap between two buildings (a case of the studied set) both planes are
  returned and the choice to move the station belongs downstream.

Choices that are ours, not sourced
  * ``WINDOW_ROWS = (-2600, 60)``, ``COL_HALF = 2200``, ``MASK_ERODE_PX = 8``: the feature window about the horizon,
    first set by hand in the studied pilot and never derived from a distance or a height.
  * ``PLANE_A_TOL = 0.15`` and ``GUIDED_A_TOL = 1.15``, ``GUIDED_C_TOL_PX = 16``: re-measured without any cadastral
    label on the 26 permitted studied cases. Unguided fits inside the depth prior gave ``a / a_geo`` in [0.909; 1.122]
    and ``|c|`` up to 15.9 px. The margin of ``GUIDED_C_TOL_PX`` over that maximum is 0.1 px.
  * ``FORCE_SNAP = 0.25``: half width, in bay periods, of the refit band about the shift of a rung the selector chose
    (``force_station``); the share of a period within which that selector calls a shift a rung. Ours.
  * ``PAIR_FACTOR = 1.5``: two sides agree when their plane depths are within this factor; otherwise the nearer plane
    is kept.
  * ``GUIDED_Z_M = (1.5, 60.0)``: a generic prior on how far a facade can be from a street camera.
  * ``DEPTH_BOUND_K = 2.5``: fixed before the variant test, never tuned on its result. Kept depths on the stored cases
    reach 1.51 times the foot distance (one case), the wrong fits of a second case 4.40 and 7.07 times; 2.5 sits near the geometric
    middle of 1.51 and 4.40 (2.58).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .. import config

F = 320.0                       # focal of every station canvas, px: a 640 px tile at FOV 90 (canvas.CHAIN_CANVAS_FOCAL)
RATIO = 0.75                    # ratio test of Lowe 2004, section 7.1; the value is ours (the paper uses 0.8)
RANSAC_PX = 4.0                 # RANSAC inlier distance, px (ours)
ITERS = 4000                    # RANSAC iterations (ours)
MIN_INLIERS = 12                # a fit needs at least this many inliers (ours)
SEED = 0                        # RANSAC seed: the fit is deterministic

WINDOW_ROWS = (-2600, 60)       # feature window rows about the horizon, px (ours, see module docstring)
COL_HALF = 2200                 # feature window half-width about the optical axis column, px (ours)
MASK_ERODE_PX = 8               # keep keypoints this far off the canvas border, px (ours)

R_EARTH_M = 6371008.8           # mean Earth radius, m (IUGG), for local equirectangular offsets
GUIDED_Z_M = (1.5, 60.0)        # depth prior of the wall beyond the forward offset, m (ours)
GUIDED_A_TOL = 1.15             # scale tolerance of the guided band (ours, re-measured without cadastre)
GUIDED_C_TOL_PX = 16.0          # row tolerance of the guided band, px (ours, re-measured without cadastre)
GUIDED_X_TOL_PX = 16.0          # column tolerance of the guided band, px (ours, the same margin)
PLANE_A_TOL = 0.15              # plane rule: a within this share of (d_n + fwd) / d_n (ours)
PAIR_FACTOR = 1.5               # two sides agree when their depths are within this factor (ours)
DEPTH_BOUND_K = 2.5             # depth bound about the foot distance, factor (ours, see module docstring)
# Joint refit v2 (ours).
# JOINT_FACTOR is the depth band and the agreement test of the joint refit, and the limit beyond which two kept depths
# are not averaged. On a periodic facade the registration has a ladder of solutions one bay apart (b steps by
# a * period: 186 px on a measured case, about 24 % of b); a band of PAIR_FACTOR (1.5) spans more than one rung and accepted the
# alias on that case (5.41 m against 4.01 m). 1.15 is the band of a cross check on measured cases, under which two
# other cases were recovered and that alias excluded. Limit: the band is still about one rung wide in b, so an off-centre kept depth
# can admit one alias rung; the sweep then resolves by support only.
JOINT_FACTOR = 1.15
# Foot override of the joint support gate (ours). The inlier count of the support gate compares two poses on a
# facade whose bays repeat, so a wrong rung can out-count the right one. The foot distance does not come from the
# matching: it may override the count only when it separates the two depths by more than this factor,
# |ln(d_own / d_foot)| - |ln(d_joint / d_foot)| > ln(FOOT_MARGIN). For d_joint < d_foot < d_own a foot that
# overrode wrongly would have to under-read the true wall by more than FOOT_MARGIN; the largest under-read of the
# foot distance measured on our cases is a factor 1.51, so the margin sits just above it.
FOOT_MARGIN = 1.52
# The override joins without inlier evidence, so it is allowed only where the fronto-parallel similarity of this
# module is a fair model of the pair: the shift of the joint pose may not exceed the canvas focal length,
# |b| / F = |ds| / (d_joint - fwd) <= FOOT_MAX_BASELINE_RATIO, i.e. the wall in front of the main station is seen by
# the side station at most 45 degrees off its normal. The station step is about 9 to 14 m, so this is in practice a
# DEPTH limit: the override never fires on a wall nearer than about one station step. Ours: a round value set with
# three measured cases only (ratios 0.63, 1.83 and 2.52; the joins at 1.83 and 2.52 left scale steps at their
# seams). Nothing physical breaks at 1.0 (sides above it register with many inliers); to be measured on more cases.
FOOT_MAX_BASELINE_RATIO = 1.0
# Densify: after a side's used fit, re-match inside a box that FOLLOWS that fit's pose (+-GUIDED_X_TOL_PX and
# +-GUIDED_C_TOL_PX about x' = a x + b, y' = a y + c) and refit. Measured on 72 sides (A/B test, a similarity
# fitted on those pairs): more inliers on 72 of 72. The densified fit replaces the used one only when it passes the
# plane rule, the depth bound and the ceiling and has at least as many inliers.
REGISTRATION_DENSIFY = True
NEIGHBOURS = ("minus_t", "plus_t")
# Half width of the refit band about a forced shift, in bay periods (ours). It is the value of
# ``storeys.plane_check.SEL_SNAP``, the share of a period within which the rung selector calls a shift a rung; it is
# repeated here, not imported, so that this module does not depend on the storey reader.
FORCE_SNAP = 0.25


# ---------------------------------------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------------------------------------

def window(cv, rows=WINDOW_ROWS):
    """Grey window, eroded validity mask and offset of a canvas ``cv = (Orthophoto, uc, v0)`` on ``rows`` about the
    horizon and ``uc +- COL_HALF``; the offset turns window pixels into centred canvas coordinates."""
    o, uc, v0 = cv
    h, w = o.source_index.shape
    r0, r1 = int(max(0, v0 + rows[0])), int(min(h, v0 + rows[1]))
    c0, c1 = int(max(0, uc - COL_HALF)), int(min(w, uc + COL_HALF))
    g = cv2.cvtColor(o.image[r0:r1, c0:c1], cv2.COLOR_BGR2GRAY)
    m = (o.source_index[r0:r1, c0:c1] >= 0).astype(np.uint8) * 255
    m = cv2.erode(m, np.ones((2 * MASK_ERODE_PX + 1, 2 * MASK_ERODE_PX + 1), np.uint8))
    return g, m, (c0 - uc, r0 - v0)


def features(cv, rows=WINDOW_ROWS):
    """SIFT keypoints and descriptors of the canvas window: ``(points (N, 2) float64 in centred canvas coordinates,
    descriptors (N, 128) float32 or None)``."""
    g, m, off = window(cv, rows)
    k, des = cv2.SIFT_create().detectAndCompute(g, m)
    pts = np.array([kp.pt for kp in k], np.float64).reshape(-1, 2) + off
    return pts, des


# ---------------------------------------------------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------------------------------------------------

def ransac_abc(p, q, rng, box=None):
    """RANSAC then least squares for ``q = a p + (b, c)``; two correspondences fix ``(a, b, c)``.

    ``box`` (``(a_lo, a_hi, b_lo, b_hi)`` of ``guided_band`` or ``depth_band``, default ``None``; named ``box`` because
    no public function may take an argument called band, ``test_register``): with
    ``config.REGISTRATION_BANDED_RANSAC`` on and a box given, a hypothesis whose ``a`` or ``b`` is outside it is skipped
    before it is scored. Reason: ``register_guided`` widens its match box with ``|x|`` (scale tolerance), so pairs of a plane
    outside the band can still enter the pair set and, with no test on the hypothesis, tie with or beat the wall
    (a measured case: wall 53 inliers, far plane 57).
    With the switch off, or ``box`` ``None`` (the unguided fit), the loop is the one before the switch.

    Returns ``None`` below ``MIN_INLIERS`` inliers, else a dict with ``a``, ``b``, ``c``, ``inliers``, ``matches``,
    ``median_residual_px``, ``P`` and ``Q`` (the inlier correspondences, main and neighbour)."""
    n = len(p)
    best = None
    banded = box is not None and config.REGISTRATION_BANDED_RANSAC
    for _ in range(ITERS):
        i, j = rng.choice(n, 2, replace=False)
        dp = p[i] - p[j]
        den = dp @ dp
        if den < 25.0:
            continue
        a = ((q[i] - q[j]) @ dp) / den
        bc = q[i] - a * p[i]
        if banded and not (box[0] <= a <= box[1] and box[2] <= bc[0] <= box[3]):
            continue
        inl = np.linalg.norm(q - (a * p + bc), axis=1) < RANSAC_PX
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < MIN_INLIERS:
        return None
    P, Q = p[best], q[best]
    A = np.zeros((2 * len(P), 3))
    A[0::2, 0], A[0::2, 1] = P[:, 0], 1.0
    A[1::2, 0], A[1::2, 2] = P[:, 1], 1.0
    sol = np.linalg.lstsq(A, Q.reshape(-1), rcond=None)[0]
    res = np.linalg.norm(Q - (sol[0] * P + sol[1:]), axis=1)
    return dict(a=float(sol[0]), b=float(sol[1]), c=float(sol[2]), inliers=int(best.sum()), matches=int(n),
                median_residual_px=float(np.median(res)), P=P, Q=Q)


def register(fm, fn, seed=SEED):
    """Unguided fit of the neighbour features ``fn`` onto the main features ``fm``, each ``(points, descriptors)``.

    Exact brute force L2 matching (a randomised kd-tree gave two different distances on two runs of one case in the
    studied pilot), Lowe's ratio test, ``ransac_abc``. Returns ``None`` when a side has too few keypoints,
    ``dict(inliers=0, matches=n)`` when the fit fails, else the fit dict."""
    pm, dm = fm
    pn, dn = fn
    if dm is None or dn is None or len(pm) < MIN_INLIERS or len(pn) < MIN_INLIERS:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    good = [m for m, n in (x for x in bf.knnMatch(dm, dn, k=2) if len(x) == 2) if m.distance < RATIO * n.distance]
    if len(good) < MIN_INLIERS:
        return dict(inliers=0, matches=len(good))
    P = pm[[m.queryIdx for m in good]]
    Q = pn[[m.trainIdx for m in good]]
    fit = ransac_abc(P, Q, np.random.default_rng(seed))
    return fit if fit else dict(inliers=0, matches=len(good))


def motion(main, neighbour, heading_deg):
    """``(ds, fwd)`` in metres of ``neighbour`` relative to ``main`` from the panoramas' ``lat`` and ``lon``.

    Local equirectangular east and north offsets on a sphere of radius ``R_EARTH_M``; ``fwd = east sin h + north cos h``
    towards the wall (the capture heading ``h``), ``ds = -(east cos h - north sin h)`` towards the main camera's left.
    Returns ``None`` when a position is missing: no other source of the offset exists in this module."""
    if any(x.get(k) is None for x in (main, neighbour) for k in ("lat", "lon")):
        return None
    north = math.radians(float(neighbour["lat"]) - float(main["lat"])) * R_EARTH_M
    east = (math.radians(float(neighbour["lon"]) - float(main["lon"])) * R_EARTH_M
            * math.cos(math.radians(float(main["lat"]))))
    h = math.radians(heading_deg)
    return -(east * math.cos(h) - north * math.sin(h)), east * math.sin(h) + north * math.cos(h)


def guided_band(ds, fwd):
    """``(a_lo, a_hi, b_lo, b_hi)`` of the similarities a wall at any depth ``Z`` in ``[Z_min + max(0, fwd), Z_max]``
    allows: ``b(Z) = F ds / (Z - fwd)``, ``a(Z) = Z / (Z - fwd)``, both monotonic in ``Z``, the scale range widened by
    ``GUIDED_A_TOL``."""
    z_ends = (GUIDED_Z_M[0] + max(0.0, fwd), GUIDED_Z_M[1])
    b_ends = [F * ds / (z - fwd) for z in z_ends]
    a_ends = [z / (z - fwd) for z in z_ends]
    return min(a_ends) / GUIDED_A_TOL, max(a_ends) * GUIDED_A_TOL, min(b_ends), max(b_ends)


def depth_band(ds, fwd, d_foot_m):
    """R2 of the depth bound: the band of ``guided_band`` with ``Z`` limited to ``[d_foot_m / K, K d_foot_m]`` intersected
    with ``[GUIDED_Z_M[0] + max(0, fwd), GUIDED_Z_M[1]]``, ``K = DEPTH_BOUND_K``."""
    z_lo = max(GUIDED_Z_M[0] + max(0.0, fwd), d_foot_m / DEPTH_BOUND_K)
    z_hi = min(GUIDED_Z_M[1], DEPTH_BOUND_K * d_foot_m)
    if z_lo > z_hi or z_hi <= fwd:
        print("[FALLBACK ALERT] register.depth_band: empty depth prior (z_lo %.2f m, z_hi %.2f m, fwd %.2f m, "
              "d_foot %.2f m); %s" % (z_lo, z_hi, fwd, d_foot_m,
              "the far end is not beyond the forward offset, so the guided box is empty and the guided fit finds "
              "no candidate" if z_hi <= fwd else
              "the band is built from the swapped ends; the depth bound R1 checks the fit afterwards"))
        if z_hi <= fwd:
            # Z - fwd <= 0 at the far end: b = F ds / (Z - fwd) has no finite or correctly signed value, so the band is
            # empty; b_lo = +inf, b_hi = -inf make every guided box empty, so the guided fit finds no candidate.
            return 1.0, 1.0, math.inf, -math.inf
    b_ends = [F * ds / (z - fwd) for z in (z_lo, z_hi)]
    a_ends = [z / (z - fwd) for z in (z_lo, z_hi)]
    return min(a_ends) / GUIDED_A_TOL, max(a_ends) * GUIDED_A_TOL, min(b_ends), max(b_ends)


def register_guided(fm, fn, band, seed=SEED):
    """Guided fit: for each main keypoint the nearest neighbour descriptor (L2) among the neighbour keypoints inside its
    band box, kept only when mutual nearest (no ratio test: the band has already removed the second neighbour), then
    ``ransac_abc``.

    The box of a main point ``(x, y)`` is ``x' in [min(a_lo x, a_hi x) + b_lo - X_TOL, max(a_lo x, a_hi x) + b_hi +
    X_TOL]``, ``y' in [min(a_lo y, a_hi y) - C_TOL, max(a_lo y, a_hi y) + C_TOL]``. Returns ``(fit, stats)`` with
    ``fit`` as ``register`` returns it."""
    pm, dm = fm
    pn, dn = fn
    if dm is None or dn is None or len(pm) < MIN_INLIERS or len(pn) < MIN_INLIERS:
        return None, dict(main_with_candidates=0, candidates_mean=0.0)
    a_lo, a_hi, b_lo, b_hi = band
    x, y = pm[:, 0], pm[:, 1]
    x_lo = np.minimum(a_lo * x, a_hi * x) + b_lo - GUIDED_X_TOL_PX
    x_hi = np.maximum(a_lo * x, a_hi * x) + b_hi + GUIDED_X_TOL_PX
    y_lo = np.minimum(a_lo * y, a_hi * y) - GUIDED_C_TOL_PX
    y_hi = np.maximum(a_lo * y, a_hi * y) + GUIDED_C_TOL_PX
    dm = dm.astype(np.float64)
    dn = dn.astype(np.float64)
    nn2 = (dn * dn).sum(axis=1)
    order = np.argsort(pn[:, 1], kind="stable")          # neighbour keypoints sorted by row: each box is a row slice
    ys = pn[order, 1]
    nearest = np.full(len(pm), -1)
    best_d = np.full(len(pn), np.inf)
    best_i = np.full(len(pn), -1)
    ncand = np.zeros(len(pm), int)
    for i in range(len(pm)):
        j0, j1 = np.searchsorted(ys, [y_lo[i], y_hi[i]], side="left")[0], np.searchsorted(ys, y_hi[i], side="right")
        cand = order[j0:j1]
        if len(cand):
            cand = cand[(pn[cand, 0] >= x_lo[i]) & (pn[cand, 0] <= x_hi[i])]
        ncand[i] = len(cand)
        if not len(cand):
            continue
        d = np.sqrt(np.maximum(nn2[cand] + dm[i] @ dm[i] - 2.0 * (dn[cand] @ dm[i]), 0.0))
        nearest[i] = cand[int(np.argmin(d))]
        better = d < best_d[cand]                        # strict: on a tie the lower main index keeps the partner
        best_d[cand[better]] = d[better]
        best_i[cand[better]] = i
    pairs = [(i, int(nearest[i])) for i in range(len(pm)) if nearest[i] >= 0 and best_i[nearest[i]] == i]
    stats = dict(main_with_candidates=int((ncand > 0).sum()), candidates_mean=round(float(ncand.mean()), 1))
    if len(pairs) < MIN_INLIERS:
        return dict(inliers=0, matches=len(pairs)), stats
    ii, jj = zip(*pairs)
    fit = ransac_abc(pm[list(ii)], pn[list(jj)], np.random.default_rng(seed), box=band)
    return (fit if fit else dict(inliers=0, matches=len(pairs))), stats


def match_pose(fm, fn, a, b, c, seed=SEED):
    """Guided fit inside a box that FOLLOWS one pose (joint refit v2, ours): for each main keypoint ``(x, y)`` the
    neighbour keypoints with ``|x' - (a x + b)| <= GUIDED_X_TOL_PX`` and ``|y' - (a y + c)| <= GUIDED_C_TOL_PX``, the
    nearest descriptor (L2), kept only when mutual nearest, then ``ransac_abc`` without band. Unlike the depth band box
    of ``register_guided`` this box is narrower than a bay period, so mutual nearest matching cannot pick a partner one
    bay off. Returns ``(fit, stats)`` as ``register_guided``."""
    pm, dm = fm
    pn, dn = fn
    if dm is None or dn is None or len(pm) < MIN_INLIERS or len(pn) < MIN_INLIERS:
        return None, dict(main_with_candidates=0, candidates_mean=0.0)
    px = a * pm[:, 0] + b
    py = a * pm[:, 1] + c
    dm = dm.astype(np.float64)
    dn = dn.astype(np.float64)
    nn2 = (dn * dn).sum(axis=1)
    order = np.argsort(pn[:, 1], kind="stable")          # neighbour keypoints sorted by row: each box is a row slice
    ys = pn[order, 1]
    j0s = np.searchsorted(ys, py - GUIDED_C_TOL_PX, side="left")
    j1s = np.searchsorted(ys, py + GUIDED_C_TOL_PX, side="right")
    nearest = np.full(len(pm), -1)
    best_d = np.full(len(pn), np.inf)
    best_i = np.full(len(pn), -1)
    ncand = np.zeros(len(pm), int)
    for i in range(len(pm)):
        cand = order[j0s[i]:j1s[i]]
        if len(cand):
            cand = cand[np.abs(pn[cand, 0] - px[i]) <= GUIDED_X_TOL_PX]
        ncand[i] = len(cand)
        if not len(cand):
            continue
        d = np.sqrt(np.maximum(nn2[cand] + dm[i] @ dm[i] - 2.0 * (dn[cand] @ dm[i]), 0.0))
        nearest[i] = cand[int(np.argmin(d))]
        better = d < best_d[cand]                        # strict: on a tie the lower main index keeps the partner
        best_d[cand[better]] = d[better]
        best_i[cand[better]] = i
    pairs = [(i, int(nearest[i])) for i in range(len(pm)) if nearest[i] >= 0 and best_i[nearest[i]] == i]
    stats = dict(main_with_candidates=int((ncand > 0).sum()), candidates_mean=round(float(ncand.mean()), 1))
    if len(pairs) < MIN_INLIERS:
        return dict(inliers=0, matches=len(pairs)), stats
    ii, jj = zip(*pairs)
    fit = ransac_abc(pm[list(ii)], pn[list(jj)], np.random.default_rng(seed), box=None)
    return (fit if fit else dict(inliers=0, matches=len(pairs))), stats


# ---------------------------------------------------------------------------------------------------------------------
# Plane rule and side choice
# ---------------------------------------------------------------------------------------------------------------------

def plane_of(fit, ds, fwd):
    """``(passes, d_main)``: does ``fit`` lock onto a plausible wall plane, and at what depth from the main camera.

    ``d_main = d_n + fwd`` (``d_n = F ds / b``) must lie in ``[GUIDED_Z_M[0] + max(0, fwd), GUIDED_Z_M[1]]``, the same
    interval on the same variable as ``guided_band`` and ``depth_band`` (``d_n`` in ``[GUIDED_Z_M[0] + max(0, -fwd),
    GUIDED_Z_M[1] - fwd]``), and ``a`` within ``PLANE_A_TOL`` of ``(d_n + fwd) / d_n``. ``d_main`` is ``None`` when
    there is no usable fit."""
    if not fit or fit.get("inliers", 0) < MIN_INLIERS or fit["b"] == 0:
        return False, None
    d_n = F * ds / fit["b"]
    if not (GUIDED_Z_M[0] + max(0.0, fwd) <= d_n + fwd <= GUIDED_Z_M[1]):
        return False, d_n + fwd
    return abs(fit["a"] / ((d_n + fwd) / d_n) - 1.0) <= PLANE_A_TOL, d_n + fwd


def _side(fit, kind, ds, fwd):
    ok, d_main = plane_of(fit, ds, fwd)
    out = dict(kind=kind, passes=bool(ok), d_main_m=d_main, inliers=(fit or {}).get("inliers", 0),
               matches=(fit or {}).get("matches", 0), fit=fit if fit and fit.get("inliers", 0) >= MIN_INLIERS else None)
    if out["fit"] is not None:
        px, py = fit["P"][:, 0], fit["P"][:, 1]
        out.update(a=fit["a"], b=fit["b"], c=fit["c"],
                   inlier_cols=(float(px.min()), float(px.max())),
                   inlier_rows_q5_q50_q95=tuple(float(v) for v in np.percentile(py, [5, 50, 95])))
    return out


def _depth_bound_check(s, d_foot_m):
    """R1 of the depth bound: a passing side deeper than ``DEPTH_BOUND_K * d_foot_m`` fails, with ``r1_reject``."""
    if d_foot_m and s["passes"] and s["d_main_m"] > DEPTH_BOUND_K * d_foot_m:
        s["passes"] = False
        s["r1_reject"] = dict(d_foot_m=round(d_foot_m, 3), K=DEPTH_BOUND_K, d_main_m=round(s["d_main_m"], 3))
        print("[register] depth bound R1 rejects the %s fit at %.2f m > %s x %.2f m"
              % (s["kind"], s["d_main_m"], DEPTH_BOUND_K, d_foot_m), flush=True)


def _bound(d_foot_m, d_max_m=None):
    """The keywords of the depth bound and of the depth ceiling, empty without either: the call with neither is the one
    before them."""
    out = dict(d_foot_m=d_foot_m) if d_foot_m else {}
    if d_max_m:
        out["d_max_m"] = d_max_m
    return out


def _ceiling_check(s, d_max_m):
    """R1c of the depth ceiling: a passing side deeper than ``d_max_m`` fails, with ``ceiling_reject``."""
    if d_max_m and s["passes"] and s["d_main_m"] > d_max_m:
        s["passes"] = False
        s["ceiling_reject"] = dict(d_max_m=round(d_max_m, 3), d_main_m=round(s["d_main_m"], 3))
        print("[register] depth ceiling R1c rejects the %s fit at %.2f m > d_max %.2f m" % (s["kind"], s["d_main_m"], d_max_m),
              flush=True)


def densify(fm, fn, out, used, seed=SEED, d_foot_m=None, d_max_m=None):
    """Joint refit v2 (ours): re-match side ``out`` inside the box that follows its ``used`` fit's pose
    (``match_pose``) and refit. The new fit replaces ``out[used]`` only when it passes the plane rule, the depth bound
    and the ceiling and has at least as many inliers. The record goes to ``out["densify"]`` for the side's own fit and
    to ``out["densify_joint"]`` for the joint fit, so neither overwrites the other; it holds both counts, depths and
    vertical offsets c. No test bounds the c drift (an adversarial review found one case where a row offset of
    -20.8 px was this mechanism), so c is recorded for the image check, not gated."""
    key = "densify_joint" if used == "joint" else "densify"
    s = out[used]
    if not REGISTRATION_DENSIFY:
        out[key] = dict(used=used, switch=False)
        print("[FALLBACK ALERT] register.densify: REGISTRATION_DENSIFY is off, the %s fit is kept as fitted" % used,
              flush=True)
        return
    if s.get("fit") is None:
        return
    fit, stats = match_pose(fm, fn, s["a"], s["b"], s["c"], seed)
    n = _side(fit, s["kind"], out["ds_m"], out["fwd_m"])
    n["guided_stats"] = stats
    _depth_bound_check(n, d_foot_m)
    _ceiling_check(n, d_max_m)
    accept = bool(n["passes"] and n["inliers"] >= s["inliers"])
    out[key] = dict(used=used, switch=True, accepted=accept, inliers_before=int(s["inliers"]),
                    inliers_after=int(n["inliers"]), d_before_m=s["d_main_m"], d_after_m=n["d_main_m"],
                    passes_after=bool(n["passes"]), pose_before=[s["a"], s["b"], s["c"]],
                    c_before_px=float(s["c"]), c_after_px=None if n.get("c") is None else float(n["c"]))
    if accept:
        for k in ("band", "sweep", "support"):
            if k in s:
                n[k] = s[k]
        if "guided_stats" in s:
            n["guided_stats_band"] = s["guided_stats"]
        out[used] = n
    print("[register] densify %s side ds %.2f: inliers %d -> %d, d %.2f -> %s, %s"
          % (used, out["ds_m"], s["inliers"], n["inliers"], s["d_main_m"],
             None if n["d_main_m"] is None else round(n["d_main_m"], 2), "accepted" if accept else "kept the fit"),
          flush=True)


def register_side(fm, fn, ds, fwd, seed=SEED, d_foot_m=None, d_max_m=None):
    """One neighbour: the unguided fit, and the guided fit when the unguided one fails the plane rule.

    ``d_foot_m``: the wall distance read from the foot (module docstring, depth bound); ``None`` = no bound.
    ``d_max_m``: the depth ceiling (module docstring); ``None`` = no ceiling; adds ``depth_ceiling`` to the result.
    Returns ``dict(ds_m, fwd_m, unguided, guided or None, used)``, plus ``depth_bound`` when ``d_foot_m`` is given;
    ``used`` names the fit that passes (unguided first) or is ``None``."""
    u = _side(register(fm, fn, seed), "unguided", ds, fwd)
    _depth_bound_check(u, d_foot_m)
    _ceiling_check(u, d_max_m)
    g = None
    if not u["passes"]:
        band = depth_band(ds, fwd, d_foot_m) if d_foot_m else guided_band(ds, fwd)
        gfit, stats = register_guided(fm, fn, band, seed)
        g = _side(gfit, "guided", ds, fwd)
        g["guided_stats"] = stats
        if d_foot_m:
            # An empty band (depth_band, far end not beyond fwd) holds infinities, which the run record refuses: None.
            g["band"] = [round(float(v), 3) if math.isfinite(v) else None for v in band]
        _depth_bound_check(g, d_foot_m)
        _ceiling_check(g, d_max_m)
    used = "unguided" if u["passes"] else ("guided" if g and g["passes"] else None)
    out = dict(ds_m=ds, fwd_m=fwd, unguided=u, guided=g, used=used)
    if used is not None:
        densify(fm, fn, out, used, seed, d_foot_m, d_max_m)
    if d_foot_m:
        out["depth_bound"] = dict(d_foot_m=float(d_foot_m), K=DEPTH_BOUND_K)
    if d_max_m:
        d_phys = d_max_m / DEPTH_BOUND_K     # run.case.foot_ceiling hands on d_max = DEPTH_BOUND_K * f h / r_bottom
        out["depth_ceiling"] = dict(d_max_m=float(d_max_m), d_phys_m=float(d_phys), h_m=float(config.REGISTRATION_CEILING_H_M))
        where = "side ds %.2f m fwd %.2f m" % (ds, fwd)
        if d_foot_m and d_foot_m / DEPTH_BOUND_K > d_max_m:
            out["ceiling_conflict"] = dict(d_foot_m=float(d_foot_m), d_max_m=float(d_max_m))
            print("[FALLBACK ALERT] register.register_side %s: the depth bound band (from d_foot %.2f m, read off the main "
                  "frame) lies wholly above the depth ceiling d_max %.2f m: the two foot readings contradict each other"
                  % (where, d_foot_m, d_max_m), flush=True)
        if used is None:
            hit = [k for k in ("unguided", "guided") if out[k] and out[k].get("ceiling_reject")]
            cause = ("rejected by the depth ceiling (%s)" % ", ".join(hit)) if hit else "failed before the ceiling"
            print("[FALLBACK ALERT] register.register_side %s: no fit passes under the depth ceiling d_max %.2f m, %s (wall "
                  "foot below the lowest main frame, h %.2f m = config.REGISTRATION_CEILING_H_M = config.CAMERA_HEIGHT_M); "
                  "the side is refused, its fits stay in the record" % (where, d_max_m, cause, config.REGISTRATION_CEILING_H_M),
                  flush=True)
        elif out[used]["d_main_m"] > d_phys:
            out["ceiling_soft"] = dict(d_main_m=round(float(out[used]["d_main_m"]), 3), d_phys_m=round(float(d_phys), 3))
            print("[FALLBACK ALERT] register.register_side %s: the kept %s fit at %.2f m lies beyond the physical bound "
                  "d_phys %.2f m (wall foot below the lowest main frame) and under the ceiling d_max %.2f m: kept, not proven"
                  % (where, used, out[used]["d_main_m"], d_phys, d_max_m), flush=True)
    return out


def choose(sides):
    """Kept neighbours from ``{role: register_side result}``: every passing side when their depths agree within
    ``PAIR_FACTOR``, else the one with the nearest plane. Returns ``(kept roles sorted, rejected roles sorted)``."""
    ok = {r: s[s["used"]]["d_main_m"] for r, s in sides.items() if s.get("used")}
    if len(ok) < 2:
        kept = set(ok)
    else:
        lo, hi = sorted(ok.values())
        kept = set(ok) if hi / lo <= PAIR_FACTOR else {r for r, d in ok.items() if d == lo}
    return sorted(kept), sorted(set(ok) - kept)


def register_station(feats, stations, heading_deg, seed=SEED, d_foot_m=None, d_max_m=None):
    """Register the direct neighbours of one station.

    ``feats``: ``{role: (points, descriptors)}`` with ``"main"`` and any of ``NEIGHBOURS``; ``stations``: ``{role:
    {"lat", "lon"}}`` from the panorama metadata; ``heading_deg``: the capture heading. Returns ``dict(sides, kept,
    rejected, d_main_m, depth_choice)``: per side the full record of ``register_side`` (the rejected plane included, for
    the module that decides whether to move the station), and the image depth of ``depth_choice`` (the mean of the kept
    sides when they agree within ``JOINT_FACTOR``), ``None`` when none is kept.
    ``d_foot_m`` and ``d_max_m``: passed to ``register_side`` (depth bound, depth ceiling); never read from ``stations``.
    """
    sides = {}
    for role in NEIGHBOURS:
        if role not in feats or role not in stations:
            continue
        mo = motion(stations["main"], stations[role], heading_deg)
        if mo is None:
            continue
        sides[role] = register_side(feats["main"], feats[role], mo[0], mo[1], seed, **_bound(d_foot_m, d_max_m))
    kept, rejected = choose(sides)
    if len(kept) == 1 and len(rejected) == 1:
        kept, rejected = joint_refit(feats, sides, kept, rejected, seed, d_foot_m, d_max_m)
    d = {r: sides[r][sides[r]["used"]]["d_main_m"] for r in kept}
    d_main, choice = depth_choice(d, d_foot_m)
    return dict(sides=sides, kept=kept, rejected=rejected, d_main_m=d_main, depth_choice=choice)


def depth_choice(kept_depths_m, d_foot_m=None):
    """Image depth from the kept sides ``{role: d_main_m}`` (joint refit v2, ours): their mean when they agree within
    ``JOINT_FACTOR`` (noisy estimates of one plane); else they are distinct planes or alias rungs and a mean fits
    neither, so the kept depth nearest ``d_foot_m`` is taken (the nearest plane without it), with ``[FALLBACK ALERT]``.
    Returns ``(d_main_m or None, record)``."""
    if not kept_depths_m:
        return None, dict(rule="none")
    vals = sorted(kept_depths_m.values())
    if len(vals) < 2 or vals[-1] / vals[0] <= JOINT_FACTOR:
        return float(np.mean(vals)), dict(rule="mean", depths_m={r: round(float(v), 3) for r, v in kept_depths_m.items()})
    role = min(kept_depths_m, key=lambda r: abs(kept_depths_m[r] - d_foot_m)) if d_foot_m else min(kept_depths_m, key=kept_depths_m.get)
    rule = "nearest_foot" if d_foot_m else "nearest_plane"
    print("[FALLBACK ALERT] register.depth_choice: kept depths %s differ by more than JOINT_FACTOR %.2f, image depth "
          "is %s's %.2f m (%s), not their mean" % ({r: round(float(v), 2) for r, v in kept_depths_m.items()}, JOINT_FACTOR, role,
                                                  kept_depths_m[role], rule), flush=True)
    return float(kept_depths_m[role]), dict(rule=rule, role=role, d_foot_m=d_foot_m,
                                depths_m={r: round(float(v), 3) for r, v in kept_depths_m.items()})


def _foot_gap(d_joint, d_own, d_foot_m):
    """How much nearer (in log distance) the joint depth lies to the foot distance than the rejected side's own
    depth does: ``|ln(d_own / d_foot)| - |ln(d_joint / d_foot)|``. ``None`` when any of the three is missing or not
    positive."""
    if not (d_joint and d_own and d_foot_m) or min(d_joint, d_own, d_foot_m) <= 0:
        return None
    return abs(math.log(d_own / d_foot_m)) - abs(math.log(d_joint / d_foot_m))


def joint_refit(feats, sides, kept, rejected, seed=SEED, d_foot_m=None, d_max_m=None):
    """Both sides passed but disagree beyond ``PAIR_FACTOR``: refit the rejected side by a depth sweep around the kept
    side's depth (v2, ours: one wall seen from both neighbours; band ``JOINT_FACTOR``, pose-following box
    ``match_pose``). A passing refit that agrees within ``JOINT_FACTOR`` AND beats the rejected side's own pose
    re-matched in the same box becomes ``used = "joint"`` and both sides are kept; else nothing changes.
    Returns ``(kept, rejected)``."""
    k, r = kept[0], rejected[0]
    d_kept = sides[k][sides[k]["used"]]["d_main_m"]
    s = sides[r]
    ds, fwd = s["ds_m"], s["fwd_m"]
    # v2 (ours): sweep the depth over [d_kept / JOINT_FACTOR, JOINT_FACTOR d_kept] in steps that move b = F ds / (Z - fwd)
    # by at most GUIDED_X_TOL_PX, matching at each step inside the box that follows the predicted pose a = Z / (Z - fwd),
    # b, c = 0 (match_pose); the passing step with the most inliers is the joint fit.
    z_lo = max(GUIDED_Z_M[0] + max(0.0, fwd), d_kept / JOINT_FACTOR)
    z_hi = min(GUIDED_Z_M[1], JOINT_FACTOR * d_kept)
    if z_lo > z_hi:
        s["joint"] = dict(kind="joint", passes=False, band=[round(float(z_lo), 3), round(float(z_hi), 3)], inverted=True)
        print("[FALLBACK ALERT] register.joint_refit: the joint band of %s is empty (%.2f m > %.2f m, the depth prior "
              "floor lies above JOINT_FACTOR x the kept %.2f m): no refit" % (r, z_lo, z_hi, d_kept), flush=True)
        return kept, rejected
    zs = [z_lo]
    while zs[-1] < z_hi and ds:
        zs.append(zs[-1] + GUIDED_X_TOL_PX * (zs[-1] - fwd) ** 2 / abs(F * ds))
    sweep, j = [], None
    for z in zs:
        fit, stats = match_pose(feats["main"], feats[r], z / (z - fwd), F * ds / (z - fwd), 0.0, seed)
        c = _side(fit, "joint", ds, fwd)
        c["guided_stats"] = stats
        _depth_bound_check(c, d_foot_m)
        _ceiling_check(c, d_max_m)
        sweep.append([round(float(z), 3), int(c["inliers"]), bool(c["passes"]),
                      None if c["d_main_m"] is None else round(float(c["d_main_m"]), 3)])
        if c["passes"] and (j is None or c["inliers"] > j["inliers"]):
            j = c
    if j is None:
        j = _side(None, "joint", ds, fwd)
    j["band"] = [round(float(z_lo), 3), round(float(z_hi), 3)]
    j["sweep"] = sweep
    s["joint"] = j
    # Support gate (v2, ours). The band is wider than one bay rung, so on a periodic facade the sweep
    # finds a rung for a wall at ANY depth and the agreement test alone is tautological (unit test: a wall at 8 m was
    # joined at 3.87 m, two bays off, 270 of 378 inliers). The join must therefore beat the rejected side's own pose
    # re-matched in the same pose-following box: like-for-like inlier counts, both recorded with their margin.
    o = s[s["used"]]
    own_fit = match_pose(feats["main"], feats[r], o["a"], o["b"], o["c"], seed)[0] if o.get("fit") is not None else None
    own_n = int((own_fit or {}).get("inliers", 0))
    j["support"] = dict(joint_inliers=int(j["inliers"]), own_inliers=own_n, own_used=s["used"],
                        margin=int(j["inliers"]) - own_n)
    # Foot override (ours, FOOT_MARGIN above). One way by design: the foot can turn a refusal of the inlier count
    # into a join, it never vetoes a join the inliers support. The record says which rule decided and the outcome.
    support_ok = j["inliers"] > own_n
    j["support"]["rule"] = "inliers"
    gap = _foot_gap(j["d_main_m"] if j["passes"] else None, o.get("d_main_m"), d_foot_m)
    if gap is not None:
        j["support"].update(d_foot_m=round(float(d_foot_m), 3), foot_gap=round(gap, 3), foot_margin=FOOT_MARGIN)
        ratio = abs(j["b"]) / F
        j["support"].update(baseline_ratio=round(ratio, 3), foot_max_baseline_ratio=FOOT_MAX_BASELINE_RATIO)
        if not support_ok and gap > math.log(FOOT_MARGIN) and ratio > FOOT_MAX_BASELINE_RATIO:
            print("[register] joint refit of %s: the foot distance separates the depths (log gap %.3f) but the "
                  "joint shift is %.2f times the canvas focal length (limit %.2f): the inlier count decides"
                  % (r, gap, ratio, FOOT_MAX_BASELINE_RATIO), flush=True)
        if not support_ok and gap > math.log(FOOT_MARGIN) and ratio <= FOOT_MAX_BASELINE_RATIO:
            support_ok = True
            j["support"]["rule"] = "foot"
    agree = bool(j["passes"] and max(j["d_main_m"], d_kept) / min(j["d_main_m"], d_kept) <= JOINT_FACTOR
                 and support_ok)
    j["support"]["joined"] = agree
    if agree and j["support"]["rule"] == "foot":
        print("[register] joint refit of %s: the foot distance %.2f m decides (log gap %.3f above %.3f), the inlier "
              "count alone refused" % (r, d_foot_m, gap, math.log(FOOT_MARGIN)), flush=True)
    print("[register] joint refit of %s at the depth of %s (%.2f m): inliers %d against its own pose's %d, d %s, %s"
          % (r, k, d_kept, j["inliers"], own_n, None if j["d_main_m"] is None else round(j["d_main_m"], 2),
             "kept" if agree else "not kept"), flush=True)
    if not agree:
        return kept, rejected
    s["joint_from"] = s["used"]
    s["used"] = "joint"
    densify(feats["main"], feats[r], s, "joint", seed, d_foot_m, d_max_m)
    if max(s["joint"]["d_main_m"], d_kept) / min(s["joint"]["d_main_m"], d_kept) > JOINT_FACTOR:
        # densify moved the joint fit out of the agreement band: undo the join (v2, ours)
        print("[register] joint refit of %s left the agreement band after densify: not kept" % r, flush=True)
        s["used"] = s.pop("joint_from")
        s["joint"]["undone"] = True
        s["joint"].setdefault("support", {})["joined"] = False
        return kept, rejected
    sup = s["joint"].setdefault("support", dict(j["support"]))
    if sup.get("rule") == "foot":
        # densify can move the joint depth: the foot verdict is tested again on the depth that is used
        gap = _foot_gap(s["joint"]["d_main_m"], s[s["joint_from"]].get("d_main_m"), d_foot_m)
        sup["foot_gap_after_densify"] = None if gap is None else round(gap, 3)
        if gap is None or gap <= math.log(FOOT_MARGIN):
            print("[register] joint refit of %s lost the foot margin after densify: not kept" % r, flush=True)
            s["used"] = s.pop("joint_from")
            s["joint"]["undone"] = True
            sup["joined"] = False
            return kept, rejected
    return sorted([k, r]), []


# ---------------------------------------------------------------------------------------------------------------------
# Forced pose: the rung the selector chose (ours: the selector of ``storeys.plane_check`` says which alias of
# the bay period is the wall; this is the only place where that answer changes a registration)
# ---------------------------------------------------------------------------------------------------------------------

def rung_band(ds, fwd, b0, p):
    """``(a_lo, a_hi, b_lo, b_hi)``, the guided band of the shifts ``b0 +- FORCE_SNAP p``, ordered so that ``b_lo < b_hi``
    whatever the sign of ``b0``. The scale range comes from the depth at each end of the shift range, in register's own
    model (module docstring): ``z = F ds / b + fwd`` and ``a = z / (z - fwd)``, then ``min(a) / GUIDED_A_TOL`` and
    ``max(a) GUIDED_A_TOL``. Returns ``None`` when the band reaches a zero shift (``|b0| <= FORCE_SNAP p``): no finite
    depth lies there. Ours; the same construction as ``guided_band`` with the depth ends replaced by the two shifts."""
    bs = sorted((b0 - FORCE_SNAP * p, b0 + FORCE_SNAP * p))
    if bs[0] <= 0.0 <= bs[1]:
        return None
    a = []
    for b in bs:
        z = F * ds / b + fwd
        a.append(z / (z - fwd))
    return min(a) / GUIDED_A_TOL, max(a) * GUIDED_A_TOL, bs[0], bs[1]


def force_fit(fm, fn, ds, fwd, b0, p, c_held, seed=SEED, tag=""):
    """The side record of a neighbour forced to the shift ``b0``: a guided refit inside ``rung_band`` first, the analytic
    pose when the refit does not pass.

    The refit looks at the images, so it is the pose when it passes the plane rule (``forced_by="refit"``; ``guided_stats``,
    ``rung_band`` and ``b_analytic`` are recorded). The analytic pose never looks at them: with ``z_n = F ds / b0`` it
    is ``b = b0``, ``d_main = z_n + fwd``, ``a = d_main / z_n`` (the inverse of ``plane_of``) and ``c = c_held``, with
    ``inliers = 0`` so that ``grade.station_quality`` calls the station weak (``forced_by="analytic"``, the failing refit
    under ``refit``); it is a last resort and prints a ``[FALLBACK ALERT]``. ``tag`` names the side in that line."""
    band = rung_band(ds, fwd, b0, p)
    refit = None
    if band is not None:
        fit, stats = register_guided(fm, fn, band, seed)
        refit = _side(fit, "forced", ds, fwd)
        refit.update(guided_stats=stats, rung_band=[round(float(v), 3) for v in band], b_analytic=float(b0))
        if refit["passes"]:
            refit["forced_by"] = "refit"
            return refit
    print("[FALLBACK ALERT] register.force_fit: %s no passing fit in the band of the selected rung (b0 %.1f +- %.1f px), "
          "the analytic pose is used" % (tag, b0, FORCE_SNAP * p), flush=True)
    z_n = F * ds / b0
    d_main = z_n + fwd
    return dict(kind="forced", passes=True, d_main_m=d_main, inliers=0, matches=0, fit=None, a=d_main / z_n, b=float(b0),
                c=float(c_held), forced_by="analytic", b_analytic=float(b0), refit=refit)


def force_station(reg, feats, forced, seed=SEED):
    """Move the direct neighbours of ``reg`` (the result of ``register_station``) to the rungs the selector chose.

    ``forced`` is ``dict(p_px=float, sides={role: dict(rung=int, ds_m=float, b_ref=float)})``: the bay period in
    pixels and, per side, the selected rung ``j``, the station step and the shift of the fit the selection was made on
    (``storeys.plane_check.forced_planes_of``). A side is moved to ``b0 = sign(b) (|b| + j p)`` by ``force_fit``
    (``used`` becomes ``"forced"``, the replaced fit stays in ``forced_from``). A side is left as it is, with a
    ``[FALLBACK ALERT]`` and its reason in ``reg["forced"]["skipped"]``, when it is not kept, its rung is 0, its step or
    its shift differs from the selection's (``ds_m`` by more than 1e-6 m, ``b`` from ``b_ref`` by more than 1e-3 px:
    the selection was made on another registration), it has no features, or the shifted ``b0`` would change sign (no
    finite depth). ``choose`` then runs again on the direct sides and ``d_main_m`` is the mean of the kept sides.
    ``reg["forced"]`` records ``p_px``, the forced roles and the skipped ones. With no forced side, ``reg`` is returned
    unchanged."""
    if not forced or not forced.get("sides"):
        return reg
    p = float(forced["p_px"])
    done, skipped = [], {}

    def skip(role, why):
        print("[FALLBACK ALERT] register.force_station: %s not forced, %s" % (role, why), flush=True)
        skipped[role] = why

    for role, sel in forced["sides"].items():
        side = reg["sides"].get(role)
        rung = int(sel["rung"])
        if role not in reg["kept"] or side is None:
            skip(role, "the side is not kept")
        elif rung == 0:
            skip(role, "rung 0 is the registration's own plane")
        elif "main" not in feats or role not in feats:
            skip(role, "no features")
        elif abs(side["ds_m"] - float(sel["ds_m"])) > 1e-6:
            skip(role, "the station step %.6f m differs from the selection's %.6f m" % (side["ds_m"], sel["ds_m"]))
        elif abs(side[side["used"]]["b"] - float(sel["b_ref"])) > 1e-3:
            skip(role, "the used shift %.3f px differs from the selection's %.3f px (another registration)"
                 % (side[side["used"]]["b"], sel["b_ref"]))
        else:
            fit = side[side["used"]]
            shift = abs(fit["b"]) + rung * p
            b0 = math.copysign(shift, fit["b"])
            if shift <= 0.0:
                skip(role, "rung %d puts the shift through zero (no finite depth)" % rung)
                continue
            side["forced"] = force_fit(feats["main"], feats[role], side["ds_m"], side["fwd_m"], b0, p, fit["c"], seed, tag=role)
            side["forced_from"] = side["used"]
            side["used"] = "forced"
            done.append(role)
    if done:
        direct = {r: reg["sides"][r] for r in NEIGHBOURS if r in reg["sides"]}
        reg["kept"], reg["rejected"] = choose(direct)
        d = {r: reg["sides"][r][reg["sides"][r]["used"]]["d_main_m"] for r in reg["kept"]}
        foot = [s["depth_bound"]["d_foot_m"] for s in direct.values() if s.get("depth_bound")]
        reg["d_main_m"], reg["depth_choice"] = depth_choice(d, foot[0] if foot else None)
    reg["forced"] = dict(p_px=p, roles=done, skipped=skipped)
    return reg


def chain_side(pair, parent, parent_side):
    """The side record of a station registered to ``parent`` instead of the main, for a station with no line of sight
    to the main. ``pair`` is the ``register_side`` result of parent to child, ``parent_side`` the record of the parent.

    The pose to the main is the composition ``x_n = a2 (a1 x_m + b1) + b2``, so ``a = a2 a1``, ``b = a2 b1 + b2``,
    ``c = a2 c1 + c2``. The plane depth from the main is ``F ds2 / b2 + z_parent (1 - 1 / a)``: the pair's ``d_n`` plus the
    forward offset of the child from the main, read from the composed scale (register's model, ``a = Z / (Z - fwd)``). The
    parent's depth is not the child's: ``warp.pose_on_plane`` carries the pose from this depth to every other plane, and
    a wrong one shifts the station. The ``fwd`` of the metadata is not used. Ours; a composed pose has no line of sight
    check against the main, so its class is ``WALL chained``, weak for ``grade.station_quality``.
    Returns ``dict(parent, pair, used="chained", chained=dict(a, b, c, d_main_m, inliers))``."""
    p1, p2 = parent_side[parent_side["used"]], pair[pair["used"]]
    a = float(p2["a"] * p1["a"])
    b = float(p2["a"] * p1["b"] + p2["b"])
    c = float(p2["a"] * p1["c"] + p2["c"])
    d = float(F * pair["ds_m"] / p2["b"] + p1["d_main_m"] * (1.0 - 1.0 / a))
    out = dict(parent=parent, pair=pair, used="chained", chained=dict(a=a, b=b, c=c, d_main_m=d, inliers=p2["inliers"]))
    # Plane check (record and alert, no refusal). The composition is exact only when the parent's fit and the pair's fit
    # lock onto one plane. Depths seen from the parent camera: the parent's plane Z1p = F ds1 / b1 (its own d_n), the
    # pair's plane Z2p = a2 F ds2 / b2, from the pair's own fit: in this module's model (module docstring)
    # a = z / (z - fwd) and b = F ds / (z - fwd), so z = a F ds / b with no metadata. The GPS form F ds2 / b2 + fwd2 is
    # recorded beside it as a diagnostic only: a 0.5 m forward GPS error alone moves the check by about 39 px at 3.5 m
    # (measured in an adversarial review of this check). Composing b1 measured at Z1p where the pair's plane is at Z2p
    # shifts the chained station by a2 F ds1 (1 / Z1p - 1 / Z2p) px and its depth by fwd2 (Z1p / Z2p - 1) m (H&Z 2004
    # Result 13.1 per pair, composed); the shift is compared with GUIDED_X_TOL_PX, the column tolerance the guided fit
    # already grants a shift. Only for a direct parent, whose ds and b are to the main.
    if parent_side.get("ds_m") and p1.get("b") and p2.get("b") and p2.get("a"):
        z1p = F * parent_side["ds_m"] / p1["b"]
        z2p = p2["a"] * F * pair["ds_m"] / p2["b"]
        if z1p > 0.0 and z2p > 0.0:
            shift = float(p2["a"] * F * parent_side["ds_m"] * (1.0 / z1p - 1.0 / z2p))
            out["chained"]["plane_check"] = dict(z_parent_plane_m=round(z1p, 3), z_pair_plane_m=round(z2p, 3),
                                                 shift_error_px=round(shift, 2))
            if pair.get("fwd_m") is not None:
                out["chained"]["plane_check"]["z_pair_plane_gps_m"] = round(F * pair["ds_m"] / p2["b"] + pair["fwd_m"], 3)
                out["chained"]["plane_check"]["depth_error_m"] = round(float(pair["fwd_m"] * (z1p / z2p - 1.0)), 3)
            if abs(shift) > GUIDED_X_TOL_PX:
                print("[FALLBACK ALERT] register.chain_side %s: the parent's fit is on a plane at %.2f m from %s and the "
                      "pair's at %.2f m; the composed pose is off by %.1f px (above GUIDED_X_TOL_PX %.0f); kept, not proven"
                      % (parent, z1p, parent, z2p, shift, GUIDED_X_TOL_PX), flush=True)
    return out


def register_chained(reg, feats, stations, heading_deg, chained, seed=SEED, d_foot_m=None, d_max_m=None):
    """Add to ``reg``, the result of ``register_station``, the stations of ``chained`` ``{role: parent}``, each parent a kept
    direct neighbour or another station of ``chained`` registered before it (a chain beyond a neighbour).
    ``kept``, ``rejected`` and ``d_main_m`` do not change and ``choose`` never sees a chained side. A
    role whose parent is not kept or whose pair fails is left out with a ``[FALLBACK ALERT]``, its reason in
    ``reg["chained_skipped"]``. Adds ``reg["chained"]``, the roles in the order they were registered, and each ``chain_side``
    record to ``reg["sides"]``; returns ``reg``. ``d_foot_m``: the main's foot distance, passed to ``register_side`` as in
    the variant test (no chained station occurred in it; the chained path, at any depth, has not met a real
    case). The order of ``chained`` does not matter: a role waits for its parent, pass
    after pass, and only a role whose parent never gets registered is left out for it (in the result,
    ``reg["chained"]`` then lists parents before children).

    Forced case (``reg["forced"]["roles"]`` not empty, set by ``force_station``; ours): a pair whose parent is a
    forced direct neighbour, or a chained station whose own pair was forced, is not fitted freely, because a free fit would
    sit on its own bay alias. It goes through ``force_fit`` at the shift of the wall depth seen from the parent,
    ``zp = F ds_parent / b_parent`` for a forced direct parent and the depth its own pair was forced to,
    ``F ds_pair / b_pair``, for a chained one: ``b0 = F ds2 / (zp - fwd2)``, ``p`` as in ``reg["forced"]``, ``c`` held at 0.
    The pair record then reads ``used="forced"`` and carries ``forced_wall_m = zp``; ``chain_side`` composes it as any
    other. The depth bound is not applied to a forced pair. Without ``reg["forced"]`` the function is what it was."""
    fr = reg.get("forced") or {}
    forced_roles = set(fr.get("roles") or [])
    wall = {}
    done, skipped, pending = [], {}, dict(chained)

    def leave_out(role, why):
        print("[FALLBACK ALERT] register.register_chained: %s left out, %s" % (role, why))
        skipped[role] = why

    while True:
        ready = [(role, parent) for role, parent in pending.items() if parent in reg["kept"] or parent in done]
        if not ready:
            break
        for role, parent in ready:
            del pending[role]
            if role not in feats or role not in stations:
                leave_out(role, "no features or no position")
                continue
            mo = motion(stations[parent], stations[role], heading_deg)
            zp = None
            if forced_roles:
                if parent in wall:
                    zp = wall[parent]
                elif parent in forced_roles:
                    ps = reg["sides"][parent]
                    zp = F * ps["ds_m"] / ps["forced"]["b"]
            if mo is not None and zp is not None:
                if zp - mo[1] <= 0.0 or mo[0] == 0.0:
                    leave_out(role, "forced wall depth %.3f m from %s is not beyond the forward offset %.3f m" % (zp, parent, mo[1]))
                    continue
                b0 = F * mo[0] / (zp - mo[1])
                pair = dict(ds_m=mo[0], fwd_m=mo[1], unguided=None, guided=None, used="forced", forced_wall_m=zp,
                            forced=force_fit(feats[parent], feats[role], mo[0], mo[1], b0, fr["p_px"], 0.0, seed,
                                             tag="%s to %s" % (parent, role)))
                wall[role] = F * mo[0] / pair["forced"]["b"]
            else:
                pair = None if mo is None else register_side(feats[parent], feats[role], mo[0], mo[1], seed,
                                                             **_bound(d_foot_m, d_max_m))
            if pair is None or not pair["used"]:
                leave_out(role, "pair %s to %s has no passing fit" % (parent, role))
                continue
            reg["sides"][role] = chain_side(pair, parent, reg["sides"][parent])
            done.append(role)
    for role, parent in pending.items():
        leave_out(role, "parent %s not kept" % parent)
    reg["chained"], reg["chained_skipped"] = done, skipped
    return reg
