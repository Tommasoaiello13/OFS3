"""The FOV 30 grid of the main station from elevations read on the images.

The grid of the study took a stored distance and height, but both only set two elevations: the sampled wall points are
``(x, -z, d)`` with ``x = d tan 45`` and ``z = d tan e``, a projection reads their direction, and ``d`` cancels. So the
grid is a function of the lower and upper elevation alone, and the elevations come from the frames: the foot of the wall
at pitch 0 and the top of the central building.

Constants as the study: FOV 30, overlap 0.25, 640 px tiles. ``HALF_SPAN_DEG`` is
half the horizontal field of the FOV 90 frame the tiles replace.
"""
import math

import numpy as np

from ..orthophoto import canvas

FOV_DEG = 30.0
OVERLAP = 0.25
FRAME_EDGE_DEG = 45.0  # half the FOV 90 frame the foot is read on
SIZE_PX = 640
HALF_SPAN_DEG = 45.0
EDGE_MARGIN_PX = 16     # a point must sit this far inside a tile to count as covered (seam room)
MAX_COLUMNS = 12
SAMPLES = 61            # wall sample points per axis for the coverage proof


def _project(points, yaw_deg, pitch_deg):
    f = canvas.focal_px(SIZE_PX, FOV_DEG)
    cam = points @ canvas.tile_rotation(yaw_deg, pitch_deg)     # row vectors: v_cam = R^T v_ref
    front = cam[:, 2] > 1e-9
    z = np.where(front, cam[:, 2], 1.0)
    return f * cam[:, 0] / z + SIZE_PX / 2.0, f * cam[:, 1] / z + SIZE_PX / 2.0, front


def _inside(points, yaw_deg, pitch_deg):
    u, v, front = _project(points, yaw_deg, pitch_deg)
    lo, hi = EDGE_MARGIN_PX, SIZE_PX - EDGE_MARGIN_PX
    return front & (u >= lo) & (u <= hi) & (v >= lo) & (v <= hi)


def wall_points(e_lo, e_hi, d=1.0):
    """Sampled wall directions for |x| <= d and elevations e_lo..e_hi at the wall's closest line, with their elevations."""
    xs = np.linspace(-d * math.tan(math.radians(HALF_SPAN_DEG)), d * math.tan(math.radians(HALF_SPAN_DEG)), SAMPLES)
    zs = np.linspace(d * math.tan(math.radians(e_lo)), d * math.tan(math.radians(e_hi)), SAMPLES)
    xx, zz = np.meshgrid(xs, zs)
    pts = np.stack([xx.ravel(), -zz.ravel(), np.full(xx.size, d)], axis=1)
    return pts, np.degrees(np.arctan2(zz.ravel(), np.hypot(xx.ravel(), d)))


def row_pitches(e_lo, e_hi):
    """Row pitches. The usable half field is the half field less the margin, plus one pixel of slack that keeps the
    street line off the margin boundary."""
    step = FOV_DEG * (1.0 - OVERLAP)
    half = math.degrees(math.atan((SIZE_PX / 2.0 - EDGE_MARGIN_PX - 1) / canvas.focal_px(SIZE_PX, FOV_DEG)))
    out, p = [], e_lo + half
    while True:
        out.append(round(min(p, canvas.PITCH_CAP_DEG), 2))
        if p + half >= e_hi or p >= canvas.PITCH_CAP_DEG:
            return sorted(set(out))
        p += step


def upper_elevation(e_top):
    """The upper elevation of the grid: one row step above the top of the building, under the pitch cap."""
    return min(e_top + FOV_DEG * (1.0 - OVERLAP), canvas.PITCH_CAP_DEG)


def lower_elevation(e_foot):
    """The lower elevation of the grid: one row step under the foot read, never past the frame edge at pitch 0. The read sits
    above the foot from the stored distance on 16 of the 25 replay cases, by 1.4 to 12 degrees, and a tile row lost there is
    the street line."""
    return max(e_foot - FOV_DEG * (1.0 - OVERLAP), -FRAME_EDGE_DEG)


def tiles_for(e_lo, e_hi):
    """``(tiles, uncovered)``: ``tiles`` the dicts ``yaw_deg``, ``pitch_deg``; ``uncovered`` the number of wall samples no tile sees."""
    pts, elev = wall_points(e_lo, e_hi)
    pitches = row_pitches(e_lo, e_hi)
    tiles = []
    for i, p in enumerate(pitches):
        lo = -90.0 if i == 0 else (pitches[i - 1] + p) / 2.0
        hi = 90.0 if i == len(pitches) - 1 else (p + pitches[i + 1]) / 2.0
        mine = pts[(elev >= lo) & (elev <= hi)]
        for n in range(1, MAX_COLUMNS + 1):
            yaws = [round(-HALF_SPAN_DEG + (j + 0.5) * 2 * HALF_SPAN_DEG / n, 2) for j in range(n)]
            cov = np.zeros(len(mine), bool)
            for y in yaws:
                cov |= _inside(mine, y, p)
            if cov.all():
                break
        tiles += [dict(yaw_deg=y, pitch_deg=p) for y in yaws]
    cov = np.zeros(len(pts), bool)
    for t in tiles:
        cov |= _inside(pts, t["yaw_deg"], t["pitch_deg"])
    return tiles, int((~cov).sum())
