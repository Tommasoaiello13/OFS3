"""Buildings along one side of a street from images alone: no footprint, no register.

Each station has one frame at pitch 0, FOV 90, facing the wall. The separator cuts it into instances; the foot row gives
the distance to the wall; a wall is a plane parallel to the street, so a column maps to a position along the street:

    s = s_station - (col - c) d / f

with ``c`` the frame centre and ``f`` the focal in pixels; columns grow to the viewer's right and ``s`` to the viewer's left.
An instance is then an interval of street. Intervals from different stations that cover the same stretch are one
building. A building's target is the middle of its interval, on the wall.

What it misses, and the replay measures it, see the thesis: corners, courtyards and set back walls (the plane
law fails), a building between two stations too far apart, a wall hidden by trees or vans, two buildings the separator
leaves as one (a silent frame gives the whole mask), one building it cuts in two when the stations disagree.
"""
import math
import statistics
from dataclasses import dataclass

import numpy as np

from .. import config
from ..geometry import geodesy
from .frames import FOV90_FOCAL_PX, wall_distance_m
from .select import axes

SAME_BUILDING = 0.5     # two intervals are one building when they overlap by this share of the shorter. Ours, unsourced
MIN_WIDTH_M = 3.0       # narrower intervals are slivers of the instance map, not buildings. Ours, unsourced
EDGE_PX = 2             # an interval touching the frame edge within this many pixels is open on that end. Ours


@dataclass
class Interval:
    lo: float
    hi: float
    open_lo: bool
    open_hi: bool
    station: str


def intervals(frame, s_station, d_m, station=""):
    """Street intervals of one frame's instances. A silent frame gives its whole building mask as one interval."""
    width = frame.instances.shape[1]
    c = width / 2.0
    masks = [frame.central] if frame.silent else [frame.instances == i for i in np.unique(frame.instances) if i > 0]
    out = []
    for mask in masks:
        cols = np.asarray(mask).any(axis=0).nonzero()[0]
        if cols.size == 0:
            continue
        lo = s_station - (cols[-1] + 1 - c) * d_m / FOV90_FOCAL_PX    # the right end of the mask is the low end of s
        hi = s_station - (cols[0] - c) * d_m / FOV90_FOCAL_PX
        if hi - lo >= MIN_WIDTH_M:
            out.append(Interval(lo, hi, cols[-1] >= width - 1 - EDGE_PX, cols[0] <= EDGE_PX, station))
    return out


def merge(items):
    """Intervals that cover the same stretch, one building each: ``[{lo, hi, open_lo, open_hi, seen, closed}, ...]`` in
    street order. ``seen`` counts the frames that saw it; ``closed`` says both ends were seen inside a frame."""
    out = []
    for iv in sorted(items, key=lambda x: x.lo):
        last = out[-1] if out else None
        overlap = min(last["hi"], iv.hi) - max(last["lo"], iv.lo) if last else -1.0
        if last and overlap >= SAME_BUILDING * min(last["hi"] - last["lo"], iv.hi - iv.lo):
            last["open_lo"] = last["open_lo"] and iv.open_lo if iv.lo <= last["lo"] else last["open_lo"]
            last["open_hi"] = iv.open_hi if iv.hi >= last["hi"] else last["open_hi"]
            last["lo"], last["hi"] = min(last["lo"], iv.lo), max(last["hi"], iv.hi)
            last["seen"] += 1
        else:
            out.append(dict(lo=iv.lo, hi=iv.hi, open_lo=iv.open_lo, open_hi=iv.open_hi, seen=1))
    return [dict(b, closed=not (b["open_lo"] or b["open_hi"])) for b in out]


def distances(answers):
    """Wall distance of each station; a station without a foot takes the median of its side. ``answers`` ``{key: Frame}``. A side
    with no foot gives no distance: the lowest building row was measured as a substitute and missed by up to 14 times."""
    read = {k: wall_distance_m(f.foot_row, config.CAMERA_HEIGHT_M) for k, f in answers.items()}
    good = [v for v in read.values() if not math.isnan(v)]
    if not good:
        return {}
    middle = statistics.median(good)
    return {k: (middle if math.isnan(v) else v) for k, v in read.items()}


def targets_of(side, answers):
    """Buildings of a side and the point of each on its wall. ``answers`` ``{pano_id: Frame}`` at pitch 0."""
    d = distances(answers)
    if not d:
        return []
    items = []
    for st in side.stations:
        if st["pano_id"] in answers and st["pano_id"] in d:
            items += intervals(answers[st["pano_id"]], st["s_m"], d[st["pano_id"]], st["pano_id"])
    t, n = axes(side.heading_deg)
    plane = geodesy.LocalPlane(*side.origin)
    wall = statistics.median(d.values())
    out = []
    for b in merge(items):
        s = (b["lo"] + b["hi"]) / 2.0
        near = min(side.stations, key=lambda st: abs(st["s_m"] - s))
        east, north = plane.to_en(near["lat"], near["lon"])
        step = s - near["s_m"]
        lat, lon = plane.to_latlon(east + step * t[0] + wall * n[0], north + step * t[1] + wall * n[1])
        out.append(dict(b, s_m=s, width_m=b["hi"] - b["lo"], lat=lat, lon=lon))
    return out
