"""One side of a street as ONE orthophoto strip, from a network of points: no address, no house number.

    python -m ofs3 street --from LAT,LON --to LAT,LON --side left --out OUT
    python -m ofs3 street --from LAT,LON --to LAT,LON --side left --out OUT --owned-data DATA
    python -m ofs3 street --from LAT,LON --to LAT,LON --length-m 60 --side left --out OUT --buy --data-dir DATA

Why this exists. The run of ``run/__main__.py`` takes house numbers. Two numbers whose nearest panorama is the same give
the same composition twice (measured on Rue Guenegaud: 11 = 13 and 25 = 27, byte identical products), and a
product is a mosaic of 20 to 30 m of wall, so neighbouring numbers overlap almost entirely. Laying such products side by
side repeats buildings.

What it does instead:

1. **Points.** Points every ``STEP_M`` metres on the segment from ``--from`` to ``--to``.
2. **Stations.** Each point is snapped to the panorama the free metadata gives there, with the two radii of the walk
   (``select.SNAP_M``, then ``select.WALK_FALLBACK_M``). The DISTINCT car panoramas of one capture pass are the stations:
   a panorama reached from many points is one station, composed once.
3. **Views.** One target per station, placed ``PROBE_M`` from it towards the chosen side, so the run's own station rule
   (``select.choose``) takes that side and that station as the main one. The group steps of ``run/batch.py`` compose
   them (``run_owned`` on frames already bought, ``run_paid`` through ``acquisition``). Two targets whose main station is
   the same after selection keep one composition.
4. **Strip.** Every product is placed on one street axis ``s`` (metres, viewer's left positive, origin ``--from``). A
   product column ``j`` lies at ``s = s_main - (j + crop_c0 + window_x0) / ppm`` (``orthophoto/grade.py`` ``facade_m``;
   columns grow to the viewer's right). The street is cut only at walls, the building ends read inside the pitch 0
   frames (``wall_intervals``, silent frames left out, grouped by ``wall_boundaries``). Each building goes whole to the
   product covering it whole whose main station is nearest its middle (``building_runs``); one no product covers whole
   is split by ``owner_runs`` with seams. Under ``OPENING_SHARE`` building a stretch is a gap; end gaps are trimmed. A
   product without a read foot row is moved onto a neighbour's read foot when they correlate (``align_feet``). Slices
   are resampled to the median px/m, cut at ``height_limit_m`` and stood on the foot row, the bottom row of every image
   (``render.crop`` ends at ``yb``).
5. **Scale check.** The scale of a product is ``ppm = f / d_img``; a wrong wall distance is a wrong scale. A station
   without a read foot and deeper than ``DEPTH_BOUND_K`` x the street reference is composed again under it (``second_pass``);
   a product above ``BOUND_EDGE`` of that bound, or off ``[median / SCALE_TOL, median * SCALE_TOL]``, is not placed, alerted.

The building identity therefore comes from geometry only (wall plane, extents along the street, overlap of the products
on the street axis), never from a house number.

Limits, stated in the thesis: one straight segment (a curved street is cut into segments by the caller);
one wall plane for the street (set back walls and courtyards are placed as if on the common plane); the separator's
boundaries are the weakest step of the run (the thesis), so a cut may fall inside a building
and is then marked as a seam.
"""
import argparse
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .. import config, pipeline
from ..geometry import geodesy, street_direction as sd
from ..orthophoto import canvas
from . import batch, buildings, frames as frames_module, select, sources
from .decisions import note

STEP_M = config.STREET_STEP_M   # spacing of the network of points (value and source: config.py). Kept as two lines:
                                # live_map/page.html cites the note() calls of this file by line number
PROBE_M = 3.0           # target point this far from its station towards the chosen side: the side of the street rule of
                        # select.choose is decided by where the target lies; 3 m stays inside the narrowest street seen
                        # (Rue Guenegaud, wall about 5 m from the camera). Ours, unsourced
SCALE_TOL = 1.5         # wall distance outside median / 1.5 .. median * 1.5 is not placed: the SCALE SUSPECT threshold of
                        # a street figure (two stations at 11.16 m and 32.81 m against a median of 5.2 m). Ours
BOUND_EDGE = 0.9        # a station composed again under the street bound whose wall lands above this share of the bound
                        # has found no wall: one station of Rue du Cherche-Midi gave 15.4 m under a 15.85 m bound (0.97) against
                        # 7.6 m on the map, Rue Mazarine 3.7 .. 4.3 m under 5 .. 15 m bounds (0.28 .. 0.82). Ours
CAP_MARGIN_DEG = 0.0    # a window top this far below the top of its highest tile, or higher, counts as cut by the frame:
                        # rows above the ceiling are rows the main tiles never showed. Four streets, 22
                        # placed products, elevation of each image top against its ceiling: the two canopy windows of Rue
                        # de Trudaine lie 0.1 and 0.5 degrees above their ceiling of 85, every product with a roofline
                        # seen lies 3.0 degrees or more below its own (Rue Mazarine, 4 m from the wall, tops at 75.7 to
                        # 77.0 under 80). A positive margin was refused: 4 m from the wall one degree
                        # under 80 is about 2 m of facade, so a taller building whose cornice was seen would be cut. Ours
MIN_CONSENSUS = 3       # below this many stations the median cannot outvote a wrong one (two: the mean; one: no
                        # check); the strip is still drawn and the weakness is printed. Ours
SNAP_CUT_M = 3.0        # a cut moves to a building boundary at most this far: about half the narrowest building width
                        # read on the survey (3.1 m). Ours, unsourced
GRID_M = 0.02           # resolution of the ownership of the street axis: below one pixel at 60 px/m is 0.017 m; 0.02 m
                        # is under one pixel of the output once resampled to the common scale. Ours
BOUNDARY_CLUSTER_M = 1.0  # ends of one wall read from different stations lie 0.3 .. 0.7 m apart (measured on Rue
                        # de Turbigo, scale and parallax of each station); ends closer than this are one wall. Ours, unsourced
OPENING_SHARE = 0.7     # a stretch with less building than this, foot row to height limit, is not a facade on the wall
                        # plane: measured on Rue de Turbigo, facades 0.86 .. 0.90, the cross street 0.36 .. 0.54,
                        # the set back body at the junction 0.40. Ours, unsourced
ALIGN_BAND_M = (4.0, 16.0)  # rows compared for the vertical offset: above the shop fronts (awnings, people, cars), below
                        # the cornice of a five storey Paris facade. Ours
ALIGN_SEARCH_M = 2.0    # largest vertical offset searched: above the 0.82 m measured. Ours
ALIGN_HALF_M = 4.0      # stretch compared around a cut, each side. Ours
ALIGN_NCC = 0.3         # least correlation to move a product: measured 0.26 .. 0.46 on the cuts of Rue de Turbigo.
                        # Ours, unsourced
GAP_BGR = (235, 235, 235)
SEAM_BGR = (0, 0, 255)


# ---------------------------------------------------------------------------------------------------------------- points
def parse_point(text):
    lat, lon = (float(v) for v in text.split(","))
    return lat, lon


def side_heading(a, b, side):
    """Heading from the street to the wall: the normal of the segment ``a`` to ``b`` on ``side`` (left or right of the
    direction of travel ``a`` to ``b``), degrees clockwise from north."""
    plane = geodesy.LocalPlane(*a)
    bearing = geodesy.bearing_of_vector(*plane.to_en(*b))
    return (bearing + (-90.0 if side == "left" else 90.0)) % 360.0


def points_on(a, b, step_m=STEP_M):
    """``[(lat, lon), ...]`` every ``step_m`` metres from ``a`` to ``b``, both ends included."""
    plane = geodesy.LocalPlane(*a)
    east, north = plane.to_en(*b)
    length = math.hypot(east, north)
    n = max(1, int(math.ceil(length / step_m)))
    return [plane.to_latlon(east * k / n, north * k / n) for k in range(n + 1)]


def end_within(a, b, length_m):
    """``b`` moved back along ``a -> b`` so that the piece is at most ``length_m`` metres long; ``b`` itself when the
    segment is already shorter or ``length_m`` is None. The piece of street is chosen by distance, never by a frame count."""
    if length_m is None:
        return b
    plane = geodesy.LocalPlane(*a)
    east, north = plane.to_en(*b)
    length = math.hypot(east, north)
    if length <= length_m:
        return b
    k = length_m / length
    return plane.to_latlon(east * k, north * k)


def street_axis(a, heading):
    """``(plane, t, n)``: the plane at ``a`` and the unit vectors of ``select.axes`` for ``heading``: ``t`` along the street
    to the viewer's left, ``n`` from the street to the wall."""
    t, n = select.axes(heading)
    return geodesy.LocalPlane(*a), t, n


def s_of(point, axis):
    plane, t, n = axis
    return select.station_coords(point, plane, t, n)[0]


# -------------------------------------------------------------------------------------------------------------- stations
def snap(lookup, points, log):
    """One row per point: the panorama the free metadata gives there (``select._query_point``: ``SNAP_M``, then
    ``WALK_FALLBACK_M`` after an empty answer). A transport failure raises, so a failed network is not an empty street."""
    rows = []
    for k, p in enumerate(points):
        tried = select._query_point(lookup, p)
        radius, answer = tried[-1]
        status = answer.get("status")
        if status not in ("OK", "ZERO_RESULTS"):
            raise sd.TransportFailure(f"street point {k}: {status}", status)
        pano = answer.get("pano_id") if status == "OK" else None
        rows.append(dict(point=k, lat=p[0], lon=p[1], radius_m=radius, status=status, pano_id=pano,
                         car=select.is_car_pano(pano), date=answer.get("date"), pano_lat=answer.get("lat"),
                         pano_lon=answer.get("lon")))
        note(log, "street point", pano, "metadata", radius, point=k, status=status, car=select.is_car_pano(pano),
             date=answer.get("date"))
    return rows


def stations_of(rows, axis):
    """``(stations, pass_date, refused)``. The stations are the distinct car panoramas of the capture pass with the most
    of them (ties: the newest), highest ``s`` (viewer's left) first. ``refused`` lists the panoramas left out and why."""
    cars = [r for r in rows if r["status"] == "OK" and r["car"]]
    refused = [dict(pano_id=r["pano_id"], point=r["point"], reason="no panorama" if r["status"] != "OK" else "not a car panorama")
               for r in rows if not (r["status"] == "OK" and r["car"])]
    if not cars:
        return [], None, refused
    count = Counter(r["date"] for r in {r["pano_id"]: r for r in cars}.values())
    pass_date = max(count, key=lambda d: (count[d], str(d)))
    seen = {}
    for r in cars:
        if r["date"] != pass_date:
            refused.append(dict(pano_id=r["pano_id"], point=r["point"], reason=f"capture pass {r['date']}, not {pass_date}"))
            continue
        st = seen.setdefault(r["pano_id"], dict(pano_id=r["pano_id"], lat=r["pano_lat"], lon=r["pano_lon"], date=r["date"],
                                                points=[]))
        st["points"].append(r["point"])
    stations = sorted(seen.values(), key=lambda st: -s_of((st["lat"], st["lon"]), axis))
    for st in stations:
        st["s_m"] = round(s_of((st["lat"], st["lon"]), axis), 2)
    return stations, pass_date, refused


def targets_of(stations, heading, axis):
    """One ``batch.Target`` per station, its point ``PROBE_M`` from the station towards the wall."""
    plane, t, n = axis
    out = []
    for k, st in enumerate(stations):
        east, north = plane.to_en(st["lat"], st["lon"])
        point = plane.to_latlon(east + PROBE_M * n[0], north + PROBE_M * n[1])
        out.append(batch.Target(f"st{k:02d}_{st['pano_id'][:8]}", point, f"station {k} {st['pano_id']}"))
    return out


def one_per_main(targets, lookup, owned_panoramas, log):
    """Targets whose main station would be the same keep the first: ``select.choose`` is run once here on the free
    metadata (memoised, so the run's own selection gives the same answer) and a repeated main is dropped before any frame
    is bought. Returns ``(kept, dropped)``."""
    kept, dropped, mains = [], [], {}
    for t in targets:
        choice = select.choose(lookup, t.point, [], owned=owned_panoramas)
        main = choice.stations.get("main", {}).get("pano_id") if choice.status == "OK" else None
        if main is not None and main in mains:
            dropped.append(dict(target=t.name, main=main, reason=f"same main station as {mains[main]}"))
            note(log, "street duplicate", t.name, "select.choose", main=main, kept=mains[main])
            continue
        if main is not None:
            mains[main] = t.name
        kept.append(t)
    return kept, dropped


# ----------------------------------------------------------------------------------------------------------- owned index
def _wrap_deg(a):
    """An angle difference in degrees brought to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def _row_centre_deg(headings):
    """Centre ``(min + max) / 2`` of the headings of one tile row, taken on the circle: a row that crosses north
    (306.24 to 18.24 degrees on rue de Trudaine) has its centre at 342.24, not at the 162.24 of the plain mean of the
    two ends. The headings are unwrapped about the first one, so a row narrower than 360 degrees is exact."""
    h0 = headings[0]
    rel = [_wrap_deg(h - h0) for h in headings]
    return (h0 + (min(rel) + max(rel)) / 2.0) % 360.0


def owned_index(data_dir, out_path):
    """The owned frames index of ``sources.Owned.from_index`` from the sidecars of an ``acquisition`` data dir.

    One record per panorama. FOV 30 tiles keep their reference heading: the grid of ``grid.tiles_for`` is symmetric about
    yaw 0 on every row, so the reference is the most common centre of the rows (``(min + max) / 2`` of the headings of a
    row, taken on the circle by ``_row_centre_deg``, rounded to 0.01 degree, which is the precision of the file key).
    Every FOV 90 frame is kept, at every heading it was bought at: ``sources.Owned.tiles90`` takes one frame per pitch,
    the one nearest to the heading of the composition. A neighbour bought once for each main it served is owned at two
    headings 0.6 degree apart on rue de Trudaine, and keeping only the reference heading gave it the wrong one. The
    reference heading is still used for the yaw of the FOV 30 tiles and to keep a panorama: a panorama with no FOV 30
    tile takes the FOV 90 heading it has most frames at."""
    data_dir = Path(data_dir)
    by_pano = defaultdict(list)
    for side in data_dir.glob("*.json"):
        try:
            d = json.loads(side.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not isinstance(d, dict) or d.get("filter_verdict") != "ok" or not d.get("pano_id"):
            continue
        path = data_dir / d["key"]
        if path.exists():
            by_pano[d["pano_id"]].append(dict(d, path=str(path)))
    index = {}
    for pano, items in by_pano.items():
        f30 = [d for d in items if d["fov_deg"] == 30]
        f90 = [d for d in items if d["fov_deg"] == 90]
        if f30:
            rows = defaultdict(list)
            for d in f30:
                rows[d["pitch_deg"]].append(d["heading_deg"])
            ref = Counter(round(_row_centre_deg(h), 2) for h in rows.values()).most_common(1)[0][0]
        elif f90:
            ref = Counter(round(d["heading_deg"], 2) for d in f90).most_common(1)[0][0]
        else:
            continue
        frames = []
        for d in f90:
            frames.append(dict(pano_id=pano, heading_deg=d["heading_deg"], pitch_deg=d["pitch_deg"], fov_deg=90,
                               path=d["path"], yaw_deg=None, heading_ref_deg=None))
        for d in f30:
            frames.append(dict(pano_id=pano, heading_deg=d["heading_deg"], pitch_deg=d["pitch_deg"], fov_deg=30,
                               path=d["path"], yaw_deg=round(_wrap_deg(d["heading_deg"] - ref), 2), heading_ref_deg=ref))
        if not any(f["fov_deg"] == 90 for f in frames):
            continue
        d0 = items[0]
        index[pano] = dict(stations=[dict(pano_id=pano, lat=d0["pano_lat"], lon=d0["pano_lon"], date=d0.get("pano_date"))],
                           frames=frames)
    Path(out_path).write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index


# -------------------------------------------------------------------------------------------------------------- products
@dataclass
class Product:
    """One composed station on the street axis. ``x0_m``, ``x1_m``: the metres of the first and last image column from
    the main station, to the viewer's right; the product covers ``s`` from ``s_main - x1_m`` to ``s_main - x0_m``."""
    name: str
    main: str
    s_main: float
    d_img: float
    ppm: float
    x0_m: float
    x1_m: float
    width_px: int
    height_px: int
    image: str = ""
    foot_source: str = ""
    grade: str = ""
    pitch0: dict = field(default_factory=dict)     # role -> (pano_id, s_m, path of the pitch 0 frame)
    cornice_found: bool = True                     # False when the run record says cornice_at_canvas_top
    ceiling_deg: float = canvas.PITCH_CAP_DEG      # elevation of the top of the highest main tile (top_ceiling_deg)
    foot_shift_m: float = 0.0                      # metres dropped from the bottom of the image (negative: added) so that
                                                   # its foot row meets a neighbour's read foot row (align_feet)

    @property
    def lo(self):
        return self.s_main - self.x1_m

    @property
    def hi(self):
        return self.s_main - self.x0_m

    def col_of(self, s):
        """Image column (float) of the street position ``s``."""
        return (self.s_main - s) * self.ppm - self.x0_m * self.ppm


def top_ceiling_deg(pitches):
    """Elevation of the top edge of the highest tile among ``pitches`` (deg) at ``canvas.STATION_FOV_DEG``, never above
    ``canvas.PITCH_CAP_DEG``: the highest elevation the canvas of those tiles can show (``canvas.rectify`` caps the pitch
    at the same value). Tiles at 0 and 35 show up to 80 degrees, a climb to 45 up to the cap of 85."""
    return min(max(float(x) for x in pitches) + canvas.STATION_FOV_DEG / 2.0, canvas.PITCH_CAP_DEG)


def product_of(t, out_dir, axis):
    """The ``Product`` of a composed target, or None when it has no image."""
    dest = Path(out_dir) / t.name
    record, arrays = dest / "run_record.json", dest / "product.npz"
    if t.status != "OK" or not record.exists() or not arrays.exists():
        return None
    r = json.loads(record.read_text(encoding="utf-8"))
    with np.load(arrays) as z:
        window, crop_cols, ppm = z["window"], z["crop_cols"], float(z["ppm"])
    image = dest / "orthophoto.png"
    h, w = cv2.imread(str(image), cv2.IMREAD_COLOR).shape[:2]
    stations = t.choice.stations
    main = stations["main"]
    x0 = (int(crop_cols[0]) + int(window[0])) / ppm
    pitch0 = {}
    for role, tiles in t.tiles.items():
        for path, pitch in tiles:
            if float(pitch) == 0.0 and role in stations:
                p = stations[role]
                pitch0[role] = (p["pano_id"], s_of((p["lat"], p["lon"]), axis), path)
    main_pitches = [pitch for _, pitch in t.tiles.get("main", [])]
    if main_pitches:
        ceiling = top_ceiling_deg(main_pitches)
    else:
        ceiling = canvas.PITCH_CAP_DEG
        print(f"[FALLBACK ALERT] street strip: {t.name} lists no main tile, its image top is checked against the pitch "
              f"cap of {canvas.PITCH_CAP_DEG:g} degrees", flush=True)
    return Product(t.name, main["pano_id"], s_of((main["lat"], main["lon"]), axis), float(r["composition"]["d_img_m"]),
                   ppm, x0, x0 + (w - 1) / ppm, w, h, str(image), str(r.get("foot_source", "")),
                   str(r.get("grade", {}).get("grade", "")), pitch0, not bool(r.get("cornice_at_canvas_top", False)),
                   ceiling)


# ------------------------------------------------------------------------------------------- the rules of the strip (pure)
def one_per_station(products):
    """Products with the same main station keep the first (same frames, same composition). ``(kept, dropped)``."""
    kept, dropped, seen = [], [], {}
    for p in products:
        if p.main in seen:
            dropped.append(dict(product=p.name, reason=f"same main station {p.main} as {seen[p.main]}"))
        else:
            seen[p.main] = p.name
            kept.append(p)
    return kept, dropped


def scale_consensus(products, tol=SCALE_TOL):
    """``(median_d, placed, dropped)``: products whose wall distance lies within ``[median / tol, median * tol]``. Each
    product left out prints a ``[FALLBACK ALERT]``: its stretch is drawn by another product or left as a gap."""
    if not products:
        return None, [], []
    median = statistics.median(p.d_img for p in products)
    placed, dropped = [], []
    for p in products:
        if median / tol <= p.d_img <= median * tol:
            placed.append(p)
        else:
            reason = f"wall {p.d_img:.2f} m against the street median {median:.2f} m: scale {p.ppm:.1f} px/m not placed"
            print(f"[FALLBACK ALERT] street strip: {p.name}: {reason}", flush=True)
            dropped.append(dict(product=p.name, reason=reason))
    return median, placed, dropped


def foot_of(record):
    """The foot distance a run record was bounded with (``depth_bound.d_foot_m`` of a registration side), or None."""
    for side in (((record.get("composition") or {}).get("registration") or {}).get("sides") or {}).values():
        d = ((side or {}).get("depth_bound") or {}).get("d_foot_m")
        if d:
            return float(d)
    return None


def street_reference(stations):
    """``(reference_m, source)`` of the street from ``[(name, d_img, d_foot or None), ...]``: the median of the foot
    distances read on the street when any, else the nearest wall distance of the street; ``(None, "none")`` when empty.

    Why a reference: on a narrow street the stereo pair of two panoramas about 10 m apart sees a wall 3 m away at a
    grazing angle and locks on far points, at about the baseline over 0.15 .. 0.6 (Rue Mazarine: 14 .. 21 m on a 3.2 m
    wall, 6 of 7 stations), so the median of the street keeps the wrong majority. The reference only has to lie below
    the lock depth over ``DEPTH_BOUND_K``: on Rue Mazarine references of 2 to 6 m all gave the wall at 3.7 .. 4.3 m
    (ours, measured). The foot comes first because the nearest plane may be an occluder (a van, a kiosk)."""
    feet = [f for _, _, f in stations if f]
    if feet:
        return float(statistics.median(feet)), "median foot distance of the street"
    walls = [d for _, d, _ in stations if d and d > 0]
    if walls:
        return float(min(walls)), "nearest wall distance of the street"
    return None, "none"


def too_deep(stations, reference_m, k):
    """Names of the stations whose wall distance lies beyond ``k`` times the street reference, among those that read
    no foot of their own. A station that read its foot is already bound by it (register.py R1 and R2), and the street
    reference must not replace a measured foot: on a square, a setback building or a widening the real wall lies
    deeper than the street reference, and forcing the reference would lose it."""
    return [n for n, d, foot in stations if reference_m and d and foot is None and d > k * reference_m]


def bound_edge_refusals(products, bounds, edge=BOUND_EDGE):
    """``(kept, dropped)``: a product composed again under a street bound (``bounds`` ``{name: bound_m}``) whose wall lies
    above ``edge`` times that bound found no wall (a plane pressed against the bound, Rue du Cherche-Midi); it is
    not placed, with a ``[FALLBACK ALERT]``."""
    kept, dropped = [], []
    for p in products:
        b = bounds.get(p.name)
        if b and p.d_img > edge * b:
            reason = (f"wall {p.d_img:.2f} m at {p.d_img / b:.2f} of the street bound {b:.2f} m: no wall found under "
                      f"the bound, not placed")
            print(f"[FALLBACK ALERT] street strip: {p.name}: {reason}", flush=True)
            dropped.append(dict(product=p.name, reason=reason))
        else:
            kept.append(p)
    return kept, dropped


def owner_runs(products, s_lo, s_hi, grid_m=GRID_M):
    """Ownership of the street axis from ``s_hi`` down to ``s_lo`` (the viewer's left to right): ``[(k or None, a, b)]``
    with ``a > b`` the ends of each run, ``k`` the index of the product that draws it (the main station nearest along
    the street among the products covering that position), None for a gap. Every position has at most one owner."""
    s = np.linspace(s_hi, s_lo, max(2, int(round((s_hi - s_lo) / grid_m)) + 1))    # exact ends: arange overshoots
    best = np.full(s.shape, np.inf)
    owner = np.full(s.shape, -1)
    for k, p in enumerate(products):
        inside = (s >= p.lo) & (s <= p.hi)
        dist = np.where(inside, np.abs(s - p.s_main), np.inf)
        better = dist < best
        owner[better], best[better] = k, dist[better]
    runs = []
    start = 0
    for i in range(1, len(s) + 1):
        if i == len(s) or owner[i] != owner[start]:
            k = int(owner[start])
            runs.append((None if k < 0 else k, float(s[start]), float(s[i - 1])))
            start = i
    return runs


def boundaries_of(intervals):
    """Building boundaries along the street: the ends of the merged buildings (``buildings.merge``) seen inside a frame (an
    end open on the frame edge is not a boundary). Not called by ``strip``, which cuts at ``wall_boundaries``."""
    out = []
    for b in buildings.merge(intervals):
        if not b["open_lo"]:
            out.append(b["lo"])
        if not b["open_hi"]:
            out.append(b["hi"])
    return sorted(out)


def snap_cuts(runs, products, bounds, snap_m=SNAP_CUT_M):
    """Move each cut between two products to the nearest building boundary within ``snap_m`` that both products cover and
    that stays between their main stations; else keep it and mark it a seam. Returns ``[(k, a, b, seam_at_b)]``, the runs in
    order, ends moved, ``seam_at_b`` True when the cut at the low end ``b`` was not snapped. Not called by ``strip``."""
    runs = [list(r) for r in runs]
    seams = [False] * len(runs)
    for i in range(len(runs) - 1):
        k1, k2 = runs[i][0], runs[i + 1][0]
        if k1 is None or k2 is None:
            continue
        p1, p2 = products[k1], products[k2]
        cut = (runs[i][2] + runs[i + 1][1]) / 2.0
        lo_ok, hi_ok = max(p1.lo, p2.lo, min(p1.s_main, p2.s_main)), min(p1.hi, p2.hi, max(p1.s_main, p2.s_main))
        cand = [b for b in bounds if abs(b - cut) <= snap_m and lo_ok <= b <= hi_ok
                and runs[i][1] > b > runs[i + 1][2]]
        if cand:
            new = min(cand, key=lambda b: abs(b - cut))
            runs[i][2], runs[i + 1][1] = new, new
        else:
            seams[i] = True
    return [(r[0], r[1], r[2], seams[i]) for i, r in enumerate(runs)]


def wall_intervals(frame, s_station, d_m, station=""):
    """Instance intervals of one pitch 0 frame, as evidence of walls; none for a silent frame. ``buildings.intervals``
    returns a silent frame's whole building mask as one interval: its ends are the ends of the mask, not walls, and in
    ``buildings.merge`` it chains the buildings it spans into one (measured on Rue de Turbigo: the walls at
    about -52.8 m and -13.7 m vanished into a 25 m building)."""
    return [] if frame.silent else buildings.intervals(frame, s_station, d_m, station)


def wall_boundaries(intervals, tol_m=BOUNDARY_CLUSTER_M):
    """Walls between buildings along the street: every end of an interval seen inside its frame (an end on the frame edge
    says only that the building goes on), ends within ``tol_m`` of the previous end grouped as one wall, placed at the
    median of the group. Returns ``[(s, n)]`` in increasing ``s``, ``n`` the number of ends that saw the wall."""
    ends = sorted([iv.lo for iv in intervals if not iv.open_lo] + [iv.hi for iv in intervals if not iv.open_hi])
    groups = []
    for e in ends:
        if groups and e - groups[-1][-1] <= tol_m:
            groups[-1].append(e)
        else:
            groups.append([e])
    return [(statistics.median(g), len(g)) for g in groups]


def building_runs(products, walls, s_lo, s_hi, log=None, share=None):
    """The street from ``s_hi`` down to ``s_lo`` cut only at the ``walls`` (defect: the image is cut by
    buildings). Each building, the stretch between two walls, goes whole to the product that covers it whole and whose
    main station is nearest its middle, the most frontal view of it; neighbouring buildings of one product form one run.
    A building that no product covers whole is split inside it by ``owner_runs`` (nearest main station), its cuts marked
    seams, with a ``[FALLBACK ALERT]``. With ``share`` (``building_share_of``), a stretch whose drawing product shows
    less than ``OPENING_SHARE`` building is an opening (a cross street) or a body set back from the wall plane: drawn as
    a gap with a ``[FALLBACK ALERT]``, since anything off the wall plane is projected differently by each fused frame and
    shows as a ghost (the corner building doubled in the cross street).
    Returns ``(runs, drawn)``: ``runs`` ``[(k, a, b, seam_at_b)]`` as ``snap_cuts``,
    ``drawn`` one record per building."""
    edges = [s_hi] + sorted((w for w in walls if s_lo + GRID_M < w < s_hi - GRID_M), reverse=True) + [s_lo]
    pieces, drawn = [], []
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2.0
        whole = [k for k, p in enumerate(products) if p.hi >= a - GRID_M and p.lo <= b + GRID_M]
        if whole:
            k = min(whole, key=lambda k: abs(products[k].s_main - mid))
            sub = [(k, a, b)]
        else:
            sub = owner_runs(products, b, a)
            msg = (f"[FALLBACK ALERT] street strip: no product covers the building {a:.2f} .. {b:.2f} m whole, it is cut "
                   f"inside by the nearest main station into {len(sub)} pieces, marked seams")
            print(msg, flush=True)
            if log is not None:
                log.append(msg)
        on_wall = None
        if share is not None and len(sub) == 1 and sub[0][0] is not None:
            on_wall = share(sub[0][0], a, b)
            if on_wall < OPENING_SHARE:
                msg = (f"[FALLBACK ALERT] street strip: {a:.2f} .. {b:.2f} m is {on_wall:.2f} building in "
                       f"{products[sub[0][0]].name}, below {OPENING_SHARE}: an opening or a set back body, not a facade "
                       f"on the wall plane; drawn as a gap")
                print(msg, flush=True)
                if log is not None:
                    log.append(msg)
                sub = [(None, a, b)]
        for j, (k, a1, b1) in enumerate(sub):
            seam = j < len(sub) - 1
            last = pieces[-1] if pieces else None
            if last is not None and last[0] == k and not last[3]:
                last[2], last[3] = b1, seam
            else:
                pieces.append([k, a1, b1, seam])
        drawn.append(dict(s_from=round(a, 2), s_to=round(b, 2), width_m=round(a - b, 2), whole=bool(whole),
                          building_share=None if on_wall is None else round(on_wall, 3),
                          drawn_by=[None if k is None else products[k].name for k, *_ in sub]))
    return [tuple(p) for p in pieces], drawn


def vertical_offset_m(pa, pb, s_hi, s_lo, ppm, band_m=ALIGN_BAND_M, search_m=ALIGN_SEARCH_M):
    """How much higher (negative: lower) the wall stands in ``pb`` than in ``pa``, both stood on their bottom rows, on the
    street stretch ``s_hi`` .. ``s_lo`` both cover: rows ``band_m`` above the bottom compared as vertical gradients
    (horizontal edges: cornices, balcony rails, window heads), ``pb`` moved by up to ``search_m``; the move with the
    highest normalised cross correlation. Returns ``(shift_m, ncc)``, ``(None, None)`` when the stretch is too small."""
    def strip_of(p):
        img = cv2.imread(p.image, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        k = ppm / p.ppm
        img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
        j0, j1 = max(0, round(p.col_of(s_hi) * k)), min(img.shape[1], round(p.col_of(s_lo) * k))
        if j1 - j0 < 3:                         # the shared stretch falls outside this image (Rue des Martyrs,
            return np.zeros((img.shape[0], 0), np.float32)  # cv2.Sobel on an empty slice); no move then
        return np.abs(cv2.Sobel(img[:, j0:j1], cv2.CV_32F, 0, 1, ksize=3))
    ga, gb = strip_of(pa), strip_of(pb)
    w = min(ga.shape[1], gb.shape[1])
    lo_px, hi_px, reach = round(band_m[0] * ppm), round(band_m[1] * ppm), round(search_m * ppm)
    if w < 20 or min(ga.shape[0], gb.shape[0]) < hi_px + reach:
        return None, None
    ref = ga[ga.shape[0] - hi_px:ga.shape[0] - lo_px, :w]
    best = (-2.0, None)
    for sh in range(-reach, reach + 1):
        r1 = gb.shape[0] - lo_px + sh
        r0 = r1 - (hi_px - lo_px)
        if r0 < 0 or r1 > gb.shape[0]:
            continue
        x, y = ref - ref.mean(), gb[r0:r1, :w] - gb[r0:r1, :w].mean()
        v = float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))
        if v > best[0]:
            best = (v, sh)
    return (None, None) if best[1] is None else (-best[1] / ppm, best[0])


def align_feet(runs, products, ppm, log=None, half_m=ALIGN_HALF_M):
    """A drawn product whose foot row was not read (``foot_source`` not ``footline``) is moved so that its wall meets the
    wall of a neighbouring run whose foot row was read, measured by ``vertical_offset_m`` on the stretch both cover
    around their cut (at most ``half_m`` each side). Kept only with a correlation of at least ``ALIGN_NCC``; every move
    is printed with a ``[FALLBACK ALERT]``. Products with a read foot row are never moved. Returns the moves."""
    moves = []
    drawn = [r for r in runs if r[0] is not None]
    for i, (k, a, b, _) in enumerate(drawn):
        p = products[k]
        if p.foot_source == "footline":
            continue
        for j in (i - 1, i + 1):
            if not 0 <= j < len(drawn) or products[drawn[j][0]].foot_source != "footline":
                continue
            q = products[drawn[j][0]]
            cut = b if j > i else a
            hi, lo = min(cut + half_m, p.hi, q.hi), max(cut - half_m, p.lo, q.lo)
            shift, ncc = vertical_offset_m(q, p, hi, lo, ppm)
            if shift is None or ncc < ALIGN_NCC:
                continue
            p.foot_shift_m = shift
            msg = (f"[FALLBACK ALERT] street strip: {p.name} has no read foot row, its wall stands {shift:+.2f} m against "
                   f"{q.name} (correlation {ncc:.2f}); {abs(shift):.2f} m {'dropped from' if shift > 0 else 'added to'} "
                   f"its bottom")
            print(msg, flush=True)
            if log is not None:
                log.append(msg)
            moves.append(dict(product=p.name, against=q.name, shift_m=round(shift, 2), ncc=round(ncc, 3)))
            break
    return moves


def trim_end_gaps(runs):
    """The runs without the gaps at the two ends of the strip (nothing on the wall plane there), and the trimmed ends."""
    runs = list(runs)
    cut = []
    while runs and runs[0][0] is None:
        cut.append(runs.pop(0))
    while runs and runs[-1][0] is None:
        cut.append(runs.pop())
    return runs, [dict(s_from=round(a, 2), s_to=round(b, 2)) for _, a, b, _ in cut]


def building_share_of(products, limit_m=None):
    """``share(k, a, b)``: the share of building pixels (``product.npz`` ``building``) of product ``k`` on the street
    stretch ``a`` .. ``b``, rows from the foot row up to ``limit_m`` metres (the whole image when None), so that every
    product is measured on the same height whatever sky its window kept."""
    cache = {}

    def share(k, a, b):
        p = products[k]
        if k not in cache:
            with np.load(Path(p.image).parent / "product.npz") as z:
                cache[k] = z["building"]
        mask = cache[k]
        rows = mask.shape[0] if limit_m is None else min(mask.shape[0], int(round(limit_m * p.ppm)))
        j0 = max(0, int(round((p.s_main - a - p.x0_m) * p.ppm)))
        j1 = min(mask.shape[1], int(round((p.s_main - b - p.x0_m) * p.ppm)))
        return float(mask[mask.shape[0] - rows:, j0:j1].mean()) if j1 > j0 else 0.0
    return share


def buildings_drawn(bounds_intervals, runs, products):
    """Each merged building and the product that draws it: the owner of its middle. ``split`` is True when a cut of the
    strip falls inside the building by more than ``SNAP_CUT_M`` / 2 from either end. Not called by ``strip``."""
    out = []
    cuts = [r[2] for r in runs[:-1]]
    for j, b in enumerate(buildings.merge(bounds_intervals)):
        mid = (b["lo"] + b["hi"]) / 2.0
        owner = next((r[0] for r in runs if r[1] >= mid >= r[2]), None)
        split = any(b["lo"] + SNAP_CUT_M / 2.0 < c < b["hi"] - SNAP_CUT_M / 2.0 for c in cuts)
        out.append(dict(building=j, lo=round(b["lo"], 2), hi=round(b["hi"], 2), closed=b["closed"], seen=b["seen"],
                        drawn_by=None if owner is None else products[owner].name, split=split))
    return out


# ----------------------------------------------------------------------------------------------------------------- image
def top_at_ceiling(p):
    """True when the top of the product's image reaches ``p.ceiling_deg`` minus ``CAP_MARGIN_DEG``, the top of its
    highest main tile, seen from its camera: the window was cut by the frame, so its top is not a roofline that was
    seen. Elevation of the top over the camera ``atan((H - h) / d_img)``, ``H`` the image height above the foot row,
    ``h`` the camera height above it (``config.CAMERA_HEIGHT_M``, the height the foot row falls back on). An error of
    1 m in ``h`` moves the elevation by about 0.4 degree near 80 degrees at 4 m from the wall, by 0.02 near 85 at
    18 m: on a narrow street a product right at its ceiling can fall on either side."""
    if not p.d_img or p.d_img <= 0:
        return False
    rise = p.height_px / p.ppm - config.CAMERA_HEIGHT_M
    return math.degrees(math.atan2(rise, p.d_img)) >= p.ceiling_deg - CAP_MARGIN_DEG


def height_limit_m(products, log=None):
    """Tallest image, in metres above the foot row, among the products whose roofline was seen; ``None`` when none was.
    A roofline is not seen when the cornice is the top row of the window (``cornice_at_canvas_top``: an image of sky
    above an unseen roofline, measured: 68 m tall on three of fourteen products of one street) or when the
    window top lies at the top of its highest tile (``top_at_ceiling``). The second case: under a row of street trees
    no column is clean, ``extent.cornice_row`` takes the median over every column and a stray building pixel in the
    canopy carries the window up to the frame (Rue de Trudaine, one station: a 206.9 m image whose top lies at
    85.1 degrees from 17.7 m under a ceiling of 85, its cornice counted as found; it set the limit of the whole strip
    at 207 m of trees and sky). Such a product is cut at the limit like one without a cornice, and says so with a
    ``[FALLBACK ALERT]``. No height threshold is set: a building taller than its neighbours keeps its height while its
    top is seen. The limit also decides which share of each slice is building (``building_share_of``), so it can move
    runs and gaps; on four streets it moved none. When no product has a roofline seen nothing is cut
    and the strip is drawn at the heights of its images, with a ``[FALLBACK ALERT]`` naming every product."""
    seen = {p.name: p.cornice_found and not top_at_ceiling(p) for p in products}
    found = [p.height_px / p.ppm for p in products if seen[p.name]]
    if not found:
        if products:
            msg = (f"[FALLBACK ALERT] street strip: no product has its roofline seen ({', '.join(p.name for p in products)}),"
                   f" nothing is cut, the strip keeps the heights of its images")
            print(msg, flush=True)
            if log is not None:
                log.append(msg)
        return None
    limit = max(found)
    for p in products:
        height = p.height_px / p.ppm
        if seen[p.name] or height <= limit:
            continue
        why = ("found no cornice" if not p.cornice_found
               else f"has its top at the top of its highest tile ({p.ceiling_deg:g} degrees), its roofline was not seen")
        msg = (f"[FALLBACK ALERT] street strip: {p.name} {why}, its {height:.1f} m image is cut at {limit:.1f} m, the "
               f"tallest product whose roofline was seen")
        print(msg, flush=True)
        if log is not None:
            log.append(msg)
    return limit


LABEL_ROW_PX = 32        # one line of product names under the strip: text 0.9 high in cv2 Hershey simplex, about 22 px, plus
                         # a gap; a name wider than its run moves down a line (label_rows). Layout only. Ours


def label_rows(labels, gap_px=12):
    """Line of each label under the strip, from ``[(x, width_px), ...]`` in strip order: the first line on which the
    label starts ``gap_px`` or more after the end of the last label already there. A run narrower than its name (Rue
    de Trudaine: a 1 m run at 0 m and four names in 25 m) no longer prints its name over its neighbour's."""
    ends, rows = [], []
    for x, width in labels:
        row = next((r for r, end in enumerate(ends) if x >= end + gap_px), len(ends))
        if row == len(ends):
            ends.append(0)
        ends[row] = x + width
        rows.append(row)
    return rows


def render(runs, products, ppm, out_png, annotated_png, limit_m=None):
    """The strip: each run cut from its product, resampled to ``ppm``, stood on the bottom row; gaps light grey. The
    annotated copy adds a metre scale, the product names and every cut dashed in red,
    a seam thicker."""
    slices, heights = [], []
    for k, a, b, seam in runs:
        width = max(1, int(round((a - b) * ppm)))
        if k is None:
            slices.append((None, width, a, b, seam))
            continue
        p = products[k]
        img = cv2.imread(p.image, cv2.IMREAD_COLOR)
        c0, c1 = p.col_of(a), p.col_of(b)
        i0, i1 = max(0, int(math.floor(c0))), min(p.width_px, int(math.ceil(c1)) + 1)
        cut = img[:, i0:i1]
        drop = int(round(p.foot_shift_m * p.ppm))
        if drop > 0:
            cut = cut[:cut.shape[0] - drop]
        elif drop < 0:
            cut = np.concatenate([cut, np.full((-drop, cut.shape[1], 3), GAP_BGR, np.uint8)])
        if limit_m is not None:
            cut = cut[max(0, cut.shape[0] - int(round(limit_m * p.ppm))):]   # rows above the limit dropped, foot kept
        height = max(1, int(round(cut.shape[0] * ppm / p.ppm)))
        piece = cv2.resize(cut, (width, height), interpolation=cv2.INTER_AREA if ppm < p.ppm else cv2.INTER_LINEAR)
        slices.append((piece, width, a, b, seam))
        heights.append(height)
    top = max(heights) if heights else 100
    total = sum(w for _, w, *_ in slices)
    canvas = np.full((top, total, 3), 255, np.uint8)
    x = 0
    spans = []
    for piece, width, a, b, seam in slices:
        if piece is None:
            canvas[:, x:x + width] = GAP_BGR
        else:
            canvas[top - piece.shape[0]:, x:x + width] = piece
        spans.append((x, width, a, b, seam))
        x += width
    cv2.imwrite(str(out_png), canvas)

    rows = label_rows([(x0 + 6, cv2.getTextSize("gap" if k is None else products[k].name, cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                                2)[0][0]) for (x0, *_s), (k, *_r) in zip(spans, runs)])
    band = 110 + LABEL_ROW_PX * (max(rows) + 1 if rows else 1)
    ann = np.full((top + band, total, 3), 255, np.uint8)
    ann[:top] = canvas
    s0 = runs[0][1] if runs else 0.0
    for m in range(0, int((s0 - (runs[-1][2] if runs else 0.0))) + 1, 5):
        xx = int(round(m * ppm))
        cv2.line(ann, (xx, top), (xx, top + (20 if m % 10 == 0 else 10)), (0, 0, 0), 2)
        if m % 10 == 0:
            cv2.putText(ann, f"{m} m", (xx + 4, top + 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    for (x0, width, a, b, seam), (k, *_rest), row in zip(spans, runs, rows):
        label = "gap" if k is None else products[k].name
        cv2.putText(ann, label, (x0 + 6, top + 90 + LABEL_ROW_PX * row), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        cv2.line(ann, (x0, top), (x0, top + band), (120, 120, 120), 1)
        if x0 + width < total:                     # every cut between two slices, dashed red over the image;
            for y in range(0, top, 24):            # a seam (cut inside a building) drawn thicker
                cv2.line(ann, (x0 + width - 1, y), (x0 + width - 1, min(top, y + 12)), SEAM_BGR, 5 if seam else 3)
    cv2.imwrite(str(annotated_png), ann)
    return canvas.shape


# ------------------------------------------------------------------------------------------------------------------ strip
def strip(targets, out_dir, axis, reader, log=None, bounds=None, reference=None):
    """The strip of the composed targets: ``strip.png``, ``strip_annotated.png`` and ``strip.json`` in ``out_dir``.
    ``bounds`` ``{name: bound_m}``: the stations composed again under the street bound (``bound_edge_refusals``);
    ``reference``: the street reference record, written to ``strip.json``."""
    out_dir = Path(out_dir)
    products = [p for p in (product_of(t, out_dir, axis) for t in targets) if p is not None]
    products, dup = one_per_station(products)
    products, at_bound = bound_edge_refusals(products, bounds or {})
    weak = len(products) < MIN_CONSENSUS
    if weak and products:
        msg = (f"[FALLBACK ALERT] street strip: {len(products)} station(s) only, below {MIN_CONSENSUS}: the scale check "
               f"cannot outvote a wrong wall distance")
        print(msg, flush=True)
        if log is not None:
            log.append(msg)
    median, placed, outliers = scale_consensus(products)
    record = dict(products=[p.name for p in products], duplicates=dup, scale_outliers=at_bound + outliers,
                  median_wall_m=median, street_reference=reference, consensus_weak=weak)
    if not placed:
        record["status"] = "NO_PRODUCT"
        (out_dir / "strip.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        return record
    intervals, seen = [], set()
    for p in placed:
        for role, (pano, s_station, path) in p.pitch0.items():
            if path not in seen:                    # a neighbour frame shared by two products counts once
                seen.add(path)
                intervals += wall_intervals(reader.read(path, 0.0), s_station, median, pano)
    walls = wall_boundaries(intervals)
    bounds = [s for s, _ in walls]
    ppm = statistics.median(p.ppm for p in placed)
    limit = height_limit_m(placed, log)
    runs, drawn = building_runs(placed, bounds, min(p.lo for p in placed), max(p.hi for p in placed), log,
                                building_share_of(placed, limit))
    runs, trimmed = trim_end_gaps(runs)
    if not runs:
        # Every run was a gap (Rue de Trudaine, two stations left, the only building at 0.19 share): there is
        # no facade to draw, and an empty canvas is not a strip.
        msg = "[FALLBACK ALERT] street strip: no run of facade on the wall plane is left to draw, no strip written"
        print(msg, flush=True)
        if log is not None:
            log.append(msg)
        record.update(status="NO_FACADE", trimmed_end_gaps=trimmed)
        (out_dir / "strip.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        return record
    moves = align_feet(runs, placed, ppm, log)
    shape = render(runs, placed, ppm, out_dir / "strip.png", out_dir / "strip_annotated.png", limit)
    record["height_limit_m"] = None if limit is None else round(limit, 2)
    record["trimmed_end_gaps"], record["foot_moves"] = trimmed, moves
    record["cut_at_limit"] = [p.name for p in placed if limit is not None and p.height_px / p.ppm > limit]
    record.update(status="OK", ppm=round(ppm, 2), size_px=[int(shape[1]), int(shape[0])],
                  placed=[dict(product=p.name, main=p.main, s_main=round(p.s_main, 2), wall_m=round(p.d_img, 2),
                               ppm=round(p.ppm, 2), covers=[round(p.hi, 2), round(p.lo, 2)], grade=p.grade,
                               foot_source=p.foot_source) for p in placed],
                  slices=[dict(product=None if k is None else placed[k].name, s_from=round(a, 2), s_to=round(b, 2),
                               width_m=round(a - b, 2), seam_at_end=bool(seam)) for k, a, b, seam in runs],
                  boundaries=[dict(s=round(s, 2), ends=n) for s, n in walls],
                  buildings=drawn)
    (out_dir / "strip.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def second_pass(targets, out_dir, reader, workers):
    """Street wall bound, stage 1 of the scale rule: the street reference (``street_reference``) from the composed
    stations; every station deeper than ``DEPTH_BOUND_K`` times it is composed again with the reference as its depth
    bound (``Target.d_foot_street``, register.py R1 and R2). Stage 2 is ``strip``: ``bound_edge_refusals`` then the
    median of ``scale_consensus``. Returns ``(bounds {name: bound_m}, reference record)``."""
    from ..orthophoto.register import DEPTH_BOUND_K

    stations = []
    for t in targets:
        f = Path(out_dir) / t.name / "run_record.json"
        if t.status == "OK" and f.exists():
            r = json.loads(f.read_text(encoding="utf-8"))
            d = (r.get("composition") or {}).get("d_img_m")
            if d:
                stations.append((t.name, float(d), foot_of(r)))
    ref, source = street_reference(stations)
    deep = too_deep(stations, ref, DEPTH_BOUND_K)
    reference = dict(reference_m=None if ref is None else round(ref, 3), source=source, k=DEPTH_BOUND_K,
                     composed_again=deep, first_wall_m={n: round(d, 2) for n, d, _ in stations if n in deep})
    if not deep:
        return {}, reference
    print(f"[FALLBACK ALERT] street bound: {len(deep)} station(s) beyond {DEPTH_BOUND_K} x the street reference "
          f"{ref:.2f} m ({source}), composed again under it: {', '.join(deep)}", flush=True)
    again = [t for t in targets if t.name in deep]
    for t in again:
        t.status, t.reason, t.d_foot_street = "PENDING", "", ref
    batch.compose_group(again, reader, out_dir, workers)
    return {n: DEPTH_BOUND_K * ref for n in deep}, reference


# -------------------------------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    """``python -m ofs3 street ...``: see the module docstring. With neither ``--owned-data`` nor ``--buy``
    it prints the stations and the estimate and buys nothing."""
    from ..acquisition import http, metadata

    ap = argparse.ArgumentParser(prog="ofs3 street", description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="a", required=True, help="first end of the street, lat,lon")
    ap.add_argument("--to", dest="b", required=True, help="second end of the street, lat,lon")
    ap.add_argument("--side", choices=("left", "right"), required=True, help="side of the street, travelling from --from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--length-m", type=float, help="longest piece of street from --from towards --to, in metres")
    ap.add_argument("--step-m", type=float, default=STEP_M)
    ap.add_argument("--cache", help="frame answers cache, default <out>/cache")
    ap.add_argument("--owned-data", help="compose from the frames of this acquisition data dir, nothing bought")
    ap.add_argument("--buy", action="store_true")
    ap.add_argument("--cap-frames", type=int)
    ap.add_argument("--data-dir")
    ap.add_argument("--workers", type=int, default=batch.COMPOSE_WORKERS)
    ap.add_argument("--view-rule", choices=config.VIEW_RULES, default=config.VIEW_RULE_DEFAULT)
    args = ap.parse_args(argv)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if args.buy and not args.data_dir:
        ap.error("--buy needs --data-dir")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache or out / "cache")
    session = http.make_session()
    key = http.cli_api_key()
    lookup = sd.LookupMemo(lambda la, lo, r: metadata.lookup(la, lo, r, session, api_key=key))
    log = []
    a = parse_point(args.a)
    b = end_within(a, parse_point(args.b), args.length_m)
    heading = side_heading(a, b, args.side)
    axis = street_axis(a, heading)
    rows = snap(lookup, points_on(a, b, args.step_m), log)
    stations, pass_date, refused = stations_of(rows, axis)
    owned = None
    if args.owned_data:
        owned_index(args.owned_data, out / "owned_index.json")
        owned = sources.Owned.from_index(out / "owned_index.json")
    targets = targets_of(stations, heading, axis)
    targets, dropped = one_per_main(targets, lookup, owned.panoramas if owned else (), log)
    plan = sources.budget(len(targets))
    network = dict(start=a, end=b, side=args.side, heading_deg=round(heading, 2), step_m=args.step_m, points=rows,
                   pass_date=pass_date, stations=stations, refused=refused, duplicates_before_purchase=dropped,
                   targets=[dict(name=t.name, point=t.point) for t in targets], estimate=plan)
    (out / "network.json").write_text(json.dumps(network, indent=1, default=str), encoding="utf-8")
    print(f"{len(rows)} points, {len(stations)} stations of pass {pass_date}, {len(targets)} compositions after "
          f"{len(dropped)} duplicate mains; {plan['frames_low']} to {plan['frames_high']} frames, {plan['usd_low']} to "
          f"{plan['usd_high']} USD if none is owned", flush=True)

    if owned is not None:
        models = pipeline.load()
        batch.run_owned(targets, lookup, owned, cache, out, models=models, workers=args.workers, view_rule=args.view_rule)
    elif args.buy:
        view = batch.view_probe_ready()
        c1 = batch.view_rule_ready(args.view_rule)
        # The ceiling follows from the piece of street: the high estimate of its stations, unless one is given.
        cap = plan["frames_high"] if args.cap_frames is None else args.cap_frames
        paid = sources.Paid(http.get_data_dir(args.data_dir), session, key, cap)
        models = pipeline.load()
        batch.run_paid(targets, lookup, paid, cache, out, models=models, workers=args.workers, view=view, c1=c1,
                       view_rule=args.view_rule)
    else:
        print("nothing bought: pass --owned-data DIR, or --buy --data-dir DIR", flush=True)
        return 0
    for t in targets:
        print(f"{t.name}: {t.status} {t.reason}".rstrip(), flush=True)
    reader = frames_module.Reader(cache, models)
    bounds, reference = second_pass(targets, out, reader, args.workers)
    record = strip(targets, out, axis, reader, log, bounds, reference)
    print("[strip]", json.dumps({k: record.get(k) for k in ("status", "ppm", "size_px", "duplicates", "scale_outliers")}),
          flush=True)
    return 0
