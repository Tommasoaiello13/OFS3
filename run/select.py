"""Stations and heading of one target from free panorama metadata: no register, no footprint, no distance to the wall.

The heading is the normal of the street on the target's side, ``geometry.street_direction``. The neighbours follow the
rule that selected the stations of the 28 case dataset, with one change: along street and across street coordinates come
from the measured bearing, not from a registered wall. ``plus_t`` is the viewer's left, as in the stored plans.

The start of ``estimate`` is a panorama, never the target itself: the estimate depends on its start point, and a panorama
is the point it was measured from. The nearest panorama to a facade point is often a user photo or another capture pass,
so the candidates are the car panoramas around it, by capture pass, newest first (a pass with owned frames goes before
any other, it costs nothing), and a refused estimate tries the next start, then the next pass.

What it does not do: move a station on the strength of an image (``run/batch.py`` does, with ``next_out``), or buy.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .. import config
from ..geometry import geodesy, street_direction as sd
from .decisions import note

ADMIT_RADIUS_M = 30             # admission radius of the panorama at the target, as the dataset survey
QUERY_STEPS_M = (-16.0, -12.0, -8.0, -4.0, 4.0, 8.0, 12.0, 16.0)    # query walk along the street, as the dataset survey
OUTER_STEPS_M = (-28.0, -24.0, -20.0, 20.0, 24.0, 28.0)   # further queries for a moved neighbour. Ours, unsourced
SNAP_M = config.STREET_SNAP_M                   # radius of each query of the walk, as the dataset survey (value and source: config.py)
# Second radius of a walk point, queried only when the SNAP_M answer is ZERO_RESULTS (value and measurement: config.py).
# A point that answers at SNAP_M keeps that answer, so a walk with no empty point is unchanged.
WALK_FALLBACK_M = config.STREET_WALK_FALLBACK_M
SAME_LANE_M = 1.5               # lane tolerance of the neighbour rule, as the dataset survey
MIN_DS_M, MAX_DS_M = 2.0, 15.0  # along street distance of a neighbour, as the dataset survey
MAX_MOVED_DS_M = 30.0           # furthest a moved neighbour may stand from the main station. Ours, unsourced
WORKERS = 8                     # metadata threads; the calls are free and IO bound
OWNED_RADIUS_M = 60             # owned panoramas this close to the target join the candidates. Ours, unsourced
MAX_STARTS = 4                  # start panoramas tried per capture pass for the street estimate. Ours, unsourced


def is_car_pano(pano_id):
    """A camera car panorama: a 22 character id. User uploads carry ``CAoS`` ids or are longer."""
    return isinstance(pano_id, str) and len(pano_id) == 22 and not pano_id.startswith("CAoS")


def axes(heading_deg):
    """Unit vectors (east, north): ``t`` along the street to the viewer's left, ``n`` from the street to the facade."""
    h = math.radians(heading_deg)
    return (-math.cos(h), math.sin(h)), (math.sin(h), math.cos(h))


def station_coords(point, plane, t, n):
    """``(s, d)`` of ``(lat, lon)`` in metres: along ``t`` and along ``n``, from the origin of ``plane``."""
    east, north = plane.to_en(point[0], point[1])
    return east * t[0] + north * t[1], east * n[0] + north * n[1]


def _query_point(lookup, point):
    """``[(radius, answer), ...]`` of one walk point: SNAP_M, then WALK_FALLBACK_M only after a ZERO_RESULTS."""
    tried = [(SNAP_M, lookup(point[0], point[1], SNAP_M))]
    if tried[0][1].get("status") == "ZERO_RESULTS":
        tried.append((WALK_FALLBACK_M, lookup(point[0], point[1], WALK_FALLBACK_M)))
    return tried


def walk(lookup, origin, plane, t, steps, log=None, around=None):
    """Distinct OK answers of the metadata queries at ``steps`` metres along ``t`` from ``origin`` ``(east, north)``.
    Each query is a ``walk query`` line of ``log`` (offset, radius, status, panorama); ``around`` names the panorama the
    walk starts from."""
    points = [plane.to_latlon(origin[0] + q * t[0], origin[1] + q * t[1]) for q in steps]
    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(lambda p: _query_point(lookup, p), points))
    found = {}
    for q, tried in zip(steps, answers):
        for radius, a in tried:
            if log is not None:
                note(log, "walk query", a.get("pano_id"), "metadata", radius, offset_m=q, status=a.get("status"),
                     around=around, date=a.get("date"))
            if a.get("status") == "OK" and a.get("pano_id"):
                found.setdefault(a["pano_id"], a)
            elif a.get("status") != "ZERO_RESULTS":
                raise sd.TransportFailure(f"walk: {a.get('status')} {a.get('detail') or ''}".rstrip(), a.get("status"))
    return list(found.values())


def pick_neighbours(main, pool):
    """``{role: panorama}``. Same capture date, a car panorama, 2 to 15 m along the street, same lane when one exists,
    else the nearest lane. ``main`` and each item of ``pool`` carry ``pano_id``, ``date``, ``s_m``, ``d_m``."""
    pool = [p for p in pool if p["pano_id"] != main["pano_id"] and p.get("date") == main.get("date")
            and is_car_pano(p["pano_id"])]
    picks = {}
    for sign, side in ((+1, "plus_t"), (-1, "minus_t")):
        cand = [p for p in pool if MIN_DS_M <= sign * (p["s_m"] - main["s_m"]) <= MAX_DS_M]
        lane = [p for p in cand if abs(p["d_m"] - main["d_m"]) <= SAME_LANE_M]
        if lane:
            picks[side] = dict(min(lane, key=lambda p: abs(p["s_m"] - main["s_m"])), lane="SAME LANE")
        elif cand:
            picks[side] = dict(min(cand, key=lambda p: (abs(p["d_m"] - main["d_m"]), abs(p["s_m"] - main["s_m"]))),
                               lane="OTHER LANE")
    return picks


def next_out(main, current, role, pool, reach_m=None):
    """The next panorama beyond ``current`` on the side of ``role`` (a near role, ``plus_t`` or ``minus_t``), same date,
    same lane rule; None when the street gives none within ``MAX_MOVED_DS_M`` of the main station. ``reach_m``: bound
    the search from ``current`` instead, at most ``reach_m`` beyond it; used from the tip of a chain of stations beyond
    a neighbour, where the main bound dropped the second station beyond (on one stored street the first one stood
    21.7 m from the main, the next about 10 m further)."""
    sign = 1 if role == "plus_t" else -1

    def within(p):
        if reach_m is None:
            return abs(p["s_m"] - main["s_m"]) <= MAX_MOVED_DS_M
        return sign * (p["s_m"] - current["s_m"]) <= reach_m

    cand = [p for p in pool if p.get("date") == main.get("date") and is_car_pano(p["pano_id"])
            and sign * (p["s_m"] - current["s_m"]) >= MIN_DS_M and within(p)]
    lane = [p for p in cand if abs(p["d_m"] - main["d_m"]) <= SAME_LANE_M]
    return min(lane or cand, key=lambda p: abs(p["s_m"] - current["s_m"]), default=None)


@dataclass
class Choice:
    """``status`` OK or the refusal word; ``stations`` ``{role: panorama}``, ``main`` first; ``pool`` every panorama seen."""
    status: str
    reason: str = ""
    heading_deg: float = None
    bearing_deg: float = None
    stations: dict = field(default_factory=dict)
    pool: list = field(default_factory=list)
    s_target_m: float = None
    origin: tuple = None


def _refuse(log, word, reason):
    note(log, "select", word, "run.select", reason=reason)
    return Choice(word, reason)


def candidates(lookup, first, target, owned):
    """Capture passes around the target: a list of lists of car panoramas, one list per date, nearest to the target
    first. Passes holding an owned panorama come first, then newest first. ``owned``: panoramas with their position."""
    around, _, status = sd.probe(lookup, first["lat"], first["lon"])
    if status:
        raise sd.TransportFailure(f"probe: {status}", status)

    def gap(p):
        return geodesy.distance_between_m(target[0], target[1], p["lat"], p["lon"])

    near = [p for p in owned if gap(p) <= OWNED_RADIUS_M]
    found = {p["pano_id"]: p for p in [first] + around + near if is_car_pano(p.get("pano_id"))}
    ordered = sorted({p.get("date") for p in found.values()}, key=str, reverse=True)
    owned_dates = {p.get("date") for p in near}
    ordered.sort(key=lambda d: d not in owned_dates)     # stable: owned passes first, newest first inside each group
    return [sorted((p for p in found.values() if p.get("date") == d), key=gap) for d in ordered]


def heading_of(lookup, passes, target, log):
    """The first MEASURED street estimate over the starts of each pass: ``(pass, start, result, input)``, or ``None``."""
    for group in passes:
        for start in group[:MAX_STARTS]:
            if geodesy.distance_between_m(target[0], target[1], start["lat"], start["lon"]) < 0.01:
                continue
            result = sd.estimate(lookup, start["lat"], start["lon"])
            inputs = sd.heading_inputs(result, camera=(start["lat"], start["lon"]), target=target)
            if inputs:
                return group, start, result, inputs[0]
            note(log, "street estimate", result.verdict, "street_direction", result.fit_residual_m, reason=result.reason,
                 start=start["pano_id"], date=start.get("date"))
    return None


def choose(lookup, target, log, owned=()):
    """Stations and heading of ``target`` ``(lat, lon)``. ``lookup(lat, lon, radius_m)`` is the free metadata call.
    ``owned``: panoramas already bought, each with ``pano_id``, ``lat``, ``lon``, ``date``; empty on a first run.

    No start measured: refuses, no heading is invented. Raises ``street_direction.TransportFailure`` on a transport
    error, so a failed network is not read as an empty street."""
    first = lookup(target[0], target[1], ADMIT_RADIUS_M)
    if first.get("status") == "ZERO_RESULTS":
        return _refuse(log, "NO_PANORAMA", f"no panorama within {ADMIT_RADIUS_M} m of the target")
    if first.get("status") != "OK":
        raise sd.TransportFailure(f"first lookup: {first.get('status')} {first.get('detail') or ''}".rstrip(),
                                  first.get("status"))   # the detail says which answer it was: Google's own status,
                                                         # a body that is not JSON, or a status Google does not list
    passes = candidates(lookup, first, target, owned)
    note(log, "capture passes", [g[0].get("date") for g in passes], "metadata probe", len(passes),
         first=first["pano_id"], first_is_car=is_car_pano(first["pano_id"]))
    if not passes:
        return _refuse(log, "NOT_CAR", "no car panorama around the target")
    found = heading_of(lookup, passes, target, log)
    if found is None:
        return _refuse(log, "STREET_UNMEASURED", "no start of any capture pass measured the street")
    group, start, direction, item = found
    heading = item["base_heading_deg"]
    note(log, "heading", round(heading, 2), "street_direction", direction.fit_residual_m,
         bearing_deg=direction.bearing_deg, verdict=direction.verdict, panoramas=direction.n_panoramas,
         start=start["pano_id"], same_drive=direction.n_same_drive,
         street_to_target_deg=item["caller"]["street_to_target_deg"])

    t, n = axes(heading)
    camera = (start["lat"], start["lon"])
    plane = geodesy.LocalPlane(*camera)

    def place(a):
        s, d = station_coords((a["lat"], a["lon"]), plane, t, n)
        return dict(a, s_m=s, d_m=d)

    s_target = station_coords(target, plane, t, n)[0]
    seen = {p["pano_id"]: place(p) for p in group}
    for p in owned:
        if geodesy.distance_between_m(target[0], target[1], p["lat"], p["lon"]) <= OWNED_RADIUS_M:
            seen.setdefault(p["pano_id"], place(p))
    for a in walk(lookup, (0.0, 0.0), plane, t, QUERY_STEPS_M, log, start["pano_id"]):
        seen.setdefault(a["pano_id"], place(a))
    same = [p for p in seen.values() if p.get("date") == start.get("date") and is_car_pano(p["pano_id"])]
    main = min(same, key=lambda p: abs(p["s_m"] - s_target))
    note(log, "main station", main["pano_id"], "nearest along the street to the target",
         round(abs(main["s_m"] - s_target), 2), date=main.get("date"))
    if main["pano_id"] != start["pano_id"]:
        for a in walk(lookup, plane.to_en(main["lat"], main["lon"]), plane, t, QUERY_STEPS_M, log, main["pano_id"]):
            seen.setdefault(a["pano_id"], place(a))

    picks = pick_neighbours(main, list(seen.values()))
    for role in ("plus_t", "minus_t"):
        p = picks.get(role)
        note(log, role, p and p["pano_id"], "neighbour rule", p and round(p["s_m"] - main["s_m"], 2),
             lane=p and p["lane"], dd_m=p and round(p["d_m"] - main["d_m"], 2), date=main.get("date"))
    return Choice("OK", heading_deg=heading, bearing_deg=direction.bearing_deg, stations=dict(main=main, **picks),
                  pool=list(seen.values()), s_target_m=s_target, origin=camera)


def extend_pool(lookup, choice, log=None, around=None):
    """Add the panoramas of the outer queries to ``choice.pool``, for a neighbour that has to move out. ``around``: a
    panorama to walk around instead of the main station, with the neighbour steps ``QUERY_STEPS_M``; used beyond the
    tip of a chain of stations."""
    plane = geodesy.LocalPlane(*choice.origin)
    t, n = axes(choice.heading_deg)
    centre = choice.stations["main"] if around is None else around
    steps = OUTER_STEPS_M if around is None else QUERY_STEPS_M
    known = {p["pano_id"] for p in choice.pool}
    for a in walk(lookup, plane.to_en(centre["lat"], centre["lon"]), plane, t, steps, log, centre["pano_id"]):
        if a["pano_id"] not in known:
            s, d = station_coords((a["lat"], a["lon"]), plane, t, n)
            choice.pool.append(dict(a, s_m=s, d_m=d))
