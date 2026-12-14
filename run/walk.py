"""A street or a zone to the panoramas that face it, from free metadata alone: no road network, no footprint.

A lattice of metadata queries over the area gives the panoramas. Each is given the street bearing of
``geometry.street_direction``; a panorama the estimate refuses (a curve, a junction, a lane change) leaves the survey and is
counted. Panoramas of one capture date, close to each other and with close bearings, make a straight run. Each run has two
sides, and each side is one list of stations looking at the wall from the same heading.

Nothing here knows where a building stands: that takes a frame per station, read by ``run/buildings.py``. The number of
frames is therefore known before any purchase, and the number of buildings is not.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ..geometry import geodesy, street_direction as sd
from .decisions import note
from .select import axes, is_car_pano, station_coords

ZONE_RADIUS_M = 150.0   # half width of an area around a geocoded street or quarter. Ours, unsourced: a flag changes it
LATTICE_M = 15.0        # query spacing: 1.5 times the median spacing of the panoramas on the stored streets (about 10 m)
QUERY_RADIUS_M = 15     # radius of each lattice query, so the query discs overlap
LINK_M = 20.0           # two panoramas of a run stand at most this far apart: twice the stored station spacing. Ours
BEND_DEG = 10.0         # two panoramas of a run differ by at most this bearing. Ours, unsourced
MIN_STATION_GAP_M = 6.0 # a side keeps stations this far apart along the street: two lanes of one drive are one station
MIN_RUN = 3             # a run shorter than this is a junction fragment
WORKERS = 8


@dataclass
class Side:
    """One side of one run: ``heading_deg`` towards the wall, ``stations`` in street order, each with ``s_m``."""
    heading_deg: float
    origin: tuple
    date: str
    stations: list = field(default_factory=list)


def lattice(center, radius_m):
    """Query points on a square lattice inside the circle of ``radius_m`` around ``center``."""
    plane = geodesy.LocalPlane(*center)
    n = int(radius_m // LATTICE_M)
    return [plane.to_latlon(i * LATTICE_M, j * LATTICE_M) for i in range(-n, n + 1) for j in range(-n, n + 1)
            if math.hypot(i, j) * LATTICE_M <= radius_m]


def panoramas(lookup, center, radius_m):
    """Distinct car panoramas the lattice finds, keyed by id."""
    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(lambda p: lookup(p[0], p[1], QUERY_RADIUS_M), lattice(center, radius_m)))
    found = {}
    for a in answers:
        if a.get("status") == "OK" and is_car_pano(a.get("pano_id")):
            found.setdefault(a["pano_id"], a)
        elif a.get("status") not in ("OK", "ZERO_RESULTS"):
            raise sd.TransportFailure(f"lattice: {a.get('status')}", a.get("status"))
    return found


def bearings(lookup, panos):
    """``{pano_id: bearing}`` of the panoramas whose street estimate is MEASURED, and the count of the others."""
    items = list(panos.values())
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(lambda a: sd.estimate(lookup, a["lat"], a["lon"], workers=1), items))
    out = {a["pano_id"]: r.bearing_deg for a, r in zip(items, results) if r.verdict == "MEASURED"}
    return out, len(items) - len(out)


def runs(panos, bearing):
    """Straight runs: connected groups of panoramas of one date within ``LINK_M`` and ``BEND_DEG`` of each other."""
    ids = list(bearing)
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k, a in enumerate(ids):
        pa = panos[a]
        for b in ids[k + 1:]:
            pb = panos[b]
            if pa.get("date") == pb.get("date") and geodesy.undirected_diff(bearing[a], bearing[b]) <= BEND_DEG \
                    and geodesy.distance_between_m(pa["lat"], pa["lon"], pb["lat"], pb["lon"]) <= LINK_M:
                parent[find(a)] = find(b)
    groups = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    return [g for g in groups.values() if len(g) >= MIN_RUN]


def sides_of(group, panos, bearing):
    """The two sides of a run, headed along the two normals (+90, +270) of the mean bearing, each bearing folded onto the first."""
    b0 = bearing[group[0]]
    folded = [b0 + (((bearing[i] - b0 + 90.0) % 180.0) - 90.0) for i in group]
    mean = sum(folded) / len(folded)
    origin = (panos[group[0]]["lat"], panos[group[0]]["lon"])
    plane = geodesy.LocalPlane(*origin)
    out = []
    for heading in ((mean + 90.0) % 360.0, (mean + 270.0) % 360.0):
        t, n = axes(heading)
        placed = sorted(({**panos[i], "s_m": station_coords((panos[i]["lat"], panos[i]["lon"]), plane, t, n)[0]}
                         for i in group), key=lambda p: p["s_m"])
        kept = []
        for p in placed:
            if not kept or p["s_m"] - kept[-1]["s_m"] >= MIN_STATION_GAP_M:
                kept.append(p)
        out.append(Side(heading, origin, panos[group[0]].get("date"), kept))
    return out


def survey(place, lookup, radius_m, log):
    """The sides of the area around ``place`` (a geocoder answer). Free."""
    center = (place["lat"], place["lon"])
    found = panoramas(lookup, center, radius_m)
    bearing, refused = bearings(lookup, found)
    groups = runs(found, bearing)
    sides = [s for g in groups for s in sides_of(g, found, bearing)]
    note(log, "survey", len(sides), "panorama lattice", radius_m=radius_m, panoramas=len(found), unmeasured=refused, runs=len(groups),
         stations=sum(len(s.stations) for s in sides))
    return sides
