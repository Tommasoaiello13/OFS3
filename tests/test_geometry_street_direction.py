"""Offline tests of module 1b: local geometry and street direction from panorama positions.

Interface under test:

``geodesy``
    ``WGS84_A``, ``WGS84_INV_F``, ``radii_of_curvature(lat_deg) -> (M, N)``,
    ``LocalPlane(lat0, lon0)`` with ``to_en(lat, lon) -> (east_m, north_m)`` and ``to_latlon(east_m, north_m)``,
    ``bearing_of_vector(east, north)`` in [0, 360), ``undirected_diff(a, b)`` in [0, 90],
    ``angle_diff(a, b)`` in [0, 180], ``bearing_between(lat1, lon1, lat2, lon2)``, ``distance_between_m(...)``.

``street_direction``
    ``estimate(lookup, lat, lon, *, workers=None) -> DirectionResult`` where ``lookup(lat, lon, radius_m)`` returns
    ``{status, pano_id, lat, lon, date}`` (the contract of ``acquisition.metadata.lookup`` once its session and key
    are bound). Verdicts: MEASURED, UNCHECKED, REFUSED, NO_ESTIMATE, TRANSPORT_ERROR. Only ``ZERO_RESULTS`` means
    "no panorama here"; any other status other than OK is a transport problem and never an absence.
    ``facade_normals(street_bearing_deg)``, ``perpendicular_heading(street_bearing_deg, camera, target=None)``,
    ``heading_inputs(result, ...)``, ``DryRunGuard``, ``TransportFailure``, ``self_check()``.

The implementation under test is chosen by the environment variable OFS3_GEOM_IMPL (default
``ofs3.geometry``). If an import fails the test FAILS with the import error, never a skip.

The ground truth of every geometric test is a Vincenty direct solution on the WGS84 ellipsoid (Vincenty, T., 1975,
"Direct and inverse solutions of geodesics on the ellipsoid with application of nested equations", Survey Review
23(176), 88-93) written out in this file, so no check uses the code it checks. WGS84 a and 1/f are NGA.STND.0036
(2014-07-08) Table 3.1. No real panorama, coordinate or id appears here: every fixture is synthetic.
"""
import ast
import importlib
import math
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from conftest import REAL_SLEEP  # conftest turns time.sleep into a no-op; the ordering tests need real latency

IMPL = os.environ.get("OFS3_GEOM_IMPL", "ofs3.geometry")

# NGA.STND.0036_1.0.0_WGS84 Table 3.1; copied here on purpose so the oracle is independent of the module.
A = 6378137.0
INV_F = 298.257223563
F = 1.0 / INV_F
E2 = F * (2.0 - F)


class _Geo:
    """Imports the implementation lazily, so a missing module fails the test body and not the fixture setup."""

    def __init__(self, base):
        self.name = base

    def _load(self, sub):
        try:
            return importlib.import_module(f"{self.name}.{sub}")
        except Exception as exc:
            pytest.fail(f"cannot import {self.name}.{sub}: {type(exc).__name__}: {exc}", pytrace=False)

    @property
    def geodesy(self):
        return self._load("geodesy")

    @property
    def sd(self):
        return self._load("street_direction")

    @property
    def config(self):
        root = self.name.rsplit(".", 1)[0]
        try:
            return importlib.import_module(f"{root}.config")
        except Exception as exc:
            pytest.fail(f"cannot import {root}.config: {type(exc).__name__}: {exc}", pytrace=False)


@pytest.fixture
def geo():
    return _Geo(IMPL)


# --- independent oracle ---------------------------------------------------------------------------------------
def vincenty_direct(lat1, lon1, azimuth_deg, distance_m):
    """Destination of a geodesic on WGS84 (Vincenty 1975, direct problem). Returns (lat, lon) in degrees."""
    b = (1.0 - F) * A
    phi1, alpha1 = math.radians(lat1), math.radians(azimuth_deg)
    sin_a1, cos_a1 = math.sin(alpha1), math.cos(alpha1)
    tan_u1 = (1.0 - F) * math.tan(phi1)
    cos_u1 = 1.0 / math.sqrt(1.0 + tan_u1 * tan_u1)
    sin_u1 = tan_u1 * cos_u1
    sigma1 = math.atan2(tan_u1, cos_a1)
    sin_alpha = cos_u1 * sin_a1
    cos2_alpha = 1.0 - sin_alpha * sin_alpha
    u2 = cos2_alpha * (A * A - b * b) / (b * b)
    big_a = 1.0 + u2 / 16384.0 * (4096.0 + u2 * (-768.0 + u2 * (320.0 - 175.0 * u2)))
    big_b = u2 / 1024.0 * (256.0 + u2 * (-128.0 + u2 * (74.0 - 47.0 * u2)))
    sigma = distance_m / (b * big_a)
    for _ in range(100):
        cos2sm = math.cos(2.0 * sigma1 + sigma)
        sin_s, cos_s = math.sin(sigma), math.cos(sigma)
        dsigma = big_b * sin_s * (cos2sm + big_b / 4.0 * (
            cos_s * (-1.0 + 2.0 * cos2sm * cos2sm)
            - big_b / 6.0 * cos2sm * (-3.0 + 4.0 * sin_s * sin_s) * (-3.0 + 4.0 * cos2sm * cos2sm)))
        new = distance_m / (b * big_a) + dsigma
        if abs(new - sigma) < 1e-13:
            sigma = new
            break
        sigma = new
    cos2sm = math.cos(2.0 * sigma1 + sigma)
    sin_s, cos_s = math.sin(sigma), math.cos(sigma)
    tmp = sin_u1 * sin_s - cos_u1 * cos_s * cos_a1
    phi2 = math.atan2(sin_u1 * cos_s + cos_u1 * sin_s * cos_a1,
                      (1.0 - F) * math.sqrt(sin_alpha * sin_alpha + tmp * tmp))
    lam = math.atan2(sin_s * sin_a1, cos_u1 * cos_s - sin_u1 * sin_s * cos_a1)
    c = F / 16.0 * cos2_alpha * (4.0 + F * (4.0 - 3.0 * cos2_alpha))
    big_l = lam - (1.0 - c) * F * sin_alpha * (
        sigma + c * sin_s * (cos2sm + c * cos_s * (-1.0 + 2.0 * cos2sm * cos2sm)))
    lon2 = (lon1 + math.degrees(big_l) + 180.0) % 360.0 - 180.0
    return math.degrees(phi2), lon2


def place(origin, bearing_deg, along_m, across_m=0.0):
    """Point ``along_m`` along ``bearing_deg`` from ``origin`` and then ``across_m`` to its left."""
    lat, lon = origin
    if along_m:
        lat, lon = vincenty_direct(lat, lon, bearing_deg % 360.0, along_m) if along_m > 0 else \
            vincenty_direct(lat, lon, (bearing_deg + 180.0) % 360.0, -along_m)
    if across_m:
        lat, lon = vincenty_direct(lat, lon, (bearing_deg - 90.0) % 360.0, across_m) if across_m > 0 else \
            vincenty_direct(lat, lon, (bearing_deg + 90.0) % 360.0, -across_m)
    return lat, lon


def und(a, b):
    """Difference of two bearings taken as undirected lines, in [0, 90]."""
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def dir_diff(a, b):
    """Smallest difference of two directed bearings, in [0, 180]."""
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def sphere_m(lat1, lon1, lat2, lon2):
    """Great-circle distance, mean radius 6371008.8 m. Only used to decide which fixture panorama a provider returns."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371008.8 * math.asin(min(1.0, math.sqrt(a)))


def oracle_fit(points_en, camera_index):
    """Chord of the two nearest points, wider line and gates quantities, with numpy eigh (not the module's method)."""
    pts = np.asarray(points_en, float)
    order = np.argsort(np.hypot(*(pts - pts[camera_index]).T), kind="stable")

    def line(sub):
        c = sub - sub.mean(axis=0)
        w, v = np.linalg.eigh(c.T @ c)
        return float(np.degrees(np.arctan2(v[0, 1], v[1, 1])) % 180.0), \
            (float(np.sqrt(max(w[0], 0.0) / len(sub))) if len(sub) > 2 else 0.0)

    chord, _ = line(pts[order[:2]])
    wide, resid = line(pts)
    return dict(chord=chord, wide=wide, resid=resid, disagree=und(chord, wide))


# --- providers -------------------------------------------------------------------------------------------------
def pano(pid, latlon, date="2024-06"):
    return {"pano_id": pid, "lat": latlon[0], "lon": latlon[1], "date": date}


def ok(p):
    return {"status": "OK", "pano_id": p["pano_id"], "lat": p["lat"], "lon": p["lon"], "date": p["date"],
            "copyright": "(c) 2024 Google"}


def status(name):
    return {"status": name, "pano_id": None, "lat": None, "lon": None, "date": None, "copyright": None}


class NearestProvider:
    """Serves the panorama nearest to the probe point, if within the radius asked. Thread safe, records every call."""

    def __init__(self, panos, override=None):
        self.panos = list(panos)
        self.override = override
        self.calls = []
        self._lock = threading.Lock()

    def __call__(self, lat, lon, radius_m):
        with self._lock:
            index = len(self.calls)
            self.calls.append((lat, lon, radius_m))
        if self.override is not None:
            forced = self.override(lat, lon, radius_m, index)
            if forced is not None:
                return forced
        best, best_d = None, float("inf")
        for p in self.panos:
            d = sphere_m(lat, lon, p["lat"], p["lon"])
            if d < best_d:
                best, best_d = p, d
        if best is None or best_d > radius_m:
            return status("ZERO_RESULTS")
        return ok(best)


class ScriptedProvider:
    """Serves ``panos[i]`` to the probe with ring index i (0 = centre, 1..6 = azimuths 0, 60, ... 300 degrees).

    The faithful way to give a probe an arbitrary found set, as the stored real sets were: independent of call order,
    so it is safe under threads."""

    def __init__(self, query, panos):
        self.query, self.panos = query, list(panos)
        self.calls = []
        self._lock = threading.Lock()

    def ring_index(self, lat, lon):
        e = math.radians(lon - self.query[1]) * 6378137.0 * math.cos(math.radians(self.query[0]))
        n = math.radians(lat - self.query[0]) * 6378137.0
        if math.hypot(e, n) < 1.0:
            return 0
        return 1 + int(round((math.degrees(math.atan2(e, n)) % 360.0) / 60.0)) % 6

    def __call__(self, lat, lon, radius_m):
        with self._lock:
            self.calls.append((lat, lon, radius_m))
        i = self.ring_index(lat, lon)
        return ok(self.panos[i]) if i < len(self.panos) else status("ZERO_RESULTS")


ORIGIN = (48.0, 10.0)


def straight_drive(origin, bearing, spacing=12.0, n_each_side=1, date="2024-06"):
    panos = []
    for k in range(-n_each_side, n_each_side + 1):
        panos.append(pano(f"P{k + n_each_side}", place(origin, bearing, k * spacing), date))
    return panos


# --- geodesy ---------------------------------------------------------------------------------------------------
def test_wgs84_constants_are_the_nga_values(geo):
    g = geo.geodesy
    assert g.WGS84_A == 6378137.0
    assert g.WGS84_INV_F == 298.257223563


def test_radii_of_curvature_known_values(geo):
    """Equator M = a(1 - e2), N = a; pole M = N = a^2 / b (NGA.STND.0036 Table 3.5: polar radius 6399593.6258 m)."""
    g = geo.geodesy
    m0, n0 = g.radii_of_curvature(0.0)
    assert m0 == pytest.approx(A * (1.0 - E2), abs=1e-6)
    assert n0 == pytest.approx(A, abs=1e-6)
    m90, n90 = g.radii_of_curvature(90.0)
    assert m90 == pytest.approx(6399593.6258, abs=1e-3)
    assert n90 == pytest.approx(6399593.6258, abs=1e-3)
    m48, n48 = g.radii_of_curvature(48.0)
    w = math.sqrt(1.0 - E2 * math.sin(math.radians(48.0)) ** 2)
    assert (m48, n48) == (pytest.approx(A * (1 - E2) / w ** 3, abs=1e-6), pytest.approx(A / w, abs=1e-6))


def test_plane_distance_and_bearing_follow_the_ellipsoid_not_a_sphere(geo):
    """A point 13 m away at 45 degrees, built with the ellipsoid, must read 45.000 degrees (the sphere reads 45.08)."""
    for lat in (48.0, 5.0, 60.0):
        plane = geo.geodesy.LocalPlane(lat, 10.0)
        for az in (45.0, 135.0, 225.0, 315.0):
            p = vincenty_direct(lat, 10.0, az, 13.0)
            e, n = plane.to_en(*p)
            assert dir_diff(geo.geodesy.bearing_of_vector(e, n), az) < 0.002, (lat, az)
            assert math.hypot(e, n) == pytest.approx(13.0, abs=0.001), (lat, az)


def test_plane_cardinal_steps_are_exact(geo):
    """A north step has bearing 0 and an east step 90 exactly: a grid frame would read 0.5 degrees off."""
    for lat in (48.0, 25.2, -33.9):
        plane = geo.geodesy.LocalPlane(lat, 10.0)
        north = vincenty_direct(lat, 10.0, 0.0, 13.0)
        east = vincenty_direct(lat, 10.0, 90.0, 13.0)
        assert dir_diff(geo.geodesy.bearing_of_vector(*plane.to_en(*north)), 0.0) < 0.001
        assert dir_diff(geo.geodesy.bearing_of_vector(*plane.to_en(*east)), 90.0) < 0.002


def test_plane_roundtrip(geo):
    plane = geo.geodesy.LocalPlane(48.0, 10.0)
    for e, n in ((0.0, 0.0), (13.0, -7.0), (-20.0, 20.0), (250.0, 3.0)):
        lat, lon = plane.to_latlon(e, n)
        e2, n2 = plane.to_en(lat, lon)
        assert (e2, n2) == (pytest.approx(e, abs=1e-7), pytest.approx(n, abs=1e-7))


def test_longitude_difference_is_wrapped_at_the_antimeridian(geo):
    """lon0 = 179.99, lon = -179.99 are 0.02 degrees apart, about 2.2 km at the equator, not 360 degrees."""
    plane = geo.geodesy.LocalPlane(0.0, 179.99)
    e, n = plane.to_en(0.0, -179.99)
    assert e == pytest.approx(math.radians(0.02) * A, rel=1e-6)
    assert n == pytest.approx(0.0, abs=1e-9)
    lat, lon = plane.to_latlon(math.radians(0.02) * A, 0.0)
    assert -180.0 <= lon < 180.0
    assert lon == pytest.approx(-179.99, abs=1e-9)
    west_plane = geo.geodesy.LocalPlane(0.0, -179.99)
    assert west_plane.to_en(0.0, 179.99)[0] == pytest.approx(-math.radians(0.02) * A, rel=1e-6)


def test_bearing_between_and_distance_match_the_geodesic(geo):
    g = geo.geodesy
    for az, dist, tol in ((20.0, 20.0, 0.003), (130.0, 200.0, 0.003), (300.0, 1000.0, 0.01)):
        p = vincenty_direct(48.0, 10.0, az, dist)
        assert dir_diff(g.bearing_between(48.0, 10.0, *p), az) < tol
        assert g.distance_between_m(48.0, 10.0, *p) == pytest.approx(dist, abs=max(0.001, dist * 5e-5))


def test_bearing_helpers(geo):
    g = geo.geodesy
    assert g.bearing_of_vector(1.0, 0.0) == pytest.approx(90.0)
    assert g.bearing_of_vector(0.0, 1.0) == pytest.approx(0.0)
    assert g.bearing_of_vector(0.0, -1.0) == pytest.approx(180.0)
    assert g.bearing_of_vector(-1.0, 0.0) == pytest.approx(270.0)
    assert g.undirected_diff(10.0, 190.0) == 0.0
    assert g.undirected_diff(5.0, 175.0) == pytest.approx(10.0)
    assert g.undirected_diff(0.0, 90.0) == pytest.approx(90.0)
    assert g.angle_diff(10.0, 350.0) == pytest.approx(20.0)
    assert g.angle_diff(10.0, 190.0) == pytest.approx(180.0)
    assert g.undirected_diff(None, 10.0) is None


# --- estimator: verdicts ---------------------------------------------------------------------------------------
def test_straight_drive_with_a_stray_panorama_of_another_year(geo):
    """A drive of 2024 plus one panorama of 2015 beside it: the estimate keeps the camera's own drive only."""
    panos = straight_drive(ORIGIN, 90.0)
    panos.append(pano("OLD", place(ORIGIN, 90.0, 2.0, 5.0), "2015-01"))
    r = geo.sd.estimate(NearestProvider(panos), *ORIGIN)
    assert r.verdict == "MEASURED", (r.verdict, r.reason)
    assert und(r.bearing_deg, 90.0) < 0.003
    assert r.n_dates == 2 and r.n_same_drive == 3 and r.n_panoramas == 4
    assert r.camera_pano_id == "P1" and r.camera_date == "2024-06"


def test_mixing_the_drives_would_change_the_answer(geo):
    """Guard for the guard above: the stray panorama is chosen so that using it would move the chord by degrees."""
    panos = straight_drive(ORIGIN, 90.0)
    panos.append(pano("OLD", place(ORIGIN, 90.0, 0.0, 4.0), "2015-01"))
    pts = [(-12.0, 0.0), (0.0, 0.0), (12.0, 0.0), (0.0, 4.0)]
    mixed = oracle_fit(pts, camera_index=1)
    assert und(mixed["chord"], 90.0) > 20.0
    r = geo.sd.estimate(NearestProvider(panos), *ORIGIN)
    assert r.verdict == "MEASURED" and und(r.bearing_deg, 90.0) < 0.003


def test_lane_change_kink_is_refused_for_the_spread_not_the_chord(geo):
    """Middle panorama 1.06 m off the line: spread 0.50 m above the 0.30 gate, chord/line 5.0 degrees below the 8 gate."""
    q = ORIGIN
    panos = [pano("A", place(q, 90.0, -12.0)), pano("B", place(q, 90.0, 0.0, 1.06)), pano("C", place(q, 90.0, 12.0))]
    r = geo.sd.estimate(ScriptedProvider(q, [panos[1], panos[2], panos[0]]), *q)
    expect = oracle_fit([(0.0, 1.06), (12.0, 0.0), (-12.0, 0.0)], camera_index=0)
    assert r.verdict == "REFUSED"
    assert r.fit_residual_m == pytest.approx(expect["resid"], abs=0.01) and r.fit_residual_m > 0.30
    assert r.chord_line_disagree_deg == pytest.approx(expect["disagree"], abs=0.05) and r.chord_line_disagree_deg < 8.0
    assert r.reason.startswith("the panoramas of this drive do not lie on a line")


def test_nearest_pair_against_whole_drive_disagreement_is_refused_for_the_angle(geo):
    """Spread 0.26 m (under 0.30) but the nearest pair turns 11 degrees off the drive: refused for the angle only."""
    q = ORIGIN
    pts = [(0.0, 0.0), (3.0, 0.6), (12.0, 0.0), (-12.0, 0.0)]
    panos = [pano(f"P{i}", place(q, 90.0, a, c)) for i, (a, c) in enumerate(pts)]
    r = geo.sd.estimate(ScriptedProvider(q, panos), *q)
    expect = oracle_fit(pts, camera_index=0)
    assert expect["resid"] < 0.30 and expect["disagree"] > 8.0
    assert r.verdict == "REFUSED"
    assert r.fit_residual_m == pytest.approx(expect["resid"], abs=0.01) and r.fit_residual_m < 0.30
    assert r.chord_line_disagree_deg == pytest.approx(expect["disagree"], abs=0.05)
    assert r.reason.startswith("the nearest pair and the whole drive disagree")


def test_just_inside_both_gates_is_measured(geo):
    """Just inside both gates is MEASURED: middle panorama 0.60 m off (spread 0.28 m), disagreement 2.9 degrees."""
    q = ORIGIN
    panos = [pano("A", place(q, 90.0, -12.0)), pano("B", place(q, 90.0, 0.0, 0.60)), pano("C", place(q, 90.0, 12.0))]
    r = geo.sd.estimate(ScriptedProvider(q, [panos[1], panos[2], panos[0]]), *q)
    expect = oracle_fit([(0.0, 0.60), (12.0, 0.0), (-12.0, 0.0)], camera_index=0)
    assert expect["resid"] < 0.30 and expect["disagree"] < 8.0
    assert r.verdict == "MEASURED", (r.verdict, r.reason)


def test_two_panoramas_on_the_drive_are_unchecked(geo):
    q = ORIGIN
    panos = [pano("A", place(q, 70.0, 0.0)), pano("B", place(q, 70.0, 12.0))]
    r = geo.sd.estimate(ScriptedProvider(q, panos), *q)
    assert r.verdict == "UNCHECKED" and r.n_same_drive == 2
    assert und(r.bearing_deg, 70.0) < 0.003
    assert "no self-check" in r.reason


def test_fewer_than_two_on_the_cameras_drive_is_no_estimate(geo):
    q = ORIGIN
    one = geo.sd.estimate(ScriptedProvider(q, [pano("A", q)]), *q)
    assert one.verdict == "NO_ESTIMATE" and one.n_panoramas == 1 and one.bearing_deg is None
    other_year = geo.sd.estimate(ScriptedProvider(q, [pano("A", q, "2024-06"), pano("B", place(q, 90.0, 12.0), "2015-01")]), *q)
    assert other_year.verdict == "NO_ESTIMATE" and other_year.n_same_drive == 1 and other_year.n_dates == 2


def test_zero_results_everywhere_is_no_estimate_with_zero_panoramas(geo):
    r = geo.sd.estimate(NearestProvider([]), *ORIGIN)
    assert r.verdict == "NO_ESTIMATE" and r.n_panoramas == 0 and r.transport_status is None


# --- estimator: transport errors must not read as absence -----------------------------------------------------------------
TRANSPORT_STATUSES = ("TLS_ERROR", "NETWORK_ERROR", "OVER_QUERY_LIMIT", "REQUEST_DENIED", "INVALID_REQUEST",
                      "UNKNOWN_ERROR", "NOT_FOUND")


@pytest.mark.parametrize("name", TRANSPORT_STATUSES)
def test_a_transport_status_everywhere_is_transport_error_never_no_estimate(geo, name):
    """TLS re-signing produced 630 'no panorama' answers in a measured run: a failed call must never read as absence."""
    r = geo.sd.estimate(lambda lat, lon, radius_m: status(name), *ORIGIN)
    assert r.verdict == "TRANSPORT_ERROR", (r.verdict, r.reason)
    assert r.transport_status == name and r.bearing_deg is None


@pytest.mark.parametrize("name", ("TLS_ERROR", "UNKNOWN_ERROR"))
def test_one_failed_ring_point_poisons_an_otherwise_good_estimate(geo, name):
    """Three panoramas found, one ring point answers with a transport status: the evidence is incomplete, so the
    verdict is TRANSPORT_ERROR and no bearing is returned."""
    panos = straight_drive(ORIGIN, 90.0)
    prov = NearestProvider(panos, override=lambda lat, lon, r, i: status(name) if i == 4 else None)
    r = geo.sd.estimate(prov, *ORIGIN, workers=1)
    assert r.verdict == "TRANSPORT_ERROR" and r.bearing_deg is None and r.transport_status == name


def test_a_lookup_that_returns_nothing_is_not_an_absence(geo):
    r = geo.sd.estimate(lambda lat, lon, radius_m: None, *ORIGIN)
    assert r.verdict == "TRANSPORT_ERROR"


def test_an_ok_answer_without_a_position_is_not_usable(geo):
    bad = {"status": "OK", "pano_id": "X", "lat": None, "lon": None, "date": "2024-06"}
    r = geo.sd.estimate(lambda lat, lon, radius_m: bad, *ORIGIN)
    assert r.verdict == "TRANSPORT_ERROR"


def test_zero_results_alone_is_the_only_absence(geo):
    panos = straight_drive(ORIGIN, 90.0)
    r = geo.sd.estimate(NearestProvider(panos), *ORIGIN)
    assert r.verdict == "MEASURED" and r.transport_status is None


# --- estimator: frame ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("lat,bearing", [(48.0, 45.0), (48.0, 135.0), (5.0, 45.0), (60.0, 0.0), (60.0, 90.0),
                                         (-33.9, 30.0), (25.2, 100.0)])
def test_true_bearing_in_true_bearing_out(geo, lat, bearing):
    """A street laid out on the ellipsoid at a known bearing and latitude comes back within 0.003 degrees.
    The tolerance is 1/27 of the sphere error (0.08 degrees) and 1/160 of a grid convergence (0.5 degrees)."""
    origin = (lat, 10.0)
    r = geo.sd.estimate(NearestProvider(straight_drive(origin, bearing)), *origin)
    assert r.verdict == "MEASURED", (r.verdict, r.reason)
    assert und(r.bearing_deg, bearing) < 0.003
    assert 0.0 <= r.bearing_deg < 180.0


def test_antimeridian_drive(geo):
    """A street along the equator across longitude 180: the estimate must not see a 360 degree jump."""
    origin = (0.0, 179.99995)
    panos = straight_drive(origin, 90.0)
    assert any(p["lon"] < 0 for p in panos)
    r = geo.sd.estimate(NearestProvider(panos), *origin)
    assert r.verdict == "MEASURED", (r.verdict, r.reason)
    assert und(r.bearing_deg, 90.0) < 0.003
    assert r.n_same_drive == 3


# --- estimator: probe geometry and gates -------------------------------------------------------------
def test_probe_geometry_is_the_recorded_one(geo):
    """Centre, then 6 points on a 13 m ring at azimuths 0, 60, ..., 300, each asking for a 10 m snap."""
    prov = NearestProvider(straight_drive(ORIGIN, 90.0))
    geo.sd.estimate(prov, *ORIGIN, workers=1)
    assert len(prov.calls) == 7
    assert all(c[2] == 10 for c in prov.calls)
    assert sphere_m(prov.calls[0][0], prov.calls[0][1], *ORIGIN) < 0.001
    for k in range(6):
        lat, lon, _ = prov.calls[1 + k]
        want = vincenty_direct(ORIGIN[0], ORIGIN[1], 60.0 * k, 13.0)
        assert sphere_m(lat, lon, *want) < 0.01, k


def test_recorded_gates_are_unchanged(geo):
    c = geo.config
    assert (c.PROBE_AZIMUTHS, c.PROBE_RADIUS_M, c.SNAP_RADIUS_M) == (6, 13.0, 10)
    assert (c.MAX_FIT_RESIDUAL_M, c.MAX_CHORD_LINE_DISAGREE_DEG, c.MIN_PANOS_FOR_CONFIDENCE) == (0.30, 8.0, 3)
    assert c.DRY_RUN_LIMIT == 5


def test_fork_street_is_a_recorded_limit_not_a_pass(geo):
    """KNOWN LIMIT. Three collinear panoramas on the arm of a fork 21 degrees from the main street: the
    estimator reports the arm, MEASURED, with a spread of 0 and no gate fires. This test asserts the known wrong
    answer on purpose; it must be rewritten the day a gate separates the arm from the street."""
    q = ORIGIN
    main_street = 90.0
    arm = main_street + 21.0
    panos = [pano(f"F{i}", place(q, arm, a)) for i, a in enumerate((0.0, 12.0, -12.0))]
    r = geo.sd.estimate(ScriptedProvider(q, panos), *q)
    assert r.verdict == "MEASURED" and r.fit_residual_m < 0.001
    assert und(r.bearing_deg, arm) < 0.003
    assert und(r.bearing_deg, main_street) == pytest.approx(21.0, abs=0.05)


# --- no hidden state, no heavy imports ---------------------------------------------------------------------------
def test_no_hidden_state_between_calls(geo):
    panos = straight_drive(ORIGIN, 33.0)
    first = geo.sd.estimate(NearestProvider(panos), *ORIGIN)
    geo.sd.estimate(lambda lat, lon, radius_m: status("TLS_ERROR"), *ORIGIN)
    second = geo.sd.estimate(NearestProvider(panos), *ORIGIN)
    assert first == second
    assert not hasattr(geo.sd, "_TRUST_DONE") and not hasattr(geo.sd, "ensure_tls_trust")


def test_result_carries_no_panorama_positions(geo):
    """Design rule: the typed result keeps verdict, counts and the camera pano id, no positions."""
    r = geo.sd.estimate(NearestProvider(straight_drive(ORIGIN, 90.0)), *ORIGIN)
    fields = set(vars(r))
    assert not fields & {"panoramas", "camera_lat", "camera_lon", "lat", "lon"}


def _geometry_dir(geo):
    return Path(importlib.import_module(geo.name).__file__).resolve().parent


def test_geometry_imports_only_the_standard_library_and_config(geo):
    allowed_relative = {"config", "geodesy", "street_direction"}
    bad = []
    # Module 1b's own files only: module 0 (camera.py, tilt.py) shares the package and needs numpy by design
    # (declared in the module 0 design); the package __init__ still imports none of them.
    for path in sorted(_geometry_dir(geo) / name for name in ("__init__.py", "geodesy.py", "street_direction.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in sys.stdlib_module_names:
                        bad.append((path.name, alias.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    top = (node.module or "").split(".")[0]
                    if top not in sys.stdlib_module_names:
                        bad.append((path.name, node.module))
                else:
                    names = {node.module} if node.module else {a.name for a in node.names}
                    if not names <= allowed_relative:
                        bad.append((path.name, "relative:" + ",".join(sorted(names))))
    assert not bad, bad


def test_importing_the_geometry_loads_no_network_or_map_library(geo):
    root = Path(importlib.import_module(geo.name.split(".")[0]).__file__).resolve().parent.parent
    code = (
        "import sys, importlib\n"
        f"importlib.import_module({geo.name + '.geodesy'!r})\n"
        f"importlib.import_module({geo.name + '.street_direction'!r})\n"
        "banned = ('requests', 'truststore', 'pyproj', 'shapely', 'osmnx', 'geopandas', 'PIL', 'scipy', 'cv2', 'numpy')\n"
        "hit = [m for m in banned if m in sys.modules]\n"
        "print('LOADED', hit)\n"
        "sys.exit(1 if hit else 0)\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(root)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


# --- facade normals and perpendicular heading --------------------------------------------------------------------
def test_facade_normals(geo):
    assert geo.sd.facade_normals(0.0) == (90.0, 270.0)
    assert geo.sd.facade_normals(10.0) == (100.0, 280.0)
    assert geo.sd.facade_normals(170.0) == (260.0, 80.0)
    assert geo.sd.facade_normals(None) is None


def test_without_a_target_both_normals_are_returned(geo):
    p = geo.sd.perpendicular_heading(40.0, ORIGIN)
    assert p.heading_deg is None and p.street_to_target_deg is None
    assert p.normals == (130.0, 310.0)


@pytest.mark.parametrize("street", [0.0, 30.0, 100.0, 170.0])
@pytest.mark.parametrize("offset", [25.0, 60.0, 120.0, 155.0, -25.0, -60.0, -120.0, -155.0])
def test_the_normal_on_the_side_of_the_target_is_chosen(geo, street, offset):
    """Target placed at a known bearing from the camera: the returned normal is the one on that side, the other
    side's normal is never returned, and the street-to-target angle is the undirected angle between the two."""
    target_bearing = (street + offset) % 360.0
    target = vincenty_direct(ORIGIN[0], ORIGIN[1], target_bearing, 15.0)
    p = geo.sd.perpendicular_heading(street, ORIGIN, target)
    normals = ((street + 90.0) % 360.0, (street + 270.0) % 360.0)
    want = min(normals, key=lambda n: dir_diff(n, target_bearing))
    assert p.heading_deg == pytest.approx(want, abs=1e-6)
    assert dir_diff(p.heading_deg, target_bearing) < 90.0
    assert p.normals == normals
    assert p.street_to_target_deg == pytest.approx(und(street, target_bearing), abs=0.01)


def test_both_sides_of_one_street_give_opposite_headings(geo):
    street = 55.0
    left = vincenty_direct(ORIGIN[0], ORIGIN[1], street - 80.0, 12.0)
    right = vincenty_direct(ORIGIN[0], ORIGIN[1], street + 80.0, 12.0)
    h_left = geo.sd.perpendicular_heading(street, ORIGIN, left).heading_deg
    h_right = geo.sd.perpendicular_heading(street, ORIGIN, right).heading_deg
    assert dir_diff(h_left, h_right) == pytest.approx(180.0, abs=1e-6)
    assert h_left == pytest.approx((street + 270.0) % 360.0) and h_right == pytest.approx((street + 90.0) % 360.0)


def test_a_target_on_the_camera_has_no_direction(geo):
    with pytest.raises(ValueError):
        geo.sd.perpendicular_heading(10.0, ORIGIN, ORIGIN)


# --- wiring: 1b output is the base heading of 1a --------------------------------------------------------------
def _measured_result(geo):
    return geo.sd.estimate(NearestProvider(straight_drive(ORIGIN, 90.0)), *ORIGIN)


def test_heading_inputs_feed_the_1a_expand_in_true_north(geo, acq):
    result = _measured_result(geo)
    target = vincenty_direct(ORIGIN[0], ORIGIN[1], 0.0, 15.0)
    inputs = geo.sd.heading_inputs(result, camera=ORIGIN, target=target)
    assert len(inputs) == 1
    views = acq.streetview.expand("single_view_default", inputs)
    assert len(views) == 1
    assert views[0].heading_reference == "true_north" and views[0].pano_id == result.camera_pano_id
    assert dir_diff(views[0].heading_deg, 0.0) < 0.01 and views[0].requested_lat == ORIGIN[0]


def test_without_a_target_heading_inputs_offer_both_sides(geo, acq):
    inputs = geo.sd.heading_inputs(_measured_result(geo))
    views = acq.streetview.expand("single_view_default", inputs)
    assert sorted(round(v.heading_deg) % 360 for v in views) == [0, 180]


@pytest.mark.parametrize("name", ("UNCHECKED", "REFUSED", "NO_ESTIMATE"))
def test_a_verdict_that_is_not_measured_gives_no_heading_and_no_substitute(geo, name, caplog):
    result = _measured_result(geo)
    fake = type(result)(**{**vars(result), "verdict": name, "reason": "synthetic"})
    with caplog.at_level("WARNING"):
        assert geo.sd.heading_inputs(fake) == []
    assert name in caplog.text


def test_unchecked_is_accepted_only_when_the_caller_says_so(geo):
    result = _measured_result(geo)
    fake = type(result)(**{**vars(result), "verdict": "UNCHECKED"})
    assert len(geo.sd.heading_inputs(fake, accept=("MEASURED", "UNCHECKED"))) == 2


def test_transport_error_stops_the_job(geo):
    result = geo.sd.estimate(lambda lat, lon, radius_m: status("TLS_ERROR"), *ORIGIN)
    with pytest.raises(geo.sd.TransportFailure):
        geo.sd.heading_inputs(result)


def test_five_consecutive_positions_with_zero_panoramas_stop_the_run(geo):
    empty = geo.sd.estimate(NearestProvider([]), *ORIGIN)
    good = _measured_result(geo)
    guard = geo.sd.DryRunGuard()
    for _ in range(4):
        guard.observe(empty)
    guard.observe(good)
    for _ in range(4):
        guard.observe(empty)
    with pytest.raises(RuntimeError, match="consecutive positions"):
        guard.observe(empty)


def test_self_check_runs_offline(geo, capsys):
    geo.sd.self_check()
    assert "self-check ok" in capsys.readouterr().out


# --- optimisations: parallel probe, lookup memo, closed-form line fit -----------------------------------------
def _result_fields(r):
    """Everything a caller can read from a result except the number of lookups issued."""
    d = dict(vars(r))
    d.pop("n_lookups")
    return d


def _fixtures():
    straight = straight_drive(ORIGIN, 70.0, n_each_side=2)
    stray = straight_drive(ORIGIN, 70.0) + [pano("OLD", place(ORIGIN, 70.0, 2.0, 5.0), "2015-01")]
    kinked = [pano("K0", place(ORIGIN, 0.0, 0.0)), pano("K1", place(ORIGIN, 0.0, 12.0, 0.9)),
              pano("K2", place(ORIGIN, 0.0, -12.0, 0.9)), pano("K3", place(ORIGIN, 0.0, 24.0))]
    return {"straight": straight, "stray": stray, "kinked": kinked, "pair": straight_drive(ORIGIN, 10.0, 0)[:1]
            + [pano("Q", place(ORIGIN, 10.0, 12.0))], "empty": []}


@pytest.mark.parametrize("name", ["straight", "stray", "kinked", "pair", "empty"])
@pytest.mark.parametrize("workers", [2, 3, 7, None])
def test_parallel_probe_gives_the_serial_answer(geo, name, workers):
    """O1: the verdict, the bearing and every diagnostic are the same whatever the number of threads."""
    panos = _fixtures()[name]
    serial = geo.sd.estimate(NearestProvider(panos), *ORIGIN, workers=1)
    parallel = geo.sd.estimate(NearestProvider(panos), *ORIGIN, workers=workers)
    assert _result_fields(parallel) == _result_fields(serial)


def test_the_default_is_seven_threads_one_per_probe_point(geo):
    assert geo.config.PROBE_WORKERS == 7
    assert len(geo.sd.ring_offsets()) == 7


def test_parallel_probe_really_overlaps_the_calls(geo):
    """A barrier of 7 opens only if the 7 lookups are in flight at the same time. Serial probing would time out."""
    gate = threading.Barrier(7, timeout=5.0)
    panos = straight_drive(ORIGIN, 90.0)
    inner = NearestProvider(panos)

    def lookup(lat, lon, radius_m):
        gate.wait()
        return inner(lat, lon, radius_m)

    r = geo.sd.estimate(lookup, *ORIGIN)
    assert r.verdict == "MEASURED" and r.n_lookups == 7


def test_serial_probing_never_has_two_calls_in_flight(geo):
    active, peak = [0], [0]
    lock = threading.Lock()
    inner = NearestProvider(straight_drive(ORIGIN, 90.0))

    def lookup(lat, lon, radius_m):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            return inner(lat, lon, radius_m)
        finally:
            with lock:
                active[0] -= 1

    geo.sd.estimate(lookup, *ORIGIN, workers=1)
    assert peak[0] == 1


def test_panoramas_are_collected_in_probe_order_not_completion_order(geo):
    """The first ring point is the slowest and the last the fastest: the list must still run centre first."""
    panos = straight_drive(ORIGIN, 90.0, n_each_side=2)
    prov = ScriptedProvider(ORIGIN, panos)
    delay = {0: 0.30, 1: 0.24, 2: 0.18, 3: 0.12, 4: 0.06, 5: 0.0, 6: 0.0}

    def lookup(lat, lon, radius_m):
        REAL_SLEEP(delay[prov.ring_index(lat, lon)])
        return prov(lat, lon, radius_m)

    found, calls, bad = geo.sd.probe(lookup, *ORIGIN)
    assert [p["pano_id"] for p in found] == [p["pano_id"] for p in panos] and calls == 7 and bad is None


def test_the_first_bad_status_in_probe_order_wins_even_when_a_later_one_answers_first(geo):
    inner = ScriptedProvider(ORIGIN, straight_drive(ORIGIN, 90.0))

    def lookup(lat, lon, radius_m):
        i = inner.ring_index(lat, lon)
        if i == 3:
            REAL_SLEEP(0.2)
            return status("OVER_QUERY_LIMIT")
        if i == 5:
            return status("TLS_ERROR")
        return inner(lat, lon, radius_m)

    r = geo.sd.estimate(lookup, *ORIGIN)
    assert r.verdict == "TRANSPORT_ERROR" and r.transport_status == "OVER_QUERY_LIMIT"


def test_a_failed_centre_costs_seven_calls_in_parallel_and_one_in_series(geo):
    """The price of overlapping: every call is already in flight when the first answer is read. Reported, not hidden."""
    series = geo.sd.estimate(lambda lat, lon, radius_m: status("TLS_ERROR"), *ORIGIN, workers=1)
    parallel = geo.sd.estimate(lambda lat, lon, radius_m: status("TLS_ERROR"), *ORIGIN)
    assert (series.n_lookups, parallel.n_lookups) == (1, 7)
    assert series.verdict == parallel.verdict == "TRANSPORT_ERROR"


def test_an_exception_in_a_worker_reaches_the_caller(geo):
    inner = NearestProvider(straight_drive(ORIGIN, 90.0))

    def lookup(lat, lon, radius_m):
        if len(inner.calls) == 3:
            raise ConnectionResetError("boom")
        return inner(lat, lon, radius_m)

    with pytest.raises(ConnectionResetError):
        geo.sd.estimate(lookup, *ORIGIN)


@pytest.mark.parametrize("bad", [0, -1, 2.5, "7", True])
def test_a_nonsense_worker_count_is_refused(geo, bad):
    with pytest.raises(ValueError):
        geo.sd.estimate(NearestProvider([]), *ORIGIN, workers=bad)


def test_more_workers_than_probe_points_is_fine(geo):
    r = geo.sd.estimate(NearestProvider(straight_drive(ORIGIN, 90.0)), *ORIGIN, workers=64)
    assert r.verdict == "MEASURED"


# O2 ------------------------------------------------------------------------------------------------------------
def test_the_memo_answers_a_repeated_point_without_asking_again(geo):
    inner = NearestProvider(straight_drive(ORIGIN, 90.0))
    memo = geo.sd.LookupMemo(inner)
    first = geo.sd.estimate(memo, *ORIGIN)
    after_first = len(inner.calls)
    second = geo.sd.estimate(memo, *ORIGIN)
    assert after_first == 7 and len(inner.calls) == 7
    assert _result_fields(first) == _result_fields(second)
    assert (memo.hits, memo.misses) == (7, 7)


def test_the_memo_remembers_zero_results_and_nothing_else_that_failed(geo):
    served = {0.0: status("ZERO_RESULTS"), 1.0: status("TLS_ERROR"), 2.0: None,
              3.0: {"status": "OK", "pano_id": "X", "lat": None, "lon": None, "date": None}}
    asked = []

    def inner(lat, lon, radius_m):
        asked.append(lat)
        return served[lat]

    memo = geo.sd.LookupMemo(inner)
    for lat in served:
        memo(lat, 0.0, 10)
        memo(lat, 0.0, 10)
    assert asked == [0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    assert memo(0.0, 0.0, 10)["status"] == "ZERO_RESULTS"


def test_the_memo_key_includes_the_radius(geo):
    inner = NearestProvider(straight_drive(ORIGIN, 90.0))
    memo = geo.sd.LookupMemo(inner)
    memo(*ORIGIN, 10)
    memo(*ORIGIN, 3)
    assert len(inner.calls) == 2


def test_a_caller_cannot_corrupt_the_memo_through_the_returned_dict(geo):
    memo = geo.sd.LookupMemo(NearestProvider(straight_drive(ORIGIN, 90.0)))
    memo(*ORIGIN, 10)
    from_cache = memo(*ORIGIN, 10)
    from_cache["pano_id"] = "TAMPERED"
    assert memo(*ORIGIN, 10)["pano_id"] != "TAMPERED"
    assert memo.hits == 2


def test_two_memos_share_nothing(geo):
    inner = NearestProvider(straight_drive(ORIGIN, 90.0))
    a, b = geo.sd.LookupMemo(inner), geo.sd.LookupMemo(inner)
    a(*ORIGIN, 10)
    b(*ORIGIN, 10)
    assert len(inner.calls) == 2


def test_the_memo_is_safe_under_threads(geo):
    inner = NearestProvider(straight_drive(ORIGIN, 90.0))
    memo = geo.sd.LookupMemo(inner)
    out = []

    def work():
        for _ in range(20):
            out.append(geo.sd.estimate(memo, *ORIGIN, workers=1).bearing_deg)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(out)) == 1 and memo.hits + memo.misses == 8 * 20 * 7
    assert memo.misses >= 7 and len(inner.calls) == memo.misses


# O4 ------------------------------------------------------------------------------------------------------------
def test_the_line_fit_matches_an_independent_eigen_decomposition(geo):
    """O4: closed-form principal axis against numpy eigh, over random scatters of 2 to 7 points."""
    rng = np.random.default_rng(20261026)
    worst_b = worst_r = 0.0
    for _ in range(3000):
        n = int(rng.integers(2, 8))
        base = rng.uniform(0, 180)
        d = rng.uniform(-40, 40, n)
        noise = rng.choice([0.0, 0.05, 0.5, 3.0])
        pts = np.column_stack([d * math.sin(math.radians(base)), d * math.cos(math.radians(base))]) \
            + rng.normal(0, noise, (n, 2))
        bearing, resid = geo.sd._fit_line([tuple(p) for p in pts])
        ref = oracle_fit(pts, 0)
        if n > 2:
            worst_r = max(worst_r, abs(resid - ref["resid"]))
        if n == 2 or ref["resid"] > 0.02:
            worst_b = max(worst_b, und(bearing, ref["wide"]))
        assert 0.0 <= bearing < 180.0
    # The oracle takes the square root of an eigenvalue of c.T @ c, which for a perfectly straight scatter is
    # roundoff of order 1e-13 and so reads 3e-7 m; the bound is the oracle's own precision, 1000 times below the gate.
    assert worst_b < 1e-6 and worst_r < 1e-6


@pytest.mark.parametrize("points,bearing", [([(0, 0), (0, 5)], 0.0), ([(0, 0), (5, 0)], 90.0),
                                            ([(0, 0), (3, 3), (-3, -3)], 45.0), ([(0, 0), (-3, 3), (3, -3)], 135.0),
                                            ([(1, 1), (1, 2), (1, 3), (1, -4)], 0.0)])
def test_the_line_fit_on_axes_and_diagonals(geo, points, bearing):
    b, resid = geo.sd._fit_line(points)
    assert und(b, bearing) < 1e-9 and resid < 1e-9


def test_the_line_fit_residual_of_two_points_is_exactly_zero_and_of_one_is_none(geo):
    assert geo.sd._fit_line([(0, 0), (4, 1)])[1] == 0.0
    assert geo.sd._fit_line([(0, 0)]) == (None, None)
    assert geo.sd._fit_line([]) == (None, None)


def test_a_straight_drive_has_no_spread_to_the_precision_of_the_coordinates(geo):
    pts = [(k * 12.0 * math.sin(0.7), k * 12.0 * math.cos(0.7)) for k in range(-3, 4)]
    assert geo.sd._fit_line(pts)[1] < 1e-9


def test_spacing_is_the_median_gap_of_the_drive_ordered_by_distance_to_the_camera(geo):
    """Along the street at 0, 10, -14 and 40 m: the gaps in order of distance are 10, 24 and 54 m, median 24, mean 29.3."""
    bearing = 30.0
    panos = [pano(f"S{k}", place(ORIGIN, bearing, a)) for k, a in enumerate((0.0, 10.0, -14.0, 40.0))]
    r = geo.sd.estimate(ScriptedProvider(ORIGIN, panos), *ORIGIN, workers=1)
    assert r.verdict == "MEASURED" and r.n_same_drive == 4
    assert abs(r.spacing_m - 24.0) < 0.01


# --- Tests that pin the baseline behaviour and the fixes of module 1b ---------------------------------
# The pins (chord and capture date, strict gates, ties) pass on the baseline code and exist so that a regression
# cannot pass unnoticed; the fix tests (distance to the camera, probe order, coincident panoramas, missing coordinates,
# transient status) fail on the baseline code.
EXACT_STEP = 2.0 ** -13   # degrees of latitude: exactly representable, so two panoramas at +/- this are exactly equidistant


def _north_south_drive(origin):
    """Four panoramas on a drive that runs almost due north: the nearest pair leans east of north, the whole drive west."""
    en = [(0.0, 0.0), (0.05, 12.0), (-0.12, 24.0), (-0.10, -12.5)]
    return en, [pano(f"N{i}", place(origin, 0.0, north, -east)) for i, (east, north) in enumerate(en)]


def test_the_chord_to_line_disagreement_is_taken_across_the_0_180_wrap(geo):
    """Chord 0.24 deg, wider line 179.99 deg: as undirected lines they differ by 0.24 deg, as plain numbers
    by 179.8, which would be REFUSED. A drive that runs north-south sits on the wrap, so this is the common case."""
    en, panos = _north_south_drive(ORIGIN)
    expect = oracle_fit(en, camera_index=0)
    assert expect["chord"] < 1.0 and expect["wide"] > 179.0 and abs(expect["chord"] - expect["wide"]) > 170.0
    r = geo.sd.estimate(ScriptedProvider(ORIGIN, panos), *ORIGIN)
    assert r.verdict == "MEASURED", (r.verdict, r.reason)
    assert r.chord_line_disagree_deg == pytest.approx(expect["disagree"], abs=0.05) and r.chord_line_disagree_deg < 1.0


def test_a_pass_of_the_same_year_and_another_month_is_another_drive(geo):
    """DOCUMENTATION limit 4: the capture date is compared at month resolution. A panorama of the same
    year but another month, and one with no date at all, are not on the camera's drive: either would add 4 m of spread."""
    panos = straight_drive(ORIGIN, 90.0)
    panos.append(pano("JUL", place(ORIGIN, 90.0, 2.0, 4.0), "2024-07"))
    panos.append(pano("UND", place(ORIGIN, 90.0, -3.0, -4.0), None))
    r = geo.sd.estimate(NearestProvider(panos), *ORIGIN)
    assert r.n_panoramas == 5, "the fixture must reach the estimator"
    assert r.verdict == "MEASURED", (r.verdict, r.reason)
    assert r.n_same_drive == 3 and r.n_dates == 2 and und(r.bearing_deg, 90.0) < 0.003


def test_a_coincident_nearest_pair_has_no_chord(geo):
    """The one declared change from the baseline code: two nearest panoramas closer than the coincidence
    distance give NO_ESTIMATE even when the drive has more panoramas, because the chord of one millimetre has no
    direction. The baseline code would have used it."""
    q = ORIGIN
    panos = [pano("A", q), pano("B", place(q, 90.0, 0.005)), pano("C", place(q, 90.0, 12.0)), pano("D", place(q, 90.0, -12.0))]
    r = geo.sd.estimate(ScriptedProvider(q, panos), *q)
    assert r.verdict == "NO_ESTIMATE" and r.bearing_deg is None and r.n_same_drive == 4
    assert "coincide" in r.reason
    apart = [panos[0], pano("B", place(q, 90.0, 0.02)), panos[2], panos[3]]
    r = geo.sd.estimate(ScriptedProvider(q, apart), *q)
    assert r.verdict != "NO_ESTIMATE" and r.bearing_deg is not None and und(r.bearing_deg, 90.0) < 0.003


def test_the_coincidence_distance_is_a_config_value_with_a_source(geo):
    assert geo.config.COINCIDENT_PANORAMAS_M == 0.01
    assert geo.sd._COINCIDENT_M == geo.config.COINCIDENT_PANORAMAS_M


@pytest.mark.parametrize("gate,field", [("MAX_FIT_RESIDUAL_M", "fit_residual_m"),
                                        ("MAX_CHORD_LINE_DISAGREE_DEG", "chord_line_disagree_deg")])
def test_a_value_exactly_on_a_gate_passes_and_just_over_it_is_refused(geo, monkeypatch, gate, field):
    """The baseline gates are strict (``>``): a spread of exactly 0.30 m or a disagreement of exactly
    8.0 deg passes. The gate is moved onto the value the fixture produces, so the boundary is hit exactly."""
    q = ORIGIN
    a, b, c = pano("A", place(q, 90.0, -12.0)), pano("B", place(q, 90.0, 0.0, 0.60)), pano("C", place(q, 90.0, 12.0))

    def run():
        return geo.sd.estimate(ScriptedProvider(q, [b, c, a]), *q)

    base = run()
    assert base.verdict == "MEASURED", (base.verdict, base.reason)
    on_the_gate = getattr(base, field)
    assert on_the_gate > 0.0
    monkeypatch.setattr(geo.config, gate, on_the_gate)
    assert run().verdict == "MEASURED"
    monkeypatch.setattr(geo.config, gate, on_the_gate * (1.0 - 1e-9))
    assert run().verdict == "REFUSED"


def test_two_panoramas_equally_near_the_query_the_first_in_probe_order_is_the_camera(geo):
    """A tie goes to the first panorama found, as the baseline ``argmin`` did. The two are exactly
    equidistant (same longitude, latitudes +/- 2**-13 degrees, both exact in binary)."""
    lat, lon = ORIGIN
    a = pano("A", (lat + EXACT_STEP, lon), "2024-06")
    b = pano("B", (lat - EXACT_STEP, lon), "2015-01")
    c = pano("C", (lat + 2.0 * EXACT_STEP, lon), "2024-06")
    r = geo.sd.estimate(ScriptedProvider(ORIGIN, [a, b, c]), lat, lon)
    assert r.camera_pano_id == "A" and r.camera_date == "2024-06"
    assert r.n_panoramas == 3 and r.n_same_drive == 2


def test_a_target_exactly_along_the_street_gets_the_street_plus_90_normal(geo):
    """The docstring of ``perpendicular_heading``: a tie returns ``street + 90``."""
    lat, lon = ORIGIN
    north = geo.sd.perpendicular_heading(0.0, ORIGIN, (lat + EXACT_STEP, lon))
    assert north.heading_deg == 90.0 and north.street_to_target_deg == 0.0
    east = geo.sd.perpendicular_heading(90.0, ORIGIN, (lat, lon + EXACT_STEP))
    assert east.heading_deg == 180.0 and east.street_to_target_deg == 0.0


def test_a_target_without_a_camera_is_refused(geo):
    with pytest.raises(ValueError, match="camera"):
        geo.sd.heading_inputs(_measured_result(geo), target=(ORIGIN[0] + EXACT_STEP, ORIGIN[1]))


@pytest.mark.parametrize("pano_id", ["", None])
def test_a_result_without_a_camera_pano_id_gives_no_heading(geo, pano_id, caplog):
    result = _measured_result(geo)
    fake = type(result)(**{**vars(result), "camera_pano_id": pano_id})
    with caplog.at_level("WARNING"):
        assert geo.sd.heading_inputs(fake) == []
    assert "MEASURED" in caplog.text


def test_transport_errors_count_as_empty_positions_for_the_dry_run_guard(geo):
    """A TLS failure everywhere has zero panoramas: five of them in a row are exactly the 'data mask' the
    guard exists for, so they must count and not reset the run."""
    failed = geo.sd.estimate(lambda lat, lon, radius_m: status("TLS_ERROR"), *ORIGIN)
    assert failed.verdict == "TRANSPORT_ERROR" and failed.n_panoramas == 0
    guard = geo.sd.DryRunGuard()
    for _ in range(4):
        guard.observe(failed)
    with pytest.raises(RuntimeError, match="consecutive positions"):
        guard.observe(failed)


def test_the_fitted_bearing_is_folded_into_0_180_even_on_a_vertical_line(geo):
    """A vertical line with an east offset below the rounding of the arctangent gives an angle of exactly
    minus pi, whose bearing is exactly 180.0; without the fold the result would leave [0, 180)."""
    bearing, _ = geo.sd._fit_line([(0.0, 0.0), (-1e-17, 12.0)])
    assert 0.0 <= bearing < 180.0


# Distance to the camera ---------------------------------------------------------------------------------------
def test_the_distance_from_the_query_to_the_camera_is_reported(geo):
    """The ring is centred on the query and the camera is the panorama nearest to it, so the verdict depends
    on where the caller starts. The distance is a scalar, not a position (decision D7)."""
    panos = straight_drive(ORIGIN, 90.0)
    off = place(ORIGIN, 90.0, 0.0, 4.0)
    r = geo.sd.estimate(NearestProvider(panos), *off)
    assert r.camera_pano_id == "P1"
    assert r.query_to_camera_m == pytest.approx(4.0, abs=0.001)
    at = geo.sd.estimate(NearestProvider(panos), *ORIGIN)
    assert at.query_to_camera_m == pytest.approx(0.0, abs=1e-6)


def test_no_camera_no_distance(geo):
    empty = geo.sd.estimate(NearestProvider([]), *ORIGIN)
    failed = geo.sd.estimate(lambda lat, lon, radius_m: status("TLS_ERROR"), *ORIGIN)
    single = geo.sd.estimate(ScriptedProvider(ORIGIN, [pano("A", ORIGIN)]), *ORIGIN)
    assert empty.query_to_camera_m is None and failed.query_to_camera_m is None and single.query_to_camera_m is None
    assert single.camera_pano_id is None


# Probe order of answers ---------------------------------------------------------------------------------------
def _failing_lookup(raise_at=(), status_at=None):
    """A lookup over a straight drive that raises at some ring indices and answers a bad status at others."""
    inner = ScriptedProvider(ORIGIN, straight_drive(ORIGIN, 90.0))
    status_at = status_at or {}

    def lookup(lat, lon, radius_m):
        i = inner.ring_index(lat, lon)
        if i in raise_at:
            raise ConnectionResetError(f"boom at {i}")
        if i in status_at:
            return status(status_at[i])
        return inner(lat, lon, radius_m)

    return lookup


@pytest.mark.parametrize("workers", [2, 3, 7, None])
@pytest.mark.parametrize("raise_at,status_at", [((2,), {1: "UNKNOWN_ERROR"}),
                                                ((1,), {2: "UNKNOWN_ERROR"}),
                                                ((3, 5), {}),
                                                ((6,), {4: "TLS_ERROR"}),
                                                ((), {3: "OVER_QUERY_LIMIT", 5: "TLS_ERROR"})])
def test_the_parallel_probe_meets_a_failure_exactly_as_the_serial_probe_does(geo, workers, raise_at, status_at):
    """Answers are read in probe order: a bad status at an earlier point ends the estimate as a verdict even
    if a later point raised, and an exception at an earlier point reaches the caller even if a later point answered a
    bad status. Whatever the number of threads, the outcome is the serial one (``n_lookups`` aside)."""
    def outcome(w):
        try:
            return "result", _result_fields(geo.sd.estimate(_failing_lookup(raise_at, status_at), *ORIGIN, workers=w))
        except ConnectionResetError as exc:
            return "raised", str(exc)

    assert outcome(workers) == outcome(1)


# Missing coordinates and transient statuses -------------------------------------------------------------------
@pytest.mark.parametrize("camera", [(None, None), (ORIGIN[0], None), (None, ORIGIN[1])])
@pytest.mark.parametrize("with_target", [True, False])
def test_a_camera_with_a_missing_coordinate_is_refused(geo, camera, with_target):
    """``metadata.by_pano`` answers a status with ``lat`` and ``lon`` None during a burst of Google errors;
    handed on as a camera it must stop here, not produce an input with no position or a TypeError later."""
    target = (ORIGIN[0] + EXACT_STEP, ORIGIN[1]) if with_target else None
    with pytest.raises(ValueError, match="camera"):
        geo.sd.heading_inputs(_measured_result(geo), camera=camera, target=target)


def test_a_transport_failure_carries_the_status_that_caused_it(geo):
    """A runner that retries later must tell a transient status from a permanent one."""
    result = geo.sd.estimate(lambda lat, lon, radius_m: status("OVER_QUERY_LIMIT"), *ORIGIN)
    with pytest.raises(geo.sd.TransportFailure) as caught:
        geo.sd.heading_inputs(result)
    assert caught.value.transport_status == "OVER_QUERY_LIMIT"
    assert result.reason in str(caught.value)
    assert geo.sd.TransportFailure("no status given").transport_status is None
