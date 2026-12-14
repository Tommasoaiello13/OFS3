"""Street direction from the positions of Street View panoramas, and the heading perpendicular to it.

What it does
  Given a query position and a metadata lookup function, it probes a ring of points around the query, collects the
  distinct panoramas the metadata endpoint returns, keeps those of the camera's own drive, and returns the street
  bearing (degrees clockwise from TRUE north, as an undirected line in [0, 180)) with a verdict. Given also a target
  point (the building), ``perpendicular_heading`` turns the street bearing into the facade normal on the target's side.
  The street bearing is the chord of the two nearest same-drive panoramas; the CONFIDENCE comes from the wider fit.

Method
  * Our method: the car drove along the street, so the positions of its panoramas are samples of
    the street, and a straight segment through the panorama at the camera and its neighbour is the street direction.
    The metadata endpoint is free, so the estimate costs nothing and reads no map.
  * One drive only: panoramas of other capture dates (other passes, often another lane) are dropped. The Static API
    reports the capture date at month resolution only, so two passes within one month cannot be told apart.
  * The shortest baseline wins: the chord of the two nearest same-drive panoramas, not a line through all of them.
  * A chord cannot check itself (two points have zero residual), so the wider total-least-squares fit and the
    disagreement between chord and fit are the gates: spread above ``MAX_FIT_RESIDUAL_M`` or disagreement above
    ``MAX_CHORD_LINE_DISAGREE_DEG`` refuses the estimate; fewer than ``MIN_PANOS_FOR_CONFIDENCE`` same-drive
    panoramas leaves it UNCHECKED. Probe geometry and gates are in ``config`` with their sources.
  * Working frame: the WGS84 local east-north plane at the query point (``geodesy.LocalPlane``). Bearings in it are
    against true north, which is the reference of the Street View heading parameter (Maps JavaScript API reference,
    ``StreetViewPov.heading``: "relative to true north"). There is no national grid in this module.

Lookup contract
  ``lookup(lat, lon, radius_m) -> {status, pano_id, lat, lon, date}``, the shape ``acquisition.metadata.lookup``
  returns once its session and key are bound (``functools.partial(metadata.lookup, session=s, api_key=k)``). Only
  ``ZERO_RESULTS`` means "no panorama here". An OK answer without a position, an answer that is not a mapping and any
  other status (``TLS_ERROR``, ``NETWORK_ERROR``, ``OVER_QUERY_LIMIT``, ``UNKNOWN_ERROR``, ...) end the estimate with
  the verdict ``TRANSPORT_ERROR`` and the offending status: a failed call is never evidence of absence (an earlier
  run read 630 TLS failures as "no Street View here").

Verdicts: MEASURED, UNCHECKED, REFUSED, NO_ESTIMATE, TRANSPORT_ERROR.

What it never does
  Read a map, read an image, buy anything, choose stations, hold module state (the TLS trust is that of the ``http``
  module of module 1a), or persist panorama positions: the typed result keeps the bearing, the verdict, counts,
  diagnostics and the camera pano id, never the list of panoramas. It does not claim the facade is parallel to the
  street: that is the working hypothesis, stated in one place (``facade_normals``).
"""
import logging
import math
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .. import config
from . import geodesy

log = logging.getLogger(__name__)

VERDICTS = ("MEASURED", "UNCHECKED", "REFUSED", "NO_ESTIMATE", "TRANSPORT_ERROR")
_COINCIDENT_M = config.COINCIDENT_PANORAMAS_M  # value and origin in config.py


@dataclass
class DirectionResult:
    """What the estimator returns. ``verdict`` is the word the pipeline acts on. No panorama positions are kept."""
    bearing_deg: float | None = None       # undirected street line in [0, 180), clockwise from true north
    verdict: str = "NO_ESTIMATE"
    reason: str = ""
    transport_status: str | None = None    # the offending status when the verdict is TRANSPORT_ERROR
    n_panoramas: int = 0                   # distinct panoramas the probe found
    n_same_drive: int = 0                  # of those, on the camera's own drive
    n_dates: int = 0                       # distinct capture dates seen
    n_lookups: int = 0                     # metadata calls issued: memo hits count, and so do calls already in flight when a bad status is read
    camera_pano_id: str | None = None
    camera_date: str | None = None
    query_to_camera_m: float | None = None  # metres from the query point to the camera panorama; None without a camera
    fit_residual_m: float | None = None    # spread of the wider fit, the confidence
    chord_line_disagree_deg: float | None = None
    spacing_m: float | None = None         # median gap between successive same-drive panoramas ordered by distance to the camera


class TransportFailure(RuntimeError):
    """The metadata lookup failed (TRANSPORT_ERROR). The job stops: nothing was learned about the street.

    ``transport_status`` is the status that ended the estimate (``UNKNOWN_ERROR``, ``OVER_QUERY_LIMIT``, ``TLS_ERROR``,
    ...), so a caller that retries later can tell a transient status from a permanent one."""

    def __init__(self, reason, transport_status=None):
        super().__init__(reason)
        self.transport_status = transport_status


# --- probe -------------------------------------------------------------------------------------------------------
def ring_offsets():
    """Probe offsets in metres ``(east, north)``: the centre, then ``PROBE_AZIMUTHS`` points on the ring."""
    n, r = config.PROBE_AZIMUTHS, config.PROBE_RADIUS_M
    return [(0.0, 0.0)] + [(r * math.sin(2 * math.pi * k / n), r * math.cos(2 * math.pi * k / n)) for k in range(n)]


def _classify(answer):
    """``("OK", panorama) | ("ZERO_RESULTS", None) | (transport_status, None)`` for one lookup answer."""
    if not isinstance(answer, dict):
        return "NO_RESPONSE", None
    status = answer.get("status")
    if status == "OK":
        pid, lat, lon = answer.get("pano_id"), answer.get("lat"), answer.get("lon")
        if not pid or lat is None or lon is None:
            return "MALFORMED_OK", None
        return "OK", {"pano_id": pid, "lat": float(lat), "lon": float(lon), "date": answer.get("date")}
    if status == "ZERO_RESULTS":
        return "ZERO_RESULTS", None
    return str(status), None


class _Raised:
    """An exception a lookup raised in a worker thread, held until its turn in probe order."""

    def __init__(self, exc):
        self.exc = exc


def _guarded(lookup, lat, lon, radius_m):
    """Call the lookup and return its answer, or a :class:`_Raised` holding the exception it raised."""
    try:
        return lookup(lat, lon, radius_m)
    except Exception as exc:
        return _Raised(exc)


def _resolve_workers(workers):
    """``None`` means ``config.PROBE_WORKERS``; anything else must be a whole number of at least 1."""
    n = config.PROBE_WORKERS if workers is None else workers
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"workers must be a whole number of at least 1, got {workers!r}")
    return n


def probe(lookup, lat, lon, *, workers=None):
    """Ring probe around a coordinate. Returns ``(panoramas, n_lookups, transport_status)``.

    Panoramas are the distinct ones in probe order (centre first), so the result does not depend on timing.
    ``transport_status`` is the first non-OK, non-ZERO_RESULTS status in probe order, else None.

    ``workers`` is the number of threads (default ``config.PROBE_WORKERS``, one per probe point). With 1 the points are
    asked one after the other and the probe stops at the first bad status. With more, all points are asked together
    and the answers are READ in probe order, so panoramas, status and every later number are identical to the serial
    run; the price is that ``n_lookups`` counts the calls issued, which on a bad centre point is 7 and not 1. An
    exception raised by the lookup is also held until its turn in probe order, so the outcome is the serial one: a bad
    status at an earlier point ends the estimate as a verdict even if a later point raised, and an exception at an
    earlier point reaches the caller even if a later point answered a bad status.

    The lookup is called from several threads, so it must be thread safe. ``acquisition.metadata.lookup`` is thread
    safe only through a session made by ``acquisition.http.make_session()``, which gives each thread its own session
    and TLS context. A plain ``requests.Session`` shared by the threads is the race measured in ``acquisition/http.py``
    (an expired certificate accepted 16 of 16 times): pass ``workers=1`` with such a session.
    """
    n_workers = _resolve_workers(workers)
    plane = geodesy.LocalPlane(lat, lon)
    points = [plane.to_latlon(east, north) for east, north in ring_offsets()]
    parallel = n_workers > 1
    if parallel:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(points)), thread_name_prefix="ofs3-probe") as pool:
            futures = [pool.submit(_guarded, lookup, la, lo, config.SNAP_RADIUS_M) for la, lo in points]
            answers = [f.result() for f in futures]
    else:
        answers = (lookup(la, lo, config.SNAP_RADIUS_M) for la, lo in points)
    found = {}
    for k, answer in enumerate(answers):
        if isinstance(answer, _Raised):
            raise answer.exc
        status, pano = _classify(answer)
        if status == "OK":
            found.setdefault(pano["pano_id"], pano)
        elif status != "ZERO_RESULTS":
            return list(found.values()), (len(points) if parallel else k + 1), status
    return list(found.values()), len(points), None


class LookupMemo:
    """Remembers the answers of a lookup for the life of the object. The caller holds it; the module keeps
    no state.

    Only a definite answer is remembered: an OK panorama or ZERO_RESULTS. A transport status, a missing answer or an
    OK without a position is never stored, so a retry asks again (the same rule as the ``Memo`` of the acquisition
    module, which does not remember transient results). The key is the exact ``(lat, lon, radius_m)`` asked, so a hit
    needs the very same point: repeated estimates at one query position, or two queries whose ring points coincide.
    The copy handed out is a fresh dict, so a caller cannot change what is remembered. ``hits`` and ``misses`` count
    calls. Thread safe; two threads asking the same new point at once may both reach the lookup, which costs a
    duplicate free call and never a wrong answer.
    """

    def __init__(self, lookup):
        self._lookup = lookup
        self._store = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __call__(self, lat, lon, radius_m):
        key = (lat, lon, radius_m)
        with self._lock:
            cached = self._store.get(key)
            if cached is not None:
                self.hits += 1
                return dict(cached)
            self.misses += 1
        answer = self._lookup(lat, lon, radius_m)
        if _classify(answer)[0] in ("OK", "ZERO_RESULTS"):
            with self._lock:
                self._store[key] = dict(answer)
        return dict(answer) if isinstance(answer, dict) else answer


# --- estimator ---------------------------------------------------------------------------------------------------
def _fit_line(points_en):
    """Total least squares line through points in the east-north plane: ``(undirected bearing in [0,180), rms residual m)``.

    Both coordinates carry error, so the principal direction of the scatter matrix is the right fit rather than a
    regression of one axis on the other. With two points the residual is 0.0 by construction.

    Closed form: for the 2 x 2 scatter matrix of the centred points the principal axis makes the angle
    ``0.5 * atan2(2 Sxy, Sxx - Syy)`` with the east axis, and the residual is the root mean square of the distances to
    that axis, which is ``sqrt(lambda_min / n)``, the quantity the singular value decomposition gave
    (``s[1] / sqrt(n)``). The residual is summed from the distances and not from ``lambda_min`` so that a perfectly
    straight drive reads 1e-14 m and not the 1e-7 m that subtracting two nearly equal eigenvalues would leave."""
    n = len(points_en)
    if n < 2:
        return None, None
    mx = sum(p[0] for p in points_en) / n
    my = sum(p[1] for p in points_en) / n
    sxx = syy = sxy = 0.0
    for x, y in points_en:
        dx, dy = x - mx, y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    c, s = math.cos(theta), math.sin(theta)
    resid = 0.0
    if n > 2:
        resid = math.sqrt(sum((c * (y - my) - s * (x - mx)) ** 2 for x, y in points_en) / n)
    return geodesy.bearing_of_vector(c, s) % 180.0, resid


def estimate(lookup, lat, lon, *, workers=None):
    """Estimate the street direction at ``(lat, lon)`` from panorama positions alone. Returns a :class:`DirectionResult`.

    The ring is centred on the query point and the camera is the panorama NEAREST to it, not necessarily the one the
    caller means. The module does not snap to the camera, so the verdict depends on the start point (16 Dubai points,
    each estimated from the sample point and from the panorama it found: 3 changed verdict). ``query_to_camera_m`` says
    how far the camera was from the query. The replay of the earlier runs started from their original sample points.

    * ``MEASURED``       the chord agrees with the wider fit and the fit is tight;
    * ``UNCHECKED``      only two same-drive panoramas exist, so a lane change between them would pass unnoticed;
    * ``REFUSED``        a gate failed, most often a curve or a lane change;
    * ``NO_ESTIMATE``    fewer than two panoramas on the camera's drive (or the two nearest coincide);
    * ``TRANSPORT_ERROR`` a lookup failed: nothing is known about the street, and absence is NOT concluded.
    """
    panos, calls, bad_status = probe(lookup, lat, lon, workers=workers)
    r = DirectionResult(n_panoramas=len(panos), n_lookups=calls)
    r.n_dates = len({p["date"] for p in panos if p.get("date")})
    if bad_status is not None:
        r.verdict, r.transport_status = "TRANSPORT_ERROR", bad_status
        r.reason = (f"the metadata lookup answered {bad_status!r} at a probe point; a failed call is not evidence "
                    f"that no panorama exists")
        return r
    if len(panos) < 2:
        r.reason = "fewer than two panoramas found by the ring probe"
        return r

    plane = geodesy.LocalPlane(lat, lon)
    xy = [plane.to_en(p["lat"], p["lon"]) for p in panos]
    d0 = [math.hypot(x, y) for x, y in xy]
    j = min(range(len(panos)), key=d0.__getitem__)
    r.camera_pano_id, r.camera_date = panos[j]["pano_id"], panos[j].get("date")
    r.query_to_camera_m = d0[j]

    keep = [k for k, p in enumerate(panos) if p.get("date") == r.camera_date]
    r.n_same_drive = len(keep)
    if len(keep) < 2:
        r.reason = "only one panorama on the camera's own drive"
        return r

    pts = [xy[k] for k in keep]
    cam = xy[j]
    order = sorted(range(len(pts)), key=lambda k: math.hypot(pts[k][0] - cam[0], pts[k][1] - cam[1]))
    two = [pts[order[0]], pts[order[1]]]
    if math.hypot(two[0][0] - two[1][0], two[0][1] - two[1][1]) < _COINCIDENT_M:
        r.reason = "the two nearest panoramas of the drive coincide, so the chord has no direction"
        return r
    chord, _ = _fit_line(two)
    r.bearing_deg = chord

    line, resid = _fit_line(pts)
    r.fit_residual_m = resid
    r.chord_line_disagree_deg = geodesy.undirected_diff(chord, line)
    gaps = sorted(math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]) for a, b in zip(order, order[1:]))
    r.spacing_m = float(statistics.median(gaps)) if gaps else None

    if len(pts) < config.MIN_PANOS_FOR_CONFIDENCE:
        r.verdict = "UNCHECKED"
        r.reason = ("two panoramas on this drive, so the chord has no self-check; a lane change between them "
                    "would not be detected")
        return r
    if resid is not None and resid > config.MAX_FIT_RESIDUAL_M:
        r.verdict = "REFUSED"
        r.reason = (f"the panoramas of this drive do not lie on a line, spread {resid:.2f} m above the "
                    f"{config.MAX_FIT_RESIDUAL_M} m gate: a curve, a junction, or the car changing lane")
        return r
    if r.chord_line_disagree_deg is not None and r.chord_line_disagree_deg > config.MAX_CHORD_LINE_DISAGREE_DEG:
        r.verdict = "REFUSED"
        r.reason = (f"the nearest pair and the whole drive disagree by {r.chord_line_disagree_deg:.1f} degrees, "
                    f"above the {config.MAX_CHORD_LINE_DISAGREE_DEG} gate")
        return r
    r.verdict, r.reason = "MEASURED", "chord of the nearest pair, confirmed by the drive"
    return r


# --- facade normals and the perpendicular heading ------------------------------------------------------------------
def facade_normals(street_bearing_deg):
    """The two candidate facade normals for a street of this bearing: ``(street + 90, street + 270)``, true north.

    Which one to use is decided by which side the building is on, not here. This is the module's only statement about
    facades, the working hypothesis (facade parallel to the street) written as one line so that it has one place to be
    wrong in."""
    if street_bearing_deg is None:
        return None
    return ((street_bearing_deg + 90.0) % 360.0, (street_bearing_deg + 270.0) % 360.0)


@dataclass(frozen=True)
class PerpendicularResult:
    """``heading_deg`` is None without a target; ``normals`` are always both candidates.

    ``street_to_target_deg`` is the undirected angle in [0, 90] between the street and the line from the camera to the
    target. It is a diagnostic only, no gate is applied: near 0 the target lies along the street and the
    side is ambiguous; near 90 the building stands across from the camera."""
    heading_deg: float | None
    normals: tuple
    street_to_target_deg: float | None


def perpendicular_heading(street_bearing_deg, camera, target=None):
    """Heading perpendicular to the street, degrees clockwise from TRUE north.

    ``camera`` and ``target`` are ``(lat, lon)``. With a target, the normal on the target's side is returned (a tie,
    target exactly along the street, returns ``street + 90``). Without a target both normals are returned and the
    caller chooses. A target on the camera raises ``ValueError``: it has no direction."""
    normals = facade_normals(street_bearing_deg)
    if normals is None:
        raise ValueError("a street bearing is required")
    if target is None:
        return PerpendicularResult(None, normals, None)
    to_target = geodesy.bearing_between(camera[0], camera[1], target[0], target[1])
    n1, n2 = normals
    heading = n1 if geodesy.angle_diff(n1, to_target) <= geodesy.angle_diff(n2, to_target) else n2
    return PerpendicularResult(heading, normals, geodesy.undirected_diff(street_bearing_deg, to_target))


# --- wiring: 1b output is the base heading of 1a -----------------------------------------------------------------
def heading_inputs(result, *, camera=None, target=None, accept=("MEASURED",)):
    """Turn a :class:`DirectionResult` into inputs for ``acquisition.streetview.expand`` (the base heading, true north).

    Returns a list of dicts ``{pano_id, base_heading_deg, heading_reference="true_north", caller, [lat, lon]}``: one
    with a ``target`` (the normal on its side), two without (both normals, the caller chooses). ``camera`` is the
    ``(lat, lon)`` of the camera panorama, which the caller reads with ``acquisition.metadata.by_pano`` from
    ``result.camera_pano_id``; the result does not carry positions. The caller checks the ``by_pano`` status first: a
    camera with a missing coordinate (a failed ``by_pano`` during a burst of Google errors) raises ``ValueError``.

    What happens on each verdict is decided here, never silently:
      * ``TRANSPORT_ERROR`` raises :class:`TransportFailure`, which carries ``transport_status``: the job stops.
      * a verdict outside ``accept`` (default only MEASURED) logs a WARNING with the verdict and reason and returns
        ``[]``: no heading is invented and no other source is substituted. To use UNCHECKED the caller says so with
        ``accept=("MEASURED", "UNCHECKED")``.
    """
    if result.verdict == "TRANSPORT_ERROR":
        raise TransportFailure(result.reason, result.transport_status)
    if result.verdict not in accept or result.bearing_deg is None or not result.camera_pano_id:
        log.warning("no heading from the street direction: verdict %s (%s)", result.verdict, result.reason)
        return []
    if target is not None and camera is None:
        raise ValueError("a target needs the camera position")
    if camera is not None and (len(camera) != 2 or any(v is None for v in camera)):
        raise ValueError(f"the camera position needs a latitude and a longitude, got {camera!r}; "
                         f"check the status of the by_pano answer before passing it")
    perpendicular = perpendicular_heading(result.bearing_deg, camera, target)
    headings = [perpendicular.heading_deg] if target is not None else list(perpendicular.normals)
    caller = {"street_bearing_deg": result.bearing_deg, "street_verdict": result.verdict,
              "street_fit_residual_m": result.fit_residual_m,
              "street_chord_line_disagree_deg": result.chord_line_disagree_deg,
              "street_to_target_deg": perpendicular.street_to_target_deg}
    inputs = []
    for heading in headings:
        item = {"pano_id": result.camera_pano_id, "base_heading_deg": heading, "heading_reference": "true_north",
                "caller": dict(caller)}
        if camera is not None:
            item["lat"], item["lon"] = camera
        inputs.append(item)
    return inputs


class DryRunGuard:
    """Stops a run after ``DRY_RUN_LIMIT`` consecutive positions with zero panoramas (caller rule).

    Five empty positions in a row is a transport or key failure wearing a data mask, not an absence of Street View
    (a run on four cities read 630 TLS failures as "no panorama"). The counter belongs to the
    caller's guard object; the module keeps none."""

    def __init__(self, limit=None):
        self.limit = config.DRY_RUN_LIMIT if limit is None else limit
        self.consecutive = 0

    def observe(self, result):
        self.consecutive = self.consecutive + 1 if result.n_panoramas == 0 else 0
        if self.consecutive >= self.limit:
            raise RuntimeError(
                f"{self.consecutive} consecutive positions returned zero panoramas. That is a transport or key "
                f"failure wearing a data mask, not an absence of Street View. Check TLS trust and the API key "
                f"before trusting any row.")


# --- self check ---------------------------------------------------------------------------------------------------
def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def self_check():
    """Offline check on synthetic panoramas: geometry, the drive filter, the transport verdict, the side choice."""
    lat0, lon0 = 48.0, 10.0
    plane = geodesy.LocalPlane(lat0, lon0)
    m, n = geodesy.radii_of_curvature(0.0)
    _require(abs(m - config.WGS84_A * (1.0 - geodesy.WGS84_E2)) < 1e-6 and abs(n - config.WGS84_A) < 1e-6,
             "radii of curvature at the equator")
    _require(abs(geodesy.bearing_of_vector(1.0, 0.0) - 90.0) < 1e-9, "bearing east")
    _require(geodesy.undirected_diff(10.0, 190.0) == 0.0, "undirected difference")
    e, nn = plane.to_en(*plane.to_latlon(13.0, -7.0))
    _require(abs(e - 13.0) < 1e-7 and abs(nn + 7.0) < 1e-7, "plane round trip")
    _require(abs(geodesy.wrap_longitude_diff(-359.98) - 0.02) < 1e-9, "antimeridian wrap")
    b, res = _fit_line([(0, 0), (10, 0), (20, 0)])
    _require(abs(b - 90.0) < 1e-6 and res < 1e-9, "line fit of a straight drive")
    _require(_fit_line([(0, 0), (10, 1), (20, 0)])[1] > 0.3, "a kink has a spread above the gate")
    _require(facade_normals(0.0) == (90.0, 270.0), "facade normals")

    street = 40.0
    drive = [plane.to_latlon(k * 12.0 * math.sin(math.radians(street)), k * 12.0 * math.cos(math.radians(street)))
             for k in (0, 1, -1)]
    stray = plane.to_latlon(0.0, -8.0)
    panoramas = [(f"P{k}", la, lo, "2024-06") for k, (la, lo) in enumerate(drive)] + [("OLD", stray[0], stray[1], "2015-01")]

    def lookup(la, lo, radius):
        best, best_d = None, float("inf")
        for pid, pla, plo, date in panoramas:
            d = geodesy.distance_between_m(la, lo, pla, plo)
            if d < best_d:
                best, best_d = (pid, pla, plo, date), d
        if best is None or best_d > radius:
            return {"status": "ZERO_RESULTS", "pano_id": None, "lat": None, "lon": None, "date": None}
        return {"status": "OK", "pano_id": best[0], "lat": best[1], "lon": best[2], "date": best[3]}

    r = estimate(lookup, lat0, lon0)
    _require(r.verdict == "MEASURED", f"verdict {r.verdict}: {r.reason}")
    _require(geodesy.undirected_diff(r.bearing_deg, street) < 0.003, f"bearing {r.bearing_deg}")
    _require(r.n_dates == 2 and r.n_same_drive == 3, f"drive filter {r.n_dates} dates, {r.n_same_drive} same drive")
    failed = estimate(lambda la, lo, radius: {"status": "TLS_ERROR"}, lat0, lon0)
    _require(failed.verdict == "TRANSPORT_ERROR", "a TLS failure must not read as no panorama")
    target = plane.to_latlon(-30.0 * math.cos(math.radians(street)), 30.0 * math.sin(math.radians(street)))
    side = perpendicular_heading(r.bearing_deg, (lat0, lon0), target)
    _require(geodesy.angle_diff(side.heading_deg, (street + 270.0) % 360.0) < 0.01, "side choice")
    print("self-check ok: the stray panorama of another year was excluded, "
          f"street {r.bearing_deg:.2f} deg true north, verdict {r.verdict}, "
          f"{r.n_same_drive} of {r.n_panoramas} panoramas on the camera's drive, "
          f"perpendicular {side.heading_deg:.2f} deg, a TLS failure gives {failed.verdict}")


if __name__ == "__main__":
    self_check()
