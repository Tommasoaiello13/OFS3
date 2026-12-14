"""Local geometry on the WGS84 ellipsoid: the one owner of the Earth model, bearings and angle differences.

What it does
  Converts latitude and longitude to metres east and north in a local tangent plane at a chosen origin
  (``LocalPlane``), and back; computes bearings clockwise from TRUE north, the distance between two nearby points, and
  the difference between two bearings, directed or taken as undirected lines. Pure Python, standard library only.

Method
  * Earth model: the WGS84 ellipsoid. In the plane at latitude phi0 one degree of latitude is the meridian radius of
    curvature M times pi/180 and one degree of longitude is the prime vertical radius N times cos(phi0) times pi/180:
        M = a (1 - e2) / (1 - e2 sin^2 phi0)^(3/2)        (Snyder 1987, eq. 4-18, radius of curvature in the meridian)
        N = a / (1 - e2 sin^2 phi0)^(1/2)                 (Snyder 1987, eq. 4-20, radius of curvature in the prime
                                                           vertical; east length of a radian of longitude is
                                                           N cos(phi0), eq. 4-21)
        e2 = f (2 - f)
    with a and 1/f from NGA.STND.0036_1.0.0_WGS84 (2014-07-08), Table 3.1, held in ``config``. The equation numbers
    are those of the printed Snyder text; eq. 4-23 of the same text reads
    h = (1 - e2 sin^2 phi)^(3/2) dy / [a (1 - e2) dphi], which is the same M.
  * The plane is an equirectangular tangent approximation at the origin, not a projection. A bearing taken in it is
    measured from the local meridian of the origin, which is TRUE north to within the meridian convergence between the
    origin and the point (about 0.5 * delta_lambda * sin(phi), 7e-5 degrees at 13 m and 2e-4 degrees at 40 m at
    latitude 49, measured). No national grid is involved, so there is no grid-to-true correction to forget.
  * Longitude differences are wrapped into [-180, 180) so that a street across the antimeridian is 0.02 degrees wide,
    not 359.98.

What it replaces (so that one quantity has one value)
  Four simpler Earth models give the same quantity: 111 000 m per degree, 111 320 m per degree,
  the sphere of 6 371 000 m (equirectangular plane without wrap), and the sphere of 6 371 008.8 m. Against the geodesic
  on the WGS84 ellipsoid, at 48.87 N and 13 m, they place a point wrong by 0.062, 0.025, 0.039 and 0.039 m; this plane
  by 0.000018 m (replay of stored Paris rows).

What it never does
  Read a map, call a service, hold state between calls, or compute survey-grade geodesics over long baselines: the
  plane is used well inside one kilometre (bearing error below 0.01 degrees at 1 km: a bound that the tests assert
  against a Vincenty direct solution, not a measured value). Two coincident points have no bearing and raise
  ``ValueError``; an earlier implementation returned 0.0 (due north) without a word.

References
  Snyder, J. P. (1987), "Map Projections: A Working Manual", U.S. Geological Survey Professional Paper 1395.
  National Geospatial-Intelligence Agency (2014), "Department of Defense World Geodetic System 1984: Its Definition
    and Relationships with Local Geodetic Systems", NGA.STND.0036_1.0.0_WGS84, version 1.0.0.
  Vincenty, T. (1975), "Direct and inverse solutions of geodesics on the ellipsoid with application of nested
    equations", Survey Review 23(176), 88-93.
"""
import math

from .. import config

WGS84_A = config.WGS84_A
WGS84_INV_F = config.WGS84_INV_F
WGS84_F = 1.0 / WGS84_INV_F
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def radii_of_curvature(lat_deg):
    """Meridian and prime vertical radii of curvature ``(M, N)`` in metres at a geodetic latitude (Snyder 4-18, 4-20)."""
    s2 = math.sin(math.radians(lat_deg)) ** 2
    w = math.sqrt(1.0 - WGS84_E2 * s2)
    return WGS84_A * (1.0 - WGS84_E2) / w ** 3, WGS84_A / w


def wrap_longitude_diff(delta_deg):
    """A longitude difference wrapped into [-180, 180) degrees."""
    return (delta_deg + 180.0) % 360.0 - 180.0


class LocalPlane:
    """East-north tangent plane at ``(lat0, lon0)``, in metres, on the WGS84 ellipsoid.

    ``to_en(lat, lon) -> (east_m, north_m)`` and ``to_latlon(east_m, north_m) -> (lat, lon)`` are inverse of each other;
    the longitude returned is in [-180, 180). The origin must not be a pole (the east scale is zero there).
    """

    def __init__(self, lat0, lon0):
        if not -90.0 < lat0 < 90.0:
            raise ValueError(f"the plane origin must lie strictly between the poles, got latitude {lat0!r}")
        self.lat0, self.lon0 = float(lat0), float(lon0)
        self.m_per_rad_lat, n = radii_of_curvature(self.lat0)
        self.m_per_rad_lon = n * math.cos(math.radians(self.lat0))

    def to_en(self, lat, lon):
        return (math.radians(wrap_longitude_diff(lon - self.lon0)) * self.m_per_rad_lon,
                math.radians(lat - self.lat0) * self.m_per_rad_lat)

    def to_latlon(self, east_m, north_m):
        return (self.lat0 + math.degrees(north_m / self.m_per_rad_lat),
                wrap_longitude_diff(self.lon0 + math.degrees(east_m / self.m_per_rad_lon)))


def bearing_of_vector(east, north):
    """Bearing of a vector in an east-north plane, degrees clockwise from north, in [0, 360)."""
    return (math.degrees(math.atan2(east, north)) + 360.0) % 360.0


def undirected_diff(a, b):
    """Difference between two bearings taken as UNDIRECTED lines, in [0, 90]: 10 and 190 differ by 0. None in, None out."""
    if a is None or b is None:
        return None
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def angle_diff(a, b):
    """Smallest difference between two DIRECTED bearings, in [0, 180]: 10 and 350 differ by 20."""
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def bearing_between(lat1, lon1, lat2, lon2):
    """Bearing from point 1 to point 2 in the tangent plane at point 1 (true north, clockwise), for nearby points."""
    east, north = LocalPlane(lat1, lon1).to_en(lat2, lon2)
    if math.hypot(east, north) < 1e-6:
        raise ValueError("two coincident points have no bearing")
    return bearing_of_vector(east, north)


def distance_between_m(lat1, lon1, lat2, lon2):
    """Distance in metres between two nearby points, in the tangent plane at point 1."""
    return math.hypot(*LocalPlane(lat1, lon1).to_en(lat2, lon2))
