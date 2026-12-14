"""East north tangent plane on the WGS84 ellipsoid, and bearings; standard library only.

The plane touches the ellipsoid at a reference point (height zero). ``to_en`` maps a latitude and longitude on the ellipsoid
to east and north metres in that plane through earth centred coordinates; ``to_latlon`` maps a point of the plane back to
the latitude and longitude of the ellipsoid point below it. Ellipsoid constants: WGS84 semi major axis 6 378 137 m and
inverse flattening 298.257223563, from NGA.STND.0036_1.0.0_WGS84 (2014-07-08), Table 3.1. It is a second copy of the
Earth model of ``geometry/geodesy.py``, kept standard library only; no module of ``report/`` imports another folder of the package.
"""
import math

A = 6378137.0                      # WGS84 semi major axis, m (NGA.STND.0036_1.0.0_WGS84, 2014-07-08, Table 3.1)
F = 1.0 / 298.257223563            # WGS84 flattening (same standard and table)
E2 = F * (2.0 - F)                 # first eccentricity squared


def _ecef(lat, lon, h=0.0):
    """Earth centred, earth fixed coordinates (m) of a geodetic point (degrees, m)."""
    p, l = math.radians(lat), math.radians(lon)
    n = A / math.sqrt(1.0 - E2 * math.sin(p) ** 2)
    return ((n + h) * math.cos(p) * math.cos(l), (n + h) * math.cos(p) * math.sin(l), (n * (1.0 - E2) + h) * math.sin(p))


def _geodetic(x, y, z):
    """Latitude and longitude (degrees) of an earth centred point, by fixed point iteration on the latitude."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - E2))
    for _ in range(20):
        n = A / math.sqrt(1.0 - E2 * math.sin(lat) ** 2)
        new = math.atan2(z + E2 * n * math.sin(lat), p)
        if abs(new - lat) < 1e-15:
            lat = new
            break
        lat = new
    return math.degrees(lat), math.degrees(lon)


class LocalPlane:
    """East north tangent plane at ``(lat0, lon0)``: ``to_en(lat, lon) -> (e, n)`` and ``to_latlon(e, n) -> (lat, lon)``."""

    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = float(lat0), float(lon0)
        self._o = _ecef(self.lat0, self.lon0)
        p, l = math.radians(self.lat0), math.radians(self.lon0)
        self._east = (-math.sin(l), math.cos(l), 0.0)
        self._north = (-math.sin(p) * math.cos(l), -math.sin(p) * math.sin(l), math.cos(p))
        self._up = (math.cos(p) * math.cos(l), math.cos(p) * math.sin(l), math.sin(p))

    def to_en(self, lat, lon):
        x, y, z = _ecef(lat, lon)
        d = (x - self._o[0], y - self._o[1], z - self._o[2])
        return (sum(a * b for a, b in zip(d, self._east)), sum(a * b for a, b in zip(d, self._north)))

    def to_latlon(self, e, n):
        x, y, z = (self._o[k] + e * self._east[k] + n * self._north[k] for k in range(3))
        return _geodetic(x, y, z)


def bearing(e, n):
    """Bearing of the vector (east, north), degrees clockwise from north in [0, 360)."""
    return math.degrees(math.atan2(e, n)) % 360.0
