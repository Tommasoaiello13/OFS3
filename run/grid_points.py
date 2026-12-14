"""Points every STEP metres inside a circle of RADIUS metres around a centre, written as an ofs3 inputs file.

Usage, with the project's Python, from the folder that holds ``ofs3``:

    python -m ofs3.run.grid_points 48.838921,2.350996 300 100 grid.json

writes ``grid.json`` in the shape of ``live_map/inputs.py`` (one ``points`` entry), so that

    python -m ofs3.run --inputs grid.json --out OUT

reads the points back as if they had been typed by hand. Geometry: a local tangent plane at the centre, 111320 m per
degree of latitude and 111320 cos(lat) m per degree of longitude, that is a sphere. Against the WGS84 ellipsoid at Paris
latitude (48.84 degrees) a degree of longitude is 1.00190 times the sphere's and a degree of latitude 0.99898 times, so
a 100 m step lands about 100.19 m apart east to west and 99.90 m apart north to south; the change of cos(lat) across
1 km adds about 0.02 %. Each grid point is one target, exactly as a point typed by hand: points closer than a
building's width can give the same building more than once.
"""
import argparse
import math
import sys

from ..live_map import inputs

M_PER_DEG_LAT = 111320.0
# Largest grid written. One point is one target of the run, so a grid is meant to cover streets, not a region: 10 000
# points are a 1 km radius at about 18 m, or a 560 m radius at 10 m. The cap stops a slip of units (a step typed in
# metres where kilometres were meant) before the list is built: 1000 m at 1 m is 3.14 million points and was measured
# at 213 MB.
MAX_POINTS = 10000
# Largest centre latitude, and the latitude the circle may not reach: near a pole cos(lat) goes to zero and a metre east
# becomes an unbounded number of degrees, so the tangent plane above no longer holds.
MAX_CENTRE_LAT = 85.0
MAX_CIRCLE_LAT = 89.0


def _inside(north, east, radius_m):
    return north * north + east * east <= radius_m * radius_m


def count(radius_m, step_m):
    """The number of points ``grid`` returns, row by row, without building them (the same test as ``grid``)."""
    n = int(radius_m // step_m)
    total = 0
    for i in range(-n, n + 1):
        north = i * step_m
        if not _inside(north, 0.0, radius_m):
            continue
        jm = int(math.sqrt(max(0.0, radius_m * radius_m - north * north)) // step_m)
        while _inside(north, (jm + 1) * step_m, radius_m):
            jm += 1
        while jm > 0 and not _inside(north, jm * step_m, radius_m):
            jm -= 1
        total += 2 * jm + 1
    return total


def _wrap_lon(lon):
    """Longitude in [-180, 180)."""
    return (lon + 180.0) % 360.0 - 180.0


def grid(lat0, lon0, radius_m, step_m):
    """The points ``"lat,lon"`` of the square lattice of side ``step_m`` centred on the centre, kept within ``radius_m``."""
    m_lat, m_lon = M_PER_DEG_LAT, M_PER_DEG_LAT * math.cos(math.radians(lat0))
    n = int(radius_m // step_m)
    points = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            north, east = i * step_m, j * step_m
            if _inside(north, east, radius_m):
                points.append("%.6f,%.6f" % (lat0 + north / m_lat, _wrap_lon(lon0 + east / m_lon)))
    return points


def _positive(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive number of metres, got %s" % text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be a positive finite number of metres, got %s" % text)
    return value


def _centre(text):
    try:
        lat, lon = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("must be LAT,LON in decimal degrees, got %s" % text)
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise argparse.ArgumentTypeError("must be finite LAT,LON, got %s" % text)
    if abs(lat) > MAX_CENTRE_LAT:
        raise argparse.ArgumentTypeError("latitude must be within -%g and %g degrees, got %s"
                                         % (MAX_CENTRE_LAT, MAX_CENTRE_LAT, text))
    if abs(lon) > 180.0:
        raise argparse.ArgumentTypeError("longitude must be within -180 and 180 degrees, got %s" % text)
    return lat, lon


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m ofs3.run.grid_points",
                                     description="Write a grid of points as an ofs3 inputs file.")
    parser.add_argument("centre", type=_centre, help="centre of the circle, LAT,LON in decimal degrees")
    parser.add_argument("radius_m", type=_positive, help="radius of the circle in metres")
    parser.add_argument("step_m", type=_positive, help="distance between neighbouring points in metres")
    parser.add_argument("out", help="inputs file to write, read back by python -m ofs3.run --inputs")
    args = parser.parse_args(argv)
    lat0, lon0 = args.centre
    if abs(lat0) + args.radius_m / M_PER_DEG_LAT > MAX_CIRCLE_LAT:
        parser.error("the circle reaches beyond %g degrees of latitude: take a smaller radius" % MAX_CIRCLE_LAT)
    # The centre row alone holds 2n + 1 points: when it already passes the cap, refuse before ``count`` walks 2n + 1
    # rows (a radius of thousands of kilometres at a millimetre step would loop for hours).
    if 2 * int(args.radius_m // args.step_m) + 1 > MAX_POINTS:
        parser.error("more than %d points: take a larger step or a smaller radius" % MAX_POINTS)
    total = count(args.radius_m, args.step_m)
    if total > MAX_POINTS:
        parser.error("%d points is more than %d: take a larger step or a smaller radius" % (total, MAX_POINTS))
    points = grid(lat0, lon0, args.radius_m, args.step_m)
    # inputs.save adds the bookkeeping (id, saved_at, command) that ``ofs3.run --inputs`` reads; it returns None (and
    # prints why) when nothing was written.
    if inputs.save(dict(kind="points", targets=points), "cli", file=args.out) is None:
        print("python -m ofs3.run.grid_points: nothing written to %s" % args.out, file=sys.stderr)
        return 1
    print("%d points every %g m within %g m of %.6f,%.6f -> %s"
          % (len(points), args.step_m, args.radius_m, lat0, lon0, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
