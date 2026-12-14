"""run/grid_points.py: the grid it writes is read back by ``ofs3.run --inputs`` and keeps its geometry.

Runs the module as the README does (``python -m ofs3.run.grid_points`` in a subprocess), on a temporary inputs file; no
network, no key.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from ofs3 import config
from ofs3.live_map import inputs
from ofs3.run import grid_points
from ofs3.run.__main__ import saved_argv

CENTRE = (48.838921, 2.350996)
# The folder that holds the ``ofs3`` package, so that ``-m ofs3.run.grid_points`` resolves in the subprocess.
PACKAGE_PARENT = str(Path(__file__).resolve().parents[2])


def _env():
    env = {k: v for k, v in os.environ.items() if k != config.ENV_API_KEY}
    env["PYTHONPATH"] = os.pathsep.join([PACKAGE_PARENT] + [p for p in [env.get("PYTHONPATH")] if p])
    return env


def _call(*args):
    return subprocess.run([sys.executable, "-m", "ofs3.run.grid_points", *args],
                          capture_output=True, text=True, env=_env())


def _run(tmp_path, radius, step, centre="%f,%f" % CENTRE):
    out = tmp_path / "grid.json"
    done = _call(centre, str(radius), str(step), str(out))
    assert done.returncode == 0, done.stderr
    return out, done.stdout


def _targets(out):
    return json.loads(out.read_text(encoding="utf-8"))["entries"][0]["targets"]


def _refused(tmp_path, centre, radius, step, words):
    out = tmp_path / "refused.json"
    done = _call(centre, str(radius), str(step), str(out))
    assert done.returncode != 0
    assert words in done.stderr, done.stderr
    assert not out.exists()


def test_grid_count_and_read_back(tmp_path):
    """300 m and 100 m: the lattice points (i, j) with i^2 + j^2 <= 9, that is 29; one saved entry with id and command."""
    out, stdout = _run(tmp_path, 300, 100)
    assert stdout.startswith("29 points every 100 m within 300 m")
    entry = inputs.pick("last", file=out)
    assert entry["kind"] == "points" and len(entry["targets"]) == 29
    assert entry["id"] and entry["command"].startswith("python -m ofs3.run")


def test_grid_read_back_by_run_inputs(tmp_path):
    """``ofs3.run --inputs`` turns the saved grid into the targets after ``--``, in the order written."""
    out, _ = _run(tmp_path, 300, 100)
    argv = saved_argv(["--out", str(tmp_path / "OUT")], str(out), "last")
    assert argv[:3] == ["--out", str(tmp_path / "OUT"), "--"]
    assert argv[3:] == _targets(out)


def test_grid_points_inside_radius_and_spaced(tmp_path):
    """Every point within the radius of the centre and the nearest neighbour at the step, to 0.5 % (local metres)."""
    out, _ = _run(tmp_path, 250, 50)
    pts = [tuple(map(float, t.split(","))) for t in _targets(out)]
    m_lat, m_lon = 111320.0, 111320.0 * math.cos(math.radians(CENTRE[0]))
    xy = [((lon - CENTRE[1]) * m_lon, (lat - CENTRE[0]) * m_lat) for lat, lon in pts]
    assert all(math.hypot(x, y) <= 250.0 + 0.1 for x, y in xy)
    nearest = [min(math.hypot(x - u, y - v) for u, v in xy if (u, v) != (x, y)) for x, y in xy]
    assert all(abs(d - 50.0) < 0.25 for d in nearest)


def _wgs84_metres_per_degree(lat_deg):
    """``(m per degree of latitude, m per degree of longitude)`` on the WGS84 ellipsoid at ``lat_deg``.

    Radii of curvature of the ellipsoid: meridian ``M = a (1 - e^2) / (1 - e^2 sin^2 lat)^(3/2)`` and prime vertical
    ``N = a / sqrt(1 - e^2 sin^2 lat)``; a degree of latitude is ``pi / 180 * M``, a degree of longitude
    ``pi / 180 * N cos lat``. Constants ``a = 6378137 m`` and ``1 / f = 298.257223563``: National Imagery and Mapping
    Agency, "Department of Defense World Geodetic System 1984", TR8350.2, 3rd edition, 2000, table 3.1. Written here
    on its own, so that the test does not check the module against its own constant."""
    a, f = 6378137.0, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    s2 = math.sin(math.radians(lat_deg)) ** 2
    meridian = a * (1.0 - e2) / (1.0 - e2 * s2) ** 1.5
    prime_vertical = a / math.sqrt(1.0 - e2 * s2)
    return math.pi / 180.0 * meridian, math.pi / 180.0 * prime_vertical * math.cos(math.radians(lat_deg))


def test_grid_spacing_against_wgs84():
    """Neighbours along a row and along a column are one step apart on the WGS84 ellipsoid: to 0.5 % at Paris, to
    1 % at the equator and at 60 degrees south.

    The module works on a sphere (111320 m per degree); this test measures its grid with the ellipsoid instead, so a
    wrong constant in the module cannot pass by being used on both sides. The sphere is worst at the equator, where a
    degree of latitude of the ellipsoid is 110574 m, 0.67 % under the sphere's: that is why the bound away from Paris
    is 1 % and not 0.5 %."""
    step = 100.0
    for lat0, lon0, bound in ((CENTRE[0], CENTRE[1], 0.005), (0.5, 10.0, 0.01), (-60.0, -70.0, 0.01)):
        m_lat, m_lon = _wgs84_metres_per_degree(lat0)
        pts = [tuple(map(float, t.split(","))) for t in grid_points.grid(lat0, lon0, 300.0, step)]
        rows = sorted(set(lat for lat, _ in pts))
        north = [(b - a) * m_lat for a, b in zip(rows, rows[1:])]
        centre_row = sorted(lon for lat, lon in pts if abs(lat - lat0) < 1e-7)
        east = [(b - a) * m_lon for a, b in zip(centre_row, centre_row[1:])]
        assert len(north) == 6 and len(east) == 6
        assert all(abs(d - step) < bound * step for d in north), (lat0, north)
        assert all(abs(d - step) < bound * step for d in east), (lat0, east)


def test_radius_smaller_than_step_is_the_centre(tmp_path):
    """A radius below the step keeps the centre alone."""
    out, stdout = _run(tmp_path, 40, 100)
    assert stdout.startswith("1 points") and _targets(out) == ["%.6f,%.6f" % CENTRE]


def test_count_equals_grid():
    """``count`` predicts the length of ``grid`` exactly, including radii that fall on a lattice point."""
    for radius, step in ((300, 100), (250, 50), (500, 100), (40, 100), (1000, 37), (707.1068, 100)):
        assert grid_points.count(radius, step) == len(grid_points.grid(CENTRE[0], CENTRE[1], radius, step))


def test_longitude_wrapped_at_the_antimeridian(tmp_path):
    """A centre next to 180 degrees east writes its eastern points as longitudes just above -180."""
    out, _ = _run(tmp_path, 300, 100, centre="0,179.999")
    lons = [float(t.split(",")[1]) for t in _targets(out)]
    assert all(-180.0 <= lon < 180.0 for lon in lons)
    assert any(lon < -179.0 for lon in lons)


def test_non_positive_step_exits_non_zero(tmp_path):
    """A step of 0 or below is refused with a clear message and no file is written."""
    for step in ("0", "-100"):
        _refused(tmp_path, "%f,%f" % CENTRE, 300, step, "positive")


def test_infinite_and_nan_refused(tmp_path):
    """inf and nan radius or step are refused before any point is built."""
    centre = "%f,%f" % CENTRE
    _refused(tmp_path, centre, "inf", 100, "finite")
    _refused(tmp_path, centre, 300, "inf", "finite")
    _refused(tmp_path, centre, "nan", 100, "finite")
    _refused(tmp_path, centre, 300, "nan", "finite")
    _refused(tmp_path, "nan,2.35", 300, 100, "finite")


def test_centre_out_of_range_refused(tmp_path):
    """Latitude beyond the tangent plane's range, longitude beyond 180, and a circle reaching the pole are refused."""
    _refused(tmp_path, "95,2.35", 300, 100, "latitude")
    _refused(tmp_path, "48.8,181", 300, 100, "longitude")
    _refused(tmp_path, "84.9,2.35", 500000, 100000, "beyond 89")


def test_too_many_points_refused(tmp_path):
    """1000 m at 1 m (3.14 million points) is refused before the list is built."""
    _refused(tmp_path, "%f,%f" % CENTRE, 1000, 1, "more than %d" % grid_points.MAX_POINTS)


def test_huge_row_refused_without_counting(tmp_path):
    """9000 km at 1 mm (inside the 89 degree limit at the equator) is refused at once, before the rows are counted."""
    started = time.perf_counter()
    _refused(tmp_path, "0,0", 9e6, 0.001, "more than %d points" % grid_points.MAX_POINTS)
    assert time.perf_counter() - started < 10.0


def test_nothing_written_exits_one(tmp_path, monkeypatch, capsys):
    """When ``inputs.save`` writes nothing (it returns None) the command says so and exits 1, with no success line."""
    monkeypatch.setattr(grid_points.inputs, "save", lambda *a, **k: None)
    assert grid_points.main(["%f,%f" % CENTRE, "300", "100", str(tmp_path / "grid.json")]) == 1
    captured = capsys.readouterr()
    assert "nothing written" in captured.err and "points every" not in captured.out


def test_help_exits_zero():
    """``--help`` lists the four arguments and exits 0."""
    done = _call("--help")
    assert done.returncode == 0
    for name in ("centre", "radius_m", "step_m", "out"):
        assert name in done.stdout
