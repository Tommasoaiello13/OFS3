"""The grid, the frame readings and the building intervals, on arrays made by hand."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from ofs3.geometry import geodesy
from ofs3.orthophoto import canvas
from ofs3.run import batch, buildings, frames, grid, walk
from ofs3.run.select import axes


def test_grid_covers_the_wall():
    tiles, uncovered = grid.tiles_for(-17.0, 60.0)
    assert uncovered == 0
    assert all(abs(t["yaw_deg"]) <= grid.HALF_SPAN_DEG for t in tiles)


def test_grid_does_not_depend_on_the_distance():
    a, _ = grid.wall_points(-10.0, 50.0, d=7.0)
    b, _ = grid.wall_points(-10.0, 50.0, d=1.0)
    assert np.abs(a / 7.0 - b).max() < 1e-12


def test_grid_golden_from_the_study():
    # grid_for(d=8.12, He=18.6) of the study: elevations and tile count of a measured case.
    e_lo = -math.degrees(math.atan2(2.5, 8.12))
    e_hi = grid.upper_elevation(math.degrees(math.atan2(16.1, 8.12)))
    tiles, _ = grid.tiles_for(e_lo, e_hi)
    assert sorted({t["pitch_deg"] for t in tiles}) == [-2.88, 19.62, 42.12, 64.62, 85.0]
    assert len(tiles) == 15


def test_upper_elevation_stops_at_the_cap():
    assert grid.upper_elevation(80.0) == canvas.PITCH_CAP_DEG
    assert grid.upper_elevation(30.0) == pytest.approx(52.5)


def test_rows_stop_under_the_cap():
    assert max(grid.row_pitches(-10.0, 85.0)) <= canvas.PITCH_CAP_DEG


def frame(instances=None, central=None, silent=False, foot=float("nan"), labels=None):
    instances = np.zeros((640, 640), np.int32) if instances is None else instances
    return frames.Frame(labels if labels is not None else np.zeros((640, 640), np.int16), instances,
                        (instances > 0) if central is None else central, silent, int(instances.max()), "COMPLETE", foot)


def test_wall_distance_is_the_camera_height_law():
    assert frames.wall_distance_m(80.0, 2.5) == pytest.approx(320.0 * 2.5 / 80.0)
    assert math.isnan(frames.wall_distance_m(float("nan"), 2.5))


def test_top_elevation_is_read_over_all_the_frames_on_the_central_columns():
    wall = np.zeros((640, 640), np.int16)
    wall[320:, 300:340] = frames.segmentation.BUILDING
    tall_neighbour = wall.copy()
    tall_neighbour[50:, 500:] = frames.segmentation.BUILDING
    central = np.zeros((640, 640), bool)
    central[:, 300:340] = True
    level = frame(central=central, labels=tall_neighbour)
    got = frames.top_elevation([(level, 0.0), (frame(central=central, labels=wall), 35.0)], level)
    assert got == pytest.approx(35.0, abs=0.2)


def test_top_elevation_of_no_building_is_none():
    assert frames.top_elevation([(frame(), 0.0)], frame()) is None


def test_lower_elevation_prefers_the_foot():
    f = frame(foot=320.0)
    assert frames.lowest_elevation(f, 2.5) == (pytest.approx(-45.0), "foot")


@pytest.mark.parametrize("index_centre, centre_row", [(False, 320.0), (True, 319.5)], ids=["studied_320", "index_centre_319_5"])
def test_lower_elevation_falls_back_with_an_alert(capsys, monkeypatch, index_centre, centre_row):
    """The lowest building row is 319; ``canvas.elevation_of_row`` measures it from the principal point row, 320 studied
    (1 px below, atan(1 / 320) = 0.1790 deg) and 319.5 under ``PRINCIPAL_POINT_INDEX_CENTRE``, where the
    centre of row 319 is half a pixel above the optical axis (atan(0.5 / 320) = 0.0895 deg). Both pinned, neither loosened."""
    monkeypatch.setattr(canvas.config, "PRINCIPAL_POINT_INDEX_CENTRE", index_centre)
    labels = np.zeros((640, 640), np.int16)
    labels[100:320, :] = frames.segmentation.BUILDING
    e, source = frames.lowest_elevation(frame(labels=labels), 2.5)
    assert source == "lowest building row"
    assert e == pytest.approx(math.degrees(math.atan((centre_row - 319.0) / 320.0)))
    assert e == pytest.approx(0.0895245826 if index_centre else 0.1790, abs=1e-4)
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


def two_buildings():
    ids = np.zeros((640, 640), np.int32)
    ids[100:500, 40:300] = 1
    ids[100:500, 300:600] = 2
    return ids


def test_columns_map_to_the_street_with_the_viewers_left_positive():
    got = buildings.intervals(frame(two_buildings()), 0.0, 8.0)
    by_lo = sorted(got, key=lambda i: i.lo)
    # The right hand instance (columns 300 to 599) lies at lower s: s = -(col - 320) d / f.
    assert by_lo[0].lo == pytest.approx(-(600 - 320) * 8.0 / 320.0)
    assert by_lo[0].hi == pytest.approx(-(300 - 320) * 8.0 / 320.0)
    assert by_lo[1].hi == pytest.approx(-(40 - 320) * 8.0 / 320.0)


def test_an_interval_at_the_frame_edge_is_open_on_that_end():
    ids = np.zeros((640, 640), np.int32)
    ids[100:500, 0:300] = 1
    iv = buildings.intervals(frame(ids), 0.0, 8.0)[0]
    assert iv.open_hi and not iv.open_lo


def test_a_silent_frame_gives_one_interval():
    central = np.zeros((640, 640), bool)
    central[:, 100:500] = True
    got = buildings.intervals(frame(two_buildings(), central=central, silent=True), 0.0, 8.0)
    assert len(got) == 1


def test_slivers_are_not_buildings():
    ids = np.zeros((640, 640), np.int32)
    ids[100:500, 300:310] = 1
    assert buildings.intervals(frame(ids), 0.0, 8.0) == []


def iv(lo, hi, open_lo=False, open_hi=False):
    return buildings.Interval(lo, hi, open_lo, open_hi, "x")


def test_two_stations_seeing_one_building_merge():
    merged = buildings.merge([iv(0.0, 10.0), iv(1.0, 11.0)])
    assert len(merged) == 1
    assert (merged[0]["lo"], merged[0]["hi"], merged[0]["seen"]) == (0.0, 11.0, 2)


def test_neighbouring_buildings_do_not_merge():
    merged = buildings.merge([iv(0.0, 10.0), iv(9.0, 20.0)])
    assert len(merged) == 2


def test_closed_needs_both_ends_seen():
    assert buildings.merge([iv(0.0, 10.0)])[0]["closed"]
    assert not buildings.merge([iv(0.0, 10.0, open_hi=True)])[0]["closed"]


def test_a_station_without_a_foot_takes_the_median_of_its_side():
    d = buildings.distances(dict(a=frame(foot=80.0), b=frame(foot=40.0), c=frame()))
    assert d["c"] == pytest.approx(15.0)


def test_no_foot_on_a_side_gives_no_building():
    side = walk.Side(0.0, (48.85, 2.35), "d", [dict(pano_id="a", lat=48.85, lon=2.35, s_m=0.0)])
    assert buildings.targets_of(side, dict(a=frame(two_buildings()))) == []


def test_the_target_stands_on_the_wall_on_the_heading_side():
    plane = geodesy.LocalPlane(48.85, 2.35)
    side = walk.Side(0.0, (48.85, 2.35), "d", [dict(pano_id="a", lat=48.85, lon=2.35, s_m=0.0)])
    ids = np.zeros((640, 640), np.int32)
    ids[100:500, 200:440] = 1
    out = buildings.targets_of(side, dict(a=frame(ids, foot=80.0)))
    assert len(out) == 1
    east, north = plane.to_en(out[0]["lat"], out[0]["lon"])
    assert north == pytest.approx(10.0, abs=0.01)      # d = 320 x 2.5 / 80, looking north
    assert east == pytest.approx(0.0, abs=0.01)


def test_axes_are_left_and_forward():
    t, n = axes(0.0)
    assert t == pytest.approx((-1.0, 0.0))
    assert n == pytest.approx((0.0, 1.0))


def test_outward_edge_reads_the_main_building_not_the_central_one():
    # The neighbour on the viewer's left sees the main building to its right, at col = 320 + 320 x 10 / 10 = 640.
    ids = np.zeros((640, 640), np.int32)
    ids[100:500, 0:400] = 1       # the next building, in front of the neighbour, at the centre of its frame
    ids[100:500, 400:640] = 2     # the main building, closed on this side
    assert batch.outward_edge(frame(ids), "plus_t", 5.0, 10.0) is False
    ids[100:500, 0:640] = 2       # the main building now runs past the neighbour
    assert batch.outward_edge(frame(ids), "plus_t", 5.0, 10.0) is True


def test_outward_edge_of_minus_t_is_the_right_edge():
    # Main axis at col = 320 - 320 x 5 / 10 = 160, inside the instance.
    ids = np.zeros((640, 640), np.int32)
    ids[100:500, 100:640] = 1
    assert batch.outward_edge(frame(ids), "minus_t", -5.0, 10.0) is True
    assert batch.outward_edge(frame(ids), "plus_t", 5.0, 10.0) is False


def test_outward_edge_says_nothing_on_a_silent_frame_or_without_a_distance():
    ids = np.ones((640, 640), np.int32)
    assert batch.outward_edge(frame(ids, silent=True), "plus_t", 5.0, 10.0) is False
    assert batch.outward_edge(frame(ids), "plus_t", 5.0, float("nan")) is False


def panos_on(east, date="A", bearing_tag=""):
    plane = geodesy.LocalPlane(48.85, 2.35)
    lat, lon = plane.to_latlon(east, 0.0)
    return dict(pano_id=f"{east}{bearing_tag}".ljust(22, "x"), lat=lat, lon=lon, date=date)


def test_runs_split_on_date_distance_and_bearing():
    items = [panos_on(float(e)) for e in (0, 10, 20, 100, 110, 120)] + [panos_on(float(e), "B", "b") for e in (5, 15, 25)]
    panos = {p["pano_id"]: p for p in items}
    bearing = {k: 90.0 for k in panos}
    assert sorted(len(g) for g in walk.runs(panos, bearing)) == [3, 3, 3]
    bent = dict(bearing)
    bent[items[1]["pano_id"]] = 120.0
    assert sorted(len(g) for g in walk.runs(panos, bent)) == [3, 3]


def test_a_run_has_two_sides_and_two_lanes_are_one_station():
    items = [panos_on(float(e)) for e in (0, 2, 10, 20)]
    panos = {p["pano_id"]: p for p in items}
    sides = walk.sides_of(list(panos), panos, {k: 90.0 for k in panos})
    assert sorted(round(s.heading_deg) for s in sides) == [0, 180]
    assert all(len(s.stations) == 3 for s in sides)


def test_sides_fold_opposite_bearings():
    items = [panos_on(float(e)) for e in (0, 10, 20)]
    panos = {p["pano_id"]: p for p in items}
    bearing = {items[0]["pano_id"]: 179.0, items[1]["pano_id"]: 1.0, items[2]["pano_id"]: 0.0}
    sides = walk.sides_of(list(panos), panos, bearing)
    assert sorted(round(s.heading_deg) % 360 for s in sides) == [90, 270]


def test_lattice_stays_in_the_circle():
    points = walk.lattice((48.85, 2.35), 60.0)
    assert len(points) == 49
    assert all(geodesy.distance_between_m(48.85, 2.35, a, b) <= 60.5 for a, b in points)


def test_reader_serial_model_keeps_the_attributes():
    lock_calls = []

    class Net:
        config = "c"

        def __call__(self, **kw):
            lock_calls.append(kw)
            return "out"

    seg = SimpleNamespace(processor="p", device="cuda", model=Net())
    reader = frames.Reader.__new__(frames.Reader)
    reader.models, reader.gpu = dict(segmentation=seg), frames.threading.Lock()
    model = reader.serial_model()
    assert model.processor == "p" and model.device == "cuda" and model.model.config == "c"
    assert model.model(x=1) == "out" and lock_calls == [dict(x=1)]
    assert not reader.gpu.locked()


def test_lower_elevation_is_one_row_step_under_the_foot_and_stops_at_the_frame_edge():
    from ofs3.run import grid
    assert grid.lower_elevation(-10.0) == pytest.approx(-32.5)
    assert grid.lower_elevation(-40.0) == pytest.approx(-45.0)
    tiles, _ = grid.tiles_for(grid.lower_elevation(-10.0), 40.0)
    assert min(x["pitch_deg"] for x in tiles) <= -10.0 + grid.FOV_DEG / 2
