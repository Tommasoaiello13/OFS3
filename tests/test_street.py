"""The rules of the street strip (``run/street.py``): one station per panorama, one product per main station, the scale
check, at most one owner per street position, street order, cuts snapped to building boundaries or marked as seams.
Offline: synthetic points, panoramas and products, no network, no model."""
import json
import math

import numpy as np
import pytest

from ofs3.run import buildings, street


A = (48.8560, 2.3390)
B = (48.8555, 2.3381)


def product(name, main, s_main, x0=-10.0, x1=10.0, d=5.0, ppm=64.0):
    return street.Product(name, main, s_main, d, ppm, x0, x1, int((x1 - x0) * ppm) + 1, 600)


def test_points_cover_the_segment_at_the_step():
    pts = street.points_on(A, B, 5.0)
    axis = street.street_axis(A, street.side_heading(A, B, "left"))
    gaps = np.abs(np.diff([street.s_of(p, axis) for p in pts]))
    assert pts[0] == pytest.approx(A) and pts[-1] == pytest.approx(B, abs=1e-9)
    assert gaps.max() <= 5.0 + 1e-6


def test_product_without_cornice_is_cut_at_the_tallest_with_one(capsys):
    a, b = product("a", "A", 0.0), product("b", "B", 10.0)
    sky = street.Product("c", "C", 20.0, 5.0, 64.0, -10.0, 10.0, 1281, 4300, cornice_found=False)
    log = []
    assert street.height_limit_m([a, b, sky], log) == pytest.approx(600 / 64.0)
    assert len(log) == 1 and "[FALLBACK ALERT]" in capsys.readouterr().out
    assert street.height_limit_m([sky]) is None


def test_length_limits_the_piece_not_the_direction():
    axis = street.street_axis(A, street.side_heading(A, B, "left"))
    full = abs(street.s_of(B, axis))
    end = street.end_within(A, B, full / 2)
    assert abs(street.s_of(end, axis)) == pytest.approx(full / 2, abs=1e-3)
    assert street.side_heading(A, end, "left") == pytest.approx(street.side_heading(A, B, "left"), abs=1e-6)
    assert street.end_within(A, B, full * 2) == B and street.end_within(A, B, None) == B


def test_side_heading_is_normal_to_the_street():
    left, right = street.side_heading(A, B, "left"), street.side_heading(A, B, "right")
    assert (right - left) % 360.0 == pytest.approx(180.0)


def test_many_points_on_one_panorama_give_one_station():
    axis = street.street_axis(A, street.side_heading(A, B, "left"))
    rows = [dict(point=k, status="OK", pano_id="P" * 22 if k < 3 else "Q" * 22, car=True, date="2022-06",
                 pano_lat=A[0], pano_lon=A[1] + k * 1e-5, radius_m=4) for k in range(5)]
    stations, date, refused = street.stations_of(rows, axis)
    assert [s["pano_id"] for s in stations].count("P" * 22) == 1
    assert len(stations) == 2 and date == "2022-06" and refused == []
    assert sorted(stations[0]["points"] + stations[1]["points"]) == [0, 1, 2, 3, 4]


def test_other_pass_and_user_photos_are_refused_not_stations():
    axis = street.street_axis(A, street.side_heading(A, B, "left"))
    rows = [dict(point=0, status="OK", pano_id="P" * 22, car=True, date="2022-06", pano_lat=A[0], pano_lon=A[1]),
            dict(point=1, status="OK", pano_id="R" * 22, car=True, date="2022-06", pano_lat=A[0], pano_lon=A[1] + 1e-4),
            dict(point=2, status="OK", pano_id="O" * 22, car=True, date="2019-03", pano_lat=A[0], pano_lon=A[1]),
            dict(point=3, status="OK", pano_id="CAoSuser", car=False, date="2023", pano_lat=A[0], pano_lon=A[1]),
            dict(point=4, status="ZERO_RESULTS", pano_id=None, car=False, date=None, pano_lat=None, pano_lon=None)]
    stations, date, refused = street.stations_of(rows, axis)
    assert {s["pano_id"] for s in stations} == {"P" * 22, "R" * 22}
    assert {r["point"] for r in refused} == {2, 3, 4}


def test_same_main_station_places_one_product():
    kept, dropped = street.one_per_station([product("a", "M", 0.0), product("b", "M", 0.0), product("c", "N", 10.0)])
    assert [p.name for p in kept] == ["a", "c"]
    assert dropped[0]["product"] == "b"


def test_scale_outlier_is_not_placed_and_alerts(capsys):
    ps = [product("a", "A", 0.0, d=5.2), product("b", "B", 10.0, d=5.1), product("c", "C", 20.0, d=11.2),
          product("e", "E", 30.0, d=5.3), product("f", "F", 40.0, d=32.8)]
    median, placed, dropped = street.scale_consensus(ps)
    assert median == pytest.approx(5.3)
    assert [p.name for p in placed] == ["a", "b", "e"]
    assert {d["product"] for d in dropped} == {"c", "f"}
    assert capsys.readouterr().out.count("[FALLBACK ALERT]") == 2


def test_every_position_has_at_most_one_owner_and_street_order():
    ps = [product("a", "A", 0.0), product("b", "B", 8.0), product("c", "C", 16.0)]
    runs = street.owner_runs(ps, -10.0, 26.0)
    ends = [(a, b) for _, a, b in runs]
    for (a1, b1), (a2, b2) in zip(ends, ends[1:]):
        assert b1 > a2                      # runs do not overlap, and go down the street axis
    assert all(a >= b for a, b in ends)
    owners = [k for k, *_ in runs]
    assert owners == [2, 1, 0]              # high s (viewer's left) first: c, then b, then a
    cuts = [runs[0][2], runs[1][2]]
    assert cuts[0] == pytest.approx(12.0, abs=0.05) and cuts[1] == pytest.approx(4.0, abs=0.05)


def test_uncovered_stretch_is_a_gap():
    ps = [product("a", "A", 0.0, -5.0, 5.0), product("b", "B", 30.0, -5.0, 5.0)]
    runs = street.owner_runs(ps, -5.0, 35.0)
    assert [k for k, *_ in runs] == [1, None, 0]


def test_outlier_stretch_drawn_by_neighbour_that_covers_it():
    good = [product("a", "A", 0.0, -15.0, 15.0), product("e", "E", 20.0, -15.0, 15.0)]
    runs = street.owner_runs(good, -15.0, 35.0)
    assert None not in [k for k, *_ in runs]


def test_cut_snaps_to_a_building_boundary_within_tolerance():
    ps = [product("a", "A", 0.0), product("b", "B", 8.0)]
    runs = street.snap_cuts(street.owner_runs(ps, -10.0, 18.0), ps, [5.5])
    assert runs[0][2] == pytest.approx(5.5) and runs[1][1] == pytest.approx(5.5)
    assert runs[0][3] is False


def test_cut_without_boundary_is_a_seam():
    ps = [product("a", "A", 0.0), product("b", "B", 8.0)]
    runs = street.snap_cuts(street.owner_runs(ps, -10.0, 18.0), ps, [0.5, 15.0])
    assert runs[0][2] == pytest.approx(4.0, abs=0.05)
    assert runs[0][3] is True


def test_boundary_outside_the_mains_is_not_used():
    ps = [product("a", "A", 0.0), product("b", "B", 4.0)]
    runs = street.snap_cuts(street.owner_runs(ps, -10.0, 14.0), ps, [-0.5])
    assert runs[0][3] is True


def test_each_building_is_drawn_by_exactly_one_product():
    ps = [product("a", "A", 0.0), product("b", "B", 8.0)]
    ivs = [buildings.Interval(-6.0, 5.5, False, False, "A"), buildings.Interval(5.5, 14.0, False, False, "B"),
           buildings.Interval(5.6, 13.0, False, False, "A")]
    runs = street.snap_cuts(street.owner_runs(ps, -10.0, 18.0), ps, street.boundaries_of(ivs))
    drawn = street.buildings_drawn(ivs, runs, ps)
    assert [d["drawn_by"] for d in drawn] == ["a", "b"]
    assert not any(d["split"] for d in drawn)


def test_owned_index_keeps_every_heading_and_a_composition_takes_one_frame_per_pitch(tmp_path):
    def side(key, pano, fov, heading, pitch):
        (tmp_path / key).write_bytes(b"x")
        (tmp_path / (key[:-4] + ".json")).write_text(json.dumps(dict(
            key=key, pano_id=pano, pano_lat=1.0, pano_lon=2.0, pano_date="2022-06", heading_deg=heading, pitch_deg=pitch,
            fov_deg=fov, filter_verdict="ok")), encoding="utf-8")
    pano = "P" * 22
    for k, h in enumerate((110.41, 140.41, 170.41)):
        side(f"{pano}_a{k}.jpg", pano, 30, h, -30.76)
    side(f"{pano}_b.jpg", pano, 30, 140.41, 81.74)
    side(f"{pano}_c.jpg", pano, 90, 140.41, 0.0)
    side(f"{pano}_d.jpg", pano, 90, 140.41, 35.0)
    side(f"{pano}_e.jpg", pano, 90, 140.55, 0.0)     # a second purchase at a close heading: kept in the index
    index = street.owned_index(tmp_path, tmp_path / "index.json")
    frames = index[pano]["frames"]
    f90 = sorted((f["pitch_deg"], f["heading_deg"]) for f in frames if f["fov_deg"] == 90)
    assert f90 == [(0.0, 140.41), (0.0, 140.55), (35.0, 140.41)]
    from ofs3.run import sources
    owned = sources.Owned.from_index(tmp_path / "index.json")
    assert [p for _, p in owned.tiles90(pano, 140.41)] == [0.0, 35.0]
    assert owned.tiles90(pano, 140.41)[0][0].endswith("_c.jpg")
    assert owned.tiles90(pano, 140.55)[0][0].endswith("_e.jpg")
    yaws = sorted(f["yaw_deg"] for f in frames if f["fov_deg"] == 30)
    assert yaws == [-30.0, 0.0, 0.0, 30.0]
    assert {f["heading_ref_deg"] for f in frames if f["fov_deg"] == 30} == {140.41}


def test_silent_frame_gives_no_walls():
    from types import SimpleNamespace
    inst = np.zeros((4, 640), int)
    inst[:, 100:300], inst[:, 300:500] = 1, 2
    frame = SimpleNamespace(instances=inst, central=inst > 0, silent=True)
    assert street.wall_intervals(frame, 0.0, 10.0) == []
    walls = street.wall_intervals(SimpleNamespace(instances=inst, central=inst > 0, silent=False), 0.0, 10.0)
    assert len(street.wall_boundaries(walls)) == 3


def test_ends_of_one_wall_from_several_stations_are_one_wall():
    ivs = [buildings.Interval(-20.0, -13.56, True, False, "A"), buildings.Interval(-20.0, -13.85, True, False, "B"),
           buildings.Interval(-14.26, -5.0, False, True, "C"), buildings.Interval(-30.0, -25.0, True, False, "D")]
    walls = street.wall_boundaries(ivs)
    assert [n for _, n in walls] == [1, 3]
    assert walls[1][0] == pytest.approx(-13.85)


def test_cuts_fall_only_on_walls_and_each_building_is_whole():
    ps = [product("a", "A", 0.0), product("b", "B", 8.0)]
    runs, drawn = street.building_runs(ps, [0.5], -10.0, 18.0)
    assert [(k, a, b, s) for k, a, b, s in runs] == [(1, 18.0, 0.5, False), (0, 0.5, -10.0, False)]
    assert all(d["whole"] and len(d["drawn_by"]) == 1 for d in drawn)


def test_buildings_of_one_product_form_one_run():
    ps = [product("a", "A", 0.0), product("b", "B", 8.0)]
    runs, _ = street.building_runs(ps, [-6.0, -3.0, 5.0], -10.0, 18.0)
    assert [k for k, *_ in runs] == [1, 0]
    assert runs[0][2] == pytest.approx(5.0)


def test_building_no_product_covers_whole_is_split_as_seam_and_alerts(capsys):
    ps = [product("a", "A", 10.0), product("b", "B", 0.0)]      # a covers 0 .. 20, b covers -10 .. 10
    log = []
    runs, drawn = street.building_runs(ps, [], -10.0, 20.0, log)
    assert len(runs) == 2 and runs[0][3] is True and runs[1][3] is False
    assert drawn[0]["whole"] is False and len(log) == 1 and "[FALLBACK ALERT]" in capsys.readouterr().out


def test_stretch_with_little_building_is_a_gap_and_alerts(capsys):
    ps = [product("a", "A", 0.0), product("b", "B", 8.0)]
    share = lambda k, a, b: 0.3 if b > 4.0 else 0.9
    runs, drawn = street.building_runs(ps, [5.0], -10.0, 18.0, None, share)
    assert [k for k, *_ in runs] == [None, 0]
    assert drawn[0]["building_share"] == pytest.approx(0.3)
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


def test_end_gaps_are_trimmed_inner_gaps_kept():
    runs = [(None, 30.0, 20.0, False), (0, 20.0, 10.0, False), (None, 10.0, 5.0, False), (1, 5.0, 0.0, False),
            (None, 0.0, -3.0, False)]
    kept, trimmed = street.trim_end_gaps(runs)
    assert [k for k, *_ in kept] == [0, None, 1] and len(trimmed) == 2


def test_wall_raised_in_a_product_is_measured_and_only_the_unread_foot_moves(tmp_path, capsys):
    import cv2
    rng = np.random.default_rng(0)
    wall = np.full((1500, 1000), 200, np.uint8)
    for y in rng.choice(np.arange(100, 1400), 40, replace=False):
        wall[y:y + 6] = rng.integers(0, 120)
    ppm = 64.0
    shift_px = 32                                                  # 0.5 m
    cv2.imwrite(str(tmp_path / "a.png"), cv2.cvtColor(wall[100:1300], cv2.COLOR_GRAY2BGR))
    cv2.imwrite(str(tmp_path / "b.png"), cv2.cvtColor(wall[100 + shift_px:1300 + shift_px], cv2.COLOR_GRAY2BGR))
    a = street.Product("a", "A", 0.0, 5.0, ppm, -7.8, 7.8, 1000, 1200, str(tmp_path / "a.png"), "footline")
    b = street.Product("b", "B", 0.0, 5.0, ppm, -7.8, 7.8, 1000, 1200, str(tmp_path / "b.png"), "F h / d_img")
    shift, ncc = street.vertical_offset_m(a, b, 4.0, -4.0, ppm)
    assert shift == pytest.approx(0.5, abs=1.5 / ppm) and ncc > 0.9
    moves = street.align_feet([(0, 7.0, 0.0, False), (1, 0.0, -7.0, False)], [a, b], ppm)
    assert [m["product"] for m in moves] == ["b"] and a.foot_shift_m == 0.0
    assert b.foot_shift_m == pytest.approx(0.5, abs=1.5 / ppm)
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


# ---------------------------------------------------------------------------------- street wall bound
def test_street_reference_takes_the_foot_first_then_the_nearest_wall():
    with_feet = [("a", 20.0, None), ("b", 3.8, 3.5), ("c", 19.0, 3.9), ("d", 2.0, None)]
    assert street.street_reference(with_feet) == (pytest.approx(3.7), "median foot distance of the street")
    no_feet = [("a", 13.8, None), ("b", 3.72, None), ("c", 19.1, None)]
    assert street.street_reference(no_feet) == (pytest.approx(3.72), "nearest wall distance of the street")
    assert street.street_reference([]) == (None, "none")


def test_only_stations_beyond_k_times_the_reference_are_composed_again():
    mazarine = [("st00", 13.83, None), ("st01", 3.72, None), ("st02", 19.11, None), ("st03", 9.2, None)]
    assert street.too_deep(mazarine, 3.72, 2.5) == ["st00", "st02"]
    assert street.too_deep(mazarine, None, 2.5) == []
    setback = [("st00", 13.83, 12.9), ("st01", 3.72, None), ("st02", 19.11, None)]
    assert street.too_deep(setback, 3.72, 2.5) == ["st02"]          # its own foot binds st00, the reference does not


def test_a_wall_pressed_against_the_street_bound_is_not_placed(capsys):
    cherche = product("st04", "M4", 40.0, d=15.4)
    found = product("st02", "M2", 20.0, d=3.77)
    untouched = product("st01", "M1", 10.0, d=30.0)
    kept, dropped = street.bound_edge_refusals([cherche, found, untouched], {"st04": 15.85, "st02": 9.3})
    assert [p.name for p in kept] == ["st02", "st01"]
    assert [d["product"] for d in dropped] == ["st04"]
    assert capsys.readouterr().out.count("[FALLBACK ALERT]") == 1


def test_foot_of_reads_the_bound_of_a_run_record():
    rec = {"composition": {"registration": {"sides": {"minus_t": {"depth_bound": {"d_foot_m": 7.56, "K": 2.5}},
                                                      "plus_t": {}}}}}
    assert street.foot_of(rec) == pytest.approx(7.56)
    assert street.foot_of({"composition": {"registration": {"sides": {"minus_t": {}}}}}) is None
    assert street.foot_of({}) is None


def test_shared_stretch_outside_one_image_gives_no_move_not_a_crash(tmp_path):
    import cv2
    img = np.full((1200, 1000), 200, np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    ppm = 64.0
    a = street.Product("a", "A", 0.0, 5.0, ppm, -7.8, 7.8, 1000, 1200, str(tmp_path / "a.png"), "footline")
    far = street.Product("b", "B", 100.0, 5.0, ppm, -7.8, 7.8, 1000, 1200, str(tmp_path / "a.png"), "F h / d_img")
    assert street.vertical_offset_m(a, far, 4.0, -4.0, ppm) == (None, None)


def test_a_tile_row_crossing_north_keeps_its_reference_heading():
    assert street._row_centre_deg([306.24, 330.24, 354.24, 18.24]) == pytest.approx(342.24)
    assert street._row_centre_deg([160.0, 170.0, 180.0]) == pytest.approx(170.0)
    assert street._wrap_deg(18.24 - 342.24) == pytest.approx(36.0)


def test_a_neighbour_owned_at_two_close_headings_gives_one_frame_per_pitch_the_nearest():
    from ofs3.run import sources
    frames = [dict(pano_id="n", heading_deg=h, pitch_deg=p, fov_deg=90, path=f"n_{h}_{p}", yaw_deg=None,
                   heading_ref_deg=None) for h in (343.68, 343.09) for p in (0.0, 35.0)]
    owned = sources.Owned([dict(pano_id="n", lat=0.0, lon=0.0, date=None)], frames)
    assert owned.tiles90("n", 343.09) == [("n_343.09_0.0", 0.0), ("n_343.09_35.0", 35.0)]
    assert owned.tiles90("n", 343.68) == [("n_343.68_0.0", 0.0), ("n_343.68_35.0", 35.0)]
    assert owned.tiles90("n", 340.0) == []


def test_composition_heading_leads_with_the_heading_of_its_fov30_grid():
    from ofs3.run import sources
    f90 = [dict(pano_id="m", heading_deg=h, pitch_deg=p, fov_deg=90, path=f"m_{h}_{p}", yaw_deg=None, heading_ref_deg=None)
           for h, ps in ((250.0, (0.0, 35.0, 40.0, 45.0)), (70.0, (0.0, 35.0))) for p in ps]
    f30 = [dict(pano_id="m", heading_deg=70.0 + y, pitch_deg=40.0, fov_deg=30, path=f"t{y}", yaw_deg=y, heading_ref_deg=70.0)
           for y in (-30.0, 0.0, 30.0)]
    owned = sources.Owned([dict(pano_id="m", lat=0.0, lon=0.0, date=None)], f90 + f30)
    assert owned.heading_of("m") == [70.0, 250.0]                   # 250 has more frames, but no FOV 30 grid


def test_a_strip_of_gaps_only_trims_to_nothing():
    runs, cut = street.trim_end_gaps([(None, 22.43, 10.0, False), (None, 10.0, -36.56, False)])
    assert runs == [] and [c["s_to"] for c in cut] == [10.0, -36.56]


def test_a_top_at_the_ceiling_of_its_tiles_does_not_set_the_limit_and_a_tall_seen_building_keeps_its_height(capsys):
    # Rue de Trudaine: 206.9 m high from 17.7 m, top at 85.1 degrees under the 85 of a climb to 45,
    # cornice "found". Rue Mazarine: tops 3.0 degrees under the 80 of tiles at 0 and 35, 4 m from the wall.
    assert street.top_ceiling_deg([0.0, 35.0]) == 80.0 and street.top_ceiling_deg([0.0, 35.0, 40.0, 45.0]) == 85.0
    assert street.top_ceiling_deg([0.0, 35.0, 40.0, 45.0, 60.0]) == 85.0

    def prod(n, h, d=17.7, ceiling=85.0):
        return street.Product(n, n.upper(), 0.0, d, 10.0, -5.0, 5.0, 101, int(round(h * 10.0)), ceiling_deg=ceiling)
    seen = [prod("a", 26.4), prod("b", 11.0), prod("c", 23.9, ceiling=80.0), prod("e", 10.7)]
    canopy = prod("d", 206.9)
    assert street.top_at_ceiling(canopy) and not street.top_at_ceiling(seen[0])
    log = []
    assert street.height_limit_m(seen + [canopy], log) == pytest.approx(26.4)
    assert len(log) == 1 and "highest tile" in log[0] and "[FALLBACK ALERT]" in capsys.readouterr().out
    # a canopy that stopped at pitch 35: top at 80.1 degrees over a ceiling of 80, far under 85
    low_canopy = prod("f", 2.5 + 17.7 * math.tan(math.radians(80.1)), ceiling=80.0)
    assert street.top_at_ceiling(low_canopy)
    assert street.height_limit_m(seen + [low_canopy]) == pytest.approx(26.4)
    # Rue Mazarine: 19.0 m from 3.8 m, top at 77.0 under 80, a roofline seen
    assert not street.top_at_ceiling(prod("g", 19.0, d=3.8, ceiling=80.0))
    # a further case: 22.5 m from 3.8 m, top at 79.2 under 80, its cornice seen, is kept
    assert not street.top_at_ceiling(prod("m", 22.5, d=3.8, ceiling=80.0))
    # a street of low houses with one six storey building: the tall one, its top seen, keeps its height
    assert street.height_limit_m([prod("h", 8.0), prod("i", 9.0), prod("j", 8.5), prod("k", 20.0)]) == pytest.approx(20.0)


def test_no_roofline_seen_cuts_nothing_and_says_so(capsys):
    canopy = street.Product("d", "D", 0.0, 17.7, 10.0, -5.0, 5.0, 101, 2069)
    log = []
    assert street.height_limit_m([canopy], log) is None
    assert len(log) == 1 and "no product has its roofline seen" in log[0] and "[FALLBACK ALERT]" in capsys.readouterr().out
    assert street.height_limit_m([]) is None


def test_product_of_reads_its_ceiling_from_the_main_tiles_of_the_target(tmp_path, capsys):
    # The wiring: product_of sets ceiling_deg from the pitches of t.tiles["main"],
    # the same list the composition read (owned_tiles_group, or the climb of run_paid, both before compose).
    from types import SimpleNamespace
    import cv2
    axis = street.street_axis(A, street.side_heading(A, B, "left"))

    def target(name, main_pitches, cornice_at_top=False):
        dest = tmp_path / name
        dest.mkdir()
        (dest / "run_record.json").write_text(json.dumps(dict(composition=dict(d_img_m=17.7),
                                                              cornice_at_canvas_top=cornice_at_top)), encoding="utf-8")
        np.savez(dest / "product.npz", window=np.array([0, 100]), crop_cols=np.array([0, 100]), ppm=np.array(10.0))
        cv2.imwrite(str(dest / "orthophoto.png"), np.zeros((300, 100, 3), np.uint8))
        tiles = {"main": [(f"{name}_{q:g}.jpg", q) for q in main_pitches]} if main_pitches else {}
        station = dict(pano_id=name.upper(), lat=A[0], lon=A[1])
        return SimpleNamespace(name=name, status="OK", tiles=tiles, choice=SimpleNamespace(stations=dict(main=station)))

    assert street.product_of(target("low", [0.0, 35.0]), tmp_path, axis).ceiling_deg == 80.0
    assert street.product_of(target("climbed", [0.0, 35.0, 40.0, 45.0]), tmp_path, axis).ceiling_deg == 85.0
    p = street.product_of(target("bare", []), tmp_path, axis)
    assert p.ceiling_deg == street.canvas.PITCH_CAP_DEG and "lists no main tile" in capsys.readouterr().out
    assert not street.product_of(target("cut", [0.0, 35.0], cornice_at_top=True), tmp_path, axis).cornice_found


def test_a_name_wider_than_its_run_moves_down_a_line_instead_of_over_its_neighbour():
    # Rue de Trudaine: a 1 m run at 0 m, then names 200 px wide in runs of 100 to 200 px
    assert street.label_rows([(6, 200), (40, 200), (300, 200), (520, 200), (560, 200)]) == [0, 1, 0, 0, 1]
    assert street.label_rows([(6, 100), (200, 100), (400, 100)]) == [0, 0, 0]
    assert street.label_rows([]) == []
