"""The selection on a fake street: no network, every panorama placed by hand. A street along east-west at latitude 48.85."""
import pytest

from ofs3.geometry import geodesy, street_direction as sd
from ofs3.run import select

ORIGIN = (48.85, 2.35)
PLANE = geodesy.LocalPlane(*ORIGIN)


def pano(name, east, north=0.0, date="2024-10"):
    lat, lon = PLANE.to_latlon(east, north)
    return dict(pano_id=name.ljust(22, "x"), lat=lat, lon=lon, date=date)


def street(step=10.0, n=7, date="2024-10", north=0.0, tag="p"):
    return [pano(f"{tag}{i + n}", i * step, north, date) for i in range(-n, n + 1)]


def lookup_of(panos):
    def lookup(lat, lon, radius_m):
        best = min(panos, key=lambda p: geodesy.distance_between_m(lat, lon, p["lat"], p["lon"]), default=None)
        if best is None or geodesy.distance_between_m(lat, lon, best["lat"], best["lon"]) > radius_m:
            return {"status": "ZERO_RESULTS"}
        return dict(best, status="OK", copyright="Google")
    return lookup


def target(east, north):
    return PLANE.to_latlon(east, north)


def test_heading_is_the_normal_on_the_side_of_the_target():
    north = select.choose(lookup_of(street()), target(3.0, 12.0), [])
    south = select.choose(lookup_of(street()), target(3.0, -12.0), [])
    assert north.status == south.status == "OK"
    assert geodesy.angle_diff(north.heading_deg, 0.0) < 0.5
    assert geodesy.angle_diff(south.heading_deg, 180.0) < 0.5


def test_plus_t_is_the_viewers_left():
    c = select.choose(lookup_of(street()), target(0.0, 12.0), [])
    # Looking north the viewer's left is west.
    assert PLANE.to_en(c.stations["plus_t"]["lat"], c.stations["plus_t"]["lon"])[0] == pytest.approx(-10.0, abs=0.01)
    assert PLANE.to_en(c.stations["minus_t"]["lat"], c.stations["minus_t"]["lon"])[0] == pytest.approx(10.0, abs=0.01)


def test_main_is_the_panorama_nearest_the_target_along_the_street():
    c = select.choose(lookup_of(street()), target(31.0, 12.0), [])
    assert PLANE.to_en(c.stations["main"]["lat"], c.stations["main"]["lon"])[0] == pytest.approx(30.0, abs=0.01)


def test_a_user_photo_at_the_target_does_not_become_a_station():
    # Its own date: the street estimate keeps only the drive of the start panorama.
    photo = dict(pano("CAoSuser", 0.0, 9.0, "2021-03"))
    photo["pano_id"] = "CAoSF0NJSE0wb2dLRUlDQWdJREU2OHE5OVFF"
    c = select.choose(lookup_of(street() + [photo]), target(0.0, 10.0), [])
    assert c.status == "OK"
    assert all(select.is_car_pano(p["pano_id"]) for p in c.stations.values())


def test_no_panorama_refuses():
    c = select.choose(lookup_of([]), target(0.0, 10.0), [])
    assert c.status == "NO_PANORAMA"
    assert c.stations == {}


def test_a_lone_panorama_refuses_and_invents_no_heading():
    c = select.choose(lookup_of([pano("a", 0.0)]), target(0.0, 10.0), [])
    assert c.status == "STREET_UNMEASURED"
    assert c.heading_deg is None


def test_a_transport_error_is_not_an_empty_street():
    with pytest.raises(sd.TransportFailure):
        select.choose(lambda la, lo, r: {"status": "OVER_QUERY_LIMIT"}, target(0.0, 10.0), [])


def test_a_refused_start_tries_the_next_pass():
    # Two old panoramas give no third point to check a line, the newer pass stands alone: only the old pass can measure.
    new = [pano("new", 0.0, 0.0, "2026-01")]
    old = street(date="2019-05", north=1.0, tag="o")
    c = select.choose(lookup_of(new + old), target(0.0, 12.0), [])
    assert c.status == "OK"
    assert c.stations["main"]["date"] == "2019-05"


def test_a_refused_start_tries_the_next_start_of_the_pass(monkeypatch):
    real, calls = sd.estimate, []

    def first_refused(lookup, lat, lon, **kw):
        calls.append((lat, lon))
        return sd.DirectionResult(verdict="REFUSED", reason="test") if len(calls) == 1 else real(lookup, lat, lon, **kw)

    monkeypatch.setattr(sd, "estimate", first_refused)
    c = select.choose(lookup_of(street()), target(0.0, 12.0), [])
    assert c.status == "OK" and len(calls) == 2


def test_an_owned_pass_goes_before_a_newer_one():
    new = street(date="2026-01")
    old = street(date="2019-05", north=0.5, tag="o")
    c = select.choose(lookup_of(new), target(0.0, 12.0), [], owned=old)
    assert c.stations["main"]["date"] == "2019-05"
    assert c.stations["main"]["pano_id"] in {p["pano_id"] for p in old}


def test_owned_panoramas_too_far_do_not_join():
    far = [pano("far", 500.0, 0.0, "2019-05")]
    c = select.choose(lookup_of(street()), target(0.0, 12.0), [], owned=far)
    assert c.stations["main"]["date"] == "2024-10"


def places(*rows):
    return [dict(pano_id=name.ljust(22, "x"), date=date, s_m=s, d_m=d) for name, date, s, d in rows]


def test_neighbours_same_date_range_and_lane():
    main, *pool = places(("m", "A", 0.0, 0.0), ("near", "A", 1.0, 0.0), ("old", "B", 5.0, 0.0), ("lane", "A", 8.0, 0.2),
                         ("other", "A", 4.0, 3.0), ("too far", "A", 16.0, 0.0), ("minus", "A", -9.0, 2.5))
    picks = select.pick_neighbours(main, pool)
    assert picks["plus_t"]["pano_id"].startswith("lane")
    assert picks["plus_t"]["lane"] == "SAME LANE"
    assert picks["minus_t"]["pano_id"].startswith("minus")
    assert picks["minus_t"]["lane"] == "OTHER LANE"


def test_neighbour_limits_are_inclusive_of_the_rule():
    main, *pool = places(("m", "A", 0.0, 0.0), ("low", "A", 2.0, 0.0), ("high", "A", -15.0, 0.0))
    picks = select.pick_neighbours(main, pool)
    assert picks["plus_t"]["pano_id"].startswith("low")
    assert picks["minus_t"]["pano_id"].startswith("high")


def test_next_out_moves_outward_on_each_side():
    main, cur, nxt, back = places(("m", "A", 0.0, 0.0), ("c", "A", 10.0, 0.0), ("n", "A", 20.0, 0.0), ("b", "A", -10.0, 0.0))
    assert select.next_out(main, cur, "plus_t", [main, cur, nxt, back])["pano_id"].startswith("n")
    assert select.next_out(main, back, "minus_t", [main, cur, nxt, back]) is None


def test_next_out_stops_at_the_limit():
    main, cur, far = places(("m", "A", 0.0, 0.0), ("c", "A", 25.0, 0.0), ("f", "A", 35.0, 0.0))
    assert select.next_out(main, cur, "plus_t", [main, cur, far]) is None


def test_is_car_pano():
    assert select.is_car_pano("MupCZIpXCEvy-PwQq8hBKw")
    assert not select.is_car_pano("CAoSMupCZIpXCEvy-PwQq8")
    assert not select.is_car_pano("short")
    assert not select.is_car_pano(None)


def test_every_decision_leaves_a_line_with_its_source():
    log = []
    select.choose(lookup_of(street()), target(0.0, 12.0), log)
    steps = [line["step"] for line in log if line["step"] != "walk query"]
    assert steps == ["capture passes", "heading", "main station", "plus_t", "minus_t"]
    assert all(line["source"] for line in log)


def snapping_only_wide(panos, hidden):
    """The behaviour of a measured case: the panoramas named in ``hidden`` answer only to a query of radius 10 m or more."""
    plain = lookup_of(panos)
    seen = lookup_of([p for p in panos if p["pano_id"] not in hidden])

    def lookup(lat, lon, radius_m):
        return plain(lat, lon, radius_m) if radius_m >= select.WALK_FALLBACK_M else seen(lat, lon, radius_m)
    return lookup


def test_a_point_empty_at_4_m_is_queried_again_and_gives_the_neighbour():
    # Viewer's left (plus_t) is west. The west panorama answers only at 10 m: before the fallback plus_t was null.
    panos = street()
    west = [p for p in panos if p["pano_id"].startswith("p6")][0]
    log = []
    c = select.choose(snapping_only_wide(panos, {west["pano_id"]}), target(0.0, 12.0), log)
    assert c.stations["plus_t"]["pano_id"] == west["pano_id"]
    wide = [line for line in log if line["step"] == "walk query" and line["score"] == select.WALK_FALLBACK_M]
    assert any(line["value"] == west["pano_id"] for line in wide)


def test_a_point_answered_at_4_m_makes_no_second_query():
    # The street estimate probes at its own radii; only the walk lines show the walk's radius.
    log = []
    select.choose(lookup_of(street(step=4.0, n=10)), target(0.0, 12.0), log)
    walk_lines = [line for line in log if line["step"] == "walk query"]
    assert walk_lines and all(line["score"] == select.SNAP_M for line in walk_lines)


def test_the_fallback_leaves_stations_unchanged_when_4_m_answers():
    panos = street(step=4.0, n=10)
    before = select.choose(lookup_of(panos), target(0.0, 12.0), []).stations
    after = select.choose(snapping_only_wide(panos, set()), target(0.0, 12.0), []).stations
    assert {r: p["pano_id"] for r, p in before.items()} == {r: p["pano_id"] for r, p in after.items()}


def test_every_walk_query_is_logged_with_offset_radius_and_status():
    log = []
    select.choose(lookup_of(street()), target(0.0, 12.0), log)
    walk_lines = [line for line in log if line["step"] == "walk query"]
    assert {line["evidence"]["offset_m"] for line in walk_lines} == set(select.QUERY_STEPS_M)
    assert all(line["evidence"]["status"] in ("OK", "ZERO_RESULTS") and line["evidence"]["around"] for line in walk_lines)


def test_a_transport_error_on_the_fallback_is_not_an_empty_street():
    plain = lookup_of(street())

    def lookup(lat, lon, radius_m):
        if radius_m == select.WALK_FALLBACK_M:
            return {"status": "OVER_QUERY_LIMIT"}
        return plain(lat, lon, radius_m) if radius_m != select.SNAP_M else {"status": "ZERO_RESULTS"}
    with pytest.raises(sd.TransportFailure):
        select.walk(lookup, (0.0, 0.0), PLANE, (1.0, 0.0), (4.0,))


def test_next_out_from_a_chain_tip_is_bounded_from_the_tip_not_from_the_main():
    """On a measured case the first station beyond stood 21.7 m from the main and the next one, about 10 m further,
    fell over MAX_MOVED_DS_M. From a chain tip the reach is measured from the tip, as for a neighbour."""
    main, cur, far, too_far = places(("m", "A", 0.0, 0.0), ("c", "A", 25.0, 0.0), ("f", "A", 35.0, 0.0), ("t", "A", 41.0, 0.0))
    assert select.next_out(main, cur, "plus_t", [main, cur, far]) is None
    assert select.next_out(main, cur, "plus_t", [main, cur, far], reach_m=select.MAX_DS_M)["pano_id"].startswith("f")
    assert select.next_out(main, cur, "plus_t", [main, cur, too_far], reach_m=select.MAX_DS_M) is None


def test_extend_pool_around_a_station_walks_the_neighbour_steps_around_it():
    panos = street()
    chosen = select.choose(lookup_of(panos), target(3.0, 12.0), [])
    assert not [p for p in chosen.pool if p["pano_id"].startswith("p10")]       # 30 m east, past the outer queries
    tip = next(p for p in chosen.pool if p["pano_id"].startswith("p9"))         # 20 m east
    select.extend_pool(lookup_of(panos), chosen, around=tip)
    assert [p for p in chosen.pool if p["pano_id"].startswith("p10")]
