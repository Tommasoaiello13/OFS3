"""The principal building rule: the reading of one frame (``run.principal``) and the purchases it orders in
``batch.run_paid(rule="principal")`` on a scripted street. No purchase, no network, no GPU.

The street of the doubles: a main station, a neighbour 10 m away on each side, one panorama further out on the ``plus``
side. ``plus`` is the viewer's left, so a building at column 0 of the main frame asks for the ``plus`` side.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from pathlib import Path

from PIL import Image

from ofs3.run import batch, frames as frames_module, principal as P, select, sources
from ofs3.view_class import model as view_class
from support.paid_double import MAIN, MINUS, PLUS, PLUS_OUT, DoublePaid, ScriptedReader, choice, frame, panorama

NINETY = 90.0
MINUS_OUT = "minusout0000000000000a"     # a panorama further out on the minus side, for the streets that need one
LEFT, RIGHT, BOTH, INSIDE = (0, 440), (200, 640), (0, 640), (200, 440)


def spans(*pairs, width=640, height=8):
    """Instance map with one instance per ``(first_col, last_col)`` span, ids from 1."""
    inst = np.zeros((height, width), np.int32)
    for k, (a, b) in enumerate(pairs, 1):
        inst[:, a:b + 1] = k
    return inst


def test_edges_touched_reads_each_edge_with_the_tolerance_of_the_release():
    assert P.EDGE_PX == batch.EDGE_PX
    assert P.edges_touched(spans((0, 639)) > 0) == (True, True)
    assert P.edges_touched(spans((2, 400)) > 0) == (True, False)
    assert P.edges_touched(spans((3, 636)) > 0) == (False, False)
    assert P.edges_touched(spans((100, 637)) > 0) == (False, True)
    assert P.edges_touched(np.zeros((8, 640), bool)) == (False, False)


def test_axis_instance_clips_the_axis_to_the_frame_and_says_so():
    inst = spans((0, 416), (417, 639))
    assert P.axis_instance(inst, -19.9, 7.35) == (0, 416, 0, True)
    assert P.axis_instance(inst, 0.0, 7.35) == (0, 416, 320, False)
    assert P.axis_instance(spans((0, 639)), 1.0, 7.35)[3] is False     # a fractional axis inside the frame
    assert P.axis_instance(np.zeros((8, 640), np.int32), 0.0, 7.35) is None


def test_without_a_wall_distance_the_building_is_followed_at_the_inward_edge():
    inst = spans((0, 416), (417, 639))
    assert P.axis_instance(inst, -19.9, float("nan")) == (0, 416, 0, True)
    assert P.axis_instance(inst, 10.2, float("nan")) == (417, 639, 639, True)


def test_a_side_goes_on_until_the_building_ends_inside_a_frame():
    right = [("minus_t", -9.9, spans((0, 639))), ("out_minus", -19.9, spans((0, 416), (417, 639)))]
    assert P.walk_side("minus", right, 7.35) == (["minus_t", "out_minus"], P.WHOLE)
    left = [("plus_t", 10.2, spans((84, 639))), ("out_plus", 20.4, spans((0, 639)))]
    assert P.walk_side("plus", left, 7.35) == (["plus_t"], P.WHOLE)


def test_a_side_at_the_edge_at_its_last_station_needs_a_station_beyond():
    stations = [("minus_t", -9.9, spans((0, 639))), ("out_minus", -19.9, spans((0, 639)))]
    assert P.walk_side("minus", stations, 7.35) == (["minus_t", "out_minus"], P.BEYOND)
    assert P.walk_side("minus", stations[:1] + [("out_minus", -19.9, None)], 7.35) == (["minus_t"], P.BEYOND)


def test_a_side_without_a_station_or_without_an_instance_is_named():
    assert P.walk_side("plus", [("plus_t", 10.2, None)], 7.35) == ([], P.NO_STATION)
    assert P.walk_side("plus", [("plus_t", 10.2, np.zeros((8, 640), np.int32))], 7.35) == (["plus_t"], P.NO_INSTANCE)


def test_asked_sides_follow_the_edges_and_a_silent_separator_gives_no_answer():
    assert P.asked_sides(frame(columns=INSIDE)) == []
    assert P.asked_sides(frame(columns=LEFT)) == ["plus"]
    assert P.asked_sides(frame(columns=RIGHT)) == ["minus"]
    assert P.asked_sides(frame(columns=BOTH)) == ["plus", "minus"]
    silent = frame(columns=BOTH)
    silent.silent = True
    assert P.asked_sides(silent) is None


def run(monkeypatch, tmp_path, script, chosen=choice, refuse=lambda view: False, extend=lambda lookup, chosen, log=None, around=None: None,
        rule="principal"):
    monkeypatch.setattr(batch.select, "choose", lambda lookup, point, log, owned=(): chosen())
    monkeypatch.setattr(batch.select, "extend_pool", extend)
    monkeypatch.setattr(frames_module, "Reader", lambda cache, models: ScriptedReader(script))
    monkeypatch.setattr(view_class, "decide", lambda images, device, offline: [SimpleNamespace(keep=True, probability=1.0, threshold=0.5)] * len(images))

    def composed(targets, reader, out_dir, workers):
        for t in batch.live(targets):
            t.status = "OK"

    monkeypatch.setattr(batch, "compose_group", composed)
    paid = DoublePaid(tmp_path / "frames", refuse)
    target = batch.Target("t0", (48.86, 2.34))
    batch.run_paid([target], lambda la, lo, r: {"status": "ZERO_RESULTS"}, paid, tmp_path / "cache", tmp_path / "out", models=dict(device="cpu"),
                   workers=1, rule=rule)
    return target, paid


def frames_bought(paid):
    """Every frame asked of the paid source, supplied or not: what the estimate has to cover."""
    return sum(len(r) for r in paid.rounds)


def pano_of(target, role):
    """Panorama id of the station ``role`` of the target, None when the target has no such station."""
    return target.choice.stations.get(role, {}).get("pano_id")


def ends_of(target, role):
    """``(value, side, reason)`` of every ``principal side`` line written for the station ``role``."""
    return [(e["value"], e["evidence"]["side"], e["evidence"].get("reason")) for e in target.log
            if e["step"] == "principal side" and e["evidence"]["role"] == role]


def level(paid):
    """Panoramas bought at pitch 0 and FOV 90, round by round, empty rounds left out."""
    rounds = [sorted(p for p, q, f in r if f == NINETY and q == 0.0) for r in paid.rounds]
    return [r for r in rounds if r]


def main_shows(columns, others=frame):
    return lambda pano, pitch: frame(columns=columns) if pano == MAIN else others()


def test_the_first_purchase_is_the_main_frame_alone(monkeypatch, tmp_path):
    target, paid = run(monkeypatch, tmp_path, main_shows(INSIDE))
    assert paid.rounds[0] == [(MAIN, 0.0, NINETY)]


def test_a_building_whole_in_the_main_frame_keeps_both_neighbours_and_moves_nowhere(monkeypatch, tmp_path):
    """Both neighbours stay as views, as in the release; though their own frames are at both edges, no side is followed."""
    def script(pano, pitch):
        return frame(columns=INSIDE if pano == MAIN else BOTH)

    target, paid = run(monkeypatch, tmp_path, script, chosen=lambda: street(out_minus=-14.0))
    assert target.status == "OK" and target.rule == "principal"
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS])]
    assert set(target.choice.stations) == {"main", "plus_t", "minus_t"} and not target.chained and target.sides == []
    line = next(e for e in target.log if e["step"] == "principal")
    assert line["value"] == [] and line["evidence"]["stations"] == [] and sorted(line["evidence"]["views"]) == ["minus_t", "plus_t"]


def test_a_building_at_the_left_edge_only_extends_to_the_left_only(monkeypatch, tmp_path):
    """The right neighbour stays as a view that does not move: its frame is at both edges and a panorama stands beyond
    it, yet the run takes a station beyond the left neighbour only."""
    def script(pano, pitch):
        return frame(columns=LEFT if pano == MAIN else BOTH)

    target, paid = run(monkeypatch, tmp_path, script, chosen=lambda: street(out_minus=-14.0))
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS]), [PLUS_OUT]]
    assert target.sides == ["plus"] and target.chained == {"out_plus": "plus_t"}
    assert set(target.choice.stations) == {"main", "plus_t", "minus_t", "out_plus"}


def test_a_building_at_the_right_edge_only_extends_to_the_right_only(monkeypatch, tmp_path):
    def script(pano, pitch):
        return frame(columns=RIGHT if pano == MAIN else BOTH)

    target, paid = run(monkeypatch, tmp_path, script, chosen=lambda: street(out_minus=-14.0))
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS]), [MINUS_OUT]]
    assert target.sides == ["minus"] and target.chained == {"out_minus": "minus_t"}
    assert set(target.choice.stations) == {"main", "plus_t", "minus_t", "out_minus"}


def test_a_building_at_both_edges_extends_both_ways(monkeypatch, tmp_path):
    target, paid = run(monkeypatch, tmp_path, main_shows(BOTH))
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS])]
    assert set(target.choice.stations) == {"main", "plus_t", "minus_t"}


def test_a_side_still_at_its_outward_edge_takes_the_next_panorama_as_a_chained_station(monkeypatch, tmp_path):
    def script(pano, pitch):
        return frame(columns={MAIN: LEFT, PLUS: BOTH, PLUS_OUT: (300, 640)}.get(pano, INSIDE))

    target, paid = run(monkeypatch, tmp_path, script)
    assert target.status == "OK"
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS]), [PLUS_OUT]]
    assert target.choice.stations["out_plus"]["pano_id"] == PLUS_OUT and target.chained == {"out_plus": "plus_t"}
    assert target.choice.stations["plus_t"]["pano_id"] == PLUS
    upper = sorted(p for r in paid.rounds for p, q, f in r if f == NINETY and q == 35.0)
    assert upper == sorted([MAIN, PLUS, MINUS, PLUS_OUT])
    assert ends_of(target, "out_plus") == [(P.WHOLE, "plus", None)]


def test_a_side_at_the_edge_with_no_panorama_beyond_says_so(monkeypatch, tmp_path):
    def script(pano, pitch):
        return frame(columns=RIGHT) if pano == MAIN else frame(columns=BOTH) if pano == MINUS else frame()

    target, paid = run(monkeypatch, tmp_path, script)
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS])]
    line = next(e for e in target.log if e["step"] == "principal side" and e["evidence"]["role"] == "minus_t")
    assert line["value"] == P.BEYOND and line["evidence"]["outer"] is None


def test_a_silent_separator_at_the_main_station_runs_the_rule_of_the_release_and_says_so(monkeypatch, tmp_path, capsys):
    def script(pano, pitch):
        answer = frame(columns=BOTH if pano == MAIN else INSIDE)
        answer.silent = pano == MAIN
        return answer

    target, paid = run(monkeypatch, tmp_path, script)
    assert target.status == "OK" and target.rule == "neighbours"
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS])]
    assert "[FALLBACK ALERT]" in capsys.readouterr().out
    assert next(e for e in target.log if e["step"] == "principal")["value"] == "unknown"


def test_a_main_frame_without_a_wall_distance_follows_the_inward_edge_and_alerts(monkeypatch, tmp_path, capsys):
    def script(pano, pitch):
        return frame(columns=LEFT, foot_row=float("nan")) if pano == MAIN else frame(columns=BOTH) if pano == PLUS else frame()

    target, paid = run(monkeypatch, tmp_path, script)
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS]), [PLUS_OUT]]
    assert "no wall distance" in capsys.readouterr().out


def test_the_default_rule_of_run_paid_buys_the_main_frame_first(monkeypatch, tmp_path):
    monkeypatch.setattr(batch.select, "choose", lambda lookup, point, log, owned=(): choice())
    monkeypatch.setattr(frames_module, "Reader", lambda cache, models: ScriptedReader(lambda pano, pitch: frame()))
    monkeypatch.setattr(view_class, "decide", lambda images, device, offline: [SimpleNamespace(keep=True, probability=1.0, threshold=0.5)] * len(images))
    monkeypatch.setattr(batch, "compose_group", lambda targets, reader, out_dir, workers: None)
    paid = DoublePaid(tmp_path / "frames")
    batch.run_paid([batch.Target("t0", (48.86, 2.34))], lambda la, lo, r: {"status": "ZERO_RESULTS"}, paid, tmp_path / "cache", tmp_path / "out",
                   models=dict(device="cpu"), workers=1)
    # The main frame at pitch 0 is bought alone first, so an empty one is refused before
    # the rest; the second purchase is every other station at every product pitch (the release order bought
    # everything in one purchase).
    assert sorted((p, q) for p, q, f in paid.rounds[0]) == [(MAIN, 0.0)]
    assert sorted((p, q) for p, q, f in paid.rounds[1]) == sorted(
        (p, q) for p in (MAIN, PLUS, MINUS) for q in batch.config.TRUNCATION_PRODUCT_PITCHES if (p, q) != (MAIN, 0.0))
    assert not [e for r in paid.rounds[:2] for e in r if e[0] == PLUS_OUT]


# The wiring of the rule in ``batch``, not only its reading.


def street(plus=10.0, minus=-10.0, out=14.0, out_minus=None):
    """A selection like ``choice`` with the neighbours and the outer panorama of each side placed, or left out (None)."""
    stations = dict(main=panorama(MAIN, 0.0))
    if plus is not None:
        stations["plus_t"] = panorama(PLUS, plus)
    if minus is not None:
        stations["minus_t"] = panorama(MINUS, minus)
    pool = list(stations.values()) + ([panorama(PLUS_OUT, out)] if out is not None else [])
    pool += [panorama(MINUS_OUT, out_minus)] if out_minus is not None else []
    return select.Choice("OK", heading_deg=150.0, bearing_deg=60.0, stations=stations, pool=pool, s_target_m=0.0, origin=(48.86, 2.34))


def two_buildings(a, b):
    """A scripted answer with two building instances on the column spans ``a`` and ``b``."""
    answer = frame(columns=(0, 640))
    answer.instances[:] = 0
    answer.instances[100:, a[0]:a[1]] = 1
    answer.instances[100:, b[0]:b[1]] = 2
    answer.k = 2
    return answer


def test_the_side_station_is_read_at_the_column_of_the_main_axis_not_at_the_other_edge(monkeypatch, tmp_path):
    """Wall at 10 m, station 10 m to the left: the axis falls at the right edge of its frame. The building there ends
    inside the frame; the other building, at the left edge, is not the principal one and orders nothing."""
    def script(pano, pitch):
        return frame(columns=LEFT) if pano == MAIN else two_buildings((0, 300), (340, 640)) if pano == PLUS else frame()

    target, paid = run(monkeypatch, tmp_path, script)
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS])] and not target.chained
    line = next(e for e in target.log if e["step"] == "principal side")
    assert line["value"] == P.WHOLE


def test_the_wall_distance_places_the_axis_inside_the_side_frame(monkeypatch, tmp_path):
    """Wall at 20 m (foot row 40), station 10 m to the left: the axis is at column 480, on the building that reaches the
    outward edge. The inward edge fallback would read the other building and stop."""
    def script(pano, pitch):
        return frame(columns=LEFT, foot_row=40.0) if pano == MAIN else two_buildings((0, 500), (520, 640)) if pano == PLUS else frame()

    target, paid = run(monkeypatch, tmp_path, script)
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS]), [PLUS_OUT]]
    assert target.chained == {"out_plus": "plus_t"}


def test_an_outer_frame_not_supplied_is_written_in_the_record(monkeypatch, tmp_path):
    def script(pano, pitch):
        return frame(columns=LEFT) if pano == MAIN else frame(columns=BOTH) if pano == PLUS else frame()

    target, paid = run(monkeypatch, tmp_path, script, refuse=lambda view: view.pano_id == PLUS_OUT)
    assert ends_of(target, "out_plus") == [(None, "plus", "frame at pitch 0 not supplied")]


def test_an_asked_side_without_a_neighbour_takes_the_next_panorama_outward_on_that_side(monkeypatch, tmp_path):
    target, paid = run(monkeypatch, tmp_path, main_shows(LEFT), chosen=lambda: street(plus=None, out=20.0))
    assert level(paid) == [[MAIN], sorted([MINUS, PLUS_OUT])]
    assert set(target.choice.stations) == {"main", "plus_t", "minus_t"} and pano_of(target, "plus_t") == PLUS_OUT
    assert target.sides == ["plus"]


def test_the_search_of_an_asked_side_looks_on_that_side(monkeypatch, tmp_path):
    """Minus side asked and without a neighbour, one panorama out on each side: the minus one is taken."""
    target, paid = run(monkeypatch, tmp_path, main_shows(RIGHT), chosen=lambda: street(minus=None, out=20.0, out_minus=-20.0))
    assert pano_of(target, "minus_t") == MINUS_OUT and pano_of(target, "plus_t") == PLUS
    assert target.sides == ["minus"] and level(paid) == [[MAIN], sorted([MINUS_OUT, PLUS])]


def test_the_search_of_an_asked_side_extends_the_pool_first(monkeypatch, tmp_path):
    """The panorama of the asked side is not in the pool of the selection; the lookup brings it."""
    target, paid = run(monkeypatch, tmp_path, main_shows(LEFT), chosen=lambda: street(plus=None, out=None),
                       extend=lambda lookup, chosen, log=None, around=None: chosen.pool.append(panorama(PLUS_OUT, 20.0)))
    assert pano_of(target, "plus_t") == PLUS_OUT and target.sides == ["plus"]


def test_an_asked_side_with_no_panorama_at_all_is_not_served_and_alerts(monkeypatch, tmp_path, capsys):
    target, paid = run(monkeypatch, tmp_path, main_shows(LEFT), chosen=lambda: street(plus=None, out=None))
    assert level(paid) == [[MAIN], [MINUS]]
    line = next(e for e in target.log if e["step"] == "principal")
    assert line["evidence"]["no_panorama"] == ["plus"] and line["evidence"]["views"] == ["minus_t"] and target.sides == []
    printed = capsys.readouterr().out
    assert "[FALLBACK ALERT]" in printed and "not served" in printed and "within 30 m of the main station" in printed


def test_a_refused_frame_on_the_asked_side_leaves_the_other_neighbour_as_the_second_view(monkeypatch, tmp_path):
    target, paid = run(monkeypatch, tmp_path, main_shows(LEFT), refuse=lambda view: view.pano_id == PLUS)
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS])]
    assert target.tiles.get("minus_t") and not target.tiles.get("plus_t")
    line = next(e for e in target.log if e["step"] == "principal side")
    assert line["value"] is None and line["evidence"]["reason"] == "frame at pitch 0 not supplied"


def test_a_silent_separator_on_a_side_frame_is_not_followed(monkeypatch, tmp_path):
    def script(pano, pitch):
        answer = frame(columns=LEFT if pano == MAIN else BOTH)
        answer.silent = pano == PLUS
        return answer

    target, paid = run(monkeypatch, tmp_path, script)
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS])] and not target.chained
    assert next(e for e in target.log if e["step"] == "principal side")["value"] == P.SILENT


def test_the_chained_stations_with_frames_reach_the_composition(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(batch.case_module, "build", lambda name, stations, tiles, heading, frames30, reader, frames30_side=None: dict(tiles=dict(tiles)))

    def compose(built, model, progress):
        seen.update(built)
        raise batch.case_module.Refused("the test stops here")

    monkeypatch.setattr(batch.pipeline, "compose_case", compose)
    target = batch.Target("t0", (48.86, 2.34))
    target.choice, target.heading = choice(), 150.0
    target.tiles = {"main": [("a", 0.0)], "plus_t": [("b", 0.0)], "out_plus": [("c", 0.0)]}
    target.chained = {"out_plus": "plus_t", "out_minus": "minus_t"}
    batch.compose_group([target], ScriptedReader(lambda pano, pitch: frame()), tmp_path, 1)
    assert seen.get("chained") == {"out_plus": "plus_t"}


class OwnedDouble:
    """Owned frames at FOV 90: ``pitches`` ``{pano_id: [pitch, ...]}``, a small image written for each."""

    def __init__(self, folder, pitches):
        self.folder, self.pitches = Path(folder), pitches

    def tiles90(self, pano_id, heading):
        out = []
        for pitch in self.pitches.get(pano_id, []):
            path = self.folder / f"01_000_{pano_id}_p{pitch:g}.jpg"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8)).save(path)
            out.append((str(path), float(pitch)))
        return out


def owned_target(monkeypatch, tmp_path, pitches, script, chosen=choice):
    """A target as ``owned_tiles_group`` and ``models_group`` leave it, on the street of ``choice``."""
    monkeypatch.setattr(view_class, "decide", lambda images, device, offline: [SimpleNamespace(keep=True, probability=1.0, threshold=0.5)] * len(images))
    owned, reader = OwnedDouble(tmp_path / "owned", pitches), ScriptedReader(script)
    target = batch.Target("t0", (48.86, 2.34))
    target.choice, target.heading = chosen(), 150.0
    target.tiles = {r: owned.tiles90(p["pano_id"], 150.0) for r, p in target.choice.stations.items()}
    target.answers = {(r, q): reader.read(p, q) for r, tiles in target.tiles.items() for p, q in tiles}
    return target, owned, reader


def test_on_owned_frames_the_neighbour_not_asked_stays_and_the_side_at_its_edge_takes_the_owned_panorama_outward(monkeypatch, tmp_path):
    def script(pano, pitch):
        return frame(columns=LEFT) if pano == MAIN else frame(columns=BOTH) if pano == PLUS else frame()

    target, owned, reader = owned_target(monkeypatch, tmp_path, {p: [0.0, 35.0] for p in (MAIN, PLUS, MINUS, PLUS_OUT)}, script)
    batch.principal_owned_group([target], owned, reader)
    assert target.rule == "principal" and set(target.choice.stations) == {"main", "plus_t", "minus_t", "out_plus"}
    assert target.chained == {"out_plus": "plus_t"} and target.tiles.get("minus_t") and ("minus_t", 0.0) in target.answers
    assert ("out_plus", 0.0) in target.answers and ("out_plus", 35.0) in target.answers
    assert any(e["step"] == "keep view" and e["evidence"]["role"] == "out_plus" for e in target.log)
    # Judged against the near station: the near span (0, 639) shifted by f 4 / 10 = 128 columns covers 128 to 639
    # of the outer frame, where the instance (200 to 439) covers 47 %, over COVER_MIN (0.4): it ends
    # inside the view, WHOLE (under 0.5 it was NOT_VISIBLE). Judged against the main span, as before the repair, nothing
    # lay over the projection: NO_INSTANCE. All three end the side.
    assert ends_of(target, "out_plus") == [(P.WHOLE, "plus", None)]
    batch.react_group([target])
    assert not [e for e in target.log if e["step"] == "move"]


def test_on_owned_frames_a_neighbour_without_a_frame_at_pitch_0_is_noted_and_the_group_goes_on(monkeypatch, tmp_path):
    target, owned, reader = owned_target(monkeypatch, tmp_path, {MAIN: [0.0], PLUS: [35.0], MINUS: [0.0]}, main_shows(LEFT))
    batch.principal_owned_group([target], owned, reader)
    line = next(e for e in target.log if e["step"] == "principal side")
    assert line["value"] is None and line["evidence"]["reason"] == "no frame at pitch 0"
    assert target.tiles.get("minus_t") and "minus_t" in target.choice.stations     # the view at pitch 0 is still there


def test_on_owned_frames_an_asked_side_without_a_neighbour_takes_the_owned_panorama_outward(monkeypatch, tmp_path, capsys):
    target, owned, reader = owned_target(monkeypatch, tmp_path, {MAIN: [0.0, 35.0], MINUS: [0.0], PLUS_OUT: [0.0, 35.0]},
                                         lambda pano, pitch: frame(columns={MAIN: LEFT, PLUS_OUT: (300, 640)}.get(pano, INSIDE)),
                                         chosen=lambda: street(plus=None, out=18.0))
    # ofs3: 18 m instead of the PORT 20 m. At d = 10 m, 20 m shifts the main span by 640 px, one column past the frame:
    # no frame sees the strip between and the side reads NOT_VISIBLE (run/principal.py, span_instance). At 18 m the
    # frames are contiguous and the continuation of the building is read.
    batch.principal_owned_group([target], owned, reader)
    assert ends_of(target, "plus_t") == [(P.WHOLE, "plus", None)]
    assert pano_of(target, "plus_t") == PLUS_OUT and target.sides == ["plus"]
    assert ("plus_t", 0.0) in target.answers and ("plus_t", 35.0) in target.answers
    assert "[FALLBACK ALERT]" not in capsys.readouterr().out


def test_on_owned_frames_the_alert_of_a_side_not_served_names_the_owned_panoramas(monkeypatch, tmp_path, capsys):
    target, owned, reader = owned_target(monkeypatch, tmp_path, {MAIN: [0.0], MINUS: [0.0]}, main_shows(LEFT),
                                         chosen=lambda: street(plus=None, out=20.0))
    batch.principal_owned_group([target], owned, reader)
    assert target.sides == [] and "among the owned panoramas" in capsys.readouterr().out


def test_run_owned_runs_the_rule_only_when_asked(monkeypatch, tmp_path):
    calls = []
    for name in ("select_group", "owned_tiles_group", "models_group", "react_group", "grid_group"):
        monkeypatch.setattr(batch, name, lambda *args: None)
    monkeypatch.setattr(batch, "principal_owned_group", lambda targets, owned, reader, *view: calls.append(len(targets)))
    monkeypatch.setattr(frames_module, "Reader", lambda cache, models: ScriptedReader(lambda pano, pitch: frame()))
    target = batch.Target("t0", (48.86, 2.34))
    batch.run_owned([target], None, None, tmp_path / "cache", tmp_path / "a", models=dict(device="cpu"), compose=False)
    assert calls == []
    batch.run_owned([target], None, None, tmp_path / "cache", tmp_path / "b", models=dict(device="cpu"), compose=False, rule="principal")
    assert calls == [1]


def test_no_script_of_the_doubles_buys_more_than_the_printed_estimate(monkeypatch, tmp_path):
    """The frames the run asks for are counted. Worst script: the building at both edges of every frame, a panorama
    beyond each neighbour, every frame truncated, so five stations climb to the last pitch. A rule that bought more
    (a third station per side, a longer climb) would pass the high bound and fail here."""
    low, high = sources.FRAMES_PER_TARGET_PRINCIPAL
    worst, paid = run(monkeypatch, tmp_path / "worst", lambda pano, pitch: frame(verdict="TRUNCATED", columns=BOTH),
                      chosen=lambda: street(out_minus=-14.0))
    at_ninety = [v for r in paid.rounds for v in r if v[2] == NINETY]
    assert len(worst.choice.stations) == 5 and len(at_ninety) == 5 * 4
    assert sources.FRAMES_PER_TARGET[1] < frames_bought(paid) <= high
    whole, paid = run(monkeypatch, tmp_path / "whole", main_shows(INSIDE))
    assert frames_bought(paid) <= high
    plan = sources.budget(2, 0, sources.FRAMES_PER_TARGET_PRINCIPAL)
    assert (low, high) == (21, 56) and (plan["frames_low"], plan["frames_high"]) == (42, 112)


def test_the_high_bound_is_reached_exactly_by_the_largest_tile_grid():
    """The worst script of the doubles buys 19 FOV 30 tiles, so it does not reach the high bound. The bound is
    the stations at four pitches plus the largest grid of FOV 30 tiles, measured at 20 (lower elevation -45 degrees,
    upper about 83.6), with no frame of slack, which is why the printed cap goes to the next ten above it. Five stations
    (40) before the chain; nine (56) with the chain of three stations beyond each side."""
    from ofs3.run import grid
    largest = max(len(grid.tiles_for(lo, hi)[0]) for lo in (-45, -30, -15, 0) for hi in range(60, 91))
    assert largest == len(grid.tiles_for(-45, 83.6)[0]) == 20
    assert (1 + 2 * (1 + P.CHAIN_MAX)) * 4 + largest == sources.FRAMES_PER_TARGET_PRINCIPAL[1]     # nine stations with the chain


# The release moves of a target that fell back, and the
# owned path's reading order, pool and end state.


FAR = "plusfar00000000000000a"      # an owned panorama beyond PLUS_OUT on the plus side


def test_a_target_that_fell_back_to_the_rule_of_the_release_still_moves_its_neighbours(monkeypatch, tmp_path):
    def script(pano, pitch):
        answer = frame(columns=BOTH if pano in (MAIN, PLUS) else INSIDE)
        answer.silent = pano == MAIN
        return answer

    target, paid = run(monkeypatch, tmp_path, script)
    assert target.rule == "neighbours" and pano_of(target, "plus_t") == PLUS
    assert pano_of(target, "out_plus") == PLUS_OUT and target.chained.get("out_plus") == "plus_t"
    assert [e["value"] for e in target.log if e["step"] == "move"] == [PLUS_OUT]


@pytest.mark.parametrize("rule", ["principal", "neighbours"])
def test_a_moved_neighbour_whose_new_frame_is_refused_does_not_end_the_run(monkeypatch, tmp_path, rule):
    """A move empties the role's frames and buys the new panorama; when that frame is refused the role is left
    with no frame, and every later step (climb, truncation reading, composition) must skip it instead of raising."""
    def script(pano, pitch):
        answer = frame(columns=BOTH if pano in (MAIN, PLUS) else INSIDE)
        answer.silent = pano == MAIN
        return answer

    target, paid = run(monkeypatch, tmp_path, script, refuse=lambda view: view.pano_id == PLUS_OUT, rule=rule)
    assert [e["value"] for e in target.log if e["step"] == "move"] == [PLUS_OUT]
    assert (tmp_path / "out" / "run.json").exists() and target.status


def test_on_owned_frames_the_outer_station_is_an_owned_panorama(monkeypatch, tmp_path):
    """A panorama not owned stands between the neighbour and an owned one further out: the owned one is taken."""
    def chosen():
        selection = street()
        selection.pool.append(panorama(FAR, 18.0))
        return selection

    def script(pano, pitch):
        return frame(columns={MAIN: LEFT, PLUS: BOTH}.get(pano, INSIDE))

    target, owned, reader = owned_target(monkeypatch, tmp_path, {p: [0.0] for p in (MAIN, PLUS, MINUS, FAR)}, script, chosen=chosen)
    batch.principal_owned_group([target], owned, reader)
    assert pano_of(target, "out_plus") == FAR and len(target.tiles.get("out_plus", [])) == 1


def test_the_outer_station_is_judged_against_its_near_station_not_the_main_one(monkeypatch, tmp_path):
    """Wall at 10 m, near station at 10 m, outer station at 22 m
    (2.2 times the wall distance), the building filling the outer frame. Projected from the main station the main span
    falls past the frame and the outer frame read NOT_VISIBLE; projected from the near station, which already saw the
    building reach its outward edge, the outer frame still shows it at its outward edge: BEYOND."""
    def script(pano, pitch):
        return frame(columns={MAIN: LEFT, PLUS: BOTH, PLUS_OUT: BOTH}.get(pano, INSIDE))

    target, paid = run(monkeypatch, tmp_path, script, chosen=lambda: street(out=22.0))
    assert target.chained == {"out_plus": "plus_t"}
    assert ends_of(target, "out_plus") == [(P.BEYOND, "plus", None)]


# A chain of up to principal.CHAIN_MAX stations beyond the near one, each registered to the one before.

PLUS_OUT2, PLUS_OUT3, PLUS_OUT4 = "plusout2000000000000aa", "plusout3000000000000aa", "plusout4000000000000aa"


def long_street():
    """Panoramas 12 m apart beyond the plus neighbour: the second one beyond stands 32 m from the main station."""
    chosen = street(out=20.0)
    chosen.pool += [panorama(PLUS_OUT2, 32.0), panorama(PLUS_OUT3, 44.0), panorama(PLUS_OUT4, 56.0)]
    return chosen


def test_a_side_at_the_edge_at_every_station_is_chained_up_to_three_stations_beyond(monkeypatch, tmp_path):
    def script(pano, pitch):
        return frame(columns=LEFT) if pano == MAIN else frame(columns=BOTH)

    target, paid = run(monkeypatch, tmp_path, script, chosen=long_street)
    assert P.CHAIN_MAX == 3 and P.SIDES["plus"] == ("plus_t", "out_plus", "out2_plus", "out3_plus")
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS]), [PLUS_OUT], [PLUS_OUT2], [PLUS_OUT3]]
    assert target.chained == {"out_plus": "plus_t", "out2_plus": "out_plus", "out3_plus": "out2_plus"}
    assert [len(ends_of(target, r)) for r in P.SIDES["plus"]] == [1, 1, 1, 1]
    assert ends_of(target, "out3_plus") == [(P.BEYOND, "plus", None)]
    assert PLUS_OUT4 not in {p for r in paid.rounds for p, q, f in r}


def test_the_chain_stops_at_the_first_station_where_the_building_ends(monkeypatch, tmp_path):
    def script(pano, pitch):
        return frame(columns={MAIN: LEFT, PLUS_OUT2: (300, 640)}.get(pano, BOTH))

    target, paid = run(monkeypatch, tmp_path, script, chosen=long_street)
    assert level(paid) == [[MAIN], sorted([PLUS, MINUS]), [PLUS_OUT], [PLUS_OUT2]]
    assert target.chained == {"out_plus": "plus_t", "out2_plus": "out_plus"}
    assert ends_of(target, "out_plus") == [(P.BEYOND, "plus", None)]
    assert ends_of(target, "out2_plus") == [(P.WHOLE, "plus", None)]


def test_on_owned_frames_the_chain_takes_the_owned_panoramas_outward(monkeypatch, tmp_path):
    def script(pano, pitch):
        return frame(columns=LEFT) if pano == MAIN else frame(columns=BOTH)

    owned_ids = (MAIN, PLUS, MINUS, PLUS_OUT, PLUS_OUT2, PLUS_OUT3, PLUS_OUT4)
    target, owned, reader = owned_target(monkeypatch, tmp_path, {p: [0.0, 35.0] for p in owned_ids}, script, chosen=long_street)
    batch.principal_owned_group([target], owned, reader)
    assert target.chained == {"out_plus": "plus_t", "out2_plus": "out_plus", "out3_plus": "out2_plus"}
    assert all(("out%s_plus" % k, 0.0) in target.answers for k in ("", "2", "3"))
    assert ends_of(target, "out3_plus") == [(P.BEYOND, "plus", None)]


MINUS_OUT2, MINUS_OUT3 = "minusout2000000000000a", "minusout3000000000000a"


def test_the_worst_chain_on_both_sides_stays_under_the_printed_estimate(monkeypatch, tmp_path):
    """The chain adds up to ``CHAIN_MAX`` stations per side, each one climbing like the others. Worst script: the
    building at both edges of every frame, every frame truncated, a full chain on both sides: nine stations at four
    pitches plus the largest tile grid. The high bound of five stations (40) was passed by this script."""
    def chained():
        chosen = long_street()
        chosen.pool += [panorama(MINUS_OUT, -20.0), panorama(MINUS_OUT2, -32.0), panorama(MINUS_OUT3, -44.0)]
        return chosen

    worst, paid = run(monkeypatch, tmp_path, lambda pano, pitch: frame(verdict="TRUNCATED", columns=BOTH), chosen=chained)
    assert len(worst.choice.stations) == 1 + 2 * (1 + P.CHAIN_MAX)
    assert frames_bought(paid) <= sources.FRAMES_PER_TARGET_PRINCIPAL[1]


# Chain edge cases: the first hop beyond the near station; a free metadata failure
# deeper in the chain.


def edge_everywhere(pano, pitch):
    return frame(columns=LEFT) if pano == MAIN else frame(columns=BOTH)


def test_the_first_station_beyond_is_searched_from_the_near_station_not_the_main_one(monkeypatch, tmp_path):
    """A near station 18 m out and the next panorama 13 m beyond it (31 m from the main): taken."""
    target, paid = run(monkeypatch, tmp_path, edge_everywhere, chosen=lambda: street(plus=18.0, out=31.0))
    assert target.chained == {"out_plus": "plus_t"}
    assert pano_of(target, "out_plus") == PLUS_OUT
    assert PLUS_OUT in {p for r in paid.rounds for p, q, f in r}


def test_the_first_station_beyond_stays_within_the_neighbour_reach_of_the_near_station(monkeypatch, tmp_path):
    """The other face: a near station 10 m out and the next panorama 17 m beyond it (27 m from the main, inside the
    old bound of 30 m from the main): not taken, the side ends at the near station."""
    target, paid = run(monkeypatch, tmp_path, edge_everywhere, chosen=lambda: street(plus=10.0, out=27.0))
    assert target.chained == {}
    assert PLUS_OUT not in {p for r in paid.rounds for p, q, f in r}
    assert ends_of(target, "plus_t") == [(P.BEYOND, "plus", None)]


def test_every_round_of_the_chain_extends_the_pool_around_its_tip(monkeypatch, tmp_path):
    """Round 1 walks around the near station, as the later rounds walk around theirs, so the panorama the bound
    from the near station allows can enter the pool."""
    walked = []

    def extend(lookup, chosen, log=None, around=None):
        walked.append(None if around is None else around["pano_id"])

    target, paid = run(monkeypatch, tmp_path, edge_everywhere, chosen=long_street, extend=extend)
    assert walked == [PLUS, PLUS_OUT, PLUS_OUT2]


def failing_around(pano_id):
    def extend(lookup, chosen, log=None, around=None):
        if around is not None and around["pano_id"] == pano_id:
            raise batch.sd.TransportFailure("metadata timeout")
    return extend


def test_a_metadata_failure_deeper_in_the_chain_ends_that_side_and_keeps_the_building(monkeypatch, tmp_path, capsys):
    """The walk around the first station beyond fails; the building, its neighbours and that station stay."""
    target, paid = run(monkeypatch, tmp_path, edge_everywhere, chosen=long_street, extend=failing_around(PLUS_OUT))
    assert target.status == "OK"
    assert target.chained == {"out_plus": "plus_t"}
    assert "out2_plus" not in target.choice.stations
    [(value, side, reason)] = ends_of(target, "out_plus")
    assert (value, side) == (P.BEYOND, "plus") and "metadata timeout" in reason
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


def test_a_metadata_failure_on_one_side_leaves_the_chain_of_the_other_side_alone(monkeypatch, tmp_path):
    """Both sides chained; the walk fails around the plus tip at depth 2, the minus side still takes its next
    stations in the same round and after it."""
    def chained():
        chosen = long_street()
        chosen.pool += [panorama(MINUS_OUT, -20.0), panorama(MINUS_OUT2, -32.0), panorama(MINUS_OUT3, -44.0)]
        return chosen

    target, paid = run(monkeypatch, tmp_path, lambda pano, pitch: frame(columns=BOTH), chosen=chained,
                       extend=failing_around(PLUS_OUT))
    assert target.status == "OK"
    assert target.chained == {"out_plus": "plus_t", "out_minus": "minus_t", "out2_minus": "out_minus",
                              "out3_minus": "out2_minus"}
