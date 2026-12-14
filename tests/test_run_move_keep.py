"""Unit tests of the move that keeps the near station (run/batch.py move_round): a neighbour that must move keeps its
near station, and the next panorama outward joins as the outer station of the same side, chained through the near one,
bought at the near station's pitches. A move is refused, with a note, for an outer role or a filled outer slot. No
network, no purchase: every collaborator of move_round is replaced by a stub.
"""
import sys
from types import SimpleNamespace

from ofs3.run import batch, principal


def _target():
    stations = {"main": {"pano_id": "M", "s_m": 0.0}, "minus_t": {"pano_id": "N1", "s_m": -10.0},
                "plus_t": {"pano_id": "P1", "s_m": 10.0}}
    return SimpleNamespace(
        tiles={"main": [("m0", 0.0)], "minus_t": [("n0", 0.0), ("n35", 35.0)], "plus_t": [("p0", 0.0)]},
        choice=SimpleNamespace(stations=stations, pool=[]), chained={}, heading=90.0, log=[], moved={})


_base_target = _target


def _run(monkeypatch, movers, nxt):
    bought = []
    monkeypatch.setattr(batch, "wants_move", lambda t, r: r in movers)
    monkeypatch.setattr(batch, "move_reason", lambda t, r: "test")
    monkeypatch.setattr(batch.select, "extend_pool", lambda *a, **k: None)
    monkeypatch.setattr(batch.select, "next_out", lambda main, st, role, pool: nxt.get(role))
    monkeypatch.setattr(batch.sources, "views90", lambda pano, heading, qs: [(pano["pano_id"], q) for q in qs])
    monkeypatch.setattr(batch, "buy_round", lambda targets, paid, wanted: bought.extend(
        (t, r, q, v) for t in targets for r, q, v in wanted(t)))
    t = _target()
    batch.move_round([t], None, None, None)
    return t, bought


def test_near_station_kept_outer_chained(monkeypatch):
    t, bought = _run(monkeypatch, {"minus_t"}, {"minus_t": {"pano_id": "N2", "s_m": -20.0}})
    outer = principal.SIDES["minus"][1]
    assert outer == "out_minus"
    st = t.choice.stations
    assert st["minus_t"]["pano_id"] == "N1"                      # the near station is kept
    assert st[outer]["pano_id"] == "N2" and t.chained == {outer: "minus_t"}
    assert t.tiles["minus_t"] == [("n0", 0.0), ("n35", 35.0)]     # its frames are kept too
    assert t.tiles[outer] == []                                  # the outer frames arrive through buy_round
    assert [(r, q, v) for _, r, q, v in bought] == [(outer, 0.0, ("N2", 0.0)), (outer, 35.0, ("N2", 35.0))]
    assert t.moved == {}                                         # nothing to undo: no station was replaced


def test_no_next_panorama_changes_nothing(monkeypatch):
    t, bought = _run(monkeypatch, {"plus_t"}, {})
    assert bought == [] and t.chained == {} and "out_plus" not in t.choice.stations
    assert t.choice.stations["plus_t"]["pano_id"] == "P1"


def test_both_sides_move(monkeypatch):
    t, bought = _run(monkeypatch, {"minus_t", "plus_t"}, {"minus_t": {"pano_id": "N2", "s_m": -20.0},
                                                          "plus_t": {"pano_id": "P2", "s_m": 20.0}})
    assert t.chained == {"out_minus": "minus_t", "out_plus": "plus_t"}
    assert {r for _, r, _, _ in bought} == {"out_minus", "out_plus"}


# Guard: move only when the role is the NEAR role of its side
# (principal.SIDES[side][0]) AND the outer slot of that side is empty; otherwise no move, with a note in t.log.
# Without it, principal.SIDES[SIDE_OF["out_plus"]][1] is "out_plus" itself (chained to itself, its frames wiped), and a
# filled outer slot (principal_outer_round runs before move_round) is overwritten with its station and frames.
def test_outer_role_is_not_moved(monkeypatch):
    def target_with_outer():
        t = _base_target()
        t.choice.stations["out_plus"] = {"pano_id": "P2", "s_m": 20.0}
        t.tiles["out_plus"] = [("q0", 0.0)]
        t.chained["out_plus"] = "plus_t"
        return t
    monkeypatch.setattr(sys.modules[__name__], "_target", target_with_outer)
    t, bought = _run(monkeypatch, {"out_plus"}, {"out_plus": {"pano_id": "P3", "s_m": 30.0}})
    assert bought == []
    assert t.chained == {"out_plus": "plus_t"}                   # never chained to itself
    assert t.choice.stations["out_plus"]["pano_id"] == "P2"
    assert t.tiles["out_plus"] == [("q0", 0.0)]                  # its frames are kept
    assert t.log                                                 # the refused move is written down


def test_filled_outer_slot_is_not_overwritten(monkeypatch):
    def target_with_outer():
        t = _base_target()
        t.choice.stations["out_minus"] = {"pano_id": "N2", "s_m": -20.0}
        t.tiles["out_minus"] = [("o0", 0.0)]
        t.chained["out_minus"] = "minus_t"
        return t
    monkeypatch.setattr(sys.modules[__name__], "_target", target_with_outer)
    t, bought = _run(monkeypatch, {"minus_t"}, {"minus_t": {"pano_id": "N9", "s_m": -30.0}})
    assert bought == []
    assert t.choice.stations["out_minus"]["pano_id"] == "N2"
    assert t.tiles["out_minus"] == [("o0", 0.0)] and t.chained == {"out_minus": "minus_t"}
    assert t.choice.stations["minus_t"]["pano_id"] == "N1"
