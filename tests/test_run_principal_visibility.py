"""The side reading of the principal building rule when the main building is not, or barely, in the side frame
(``run.principal``). Offline: instance maps built by hand, no model, no network.

The focal of the 640 px, 90 degree frame is 320 px, so a station ``ds`` metres along a wall ``d`` metres away sees the
main span shifted by ``320 ds / d`` columns. The cases copy the geometry of pairs measured on the 25 Paris cases.
"""
import numpy as np

from ofs3.run import frames as frames_module
from ofs3.run import principal as P

D = 8.0


def spans(*pairs, width=640, height=8):
    """Instance map with one instance per ``(first_col, last_col)`` span, ids from 1."""
    inst = np.zeros((height, width), np.int32)
    for k, (a, b) in enumerate(pairs, 1):
        inst[:, a:b + 1] = k
    return inst


def ds_for_shift(shift):
    return shift * D / frames_module.FOV90_FOCAL_PX


def test_focal_is_the_one_the_cases_assume():
    assert abs(frames_module.FOV90_FOCAL_PX - 320.0) < 1e-9


def test_projected_span_shifts_and_cuts_the_main_span():
    assert P.projected_span((100, 299), ds_for_shift(0), D, 640) == (100, 299, 1.0)
    assert P.projected_span((0, 399), ds_for_shift(540), D, 640) == (540, 639, 0.25)
    lo, hi, share = P.projected_span((0, 400), ds_for_shift(800), D, 640)
    assert hi < lo and share == 0.0


def test_main_out_of_frame_is_not_visible_where_the_axis_reading_judged_the_next_building():
    inst = spans((560, 639))                       # the next building at the inward edge, as in a measured case, plus side
    ds = ds_for_shift(800)
    assert P.side_state("plus", inst, ds, D) == P.WHOLE    # the axis reading takes the next building
    assert P.side_state("plus", inst, ds, D, main_cols=(0, 400)) == P.NOT_VISIBLE


def test_a_sliver_under_the_visible_share_is_not_visible():
    inst = spans((500, 639))                       # 34 of 386 columns visible, share 0.088 as in a measured case, plus side (a side not
    # asked: the main span stops short of the plus edge, so the building does not continue that way)
    assert P.side_state("plus", inst, ds_for_shift(576), D, main_cols=(30, 415)) == P.NOT_VISIBLE


def test_a_sliver_on_the_side_where_the_building_continues_is_read():
    # Same sliver, but the main span touches the plus edge (an asked side): the side frame is contiguous with the main
    # frame and the continuation fills it outward, so the instance is read.
    inst = spans((100, 639))
    assert P.side_state("plus", inst, ds_for_shift(606), D, main_cols=(0, 385)) == P.WHOLE
    inst = spans((0, 639))
    assert P.side_state("plus", inst, ds_for_shift(606), D, main_cols=(0, 385)) == P.BEYOND


def test_with_no_contiguous_column_the_continuing_side_is_not_visible():
    # Shift past the frame: a strip of the facade is seen by no frame; the next building at the inward edge is not read.
    inst = spans((300, 639))
    assert P.side_state("plus", inst, ds_for_shift(640), D, main_cols=(0, 439)) == P.NOT_VISIBLE
    assert P.side_state("minus", inst[:, ::-1].copy(), -ds_for_shift(640), D, main_cols=(200, 639)) == P.NOT_VISIBLE


def test_a_quarter_visible_is_still_read():
    inst = spans((540, 639))                       # share 0.25, as in a measured case, plus side, an asked side that must stay
    assert P.side_state("plus", inst, ds_for_shift(540), D, main_cols=(0, 399)) == P.WHOLE
    # The mirror on a minus station, whose offset is negative and whose outward edge is the last column.
    assert P.side_state("minus", spans((0, 99)), -ds_for_shift(540), D, main_cols=(240, 639)) == P.WHOLE
    assert P.side_state("minus", spans((0, 639)), -ds_for_shift(540), D, main_cols=(240, 639)) == P.BEYOND


def test_the_span_finds_the_building_where_the_axis_falls_on_a_gap():
    inst = spans((100, 310), (330, 500))           # axis column 320 on a gap, as in a measured case, plus side
    assert P.side_state("plus", inst, 0.0, D) == P.NO_INSTANCE
    assert P.side_state("plus", inst, 0.0, D, main_cols=(100, 310)) == P.WHOLE


def test_majority_over_the_span_not_a_sliver_at_the_axis():
    inst = spans((0, 300), (301, 340), (341, 639))  # a 40 px sliver at the axis, the body on the left
    assert P.side_state("plus", inst, 0.0, D) == P.WHOLE           # the sliver
    assert P.side_state("plus", inst, 0.0, D, main_cols=(0, 330)) == P.BEYOND   # the body, reaching column 0


def test_no_instance_covering_half_the_span_is_not_visible():
    inst = spans((100, 159), (160, 219), (220, 279))               # three instances of a third each
    assert P.side_state("plus", inst, 0.0, D, main_cols=(100, 279)) == P.NOT_VISIBLE


def test_walk_side_ends_on_not_visible_with_no_further_station():
    far = spans((560, 639))
    out = spans((0, 639))
    stations = [("plus_t", ds_for_shift(800), far), ("out_plus", ds_for_shift(1600), out)]
    assert P.walk_side("plus", stations, D, main_cols=(0, 400)) == (["plus_t"], P.NOT_VISIBLE)


def test_without_a_wall_distance_the_axis_reading_is_kept():
    inst = spans((0, 416), (417, 639))
    assert P.side_state("plus", inst, 10.2, float("nan"), main_cols=(0, 300)) == P.side_state("plus", inst, 10.2,
                                                                                            float("nan"))


def test_the_live_map_words_match_the_two_readings_of_a_side():
    """With a wall distance the side instance is the one over the projected main span, and ``main not visible``
    also fires when no instance covers half of that span; the page must not promise the centre line or a building
    almost all outside the view."""
    from pathlib import Path
    page = (Path(P.__file__).resolve().parents[1] / "live_map" / "page.html").read_text(encoding="utf-8")
    says = page[page.index("const SIDE_SAY"):page.index("const TOP_SAY")]
    assert "almost all outside" not in says and "found on the main view" not in says
    assert "where the previous station puts it" in says and "covers half" not in says     # outer stations, COVER_MIN


def test_the_share_minimum_sits_between_the_wrong_and_the_right_slivers_measured():
    """On the sides where the building does not continue, the wrong readings checked against OSM
    reach a share of 0.139 (minus side, 47 of 338 columns) and the right ones start at 0.178 (plus side, 64 of 360)."""
    wrong = spans((590, 639))
    assert P.side_state("plus", wrong, ds_for_shift(563), D, main_cols=(30, 367)) == P.NOT_VISIBLE
    right = spans((560, 639))
    assert P.side_state("plus", right, ds_for_shift(546), D, main_cols=(30, 389)) == P.WHOLE


def test_a_continuing_side_split_in_two_instances_is_still_followed():
    """Plus side, an asked side, the building continuing. Over the projected main span (217 to
    553) the separator splits the building in two; the one holding most pixels (0 to 372) is the principal building by
    OSM and reaches the outward edge, but covers 156 of 337 columns (0.463). Under a cover minimum of 0.5 the side read
    ``NOT_VISIBLE`` and the station beyond was not taken."""
    inst = np.zeros((8, 640), np.int32)
    inst[:, 0:373] = 1
    inst[4:, 373:554] = 2
    assert P.side_state("plus", inst, 10.18, 15.08, main_cols=(0, 337)) == P.BEYOND


def test_register_chained_registers_a_station_whose_parent_is_itself_chained(monkeypatch):
    """A chained station was registered to a kept direct neighbour only; the second one beyond was skipped."""
    from ofs3.orthophoto import register

    def fit():
        return dict(a=1.0, b=40.0, c=0.0, d_main_m=20.0, inliers=30)

    monkeypatch.setattr(register, "motion", lambda a, b, h: (10.0, 0.0))
    monkeypatch.setattr(register, "register_side", lambda f1, f2, ds, fwd, seed, **kw: dict(used="h", h=fit(), ds_m=10.0))
    reg = dict(kept=["plus_t"], rejected=[], d_main_m=20.0, sides={"plus_t": dict(used="h", h=fit())})
    roles = ("plus_t", "out_plus", "out2_plus", "out3_plus")
    reg = register.register_chained(reg, {r: None for r in roles}, {r: {} for r in roles}, 150.0,
                                    {"out_plus": "plus_t", "out2_plus": "out_plus", "out3_plus": "out2_plus"})
    assert reg["chained"] == ["out_plus", "out2_plus", "out3_plus"] and not reg["chained_skipped"]
    assert reg["sides"]["out3_plus"]["parent"] == "out2_plus"


def test_register_chained_does_not_depend_on_the_order_of_the_chain(monkeypatch, capsys):
    """A case written by hand may list a child before its parent; it was left out with
    the false reason "parent not kept". A role whose parent is truly missing is still left out and named."""
    from ofs3.orthophoto import register

    def fit():
        return dict(a=1.0, b=40.0, c=0.0, d_main_m=20.0, inliers=30)

    monkeypatch.setattr(register, "motion", lambda a, b, h: (10.0, 0.0))
    monkeypatch.setattr(register, "register_side", lambda f1, f2, ds, fwd, seed, **kw: dict(used="h", h=fit(), ds_m=10.0))
    reg = dict(kept=["plus_t"], rejected=[], d_main_m=20.0, sides={"plus_t": dict(used="h", h=fit())})
    roles = ("plus_t", "out_plus", "out2_plus", "out3_plus", "out_minus")
    reg = register.register_chained(reg, {r: None for r in roles}, {r: {} for r in roles}, 150.0,
                                    {"out3_plus": "out2_plus", "out2_plus": "out_plus", "out_plus": "plus_t",
                                     "out_minus": "minus_t"})
    assert reg["chained"] == ["out_plus", "out2_plus", "out3_plus"]
    assert reg["chained_skipped"] == {"out_minus": "parent minus_t not kept"}
    assert reg["sides"]["out3_plus"]["parent"] == "out2_plus"
    assert capsys.readouterr().out.count("[FALLBACK ALERT]") == 1


def test_a_low_wall_carrying_the_building_to_the_edge_does_not_continue_it():
    """Paid runs of two measured cases, plus side: the building ends 41 to 65 px inside the frame and a low wall,
    part of the same instance, reaches the outward edge; read by any row the side went on and bought a station beyond."""
    inst = np.zeros((400, 640), np.int32)
    inst[:, 120:640] = 1                           # the building, full height
    inst[340:400, 0:120] = 1                       # a low wall of the same instance, to the plus edge
    assert P.span_instance(inst, 0.0, D, (300, 639)) == (120, 639)
    assert P.side_state("plus", inst, 0.0, D, main_cols=(300, 639)) == P.WHOLE
    inst[:, 0:120] = 1                             # the building itself to the edge: the side goes on
    assert P.side_state("plus", inst, 0.0, D, main_cols=(300, 639)) == P.BEYOND
