"""The rule that governs the movement along the street and the number of stations: the principal building.

Design decision: the main station is read first; segmentation and separation run on its frame; the
building the separator calls central is the principal building, and the run behaves according to it. Where it reaches
the left edge of the frame the wall is extended to the left, where it reaches the right edge to the right, where it
reaches both, both ways, where it reaches one edge only, on that side only, since the building already ends on the
other. Each side goes on, station after station, until the building ends inside a frame. The number of stations is
therefore an outcome of the rule and not a setting: the run keeps moving in that direction until the whole
building is in view. A cut top is answered by the pitch, as before (``truncation``).

The side the building does not reach. When the building touches only the left edge, the run moves only to the left,
since on the right the building has already ended. Reading in force: the
rule says where the run moves, not which views it keeps. The run does not move on the finished side; the
neighbour the street already gave there stays as a view, so the composition keeps the two direct views of the
release and their depth cross check (``orthophoto/register.py``, ``choose``). A later decision that the finished
side must carry no station, or a composition where that view pushes out the asked side, overturns this reading. Where
that happens the outer station of the asked side is lost with it: a chained station needs its parent kept
(``register_chained``). Not observed: the 13 development walls were composed under the rule on owned
frames; it asked for an outer station on two of them only, both were left out for another reason, their pair having
no passing fit, and the 13 products were byte identical to those of the release's stations. The effect of the rule on
the product is unmeasured.

Chain beyond the first station of a side (added after a case in which one station beyond was bought and its building still
ran out of the composition): up to ``CHAIN_MAX`` stations, each registered to the one before
(``orthophoto/register.py``, ``register_chained``) and searched from it, within ``select.MAX_DS_M`` beyond
(``select.next_out``, ``reach_m``). A side still at its outward edge at the last one is logged as ``BEYOND`` and goes no
further. Ours, unsourced: ``CHAIN_MAX``. Each hop composes the pose of its parent, so the error of a far station grows
with its depth and its class is ``WALL chained``, weak for the grade. Formerly the run took one station beyond:
on the 13 development walls the rule asked for an outer station twice (one on each of two walls), neither pair registered.

This module holds the reading of one frame; ``run/batch.py`` holds the purchases and the stations.

    main station    the central mask of the separator at pitch 0. When the separator is silent no building was told
                    apart: the principal building is unknown and the caller says so.
    side station    the instance at the column of the main station's axis, ``col = c + f ds / d``, clipped to the frame,
                    and whether it reaches the edge away from the main station. ``plus`` stations stand on the viewer's
                    left, so their outward edge is column 0.

Ours, unsourced: ``EDGE_PX``, and the inward edge fallback of ``axis_instance`` for a main frame without a wall
distance. The fallback prints ``[FALLBACK ALERT]`` in the caller.

Main building not visible on the side frame. Where ``|ds|`` is large against ``d`` the clipped
axis lands on the inward edge, and when the principal building lies wholly outside the side frame the instance there is
the next building: the single column reading then states ``WHOLE`` or ``BEYOND`` about a building that is not the
principal one. Given the column span ``main_cols`` of the central mask, the side reading shifts the whole span by
``f ds / d`` (the shift of a wall parallel to the image plane, the same formula as the axis), cuts it to the frame and:
    - returns ``NOT_VISIBLE`` when the visible part is under ``VISIBLE_SHARE_MIN`` of the main span width;
    - takes the instance holding most pixels over the visible projected columns, not over one column;
    - returns ``NOT_VISIBLE`` when that instance covers under ``COVER_MIN`` of the visible projected columns.
``NOT_VISIBLE`` ends the side with no purchase: the station cannot speak of the principal building.
Measured on 25 Paris cases (a rerun on owned frames), OSM footprints used to check only: the single
column reading picks a different OSM building on 4 of 29 pairs (all with the main span under 9 % visible); this reading
on none, with no asked side changing state (tests in ``tests/test_run_principal_visibility.py``).
Ours, unsourced: ``VISIBLE_SHARE_MIN`` and ``COVER_MIN``. The share (formerly 0.12) lies in the gap
measured on sides where the building does not continue: wrong readings up to 0.139 (wall distance from the foot row,
the one the run uses), right ones from 0.178 (wall distance from the composition; from 0.383 on the foot row). 0.15 sits
0.011 above the wrong reading: no measured margin. On those sides a visible width in pixels (64) or on the wall (2 m)
splits the same pairs; the share was kept as it depends on neither the image size nor the building width. The two wall
distances differ by up to 64 % on one case. The share never acts on a side where the building continues (``continues``
below), the only sides the run reads. There the gate that acts is ``COVER_MIN``: formerly 0.5,
which turned one asked side read right by OSM (cover 0.463, the building split in two instances) into
``NOT_VISIBLE`` and dropped its station beyond. Every wrong reading measured has cover 1.0 and is stopped by the share;
0.4 keeps every right one, 0.06 under the lowest.
"""
import numpy as np

from . import frames as frames_module

EDGE_PX = 2                 # a mask this close to the frame edge is cut by the frame. Same value as ``batch.EDGE_PX``
CHAIN_MAX = 3               # stations beyond the near one per side, each chained to the one before (ours)
SIDES = {side: (f"{side}_t", f"out_{side}") + tuple(f"out{k}_{side}" for k in range(2, CHAIN_MAX + 1))
         for side in ("plus", "minus")}     # nearest first; each next one is chained to the one before
SIDE_OF = {role: side for side, roles in SIDES.items() for role in roles}

WHOLE = "whole"
BEYOND = "needs a station beyond"
NO_INSTANCE = "no instance at the axis"
NO_STATION = "no station"
SILENT = "separator silent"     # a side frame where no building was told apart: not followed, as in the release
NOT_VISIBLE = "main not visible"    # the projected principal building is (almost) outside the side frame: not followed

VISIBLE_SHARE_MIN = 0.15    # visible part of the projected main span, against its width, below which NOT_VISIBLE
COVER_MIN = 0.4             # share of the visible projected columns the picked instance must reach (formerly 0.5)
SPAN_HEIGHT_SHARE = 0.5     # a column belongs to the picked span where the instance stands at least this share of its
                            # median column height (ours: a low wall of the same instance carried the building
                            # to the frame edge on two stored cases; gap 41 to 66 px for any share 0.3 to 0.7)


def edges_touched(mask, edge_px=EDGE_PX):
    """``(left, right)``: whether a boolean mask reaches the left and the right edge of its frame."""
    cols = np.flatnonzero(np.asarray(mask, bool).any(axis=0))
    if cols.size == 0:
        return False, False
    return bool(cols[0] <= edge_px), bool(cols[-1] >= mask.shape[1] - 1 - edge_px)


def axis_instance(instances, ds_m, d_m):
    """Column span of the instance at the main axis seen from a station ``ds_m`` along the street, or ``None``.

    ``d_m`` the wall distance read at the main station; nan or zero when it was not read, and the instance is then the
    one at the inward edge of the frame, where the clipped axis falls whenever ``|ds| > d``.
    Returns ``(first_col, last_col, col, clipped)``; ``clipped`` when the axis falls outside the frame."""
    width = instances.shape[1]
    if not d_m or d_m != d_m:
        raw = float("inf") if ds_m > 0 else float("-inf")
    else:
        raw = width / 2.0 + frames_module.FOV90_FOCAL_PX * ds_m / d_m
    col = int(min(max(raw, 0), width - 1))
    ids = instances[:, col]
    ids = ids[ids > 0]
    if ids.size == 0:
        return None
    cols = np.flatnonzero((instances == np.bincount(ids).argmax()).any(axis=0))
    return int(cols[0]), int(cols[-1]), col, bool(raw < 0 or raw > width - 1)


def projected_span(main_cols, ds_m, d_m, width):
    """The main span ``(first_col, last_col)`` seen from a station ``ds_m`` along the street: shifted by ``f ds / d``
    and cut to the frame. Returns ``(first_col, last_col, visible_share)``; ``first_col > last_col`` when none of it
    is in the frame. ``visible_share`` is the visible width over the main span width."""
    shift = frames_module.FOV90_FOCAL_PX * ds_m / d_m
    lo, hi = int(np.ceil(main_cols[0] + shift)), int(np.floor(main_cols[1] + shift))
    lo, hi = max(lo, 0), min(hi, width - 1)
    return lo, hi, max(hi - lo + 1, 0) / float(main_cols[1] - main_cols[0] + 1)


def span_instance(instances, ds_m, d_m, main_cols, continues=False):
    """Column span of the instance holding most pixels over the projected main span, ``NOT_VISIBLE`` when the
    principal building is not (enough) in the frame, or ``None`` when no instance lies over it.

    ``continues``: the main span touches the outward edge of this side on the main frame, so the building goes on
    beyond it. Then any visible column of the projected span is enough (no ``VISIBLE_SHARE_MIN``): the side frame is
    contiguous with what the main frame saw and the continuation fills it from there outward. With no visible column a
    strip of the facade is seen by no frame and ``NOT_VISIBLE`` stands. Reason: on 19 asked
    sides the window between the two (share under the minimum, then 0.12, still contiguous) is 1 to 3 m of station offset wide.

    The span returned holds the columns where the picked instance stands at least ``SPAN_HEIGHT_SHARE`` of its median column
    height: a low wall or fence the separator joins to the building does not carry it to the frame edge."""
    lo, hi, share = projected_span(main_cols, ds_m, d_m, instances.shape[1])
    if hi < lo or share < (0.0 if continues else VISIBLE_SHARE_MIN):
        return NOT_VISIBLE
    band = instances[:, lo:hi + 1]
    ids = band[band > 0]
    if ids.size == 0:
        return None
    picked = np.bincount(ids).argmax()
    if (band == picked).any(axis=0).mean() < COVER_MIN:
        return NOT_VISIBLE
    h = (instances == picked).sum(axis=0)
    cols = np.flatnonzero(h >= SPAN_HEIGHT_SHARE * np.median(h[h > 0]))
    return int(cols[0]), int(cols[-1])


def side_state(side, instances, ds_m, d_m, edge_px=EDGE_PX, main_cols=None):
    """What one side station says of the principal building: ``WHOLE`` (it ends inside this frame), ``BEYOND`` (it
    reaches the outward edge, the side goes on), ``NO_INSTANCE`` (no instance at the axis or over the span) or,
    given ``main_cols`` and a wall distance, ``NOT_VISIBLE`` (the principal building is not in this frame).
    Without ``main_cols`` or without a wall distance, the single axis column reading of ``axis_instance``."""
    if main_cols is not None and d_m and d_m == d_m:
        width = instances.shape[1]
        continues = main_cols[0] <= edge_px if side == "plus" else main_cols[1] >= width - 1 - edge_px
        span = span_instance(instances, ds_m, d_m, main_cols, continues)
        if span == NOT_VISIBLE:
            return NOT_VISIBLE
    else:
        span = axis_instance(instances, ds_m, d_m)
    if span is None:
        return NO_INSTANCE
    outward = span[0] <= edge_px if side == "plus" else span[1] >= instances.shape[1] - 1 - edge_px
    return BEYOND if outward else WHOLE


def walk_side(side, stations, d_m, edge_px=EDGE_PX, main_cols=None):
    """Stations of one side, nearest first, as ``[(role, ds_m, instances or None)]``. Returns ``(used, end)``: the roles
    the side takes and how it ends (``WHOLE``, ``BEYOND`` at the last station there is, ``NO_INSTANCE``,
    ``NOT_VISIBLE``, ``NO_STATION``). ``main_cols``: the column span of the main central mask (see ``side_state``)."""
    used = []
    for role, ds_m, instances in stations:
        if instances is None:
            break
        used.append(role)
        state = side_state(side, instances, ds_m, d_m, edge_px, main_cols)
        if state != BEYOND:
            return used, state
    return used, BEYOND if used else NO_STATION


def asked_sides(main_frame):
    """The sides the main frame asks for: ``None`` when the separator is silent (principal building unknown), else the
    list among ``"plus"`` (left edge reached) and ``"minus"`` (right edge reached), empty when the building is whole."""
    if main_frame.silent:
        return None
    left, right = edges_touched(main_frame.central)
    return [side for side, touched in (("plus", left), ("minus", right)) if touched]
