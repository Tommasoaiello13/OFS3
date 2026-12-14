"""Pitch rule: which camera pitch to request next for one facade from one station, and when to stop.

What it does
    Walks an ascending ladder of pitches, ``config.TRUNCATION_PITCH_LADDER``, one view at a time. The caller requests the
    view at the pitch it is told, reads its truncation verdict, appends it to the history and calls ``next_step`` again.
    The walk stops at the first COMPLETE view, which is the final pitch. A top rung without COMPLETE is an abstention:
    no final pitch, stated with a flag, never a best guess. So is a requested rung the caller cannot supply: it appends
    ``(pitch, TILE_NOT_AVAILABLE)`` and the walk abstains there, with no substitution by a nearby stored pitch.

Input and output
    ``history``  the views taken so far, in order, as ``(pitch_deg, verdict)``; ``verdict`` is the ``verdict`` field of
                 ``truncation.verdict(..., combine="width")``, or ``TILE_NOT_AVAILABLE`` when the requested view could
                 not be supplied. Empty for the first call.
    ``ladder``   optional replacement of the configured rungs, for studies.
    Returns ``PitchDecision(next_pitch, final_pitch, abstain, reason, occluded_raised, framed_after_occluded)``. Exactly
    one holds: ``next_pitch`` is set (take that view), ``final_pitch`` is set (done), or ``abstain`` is True (done, no
    framed view). ``occluded_raised``: this step raises because the last view was OCCLUDED. ``framed_after_occluded``:
    the walk stopped on COMPLETE with an OCCLUDED view before it, the case whose false Y rate is counted apart.

Method and sources
    Rungs 0, 35 and 40 degrees. No external source gives these values: 35 and 40 are read
    on the 91 Paris facades of the study's design set, first framed pitch at most 40 (the thesis).
    Rungs are defined for the 90 degree, 640 px crop of the study (focal 320 px); a row r of such a crop at pitch p looks
    at elevation p + atan((319.5 - r) / 320). The verdict and its frame tolerance are ``rule.py``. ``cap_row`` of the
    verdict belongs to the caller: it is 0 on every configured rung, and a study ladder with a rung above 45 degrees (where
    the zenith enters the frame) must compute it.

What it never does
    It never reads an image, a mask, tile metadata or the wall foot row, and it never requests a view or looks in a
    store: the caller does, and tells it what happened.
    It never decides the width or axis reading of a view, and it never promotes a route. It keeps no state between
    calls. It is a refused option (the thesis): the product takes a constant. Its only
    callers are ``pipeline.walk_pitch``, itself uncalled, and the tests (``tests/test_pitch_rule.py``, ``tests/test_pipeline_pitch.py``); the run (``run/``) never
    calls it. It is kept, not retired: it may be retired later. It makes no claim
    outside the design set: the held out check is not a validation, and no claim is made for any other city. It never says
    why a view failed: TRUNCATED and NO_FACADE raise the pitch, OCCLUDED abstains, and an abstention keeps those verdicts
    in the caller's history. All rungs share one optical centre, so a higher rung cannot unhide an obstacle: the
    abstention on OCCLUDED is ``config.TRUNCATION_PITCH_OCCLUDED_ACTION``, set once by the
    criterion ``config.TRUNCATION_PITCH_OCCLUDED_FLIP_K`` (0 of 6 facades recovered); raising on NO_FACADE is given by the
    table of the thesis.
"""
from dataclasses import dataclass
from typing import Optional

from .. import config
from .rule import COMPLETE, NO_FACADE, OCCLUDED, TRUNCATED

TILE_NOT_AVAILABLE = "TILE_NOT_AVAILABLE"
VERDICTS = (TRUNCATED, COMPLETE, OCCLUDED, NO_FACADE, TILE_NOT_AVAILABLE)
FIRST_VIEW, RAISE, FRAMED, TOP_OF_LADDER = "first_view", "raise", "framed", "top_of_ladder"
OCCLUDED_VIEW = "occluded"
NOT_SUPPLIED = "tile_not_available"


@dataclass(frozen=True)
class PitchDecision:
    """One step of the walk: take ``next_pitch``, or stop at ``final_pitch``, or abstain; ``reason`` names which."""
    next_pitch: Optional[float]
    final_pitch: Optional[float]
    abstain: bool
    reason: str
    occluded_raised: bool = False
    framed_after_occluded: bool = False


def next_step(history=(), ladder=None):
    """The next decision for one facade from one station.

    ``history`` must be a prefix of the ladder walked in order, with COMPLETE or TILE_NOT_AVAILABLE at most on its last
    view; anything else
    raises ValueError, because a skipped rung or a view taken after the stop would make the result depend on a walk the
    rule did not make. A view with no building mask reaches here as NO_FACADE and raises the pitch like any other
    non COMPLETE verdict (step 12 table, the thesis)."""
    rungs = tuple(float(p) for p in (config.TRUNCATION_PITCH_LADDER if ladder is None else ladder))
    if not rungs or list(rungs) != sorted(set(rungs)):
        raise ValueError("ladder must be strictly ascending and not empty, got %r" % (rungs,))
    steps = list(history)
    if len(steps) > len(rungs):
        raise ValueError("history has %d views, the ladder has %d rungs" % (len(steps), len(rungs)))
    for i, (pitch, verdict) in enumerate(steps):
        if float(pitch) != rungs[i]:
            raise ValueError("view %d is at pitch %r, the ladder asks %r" % (i, pitch, rungs[i]))
        if verdict not in VERDICTS:
            raise ValueError("view %d has verdict %r, expected one of %s" % (i, verdict, VERDICTS))
        if verdict in (COMPLETE, TILE_NOT_AVAILABLE) and i != len(steps) - 1:
            raise ValueError("view %d is %s, the walk stops there, the history goes on" % (i, verdict))
    if not steps:
        return PitchDecision(rungs[0], None, False, FIRST_VIEW)
    if steps[-1][1] == COMPLETE:
        return PitchDecision(None, float(steps[-1][0]), False, FRAMED,
                             framed_after_occluded=any(v == OCCLUDED for _, v in steps[:-1]))
    if steps[-1][1] == TILE_NOT_AVAILABLE:
        return PitchDecision(None, None, True, NOT_SUPPLIED)
    if steps[-1][1] == OCCLUDED and config.TRUNCATION_PITCH_OCCLUDED_ACTION == "abstain":
        return PitchDecision(None, None, True, OCCLUDED_VIEW)
    if len(steps) == len(rungs):
        return PitchDecision(None, None, True, TOP_OF_LADDER)
    return PitchDecision(rungs[len(steps)], None, False, RAISE, occluded_raised=steps[-1][1] == OCCLUDED)
