"""Offline tests of the pitch rule (``ofs3.truncation.pitch_rule``): histories only, no image and no model.
The walk on the configured ladder, the stop, the abstention, the refused histories and the absence of hidden state."""
import pytest

from ofs3 import config
from ofs3 import truncation as T

LADDER = config.TRUNCATION_PITCH_LADDER
NOT_FRAMED = (T.TRUNCATED, T.OCCLUDED, T.NO_FACADE)


def walk(verdicts):
    """Run the loop a caller runs, reading the verdict of each requested rung from ``verdicts``; returns the decisions."""
    history, seen = [], []
    while True:
        d = T.next_step(history)
        seen.append(d)
        if d.next_pitch is None:
            return seen
        history.append((d.next_pitch, verdicts[d.next_pitch]))


def test_configured_ladder_is_candidate_a():
    assert tuple(LADDER) == (0.0, 35.0, 40.0)


def test_first_call_asks_the_lowest_rung():
    assert T.next_step() == T.PitchDecision(0.0, None, False, "first_view")


def test_complete_on_the_first_view_stops_with_one_photo():
    seen = walk({0.0: T.COMPLETE})
    assert len(seen) == 2 and seen[-1] == T.PitchDecision(None, 0.0, False, "framed")


@pytest.mark.parametrize("v", (T.TRUNCATED, T.NO_FACADE))
def test_truncated_and_no_facade_raise_the_pitch(v):
    assert T.next_step([(0.0, v)]) == T.PitchDecision(35.0, None, False, "raise")
    assert T.next_step([(0.0, v), (35.0, v)]) == T.PitchDecision(40.0, None, False, "raise")


@pytest.mark.parametrize("history", [[(0.0, T.OCCLUDED)], [(0.0, T.TRUNCATED), (35.0, T.OCCLUDED)]])
def test_occluded_abstains_at_once(history):
    assert T.next_step(history) == T.PitchDecision(None, None, True, "occluded")


def test_complete_at_each_higher_rung_is_final():
    assert walk({0.0: T.TRUNCATED, 35.0: T.COMPLETE})[-1].final_pitch == 35.0
    assert walk({0.0: T.TRUNCATED, 35.0: T.TRUNCATED, 40.0: T.COMPLETE})[-1].final_pitch == 40.0


@pytest.mark.parametrize("v", (T.TRUNCATED, T.NO_FACADE))
def test_top_of_the_ladder_without_complete_abstains_and_never_guesses(v):
    d = walk({p: v for p in LADDER})[-1]
    assert d == T.PitchDecision(None, None, True, "top_of_ladder")


@pytest.mark.parametrize("history", [
    [(0.0, T.TILE_NOT_AVAILABLE)],
    [(0.0, T.TRUNCATED), (35.0, T.TILE_NOT_AVAILABLE)],
    [(0.0, T.TRUNCATED), (35.0, T.TRUNCATED), (40.0, T.TILE_NOT_AVAILABLE)],
])
def test_a_rung_that_cannot_be_supplied_abstains_at_once_and_says_so(history):
    assert T.next_step(history) == T.PitchDecision(None, None, True, "tile_not_available")


def test_no_mask_on_a_lower_rung_does_not_end_the_walk():
    assert walk({0.0: T.NO_FACADE, 35.0: T.COMPLETE})[-1].final_pitch == 35.0


@pytest.mark.parametrize("history", [
    [(35.0, T.TRUNCATED)],                                   # first rung skipped
    [(0.0, T.TRUNCATED), (40.0, T.TRUNCATED)],               # middle rung skipped
    [(0.0, T.COMPLETE), (35.0, T.TRUNCATED)],                # view after the stop
    [(0.0, "Y")],                                            # label, not a verdict
    [(0.0, T.TILE_NOT_AVAILABLE), (35.0, T.COMPLETE)],       # walk went on past a missing view
    [(0.0, T.TRUNCATED), (35.0, T.TRUNCATED), (40.0, T.TRUNCATED), (45.0, T.TRUNCATED)],  # past the top
])
def test_a_walk_the_rule_did_not_make_is_refused(history):
    with pytest.raises(ValueError):
        T.next_step(history)


@pytest.mark.parametrize("ladder", [(), (35.0, 0.0), (0.0, 35.0, 35.0)])
def test_bad_ladder_is_refused(ladder):
    with pytest.raises(ValueError):
        T.next_step((), ladder=ladder)


def test_a_study_ladder_is_walked_the_same_way():
    assert T.next_step([(0.0, T.TRUNCATED)], ladder=(0, 45)) == T.PitchDecision(45.0, None, False, "raise")


def test_same_history_same_decision_and_history_not_touched():
    h = [(0.0, T.TRUNCATED)]
    assert T.next_step(h) == T.next_step(h) and h == [(0.0, T.TRUNCATED)]


def test_occluded_fields_name_the_step_and_the_facade(monkeypatch):
    monkeypatch.setattr(config, "TRUNCATION_PITCH_OCCLUDED_ACTION", "raise")
    assert T.next_step(((0.0, T.OCCLUDED),)).occluded_raised
    assert not T.next_step(((0.0, T.TRUNCATED),)).occluded_raised
    assert not T.next_step().occluded_raised
    assert T.next_step(((0.0, T.OCCLUDED), (35.0, T.COMPLETE))).framed_after_occluded
    assert not T.next_step(((0.0, T.TRUNCATED), (35.0, T.COMPLETE))).framed_after_occluded
    assert not T.next_step(((0.0, T.OCCLUDED), (35.0, T.OCCLUDED), (40.0, T.OCCLUDED))).framed_after_occluded
    assert config.TRUNCATION_PITCH_OCCLUDED_FLIP_K == 2
