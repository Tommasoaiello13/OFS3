"""The climb of the run (``run/batch.py`` climb_rounds): which verdicts at the last pitch buy the higher rungs.

Design decision: OCCLUDED climbs too, because a crown above the top hides whether the top is in frame. The verdict
itself is not changed; only the trigger of the climb (``config.TRUNCATION_CLIMB_ON``). Nothing is bought: the purchase is a fake.
"""
from types import SimpleNamespace

import pytest

from ofs3 import config
from ofs3.run import batch


class FakePaid:
    """Records each purchase round and returns a path per view."""

    def __init__(self):
        self.rounds = []

    def buy(self, views):
        self.rounds.append(list(views))
        return {v: f"frame_{len(self.rounds)}_{i}.jpg" for i, v in enumerate(views)}


class FakeReader:
    """The same verdict for every frame read."""

    def __init__(self, verdict):
        self.verdict = verdict

    def read(self, path, pitch):
        return SimpleNamespace(verdict=self.verdict)


def target():
    pano = dict(pano_id="p_main", lat=48.85, lon=2.30)
    t = batch.Target(name="t", point=(48.85, 2.30), heading=70.0)
    t.choice = SimpleNamespace(stations={"main": pano})
    t.tiles = {"main": [("f0.jpg", 0.0), ("f35.jpg", 35.0)]}
    return t


@pytest.mark.parametrize("verdict", ["TRUNCATED", "OCCLUDED"])
def test_climbing_verdicts_reach_every_rung(verdict):
    t, paid = target(), FakePaid()
    batch.climb_rounds([t], paid, FakeReader(verdict))
    assert [q for _, q in t.tiles["main"]] == [0.0, 35.0, *config.TRUNCATION_CLIMB_PITCHES]
    assert len(paid.rounds) == len(config.TRUNCATION_CLIMB_PITCHES)
    climbs = [e for e in t.log if e.get("step") == "climb"]
    assert len(climbs) == len(config.TRUNCATION_CLIMB_PITCHES)


@pytest.mark.parametrize("verdict", ["COMPLETE", "NO_FACADE"])
def test_other_verdicts_do_not_climb(verdict):
    t, paid = target(), FakePaid()
    batch.climb_rounds([t], paid, FakeReader(verdict))
    assert [q for _, q in t.tiles["main"]] == [0.0, 35.0]
    assert paid.rounds == []


def test_the_trigger_is_the_config_tuple():
    assert config.TRUNCATION_CLIMB_ON == ("TRUNCATED", "OCCLUDED")
