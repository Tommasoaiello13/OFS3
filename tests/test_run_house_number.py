"""A typed address whose house number the geocoder does not know is one building, never the survey of the street.

The defect: "12 rue Cler, Paris" was answered by the French address service with kind ``street`` only, and
the run planned the survey of every side of the street (24 sides, 124 frames). Offline: the geocoder and the survey are
replaced by stubs, nothing is bought and no network is used.
"""
import pytest

from ofs3.run import __main__ as run_cli
from ofs3.run import geocode, walk

STREET = dict(lat=48.8561, lon=2.3060, label="Rue Cler 75007 Paris", kind="street", score=0.73, city="Paris")
HOUSE = dict(lat=48.8389, lon=2.3510, label="1 Rue Exemple 75005 Paris", kind="housenumber", score=0.95, city="Paris")


@pytest.fixture
def stubs(monkeypatch):
    calls = {"survey": 0}

    def survey(place, lookup, radius_m, log):
        calls["survey"] += 1
        return ["side"]

    monkeypatch.setattr(walk, "survey", survey)
    return calls


def _read(monkeypatch, text, place):
    monkeypatch.setattr(geocode, "search", lambda t, session: place)
    return run_cli.read_input(text, None, None, 100.0, [])


def test_number_answered_by_street_is_one_building(monkeypatch, stubs, capsys):
    targets, sides = _read(monkeypatch, "12 rue Cler, Paris", STREET)
    assert len(targets) == 1 and sides == [] and stubs["survey"] == 0
    assert targets[0].point == (STREET["lat"], STREET["lon"])
    out = capsys.readouterr().out
    assert "[FALLBACK ALERT]" in out and "lat,lon" in out


def test_street_name_alone_is_still_a_survey(monkeypatch, stubs, capsys):
    targets, sides = _read(monkeypatch, "rue Cler, Paris", STREET)
    assert targets == [] and sides == ["side"] and stubs["survey"] == 1
    assert "[FALLBACK ALERT]" not in capsys.readouterr().out


def test_house_number_answer_is_unchanged(monkeypatch, stubs, capsys):
    targets, sides = _read(monkeypatch, "1 rue Exemple, Paris", HOUSE)
    assert len(targets) == 1 and sides == [] and stubs["survey"] == 0
    assert "[FALLBACK ALERT]" not in capsys.readouterr().out


@pytest.mark.parametrize("text, expected", [
    ("12 rue Cler, Paris", True),
    ("12bis rue Cler", True),
    ("12 ter, rue Cler", True),
    ("7B rue Cler", True),
    ("75007 Paris", False),
    ("rue Cler", False),
    ("Paris 7e", False),
])
def test_house_number_pattern(text, expected):
    assert bool(run_cli.HOUSE_NUMBER.match(text)) is expected


def test_locality_with_number_is_not_one_building():
    place = dict(STREET, kind="municipality", label="Paris")
    assert run_cli.one_building("75007 Paris", place) == (False, "")
