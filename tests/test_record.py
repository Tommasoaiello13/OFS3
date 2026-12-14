"""Offline tests of the case record package.

Interface under test (module ``record``):

``FIELDS``                       {field path: (owner module, unit, description)}
``new_run(data_dir, building_id, run_id=None) -> Run``    run id = UTC timestamp + 6 hex chars unless given
``write_field(run, field, value, module, key=None)``      unknown field, wrong owner, repeated write -> ValueError
``save(run) -> Path``            atomic; refuses to replace a file that belongs to another run object
``load(path) -> Run``
``from_street_direction(run, result, facade_normal_deg=None)``   result duck typed: bearing_deg, verdict
``from_tilt(run, panorama_key, estimate)``    estimate duck typed: pitch_offset_deg, roll_deg, sigma_pitch_offset_deg,
                                              sigma_roll_deg, verdict, systematic_floor_deg, heading_deg, n_inliers,
                                              rule_pv2b_holds; all or nothing
Layout: ``<data_dir>/records/<building_id>/<run_id>.json``.

The implementation is chosen by OFS3_RECORD_IMPL (default ``ofs3.record``). An import failure FAILS the
test, never a skip. Every fixture is synthetic: no real pano id, coordinate or image.
"""
import importlib
import json
import os
import re
from types import SimpleNamespace

import pytest

IMPL = os.environ.get("OFS3_RECORD_IMPL", "ofs3.record")


@pytest.fixture
def rec():
    try:
        return importlib.import_module(IMPL)
    except Exception as exc:
        pytest.fail(f"cannot import {IMPL}: {type(exc).__name__}: {exc}", pytrace=False)


def test_new_run_id_and_path(rec, tmp_path):
    run = rec.new_run(tmp_path, "bldg-001")
    assert re.fullmatch(r"\d{8}T\d{6}Z_[0-9a-f]{6}", run.run_id)
    assert run.path == tmp_path / "records" / "bldg-001" / f"{run.run_id}.json"
    assert rec.new_run(tmp_path, "bldg-001").run_id != run.run_id


def test_bad_names_refused(rec, tmp_path):
    for bad in ("../x", "a/b", "", ".hidden", "abc\n", "bb.", "CON", "con", "Nul.txt", "COM3", "lpt9", "aux.json"):
        with pytest.raises(ValueError):
            rec.new_run(tmp_path, bad)
    run = rec.new_run(tmp_path, "b")
    with pytest.raises(ValueError):
        rec.write_field(run, "crop.heading_deg", 90.0, "1a", key="../k")


def test_names_close_to_reserved_ones_are_accepted(rec, tmp_path):
    for ok in ("console", "com", "COM10", "com1x", "a.CON", "nulled"):
        assert rec.new_run(tmp_path, ok).building_id == ok
    run = rec.new_run(tmp_path, "b")
    with pytest.raises(ValueError):
        rec.write_field(run, "crop.heading_deg", 90.0, "1a", key="k\n")


def test_unknown_field_wrong_owner_and_double_write(rec, tmp_path):
    run = rec.new_run(tmp_path, "b")
    with pytest.raises(ValueError):
        rec.write_field(run, "building.nonsense", 1, "1b")
    with pytest.raises(ValueError):
        rec.write_field(run, "building.street_bearing_deg", 10.0, "0")
    rec.write_field(run, "building.street_bearing_deg", 10.0, "1b")
    with pytest.raises(ValueError):
        rec.write_field(run, "building.street_bearing_deg", 11.0, "1b")
    assert run.data["building"]["street_bearing_deg"] == 10.0


def test_key_rules(rec, tmp_path):
    run = rec.new_run(tmp_path, "b")
    with pytest.raises(ValueError):
        rec.write_field(run, "crop.heading_deg", 90.0, "1a")
    with pytest.raises(ValueError):
        rec.write_field(run, "building.street_bearing_deg", 10.0, "1b", key="k")
    rec.write_field(run, "crop.heading_deg", 90.0, "1a", key="f1")
    rec.write_field(run, "crop.heading_deg", 180.0, "1a", key="f2")
    with pytest.raises(ValueError):
        rec.write_field(run, "crop.heading_deg", 0.0, "1a", key="f1")


def test_save_load_roundtrip_and_atomic_leftovers(rec, tmp_path):
    run = rec.new_run(tmp_path, "b")
    rec.write_field(run, "crop.size", "640x640", "1a", key="f1")
    rec.write_field(run, "building.street_verdict", "MEASURED", "1b")
    path = rec.save(run)
    assert path.is_file()
    assert [p.name for p in path.parent.iterdir()] == [path.name]
    loaded = rec.load(path)
    assert loaded.data == run.data
    assert json.loads(path.read_text(encoding="utf-8"))["crops"]["f1"]["size"] == "640x640"
    with pytest.raises(ValueError):
        rec.write_field(loaded, "building.street_verdict", "REFUSED", "1b")


def test_save_twice_same_run_ok_other_run_refused(rec, tmp_path):
    run = rec.new_run(tmp_path, "b", run_id="r1")
    rec.write_field(run, "building.street_verdict", "MEASURED", "1b")
    rec.save(run)
    rec.write_field(run, "building.street_bearing_deg", 5.0, "1b")
    rec.save(run)
    assert rec.load(run.path).data["building"]["street_bearing_deg"] == 5.0
    other = rec.new_run(tmp_path, "b", run_id="r1")
    with pytest.raises(ValueError):
        rec.save(other)
    assert rec.load(run.path).data["building"]["street_verdict"] == "MEASURED"
    with pytest.raises(ValueError):
        rec.save(rec.load(run.path))


def test_unserialisable_value_refused_and_nothing_stored(rec, tmp_path):
    run = rec.new_run(tmp_path, "b")
    with pytest.raises(TypeError):
        rec.write_field(run, "crop.size", object(), "1a", key="f1")
    assert "f1" not in run.data["crops"]
    rec.write_field(run, "crop.size", "640x640", "1a", key="f1")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_value_refused_and_nothing_stored(rec, tmp_path, bad):
    run = rec.new_run(tmp_path, "b")
    with pytest.raises(ValueError):
        rec.write_field(run, "building.street_bearing_deg", bad, "1b")
    assert run.data["building"] == {}
    rec.write_field(run, "building.street_bearing_deg", 10.0, "1b")


def test_save_refuses_a_non_finite_value_and_stores_nothing(rec, tmp_path):
    run = rec.new_run(tmp_path, "b")
    rec.write_field(run, "building.street_verdict", "MEASURED", "1b")
    run.data["building"]["street_bearing_deg"] = float("nan")
    with pytest.raises(ValueError):
        rec.save(run)
    assert not run.path.exists()
    assert list(run.path.parent.iterdir()) == []


def _crafted(tmp_path, folder_building, file_name, building_id, run_id):
    folder = tmp_path / "records" / folder_building
    folder.mkdir(parents=True)
    path = folder / file_name
    path.write_text(json.dumps({"schema_version": 1, "building_id": building_id, "run_id": run_id, "building": {},
                                "panoramas": {}, "crops": {}}), encoding="utf-8")
    return path


def test_load_refuses_ids_that_do_not_match_the_file(rec, tmp_path):
    """A crafted record must neither point ``save`` outside the data directory nor become another run."""
    escape = _crafted(tmp_path, "x", "a.json", "..", "..\\..\\..\\ESCAPED")
    with pytest.raises(ValueError):
        rec.load(escape)
    swapped = _crafted(tmp_path, "y", "file_a.json", "y", "file_b")
    with pytest.raises(ValueError):
        rec.load(swapped)
    other_building = _crafted(tmp_path, "z", "r1.json", "w", "r1")
    with pytest.raises(ValueError):
        rec.load(other_building)
    honest = _crafted(tmp_path, "h", "r1.json", "h", "r1")
    assert rec.load(honest).run_id == "r1"
    assert sorted(p.name for p in tmp_path.rglob("*.json")) == ["a.json", "file_a.json", "r1.json", "r1.json"]


def test_from_street_direction(rec, tmp_path):
    run = rec.new_run(tmp_path, "b")
    rec.from_street_direction(run, SimpleNamespace(bearing_deg=33.5, verdict="MEASURED"), facade_normal_deg=123.5)
    assert run.data["building"] == {"street_bearing_deg": 33.5, "street_verdict": "MEASURED",
                                    "facade_normal_deg": 123.5}
    run2 = rec.new_run(tmp_path, "b")
    rec.from_street_direction(run2, SimpleNamespace(bearing_deg=None, verdict="NO_ESTIMATE"))
    assert run2.data["building"] == {"street_bearing_deg": None, "street_verdict": "NO_ESTIMATE"}


def _tilt_estimate(**over):
    base = dict(pitch_offset_deg=1.0, roll_deg=-0.5, sigma_pitch_offset_deg=0.05, sigma_roll_deg=0.04,
                verdict="MEASURED", systematic_floor_deg=1.0, heading_deg=135.0, n_inliers=57, rule_pv2b_holds=True)
    base.update(over)
    return SimpleNamespace(**base)


def test_from_tilt(rec, tmp_path):
    est = _tilt_estimate()
    run = rec.new_run(tmp_path, "b")
    rec.from_tilt(run, "p1", est)
    assert run.data["panoramas"]["p1"] == {
        "tilt.pitch_offset_deg": 1.0, "tilt.roll_deg": -0.5, "tilt.sigma_pitch_offset_deg": 0.05,
        "tilt.sigma_roll_deg": 0.04, "tilt.verdict": "MEASURED", "tilt.systematic_floor_deg": 1.0,
        "tilt.heading_deg": 135.0, "tilt.n_inliers": 57, "tilt.rule_pv2b_holds": True}
    with pytest.raises(ValueError):
        rec.from_tilt(run, "p1", est)
    rec.from_tilt(run, "p2", est)
    rec.save(run)
    assert rec.load(run.path).data["panoramas"]["p2"]["tilt.heading_deg"] == 135.0


def test_from_tilt_single_crop_and_not_measurable_store_nulls(rec, tmp_path):
    run = rec.new_run(tmp_path, "b")
    rec.from_tilt(run, "p1", _tilt_estimate(rule_pv2b_holds=None))
    rec.from_tilt(run, "p2", _tilt_estimate(verdict="NOT_MEASURABLE", pitch_offset_deg=None, roll_deg=None,
                                            sigma_pitch_offset_deg=None, sigma_roll_deg=None, n_inliers=3,
                                            rule_pv2b_holds=None))
    assert run.data["panoramas"]["p1"]["tilt.rule_pv2b_holds"] is None
    assert run.data["panoramas"]["p2"]["tilt.n_inliers"] == 3
    path = rec.save(run)
    assert rec.load(path).data == run.data


def test_from_tilt_is_all_or_nothing(rec, tmp_path):
    """A missing attribute, an unwritable value or a repeated key leaves the run untouched."""
    run = rec.new_run(tmp_path, "b")
    with pytest.raises(AttributeError):
        rec.from_tilt(run, "p1", SimpleNamespace(pitch_offset_deg=1.0))
    assert run.data["panoramas"] == {} and run._written == set()
    with pytest.raises(ValueError):
        rec.from_tilt(run, "p1", _tilt_estimate(sigma_roll_deg=float("nan")))
    assert run.data["panoramas"] == {} and run._written == set()
    with pytest.raises(TypeError):
        rec.from_tilt(run, "p1", _tilt_estimate(rule_pv2b_holds=object()))
    assert run.data["panoramas"] == {} and run._written == set()
    with pytest.raises(ValueError):
        rec.from_tilt(run, "../p1", _tilt_estimate())
    assert run.data["panoramas"] == {}
    rec.from_tilt(run, "p1", _tilt_estimate())
    before = json.dumps(run.data, sort_keys=True)
    with pytest.raises(ValueError):
        rec.from_tilt(run, "p1", _tilt_estimate())
    assert json.dumps(run.data, sort_keys=True) == before


def test_fields_registry_shape_and_owners(rec):
    for path, (owner, unit, desc) in rec.FIELDS.items():
        assert path.split(".")[0] in ("building", "panorama", "crop")
        assert owner in ("0", "1a", "1b") and unit and desc
    assert all(v[0] == "0" for k, v in rec.FIELDS.items() if k.startswith("panorama.tilt."))
    for name in ("heading_deg", "n_inliers", "rule_pv2b_holds"):
        assert f"panorama.tilt.{name}" in rec.FIELDS


def test_schema_version_recorded(rec, tmp_path):
    from ofs3 import config
    run = rec.new_run(tmp_path, "b")
    assert run.data["schema_version"] == getattr(config, "RECORD_SCHEMA_VERSION")
