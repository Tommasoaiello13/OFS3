"""Capture date of the composed imagery and its limits.

The date comes from the sidecar written at purchase; nothing is requested. Stale, mixed and missing dates each give a named
limit; a missing date is never guessed; a record without a capture block keeps the limits of older code."""
import datetime
import json

from ofs3 import config
from ofs3.orthophoto import product

RUN = datetime.date(2026, 11, 17)
STALE = "capture_older_than_%dy" % config.CAPTURE_STALE_YEARS


def _frame(tmp_path, name, date):
    img = tmp_path / (name + ".jpg")
    img.write_bytes(b"")
    side = {"pano_id": name}
    if date is not None:
        side["pano_date"] = date
    (tmp_path / (name + ".json")).write_text(json.dumps(side), encoding="utf-8")
    return str(img)


def _rec(capture):
    return dict(foot_source="footline", cornice_at_canvas_top=False, capture=capture)


def test_2022_06_at_a_fixed_run_date_is_stale(tmp_path):
    cap = product.capture_record({"main": [_frame(tmp_path, "A", "2022-06")], "plus_t": [_frame(tmp_path, "B", "2022-06")]},
                                 RUN)
    assert cap["roles"]["main"] == {"pano_id": "A", "pano_date": "2022-06", "source": "sidecar"}
    assert cap["oldest"] == "2022-06" and cap["oldest_age_years"] == 4.42 and cap["oldest_precision"] == "month"
    assert cap["run_date"] == "2026-11-17"
    assert product.limits(_rec(cap)) == [STALE]


def test_recent_capture_has_no_limit(tmp_path):
    cap = product.capture_record({"main": [_frame(tmp_path, "A", "2025-03")]}, RUN)
    assert cap["oldest_age_years"] == 1.67 and product.limits(_rec(cap)) == []


def test_mixed_dates_get_the_mixed_limit(tmp_path):
    cap = product.capture_record({"main": [_frame(tmp_path, "A", "2025-03")], "minus_t": [_frame(tmp_path, "C", "2024-09")]},
                                 RUN)
    assert cap["oldest"] == "2024-09" and product.limits(_rec(cap)) == ["capture_dates_mixed"]


def test_missing_date_gets_a_limit_never_a_guess(tmp_path):
    cap = product.capture_record({"main": [_frame(tmp_path, "A", None)]}, RUN)
    assert cap["roles"]["main"]["pano_date"] is None
    assert cap["oldest"] is None and cap["oldest_age_years"] is None
    assert product.limits(_rec(cap)) == ["capture_date_missing"]


def test_absent_sidecar_is_missing(tmp_path):
    cap = product.capture_record({"main": [str(tmp_path / "nothing.jpg")]}, RUN)
    assert cap["roles"]["main"] == {"pano_id": None, "pano_date": None, "source": None}
    assert product.limits(_rec(cap)) == ["capture_date_missing"]


def test_year_only_date_is_a_lower_bound(tmp_path):
    age, precision = product.capture_age_years("2022", RUN)
    assert precision == "year" and age == 3.92          # taken as December 2022: the true age is at least this
    assert product.capture_age_years("2022-01", RUN)[0] > age


def test_record_without_capture_keeps_the_old_limits():
    assert product.limits(dict(foot_source="formula", cornice_at_canvas_top=True)) == \
        ["foot_from_formula", "cornice_at_canvas_top"]


def test_tiles_of_the_composed_roles_only(tmp_path):
    tiles = {"main": [(_frame(tmp_path, "A", "2025-03"), 0.0)], "minus_t": [(_frame(tmp_path, "C", "2019-01"), 0.0)]}
    cap = product.capture_from_tiles(["main"], tiles, RUN)
    assert list(cap["roles"]) == ["main"] and cap["oldest"] == "2025-03"


def test_report_words_carry_the_threshold_of_the_name():
    from ofs3.report import figures
    assert figures.limit_words(STALE) == "imagery captured more than %d years before the run" % config.CAPTURE_STALE_YEARS
    assert figures.limit_words("capture_dates_mixed") == "stations captured on different dates"


def test_imported_frame_reads_its_import_record(tmp_path):
    from ofs3.acquisition import streetview
    old = tmp_path / "old_purchase.jpg"
    old.write_bytes(b"")
    streetview.IMPORTS_BY_PATH[str(old)] = {"pano_id": "Z", "pano_date": "2021-05"}
    try:
        cap = product.capture_record({"main": [str(old)]}, RUN)
    finally:
        streetview.IMPORTS_BY_PATH.pop(str(old))
    assert cap["roles"]["main"] == {"pano_id": "Z", "pano_date": "2021-05", "source": "import record"}
    assert product.limits(_rec(cap)) == [STALE]


def test_oldest_is_by_age_not_by_text(tmp_path):
    cap = product.capture_record({"main": [_frame(tmp_path, "A", "2023-01")], "plus_t": [_frame(tmp_path, "B", "2023")]}, RUN)
    assert cap["oldest"] == "2023-01" and cap["oldest_age_years"] == 3.83 and STALE in product.limits(_rec(cap))


def test_malformed_sidecar_is_missing_and_never_raises(tmp_path):
    img = tmp_path / "L.jpg"
    img.write_bytes(b"")
    (tmp_path / "L.json").write_text("[1, 2]", encoding="utf-8")
    num = _frame(tmp_path, "N", None)
    (tmp_path / "N.json").write_text(json.dumps({"pano_id": "N", "pano_date": 202206}), encoding="utf-8")
    bad = _frame(tmp_path, "B", "June 2022")
    cap = product.capture_record({"main": [str(img)], "plus_t": [num], "minus_t": [bad]}, RUN)
    assert all(v["pano_date"] is None for v in cap["roles"].values())
    assert product.limits(_rec(cap)) == ["capture_date_missing"]
