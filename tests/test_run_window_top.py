"""The window top of the run (``run/batch.py`` raised_top): when the first composition ends on wall, the second asks for
the top the FOV 30 grid covers. Synthetic arrays only, no model, nothing bought."""
import math

import numpy as np
import pytest

from ofs3.orthophoto import canvas, extent
from ofs3.run import batch, grid

F = canvas.focal_px(640, 90.0)


def first_pass(row0_class, valid_row0=True, cornice=0, ye=-319.5, yb=52.9):
    labels = np.full((2, 6, 8), extent.BUILDING, np.int64)
    labels[0, 0, :] = row0_class
    valid = np.ones((2, 6, 8), bool)
    valid[0, 0, :] = valid_row0
    result = dict(status="OK", crop=dict(cornice=cornice), labels=labels, valid=valid, record=dict(ye=ye, yb=yb))
    built = dict(main_tile_labels=[(np.zeros((640, 640), np.int64), 0.0), (np.zeros((640, 640), np.int64), 35.0)])
    return result, built


def test_wall_on_row_0_raises_to_the_grid_upper_elevation():
    out = batch.raised_top(*first_pass(extent.BUILDING))
    e_top = math.degrees(math.atan2(319.5, F))
    assert out["e_top"] == pytest.approx(e_top)
    assert out["e2"] == pytest.approx(grid.upper_elevation(e_top))
    assert out["band"][0] == pytest.approx(-F * math.tan(math.radians(out["e2"])))
    assert out["band"][1] == 52.9 and out["band"][0] < -319.5


def test_vegetation_on_row_0_counts_as_not_sky():
    assert batch.raised_top(*first_pass(extent.CITYSCAPES_LABELS.index("vegetation"))) is not None


@pytest.mark.parametrize("case", ["sky", "no valid cell", "cornice below row 0", "not composed"])
def test_no_second_pass(case):
    result, built = first_pass(extent.SKY if case == "sky" else extent.BUILDING, valid_row0=case != "no valid cell",
                               cornice=5 if case == "cornice below row 0" else 0)
    if case == "no valid cell":
        result["valid"][0] = False
    if case == "not composed":
        result["status"] = "NO_NEIGHBOUR"
    assert batch.raised_top(result, built) is None


def test_no_raise_past_the_pitch_cap():
    ye = -F * math.tan(math.radians(canvas.PITCH_CAP_DEG))
    assert batch.raised_top(*first_pass(extent.BUILDING, ye=ye)) is None


def _compose_with(monkeypatch, tmp_path, sky_tops, e2=85.0):
    """compose_group on a target whose first pass ends on wall: the second pass is raised to ``e2`` degrees, ``sky_tops``
    what ``skyline_top`` answers on each result it is given. Returns (rows of the result saved, compose_case calls, log)."""
    calls, saved = [], {}

    class _R:
        def serial_model(self):
            return None

        def release(self):
            return 0

    def compose(case, *a):
        calls.append(case.get("row_band"))
        return dict(status="OK", foot_source="footline", ppm=12.8, rows=10 if case.get("row_band") is None else 400)

    monkeypatch.setattr(batch.case_module, "build", lambda *a: {})
    monkeypatch.setattr(batch.pipeline, "compose_case", compose)
    monkeypatch.setattr(batch, "raised_top", lambda r, b: dict(band=(-3657.6, 31.6), e_top=66.7, e2=e2, share=0.83)
                        if r["rows"] == 10 else None)
    answers = iter(sky_tops)
    monkeypatch.setattr(batch, "skyline_top", lambda r: next(answers))
    monkeypatch.setattr(batch, "trim_top", lambda r, top: r)
    monkeypatch.setattr(batch.product, "save", lambda result, *a, **k: saved.update(rows=result["rows"]))
    t = batch.Target("c541", (48.9, 2.4))
    t.choice = type("C", (), {"stations": {}})()
    batch.compose_group([t], _R(), tmp_path, 1)
    return saved.get("rows"), calls, t.log


def test_a_raised_window_with_no_roof_line_found_falls_back_to_the_first_window(monkeypatch, tmp_path):
    """A measured case: the raise to 85 degrees found no roof line (skyline kept 0 of 1509 columns) and the product was
    4059 rows of stretched sky. The first window stands, composed again, and the log says why."""
    rows, calls, log = _compose_with(monkeypatch, tmp_path, [dict(top=None, kept=0, columns=1509), None])
    assert rows == 10
    assert calls == [None, (-3657.6, 31.6), None]
    assert any("window top" in str(e) and "first window" in str(e) for e in log)


def test_a_raised_window_with_a_roof_line_is_kept_and_trimmed(monkeypatch, tmp_path):
    rows, calls, _ = _compose_with(monkeypatch, tmp_path, [dict(top=120, kept=900, columns=1509)])
    assert rows == 400 and calls == [None, (-3657.6, 31.6)]


def test_a_raised_window_whose_cornice_was_found_is_kept(monkeypatch, tmp_path):
    rows, calls, log = _compose_with(monkeypatch, tmp_path, [None])
    assert rows == 400 and calls == [None, (-3657.6, 31.6)]
    assert not any(e["step"] == "window top" and e["value"] is None for e in log)


def test_a_raised_window_below_the_cap_with_no_roof_line_is_kept(monkeypatch, tmp_path):
    # A measured case: crowns hide the sky, the skyline abstains (146 of 1281 columns), and the raise to
    # 60.55 degrees brought the mansard and the top floors into the image; the first window would cut them.
    rows, calls, log = _compose_with(monkeypatch, tmp_path, [dict(top=None, kept=146, columns=1281)], e2=60.55)
    assert rows == 400 and calls == [None, (-3657.6, 31.6)]


def test_the_cap_line_is_sharp_a_raise_just_below_it_is_kept(monkeypatch, tmp_path):
    # Pins the threshold where a review put it: only a raise that reached canvas.PITCH_CAP_DEG falls
    # back; at 84.99 degrees the raised window stays even when the skyline abstains (no case measured from 73 to 85).
    rows, calls, _ = _compose_with(monkeypatch, tmp_path, [dict(top=None, kept=0, columns=1509)], e2=84.99)
    assert rows == 400 and calls == [None, (-3657.6, 31.6)]


def test_the_fallback_note_names_the_skyline_reading(monkeypatch, tmp_path):
    # The live map words the event from the note source (live_map/page.html, "no roof line").
    _, _, log = _compose_with(monkeypatch, tmp_path, [dict(top=None, kept=0, columns=1509), None])
    sources = [e["source"] for e in log if e["step"] == "window top" and e["value"] is None]
    assert sources and "no roof line" in sources[0] and "raised window" in sources[0]
