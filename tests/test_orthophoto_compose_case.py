"""``orthophoto.pipeline.compose_case``: the order of the stages, and one stored case end to end.

The stored case needs the dataset and about 3 GB, so it runs only with ``OFS3_STORED_CASE`` naming a case and ``OFS3_COMPOSE_BENCH``
the path of the bench that loads it, one heavy process at a time. Its assertions are the acceptance check: the owner is
the stored composition owner and differs from rule keep, so a chain that stops at rule keep fails.
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import pipeline as cp  # noqa: E402


def test_grade_registration_reads_the_used_fit_and_marks_failed_sides():
    sides = dict(plus_t=dict(used="guided", guided=dict(inliers=33)), minus_t=dict(used=None))
    r = cp.grade_registration(sides, ["main", "plus_t", "minus_t", "far"])
    assert r == dict(plus_t=dict(cls="WALL", inliers=33), minus_t=dict(cls="NONE", inliers=0), far=dict(cls="NONE", inliers=0))


def test_compose_case_stops_with_the_record_when_no_neighbour_is_kept(monkeypatch):
    monkeypatch.setattr(cp.warp, "stage", lambda *a, **k: (dict(status="NO NEIGHBOUR"), None))
    r = cp.compose_case(dict(name="X", tiles={}, heading=0.0, stations={}, tiles30=[], heading_ref30=0.0, row_band=(0, 1)))
    assert r == dict(status="NO NEIGHBOUR", record=dict(status="NO NEIGHBOUR"))


def test_compose_case_takes_the_band_from_the_images_when_the_case_has_none(monkeypatch):
    seen = {}

    def fake_band(tiles, names, h=None):
        seen["band"] = (tiles, names, h)
        return "band"

    def fake_stage(tiles, heading, stations, band, tiles30=None, heading_ref30=None, log=None):
        seen["stage"] = band
        return dict(status="NO NEIGHBOUR"), None

    monkeypatch.setattr(cp.extent, "row_band_from_tiles", fake_band)
    monkeypatch.setattr(cp.warp, "stage", fake_stage)
    cp.compose_case(dict(name="X", tiles={}, heading=0.0, stations={}, tiles30=[], heading_ref30=0.0, main_tile_labels=[1],
                         label_names=["building"], camera_h=2.5))
    assert seen == dict(band=([1], ["building"], 2.5), stage="band")


def test_the_v3_pipeline_exposes_the_composition():
    from ofs3 import pipeline
    assert pipeline.compose_case.__module__ == "ofs3.pipeline"


@pytest.mark.skipif(not (os.environ.get("OFS3_STORED_CASE") and os.environ.get("OFS3_COMPOSE_BENCH")), reason="stored case not named: the run needs the dataset and the lock")
def test_stored_case_end_to_end_is_the_stored_composition_and_not_keep():
    bench = os.environ["OFS3_COMPOSE_BENCH"]
    spec = importlib.util.spec_from_file_location("compose_case_bench", bench)
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    name = os.environ["OFS3_STORED_CASE"]
    b.canvas.MASK_ERODE_PX = int(os.environ.get("OFS3_MASK_ERODE_PX", b.canvas.MASK_ERODE_PX))
    case, _ = b.stored_case(name, forced=True)
    r = cp.compose_case(case)
    own, mos = b.reference(name)
    assert r["status"] == "OK"
    assert (r["owner"] != r["owner_keep"]).any(), "the composition stopped at rule keep"
    assert np.array_equal(r["owner"], own)
    assert np.array_equal(r["mosaic"], mos)
    assert r["image"] is not None and r["grade"]["grade"] is not None


def test_the_capture_heading_of_module_1b_reaches_the_stage_unchanged(monkeypatch):
    """Street along true north, target to the east of the camera: ``heading_inputs`` gives the normal on the target's side, 90 degrees,
    and ``compose_case`` hands that value to ``warp.stage`` as it is. The target is never an input of the stage."""
    from ofs3.geometry import street_direction as sd
    camera, target = (48.85, 2.35), (48.85, 2.351)
    result = sd.DirectionResult(bearing_deg=0.0, verdict="MEASURED", camera_pano_id="pano")
    heading = sd.heading_inputs(result, camera=camera, target=target)[0]["base_heading_deg"]
    assert heading == pytest.approx(90.0)
    seen = {}

    def fake_stage(tiles, heading_in, stations, band, tiles30=None, heading_ref30=None, log=None):
        seen["heading"] = heading_in
        return dict(status="NO NEIGHBOUR"), None

    monkeypatch.setattr(cp.warp, "stage", fake_stage)
    cp.compose_case(dict(name="X", tiles={}, heading=heading, stations={}, tiles30=[], heading_ref30=heading, row_band=(0, 1)))
    assert seen["heading"] == heading


def test_grade_registration_marks_a_chained_side_weak_for_grade():
    sides = dict(far=dict(used="chained", chained=dict(inliers=31)))
    assert cp.grade_registration(sides, ["main", "far"]) == dict(far=dict(cls="WALL chained", inliers=31))


def test_compose_case_hands_the_chained_key_to_the_stage_only_when_the_case_carries_it(monkeypatch):
    seen = []

    def fake_stage(tiles, heading, stations, band, tiles30=None, heading_ref30=None, log=None, **extra):
        seen.append(extra)
        return dict(status="NO NEIGHBOUR"), None

    monkeypatch.setattr(cp.warp, "stage", fake_stage)
    case = dict(name="X", tiles={}, heading=0.0, stations={}, tiles30=[], heading_ref30=0.0, row_band=(0, 1))
    cp.compose_case(dict(case))
    cp.compose_case(dict(case, chained=dict(far="minus_t")))
    assert seen == [{}, dict(chained=dict(far="minus_t"))]


def test_compose_case_asks_the_owner_for_the_product_classes_and_hands_uncertain_to_finish():
    """The run path reads ``render.PRODUCT_MASK_CLASSES`` and carries ``uncertain`` from the owner module to
    ``render.finish``. Read on the source: the stages before need stored tiles."""
    import inspect
    src = inspect.getsource(cp.compose_case)
    assert "mask_classes=render.PRODUCT_MASK_CLASSES" in src
    assert 'uncertain=res["uncertain"]' in src
    assert 'image_hatched=fin["crop_hatched"]' in src

