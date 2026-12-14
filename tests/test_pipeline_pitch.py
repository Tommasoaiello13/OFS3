"""Offline tests of the pitch walk of ``pipeline.py``: the truncation verdicts are scripted, the purchases go through the
real acquisition module on a fake session, no model and no network."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import API_KEY, FakeSession, facade_array, jpeg_bytes, ok_metadata
from PIL import Image

from ofs3 import config, pipeline, truncation as T
from ofs3.acquisition import streetview as sv

ITEM = dict(pano_id="A", base_heading_deg=10.0, heading_reference="true_north")


def scripted(monkeypatch, verdicts):
    """``verdict_frame`` answers from ``verdicts`` {pitch: verdict}; the pitch reaches it inside the fake frame."""
    monkeypatch.setattr(pipeline, "run_frame", lambda image, models: None)
    monkeypatch.setattr(pipeline, "verdict_frame",
                        lambda image, separated, models: SimpleNamespace(verdict=verdicts[float(image[0, 0, 0])]))


def frames(tmp_path, pitches):
    """take_view over small files whose first pixel value is the pitch; records what was asked."""
    asked = []

    def take(pitch):
        asked.append(pitch)
        if pitch not in pitches:
            return None
        path = tmp_path / ("p%g.png" % pitch)
        Image.fromarray(np.full((4, 4, 3), int(pitch), np.uint8)).save(path)
        return str(path)
    return take, asked


def test_walk_stops_at_the_first_complete_and_asks_for_no_higher_rung(monkeypatch, tmp_path):
    scripted(monkeypatch, {0.0: T.TRUNCATED, 35.0: T.COMPLETE})
    take, asked = frames(tmp_path, (0.0, 35.0, 40.0))
    walk = pipeline.walk_pitch(take, None)
    assert asked == [0.0, 35.0]
    assert walk.decision.final_pitch == 35.0 and not walk.decision.abstain
    assert walk.history == ((0.0, T.TRUNCATED), (35.0, T.COMPLETE))
    assert walk.final_path == walk.paths[35.0] and walk.final_path.endswith("p35.png")


def test_the_rungs_walked_are_the_configured_ladder(monkeypatch, tmp_path):
    scripted(monkeypatch, {p: T.TRUNCATED for p in config.TRUNCATION_PITCH_LADDER})
    take, asked = frames(tmp_path, config.TRUNCATION_PITCH_LADDER)
    walk = pipeline.walk_pitch(take, None)
    assert tuple(asked) == config.TRUNCATION_PITCH_LADDER
    assert walk.decision.abstain and walk.final_path is None


def test_a_view_that_cannot_be_supplied_abstains_with_no_substitution(monkeypatch, tmp_path):
    scripted(monkeypatch, {0.0: T.TRUNCATED})
    take, asked = frames(tmp_path, (0.0,))
    walk = pipeline.walk_pitch(take, None)
    assert asked == [0.0, 35.0]
    assert walk.history[-1] == (35.0, T.TILE_NOT_AVAILABLE)
    assert walk.decision.abstain and walk.decision.final_pitch is None and walk.final_path is None


def source(tmp_path, session, **kw):
    args = dict(session=session, api_key=API_KEY, cap=10, confirm=True)
    args.update(kw)
    return pipeline.street_view_source(ITEM, tmp_path, **args)


def good_session():
    return FakeSession(metadata={"A": ok_metadata("A")}, images={"A": [jpeg_bytes(facade_array())]})


def test_the_source_buys_only_the_rung_asked_and_reuses_it(tmp_path):
    session = good_session()
    take = source(tmp_path, session)
    path = take(35.0)
    assert path and sv.ledger_count(tmp_path) == 1
    assert sv.read_ledger(tmp_path) and "_p35" in path
    assert take(35.0) == path and sv.ledger_count(tmp_path) == 1


def test_a_frame_of_a_changed_panorama_is_not_served(tmp_path):
    assert source(tmp_path, good_session())(35.0)
    moved = FakeSession(metadata={"A": ok_metadata("A", date="2027-01")}, images={"A": [jpeg_bytes(facade_array())]})
    assert source(tmp_path, moved)(35.0) is None and sv.ledger_count(tmp_path) == 1


def test_an_imported_frame_is_served_from_its_own_path_and_not_bought(tmp_path):
    body = jpeg_bytes(facade_array())
    old = tmp_path / "old.jpg"
    old.write_bytes(body)
    data = tmp_path / "d"
    data.mkdir()
    view = sv.expand("facade_fov90", [dict(ITEM, pitches_deg=[35.0])])[0]
    sv.ledger_append(data, dict(kind="owned_import", key=sv.content_key(view), path=str(old), pano_id="A",
                                pano_date="2026-09", bytes_sha256=hashlib.sha256(body).hexdigest()))
    assert source(data, good_session())(35.0) == str(old)


def test_the_source_stops_on_the_cap_and_without_confirmation(tmp_path):
    with pytest.raises(sv.ConfirmationRequired):
        source(tmp_path, good_session(), confirm=False)(35.0)
    with pytest.raises(sv.CapExceeded):
        source(tmp_path, good_session(), cap=0)(35.0)


def test_the_source_returns_none_on_a_withdrawn_panorama_and_on_a_placeholder(tmp_path):
    gone = FakeSession(metadata={"A": {"status": "ZERO_RESULTS"}}, images={"A": [jpeg_bytes(facade_array())]})
    assert source(tmp_path / "gone", gone)(35.0) is None
    flat = FakeSession(metadata={"A": ok_metadata("A")},
                       images={"A": [jpeg_bytes(np.full((640, 640, 3), 228, np.uint8))]})
    assert source(tmp_path / "flat", flat)(35.0) is None


def test_the_product_takes_every_configured_pitch_and_flags_only_the_flag_pitch(monkeypatch, tmp_path):
    scripted(monkeypatch, {35.0: T.OCCLUDED})
    take, asked = frames(tmp_path, config.TRUNCATION_PRODUCT_PITCHES)
    views = pipeline.facade_views(take, None)
    assert tuple(asked) == config.TRUNCATION_PRODUCT_PITCHES == (0.0, 35.0)
    assert [p for _, p in views.tiles] == [0.0, 35.0] and views.tiles[1][0].endswith("p35.png")
    assert views.flag == T.OCCLUDED


def test_the_flag_is_no_gate_a_truncated_flag_keeps_every_tile(monkeypatch, tmp_path):
    scripted(monkeypatch, {35.0: T.TRUNCATED})
    take, _ = frames(tmp_path, config.TRUNCATION_PRODUCT_PITCHES)
    views = pipeline.facade_views(take, None)
    assert len(views.tiles) == 2 and views.flag == T.TRUNCATED


def test_a_missing_flag_view_is_named_and_the_other_tile_stays(monkeypatch, tmp_path):
    scripted(monkeypatch, {})
    take, _ = frames(tmp_path, (0.0,))
    views = pipeline.facade_views(take, None)
    assert [p for _, p in views.tiles] == [0.0] and views.flag == T.TILE_NOT_AVAILABLE


def test_a_missing_low_view_does_not_lose_the_flag_view(monkeypatch, tmp_path):
    scripted(monkeypatch, {35.0: T.COMPLETE})
    take, _ = frames(tmp_path, (35.0,))
    views = pipeline.facade_views(take, None)
    assert [p for _, p in views.tiles] == [35.0] and views.flag == T.COMPLETE


def test_the_climb_adds_a_pitch_only_while_the_verdict_says_truncated_and_keeps_every_lower_tile(monkeypatch, tmp_path):
    scripted(monkeypatch, {35.0: T.TRUNCATED, 40.0: T.TRUNCATED, 45.0: T.COMPLETE})
    take, asked = frames(tmp_path, (0.0, 35.0, 40.0, 45.0))
    views = pipeline.facade_views(take, None)
    assert tuple(asked) == (0.0, 35.0, 40.0, 45.0)
    assert [p for _, p in views.tiles] == [0.0, 35.0, 40.0, 45.0]
    assert views.flag == T.COMPLETE and views.flag_pitch == 45.0


def test_the_climb_stops_at_the_first_pitch_not_truncated(monkeypatch, tmp_path):
    scripted(monkeypatch, {35.0: T.TRUNCATED, 40.0: T.OCCLUDED, 45.0: T.COMPLETE})
    take, asked = frames(tmp_path, (0.0, 35.0, 40.0, 45.0))
    views = pipeline.facade_views(take, None)
    assert tuple(asked) == (0.0, 35.0, 40.0)
    assert views.flag == T.OCCLUDED and views.flag_pitch == 40.0


@pytest.mark.parametrize("verdict", [T.COMPLETE, T.OCCLUDED])
def test_no_climb_and_no_extra_image_unless_the_verdict_says_truncated(monkeypatch, tmp_path, verdict):
    scripted(monkeypatch, {35.0: verdict})
    take, asked = frames(tmp_path, (0.0, 35.0, 40.0, 45.0))
    views = pipeline.facade_views(take, None)
    assert tuple(asked) == (0.0, 35.0) and views.flag == verdict and views.flag_pitch == 35.0


def test_a_top_of_ladder_still_truncated_stays_named_truncated(monkeypatch, tmp_path):
    scripted(monkeypatch, {35.0: T.TRUNCATED, 40.0: T.TRUNCATED, 45.0: T.TRUNCATED})
    take, asked = frames(tmp_path, (0.0, 35.0, 40.0, 45.0))
    views = pipeline.facade_views(take, None)
    assert len(views.tiles) == 4 and views.flag == T.TRUNCATED and views.flag_pitch == 45.0


def test_a_missing_climb_view_ends_the_climb_on_the_last_verdict_read(monkeypatch, tmp_path):
    scripted(monkeypatch, {35.0: T.TRUNCATED})
    take, asked = frames(tmp_path, (0.0, 35.0))
    views = pipeline.facade_views(take, None)
    assert tuple(asked) == (0.0, 35.0, 40.0)
    assert [p for _, p in views.tiles] == [0.0, 35.0]
    assert views.flag == T.TRUNCATED and views.flag_pitch == 35.0


def test_the_climb_pitches_rise_above_the_flag_pitch():
    climb = (config.TRUNCATION_FLAG_PITCH,) + config.TRUNCATION_CLIMB_PITCHES
    assert list(climb) == sorted(set(climb)) and len(climb) == 3


def test_the_tiles_reach_the_composer_as_one_role_of_the_case(monkeypatch, tmp_path):
    from ofs3.orthophoto import pipeline as composition
    scripted(monkeypatch, {35.0: T.COMPLETE})
    take, _ = frames(tmp_path, config.TRUNCATION_PRODUCT_PITCHES)
    views = pipeline.facade_views(take, None)
    seen = {}

    def stage(tiles, heading, stations, band, tiles30=None, heading_ref30=None, log=None):
        seen.update(tiles)
        return dict(status="NO NEIGHBOUR"), None

    monkeypatch.setattr(composition.warp, "stage", stage)
    pipeline.compose_case(dict(name="X", tiles={"main": list(views.tiles)}, heading=0.0, stations={}, tiles30=[],
                               heading_ref30=0.0, row_band=(0, 1)))
    assert [p for _, p in seen["main"]] == [0.0, 35.0] and all(path.endswith(".png") for path, _ in seen["main"])
