"""The FOV 30 tiles of the side stations reach the composition (``config.SIDE_FROM_FOV30``): ``sources.Owned.tiles30_any``
re-expresses the yaw from the composition's heading, ``batch.side30_of`` keys the frames by panorama, and ``case.build``
gives each role the frames of the panorama it holds when it is built. Offline: synthetic frames, no network, no model."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ofs3 import config
from ofs3.run import batch, case, sources


def frame30(pano, heading, pitch, ref, path="x.jpg"):
    return dict(pano_id=pano, heading_deg=heading, pitch_deg=pitch, fov_deg=30, path=path,
                yaw_deg=round(heading - ref, 2), heading_ref_deg=ref)


def test_tiles30_any_takes_every_tile_of_the_panorama_with_the_yaw_from_the_given_heading():
    owned = sources.Owned([], [frame30("N", 100.0, 0.0, 115.0), frame30("N", 130.0, 11.0, 115.0),
                               frame30("M", 110.0, 0.0, 110.0)])
    got = owned.tiles30_any("N", 110.0)
    assert [(f["yaw_deg"], f["heading_ref_deg"], f["pitch_deg"]) for f in got] == [(-10.0, 110.0, 0.0), (20.0, 110.0, 11.0)]
    # the absolute heading of every tile is kept: reference plus yaw
    assert all(f["heading_ref_deg"] + f["yaw_deg"] == pytest.approx(f["heading_deg"]) for f in got)
    # the grid laid out from 115 degrees is not found by the strict lookup at 110 degrees
    assert owned.tiles30("N", 110.0) == []
    assert owned.tiles30_any("absent", 110.0) == []


def test_tiles30_any_wraps_the_yaw_across_north():
    owned = sources.Owned([], [frame30("N", 355.0, 0.0, 355.0)])
    assert owned.tiles30_any("N", 5.0)[0]["yaw_deg"] == -10.0


def _target():
    stations = dict(main=dict(pano_id="M"), plus_t=dict(pano_id="P"), minus_t=dict(pano_id="Q"))
    return SimpleNamespace(heading=110.0, choice=SimpleNamespace(stations=stations), frames30_side={})


def test_side30_of_keys_the_neighbour_frames_by_panorama(monkeypatch):
    monkeypatch.setattr(config, "SIDE_FROM_FOV30", True)
    owned = sources.Owned([], [frame30("P", 100.0, 0.0, 100.0), frame30("M", 110.0, 0.0, 110.0)])
    t = _target()
    batch.side30_of(t, owned)
    assert set(t.frames30_side) == {"P", "Q"}
    assert len(t.frames30_side["P"]) == 1 and t.frames30_side["Q"] == []


def test_side30_of_is_inert_with_the_switch_off(monkeypatch):
    monkeypatch.setattr(config, "SIDE_FROM_FOV30", False)
    t = _target()
    batch.side30_of(t, sources.Owned([], [frame30("P", 100.0, 0.0, 100.0)]))
    assert t.frames30_side == {}


class _Reader:
    def read(self, path, pitch):
        return SimpleNamespace(foot_row=float("nan"), instances=[], labels=np.zeros((4, 4), np.uint8))


@pytest.mark.parametrize("switch", [True, False])
def test_build_gives_each_role_the_frames_of_the_panorama_it_holds(tmp_path, monkeypatch, switch):
    monkeypatch.setattr(config, "SIDE_FROM_FOV30", switch)
    img = tmp_path / "t.jpg"
    cv2.imwrite(str(img), np.zeros((8, 8, 3), np.uint8))
    stations = dict(main=dict(pano_id="M", lat=0.0, lon=0.0), plus_t=dict(pano_id="P2", lat=0.0, lon=0.0),
                    minus_t=dict(pano_id="Q", lat=0.0, lon=0.0))
    tiles = dict(main=[("m.jpg", 0.0)], plus_t=[("p.jpg", 0.0)], minus_t=[("q.jpg", 0.0)])
    main30 = [dict(path=str(img), yaw_deg=0.0, pitch_deg=0.0, heading_ref_deg=110.0)]
    side = dict(P1=[dict(path=str(img), yaw_deg=-10.0, pitch_deg=0.0, heading_ref_deg=110.0)],     # the station before a move
                P2=[dict(path=str(img), yaw_deg=20.0, pitch_deg=0.0, heading_ref_deg=110.0)],
                M=[dict(path=str(img), yaw_deg=0.0, pitch_deg=0.0, heading_ref_deg=110.0)])
    built = case.build("c", stations, tiles, 110.0, main30, _Reader(), frames30_side=side)
    if switch:
        assert set(built["tiles30_side"]) == {"plus_t"}          # main never, Q owns none
        assert [t["yaw"] for t in built["tiles30_side"]["plus_t"]] == [20.0]   # P2, the panorama it holds now
    else:
        assert built["tiles30_side"] == {}
