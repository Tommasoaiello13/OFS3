"""Occlusion height class of run/batch.py (design decision): class of a pitch 0 label map, and that the class alone asks
for no move. Synthetic label maps, no model, no frame."""
import numpy as np
import pytest

from ofs3 import config
from ofs3.orthophoto import owner
from ofs3.run import batch

H = W = 640
BUILD, CAR, VEG = owner.IDS["building"], owner.IDS["car"], owner.IDS["vegetation"]


def frame(rows=(), cls=CAR):
    """Building everywhere; ``cls`` over the given row fractions of the central third."""
    lab = np.full((H, W), BUILD, np.int16)
    for r0, r1 in rows:
        lab[int(r0 * H):int(r1 * H), W // 3:2 * W // 3] = cls
    return lab


def test_clean_frame_is_low():
    assert batch.occlusion_class(frame())[0] == "LOW"


def test_parked_cars_and_a_truck_are_low():
    # A truck up to the middle band still leaves the upper band clear: the ground floor may be covered.
    assert batch.occlusion_class(frame([(0.6, 1.0)]))[0] == "LOW"
    assert batch.occlusion_class(frame([(0.33, 1.0)]))[0] == "LOW"


def test_tree_crown_in_the_upper_band_is_tall():
    cls, shares = batch.occlusion_class(frame([(0.0, 0.3)], VEG))
    assert cls == "TALL" and shares["upper"] >= config.VIEW_OCCLUSION_TALL


def test_occluder_from_ground_to_top_is_full():
    assert batch.occlusion_class(frame([(0.0, 1.0)], VEG))[0] == "FULL"


def test_occluders_outside_the_central_third_do_not_count():
    lab = frame()
    lab[:, :W // 3] = VEG
    lab[:, 2 * W // 3:] = VEG
    assert batch.occlusion_class(lab) == ("LOW", {"upper": 0.0, "middle": 0.0, "lower": 0.0})


class _Frame:
    foot_row = float("nan")
    silent = True


def _target(cls):
    t = batch.Target("t", (0.0, 0.0))
    t.answers = {("main", 0.0): _Frame(), ("plus_t", 0.0): _Frame()}
    t.occlusion = {"plus_t": cls}
    return t


@pytest.mark.parametrize("cls", ["FULL", "TALL", "LOW"])
def test_occlusion_class_alone_never_moves_a_side_station(monkeypatch, cls):
    monkeypatch.setattr(batch, "outward_edge", lambda *a, **k: False)
    t = _target(cls)
    t.choice = type("C", (), {"stations": {"main": {"s_m": 0.0}, "plus_t": {"s_m": 10.0}}})()
    assert batch.wants_move(t, "plus_t") is False
