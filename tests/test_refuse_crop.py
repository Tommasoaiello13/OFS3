"""The refusal of a main station with no building to compose (``run/batch.py``
refuse_empty_main).
Synthetic arrays only, no model, nothing bought (the thesis)."""
from types import SimpleNamespace

import numpy as np

from ofs3.run import batch, frames as frames_module
from ofs3.run.frames import Frame
from ofs3.view_class import model as view_class
from support.paid_double import MAIN, DoublePaid, ScriptedReader, choice, frame as scripted, panorama

H, W = 64, 640


def frame(central, silent=False, building_px=True):
    labels = np.zeros((H, W), np.uint8)
    if building_px:
        labels[0, 0] = batch.frames_module.segmentation.BUILDING
    return Frame(labels=labels, instances=np.zeros((H, W), np.int32), central=central, silent=silent, k=1,
                 verdict="", foot_row=float("nan"))


def span(c0, c1):
    m = np.zeros((H, W), bool)
    m[:, c0:c1] = True
    return m


def target(answer):
    t = batch.Target(name="t", point=(48.85, 2.35))
    t.answers[("main", 0.0)] = answer
    return t


# --- (a) refusal --------------------------------------------------------------------------------------------------

def test_empty_central_mask_is_refused_even_with_building_labels():
    t = target(frame(np.zeros((H, W), bool), silent=True, building_px=True))
    batch.refuse_after_level([t])
    assert t.status == "NO_BUILDING" and t.reason == batch.EMPTY_MAIN_REASON


def test_silent_frame_with_a_mask_is_kept():
    t = target(frame(span(100, 500), silent=True))
    batch.refuse_after_level([t])
    assert t.status == "PENDING"


def test_refuse_empty_main_leaves_targets_without_the_frame():
    t = batch.Target(name="t", point=(0.0, 0.0))
    batch.refuse_empty_main([t])
    assert t.status == "PENDING"


def test_refuse_empty_main_skips_stopped_targets():
    t = target(frame(np.zeros((H, W), bool)))
    t.status = "NO_NEIGHBOUR"
    batch.refuse_empty_main([t])
    assert t.status == "NO_NEIGHBOUR"


# --- the wiring in run_paid and compose_group ---------------------------------------------------------------------

def empty_main(pano, pitch):
    """Building labels on the main frame, an empty central mask: what the argmax test let through on two measured cases."""
    answer = scripted()
    if pano == MAIN:
        answer.central = np.zeros_like(answer.central)
        answer.silent = True
    return answer


def paid_run(monkeypatch, tmp_path, rule):
    monkeypatch.setattr(batch.select, "choose", lambda lookup, point, log, owned=(): choice())
    monkeypatch.setattr(frames_module, "Reader", lambda cache, models: ScriptedReader(empty_main))
    monkeypatch.setattr(view_class, "decide", lambda images, device, offline: [SimpleNamespace(keep=True, probability=1.0, threshold=0.5)] * len(images))
    composed = []
    monkeypatch.setattr(batch, "compose_group", lambda targets, reader, out_dir, workers: composed.extend(batch.live(targets)))
    paid = DoublePaid(tmp_path / "frames")
    target = batch.Target("t0", (48.86, 2.34))
    batch.run_paid([target], lambda la, lo, r: {"status": "ZERO_RESULTS"}, paid, tmp_path / "cache", tmp_path / "out",
                   models=dict(device="cpu"), workers=1, rule=rule)
    return target, [r for r in paid.rounds if r], composed


def test_principal_refuses_an_empty_main_before_the_side_frames_are_bought(monkeypatch, tmp_path):
    target, rounds, composed = paid_run(monkeypatch, tmp_path, "principal")
    assert target.status == "NO_BUILDING" and target.reason == batch.EMPTY_MAIN_REASON
    assert [sorted({p for p, q, f in r}) for r in rounds] == [[MAIN]] and not composed


def test_neighbours_refuses_an_empty_main_before_the_other_frames_are_bought(monkeypatch, tmp_path):
    target, rounds, composed = paid_run(monkeypatch, tmp_path, "neighbours")
    assert target.status == "NO_BUILDING" and target.reason == batch.EMPTY_MAIN_REASON
    assert [sorted({(p, q) for p, q, f in r}) for r in rounds] == [[(MAIN, 0.0)]] and not composed


def test_neighbours_buys_the_main_frame_first_then_the_rest_once(monkeypatch, tmp_path):
    monkeypatch.setattr(batch.select, "choose", lambda lookup, point, log, owned=(): choice())
    monkeypatch.setattr(frames_module, "Reader", lambda cache, models: ScriptedReader(lambda pano, pitch: scripted()))
    monkeypatch.setattr(view_class, "decide", lambda images, device, offline: [SimpleNamespace(keep=True, probability=1.0, threshold=0.5)] * len(images))
    monkeypatch.setattr(batch, "compose_group", lambda targets, reader, out_dir, workers: None)
    paid = DoublePaid(tmp_path / "frames")
    target = batch.Target("t0", (48.86, 2.34))
    batch.run_paid([target], lambda la, lo, r: {"status": "ZERO_RESULTS"}, paid, tmp_path / "cache", tmp_path / "out",
                   models=dict(device="cpu"), workers=1)
    product = [(p, q) for r in paid.rounds for p, q, f in r if f == 90.0 and q in batch.config.TRUNCATION_PRODUCT_PITCHES]
    assert [(p, q) for p, q, f in paid.rounds[0]] == [(MAIN, 0.0)]
    assert sorted(product) == sorted({(p, q) for p, q in product})     # no product pitch frame bought twice
    assert len(product) == 3 * len(batch.config.TRUNCATION_PRODUCT_PITCHES)
    assert [q for _, q in target.tiles["main"]][:2] == list(batch.config.TRUNCATION_PRODUCT_PITCHES)
    assert target.status == "PENDING"


def test_neighbours_reads_the_main_frame_once_at_pitch_0(monkeypatch, tmp_path):
    monkeypatch.setattr(batch.select, "choose", lambda lookup, point, log, owned=(): choice())
    monkeypatch.setattr(frames_module, "Reader", lambda cache, models: ScriptedReader(lambda pano, pitch: scripted()))
    monkeypatch.setattr(view_class, "decide", lambda images, device, offline: [SimpleNamespace(keep=True, probability=1.0, threshold=0.5)] * len(images))
    monkeypatch.setattr(batch, "compose_group", lambda targets, reader, out_dir, workers: None)
    target = batch.Target("t0", (48.86, 2.34))
    batch.run_paid([target], lambda la, lo, r: {"status": "ZERO_RESULTS"}, DoublePaid(tmp_path / "frames"), tmp_path / "cache",
                   tmp_path / "out", models=dict(device="cpu"), workers=1)
    roles = [e["evidence"]["role"] for e in target.log if e["step"] == "occlusion height"]
    assert sorted(roles) == ["main", "minus_t", "plus_t"]              # each pitch 0 frame judged once, not twice


OTHER = ("othermain00000000000aa", "otherplus00000000000aa", "otherminus0000000000aa")


def other_choice():
    """The selection of ``choice`` with panoramas of its own, so its frames are told apart from the first target's."""
    stations = dict(main=panorama(OTHER[0], 0.0), plus_t=panorama(OTHER[1], 10.0), minus_t=panorama(OTHER[2], -10.0))
    return batch.select.Choice("OK", heading_deg=150.0, bearing_deg=60.0, stations=stations, pool=list(stations.values()),
                               s_target_m=0.0, origin=(48.87, 2.35))


def test_neighbours_refuses_one_target_of_a_group_and_buys_the_rest_of_the_other(monkeypatch, tmp_path):
    monkeypatch.setattr(batch.select, "choose", lambda lookup, point, log, owned=(): choice() if point[0] < 48.865 else other_choice())
    monkeypatch.setattr(frames_module, "Reader", lambda cache, models: ScriptedReader(empty_main))
    monkeypatch.setattr(view_class, "decide", lambda images, device, offline: [SimpleNamespace(keep=True, probability=1.0, threshold=0.5)] * len(images))
    composed = []
    monkeypatch.setattr(batch, "compose_group", lambda targets, reader, out_dir, workers: composed.extend(batch.live(targets)))
    paid = DoublePaid(tmp_path / "frames")
    empty, full = batch.Target("t0", (48.86, 2.34)), batch.Target("t1", (48.87, 2.35))
    batch.run_paid([empty, full], lambda la, lo, r: {"status": "ZERO_RESULTS"}, paid, tmp_path / "cache", tmp_path / "out",
                   models=dict(device="cpu"), workers=1)
    rounds = [r for r in paid.rounds if r]
    assert sorted(p for p, q, f in rounds[0]) == sorted([MAIN, OTHER[0]])
    assert {p for p, q, f in rounds[1]} == {OTHER[1], OTHER[2], OTHER[0]}
    assert all(p in OTHER for r in rounds[1:] for p, q, f in r)        # nothing more for the refused target
    assert empty.status == "NO_BUILDING" and composed == [full]


def test_neighbours_stops_a_target_whose_main_frame_was_not_supplied(monkeypatch, tmp_path):
    monkeypatch.setattr(batch.select, "choose", lambda lookup, point, log, owned=(): choice())
    monkeypatch.setattr(frames_module, "Reader", lambda cache, models: ScriptedReader(lambda pano, pitch: scripted()))
    monkeypatch.setattr(view_class, "decide", lambda images, device, offline: [SimpleNamespace(keep=True, probability=1.0, threshold=0.5)] * len(images))
    composed = []
    monkeypatch.setattr(batch, "compose_group", lambda targets, reader, out_dir, workers: composed.extend(batch.live(targets)))
    paid = DoublePaid(tmp_path / "frames", refuse=lambda v: v.pano_id == MAIN and float(v.pitch_deg) == 0.0)
    target = batch.Target("t0", (48.86, 2.34))
    batch.run_paid([target], lambda la, lo, r: {"status": "ZERO_RESULTS"}, paid, tmp_path / "cache", tmp_path / "out",
                   models=dict(device="cpu"), workers=1)
    assert target.status == "NO_LEVEL_FRAME" and not composed
    assert [sorted((p, q) for p, q, f in r) for r in paid.rounds if r] == [[(MAIN, 0.0)]]
