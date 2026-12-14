"""Synthetic tests of ``ofs3.orthophoto.product``: a painted composition result, no Street View image.

Each test states the rule it checks and writes the expected map from the rule itself (precedence of the classes, frame of
the crop), never from the function under test.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import grade as gr  # noqa: E402
from ofs3.orthophoto import product as pr  # noqa: E402


def painted():
    """Two stations on a 6 by 8 window. Column 0 has no owner, the rest is main but for columns 6 and 7, owned by plus_t."""
    owner = np.zeros((6, 8), np.int8)
    owner[:, 0] = -1
    owner[:, 6:] = 1
    tier = np.zeros((6, 8), np.int8)
    tier[0, 3] = gr.TIER_HALO
    tier[1, 3] = gr.TIER_UNSEEN
    valid = np.ones((2, 6, 8), bool)
    labels = np.full((2, 6, 8), 2, np.uint8)
    labels[1, :, 7] = 10
    image = np.full((4, 7, 3), 200, np.uint8)
    return dict(status="OK", record=dict(registration=dict(kept=["plus_t"]), d_img_m=9.0, stage="painted"), names=["main", "plus_t"],
                window=(-40, -32, -8, -2), ppm=30.0, owner=owner, tier=tier, valid=valid, labels=labels, image=image,
                mosaic=np.zeros((6, 8, 3), np.uint8), masked=np.zeros((6, 8), bool), foot_source="footline",
                crop=dict(rows=(1, 5), cols=(1, 8), cornice=2, facade_cols=[1, 7]),
                grade=dict(station_quality=dict(main="direct", plus_t="weak")))


def test_class_map_follows_the_precedence_of_the_classes():
    r = pr.class_map(painted())
    want = np.ones((6, 8), np.int8)
    want[:, 0] = 0                       # no owner
    want[:, 6:] = 2                      # weak owner
    want[0, 3] = 2                       # halo
    want[1, 3] = 3                       # unseen
    assert r.dtype == np.int8
    assert np.array_equal(r, want)


def test_class_map_needs_a_quality_for_every_station():
    res = painted()
    res["grade"] = dict(station_quality=dict(main="direct"))
    with pytest.raises(ValueError, match="plus_t"):
        pr.class_map(res)


def test_to_image_frame_cuts_the_crop_rows_and_columns():
    res = painted()
    m = np.arange(48).reshape(6, 8)
    cut = pr.to_image_frame(m, res["crop"], res["image"].shape)
    assert np.array_equal(cut, m[1:5, 1:8])


def test_to_image_frame_refuses_a_map_that_does_not_fit_the_image():
    res = painted()
    res["image"] = np.zeros((3, 7, 3), np.uint8)
    with pytest.raises(ValueError, match="image"):
        pr.to_image_frame(np.zeros((6, 8)), res["crop"], res["image"].shape)


def test_building_needs_the_owner_label_and_a_valid_pixel():
    res = painted()
    res["valid"][0, 2, 2] = False
    b = pr.building_map(res)
    assert not b[:, 0].any()             # no owner
    assert not b[:, 7].any()             # plus_t sees sky there
    assert not b[2, 2]                   # the owner's pixel is not valid
    assert b[2, 3] and b[2, 6]


def test_save_writes_every_array_with_its_sha256(tmp_path):
    rec = pr.save(painted(), tmp_path, dict(tiles="painted"), seconds=1.5, peak_mb=12.0)
    z = np.load(tmp_path / "product.npz")
    for k in ("owner", "tier", "class_map", "class_map_image", "valid", "building", "masked", "ppm", "window", "crop_rows", "crop_cols"):
        assert k in z.files
        assert rec["sha256"][k] == hashlib.sha256(z[k].tobytes()).hexdigest()
    assert rec["sha256"]["orthophoto.png"] == hashlib.sha256((tmp_path / "orthophoto.png").read_bytes()).hexdigest()
    disk = json.loads((tmp_path / "run_record.json").read_text(encoding="utf-8"))
    assert disk == json.loads(json.dumps(rec))
    assert (disk["inputs"], disk["seconds"], disk["peak_mb"], disk["stations"]) == (dict(tiles="painted"), 1.5, 12.0, ["main", "plus_t"])
    assert disk["foot_source"] == "footline"
    assert disk["seeds"]["register"] == pr.register.SEED


def test_save_records_the_state_of_the_composition_switches(tmp_path, monkeypatch):
    """The record says which convention made the product, composed or refused, and the
    switches follow ``config`` at the time of the run (flipped here, not read from the writer). Arrays and hashes do not move."""
    from ofs3 import config
    names = ("PRINCIPAL_POINT_INDEX_CENTRE", "SIDE_FROM_FOV30", "OWNER_ISLANDS_MERGE",
             "REGISTRATION_BANDED_RANSAC")
    assert pr.COMPOSITION_SWITCHES == names
    a = pr.save(painted(), tmp_path / "a", {}, seconds=0.0, peak_mb=0.0)
    assert a["composition"]["switches"] == {k: getattr(config, k) for k in names}
    assert a["composition"]["switches"]["PRINCIPAL_POINT_INDEX_CENTRE"] is True and a["composition"]["switches"]["SIDE_FROM_FOV30"] is True
    for k in names:
        monkeypatch.setattr(config, k, not getattr(config, k))
    b = pr.save(painted(), tmp_path / "b", {}, seconds=0.0, peak_mb=0.0)
    assert b["composition"]["switches"] == {k: getattr(config, k) for k in names}
    assert b["composition"]["switches"] != a["composition"]["switches"]
    assert a["sha256"] == b["sha256"]
    refused = pr.save(dict(status="NO NEIGHBOUR", record=dict(status="NO NEIGHBOUR")), tmp_path / "c", {}, seconds=0.0, peak_mb=0.0)
    assert refused["composition"]["switches"] == b["composition"]["switches"]
    disk = json.loads((tmp_path / "a" / "run_record.json").read_text(encoding="utf-8"))
    assert disk["composition"]["switches"] == a["composition"]["switches"]


def test_save_class_map_on_the_image_frame_matches_the_window_map(tmp_path):
    res = painted()
    pr.save(res, tmp_path, {}, seconds=0.0, peak_mb=0.0)
    z = np.load(tmp_path / "product.npz")
    assert np.array_equal(z["class_map_image"], z["class_map"][1:5, 1:8])
    assert z["class_map_image"].shape == res["image"].shape[:2]


def test_save_of_a_refused_case_writes_the_record_and_no_arrays(tmp_path):
    rec = pr.save(dict(status="NO NEIGHBOUR", record=dict(status="NO NEIGHBOUR")), tmp_path, dict(tiles="painted"), seconds=2.0, peak_mb=3.0)
    assert rec["status"] == "NO NEIGHBOUR"
    assert (tmp_path / "run_record.json").exists()
    assert not (tmp_path / "product.npz").exists()
    assert not (tmp_path / "orthophoto.png").exists()


def test_save_without_an_image_keeps_the_arrays_and_says_so(tmp_path):
    res = painted()
    res["image"] = None
    rec = pr.save(res, tmp_path, {}, seconds=0.0, peak_mb=0.0)
    assert rec["image"] is False
    assert not (tmp_path / "orthophoto.png").exists()
    assert "class_map_image" not in np.load(tmp_path / "product.npz").files


def test_record_names_no_limit_on_an_observed_foot_under_a_seen_cornice(tmp_path):
    rec = pr.save(painted(), tmp_path, dict(tiles="painted"), seconds=1.0, peak_mb=1.0)
    assert rec["limits"] == [] and rec["cornice_at_canvas_top"] is False


def test_record_names_a_foot_from_the_formula_and_a_cornice_on_the_canvas_top(tmp_path):
    r = painted()
    r["foot_source"] = "F h / d_img"
    r["crop"] = dict(r["crop"], cornice=0)
    rec = pr.save(r, tmp_path, dict(tiles="painted"), seconds=1.0, peak_mb=1.0)
    assert rec["limits"] == ["foot_from_formula", "cornice_at_canvas_top"] and rec["cornice_at_canvas_top"] is True
    assert rec["skyline_top"] is None


def test_a_crop_trimmed_to_the_skyline_does_not_flag_the_canvas_top(tmp_path):
    """run/batch.py trim_top moved the top to the roof line under the sky: the top edge is sky, not building."""
    r = painted()
    r["crop"] = dict(r["crop"], cornice=0, skyline_top=1)
    rec = pr.save(r, tmp_path, dict(tiles="painted"), seconds=1.0, peak_mb=1.0)
    assert rec["cornice_at_canvas_top"] is False and "cornice_at_canvas_top" not in rec["limits"]
    assert rec["skyline_top"] == 1 and rec["cornice_row"] == 0


def test_save_writes_the_uncertain_map_and_the_hatched_orthophoto_with_their_sha256(tmp_path):
    """Design decision: ``orthophoto.png`` with the dashed outline, ``orthophoto_hatched.png`` fully hatched."""
    res = painted()
    res["uncertain"] = np.zeros((6, 8), bool)
    res["uncertain"][2:4, 3:5] = True
    res["image_hatched"] = np.full((4, 7, 3), 80, np.uint8)
    rec = pr.save(res, tmp_path, {}, seconds=0.0, peak_mb=0.0)
    z = np.load(tmp_path / "product.npz")
    assert z["uncertain"].dtype == bool and np.array_equal(z["uncertain"], res["uncertain"])
    assert rec["sha256"]["uncertain"] == hashlib.sha256(z["uncertain"].tobytes()).hexdigest()
    assert rec["sha256"]["orthophoto_hatched.png"] == hashlib.sha256((tmp_path / "orthophoto_hatched.png").read_bytes()).hexdigest()
    assert (tmp_path / "orthophoto.png").exists()


def test_save_of_a_result_without_the_new_keys_writes_neither(tmp_path):
    rec = pr.save(painted(), tmp_path, {}, seconds=0.0, peak_mb=0.0)
    assert "uncertain" not in np.load(tmp_path / "product.npz").files
    assert not (tmp_path / "orthophoto_hatched.png").exists() and "orthophoto_hatched.png" not in rec["sha256"]

