"""Route gate: one regression check for every change to separation, truncation or the pitch policy.

The frozen manifest lists 813 Street View views with their reference framing label (548 views used to set the width
rule, 265 views never used to set it, 104 of them above 45 degrees with the zenith row ``cap_row``). The manifest and
the pixels stay on the data drive; ``OFS3_ROUTE_GATE`` names the manifest file. Unset, every test here skips with that
reason. Two levels:

* cached inputs (default): the frozen central masks and module 2 label maps are read back, checked by md5, and the
  width verdict (``truncation.verdict(combine="width", cap_row=...)``) must give the reference label on every view;
* live route (``OFS3_ROUTE_GATE_LIVE=1``, a GPU strongly advised, about 10 minutes): the images go through
  ``pipeline.load``, ``pipeline.run_frame`` (module 2 then the separator) and ``pipeline.verdict_frame``; the label
  must again be the reference on every view. Pixel differences against the cache are GPU run to run noise
  (``separation/model.py``) and are reported, never asserted. ``OFS3_ROUTE_GATE_OUT`` (a directory) receives the per
  view result table.

This gate measures regression, not validation: the reference labels are the frozen rule's own output (and, for 548
views, the rule was set on them). Every label change is listed per view in the failure message.
"""
import hashlib
import json
import os

import numpy as np
import pytest

from ofs3 import config
from ofs3 import truncation as T
from ofs3.segmentation.labels import BUILDING

MANIFEST_MD5 = "09585c64b7c39971e910d6467acf2a2d"   # frozen manifest, version 1 (2026-11-03)
SIZE = 640
# The label alone is blind to parameter drift on this set: sky_adjacent_px 8 -> 4 moves the column counts of 434 views
# and no label, frame_top_tol_px 3 -> 0 moves 218 and no label (measured 2026-11-03). The framed share is compared too:
# exactly on the frozen inputs, within LIVE_FRAMED_TOL on the live route (GPU noise moves a few pixels).
LIVE_FRAMED_TOL = 0.01
LABEL = {T.TRUNCATED: "N", T.COMPLETE: "Y", T.OCCLUDED: "O", T.NO_FACADE: "NO_MASK"}


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


@pytest.fixture(scope="module")
def manifest():
    path = os.environ.get("OFS3_ROUTE_GATE")
    if not path:
        pytest.skip("OFS3_ROUTE_GATE is unset: the route gate needs the frozen manifest on the data drive")
    assert os.path.isfile(path), "OFS3_ROUTE_GATE names a missing file: %s" % path
    with open(path) as f:
        man = json.load(f)
    man["_md5"] = _md5(path)
    return man


def _path(man, ref):
    root, rel = ref
    return os.path.join(man["roots"][root], rel)


def _central(man, view):
    if view["central"] is None:
        return None
    packed = np.load(_path(man, view["central"]))
    return np.unpackbits(packed)[:SIZE * SIZE].reshape(SIZE, SIZE).astype(bool)


def _label(mask, lab, cap_row):
    """The route's answer for one view: the width verdict on the separator's central mask, as a frame label."""
    if mask is None or not mask.any():
        return "NO_MASK", None
    v = T.verdict(lab == BUILDING, label_map=lab, axis_mask=mask, cap_row=cap_row, combine="width")
    return LABEL[v.verdict], v.width["framed_share"]


def _changed(ref_label, ref_framed, got, framed, tol):
    return got != ref_label or (ref_framed is not None and framed is not None and abs(framed - ref_framed) > tol)


def _diff_message(rows):
    return "%d label or framed share changes:\n" % len(rows) + "\n".join(
        "  %s %s cand %s pitch %g cap_row %d: reference %s framed %s, route %s framed %s"
        % (r["set"], r["frame"], r["cand"], r["pitch"], r["cap_row"], r["ref"], r["ref_framed"], r["got"], r["framed"])
        for r in rows)


def test_manifest_is_the_frozen_one(manifest):
    assert manifest["_md5"] == MANIFEST_MD5
    c = manifest["counts"]
    assert (c["design"], c["free_test"], c["no_mask"], c["capped"]) == (548, 265, 21, 104)


def test_model_identity(manifest):
    """The separator checkpoint and the module 2 revision are the frozen ones."""
    m = manifest["models"]
    assert _md5(m["separator_checkpoint"]) == m["separator_md5"]
    assert (config.SEG_MODEL_ID, config.SEG_REVISION) == (m["seg_model"], m["seg_revision"])


def test_cached_inputs_are_frozen(manifest):
    bad = [v["frame"] for v in manifest["views"] for key in ("central", "labels")
           if v[key] is not None and _md5(_path(manifest, v[key])) != v[key + "_md5"]]
    assert not bad, "cached inputs changed on %d views: %s" % (len(bad), bad[:20])


def test_cap_row_formula(manifest):
    """cap_row = ceil(c_y - f / tan(p + dp)) above 45 degrees (c_y 319.5, f 320 at 90 degrees FOV), else 0."""
    import math
    for v in manifest["views"]:
        if v["pitch"] > 45 and v["ref_label"] != "NO_MASK":
            assert v["cap_row"] == math.ceil(319.5 - 320.0 / math.tan(math.radians(v["pitch"] + v["dp"]))), v["frame"]
        else:
            assert v["cap_row"] == 0, v["frame"]


def test_labels_on_cached_inputs(manifest):
    """On the frozen inputs: every view gives its reference label and, where stored, framed share."""
    rows = []
    for v in manifest["views"]:
        lab = np.load(_path(manifest, v["labels"])).astype(np.int64) if v["labels"] else None
        got, framed = _label(_central(manifest, v), lab, v["cap_row"])
        if _changed(v["ref_label"], v["ref_framed_share"], got, framed, 5e-4):
            rows.append(dict(v, ref=v["ref_label"], ref_framed=v["ref_framed_share"], got=got, framed=framed))
    assert not rows, _diff_message(rows)


@pytest.mark.skipif(os.environ.get("OFS3_ROUTE_GATE_LIVE") != "1", reason="live route: set OFS3_ROUTE_GATE_LIVE=1")
def test_labels_through_the_live_route(manifest):
    """The images through pipeline.run_frame and pipeline.verdict_frame, the default route, give
    the reference label on every view."""
    import time

    import cv2
    from ofs3 import pipeline
    from ofs3.segmentation import model as seg

    models = pipeline.load(separation_checkpoint=manifest["models"]["separator_checkpoint"])
    rows, table, t0 = [], [], time.time()
    for v in manifest["views"]:
        rgb = cv2.cvtColor(cv2.imread(_path(manifest, v["image"])), cv2.COLOR_BGR2RGB)
        sep = pipeline.run_frame(rgb, models)
        mask = np.asarray(sep.central, bool)
        lab = seg.segment(rgb, models["segmentation"]).astype(np.int64)
        answer = pipeline.verdict_frame(rgb, sep, models, cap_row=v["cap_row"])
        assert answer.combine == config.TRUNCATION_COMBINE == "width"
        got, framed = LABEL[answer.verdict], answer.width.get("framed_share")
        old = _central(manifest, v)
        old_lab = np.load(_path(manifest, v["labels"])) if v["labels"] else None
        table.append(dict(set=v["set"], frame=v["frame"], cand=v["cand"], pitch=v["pitch"], cap_row=v["cap_row"],
                          ref=v["ref_label"], got=got, framed=framed, ref_framed=v["ref_framed_share"],
                          mask_px_diff=None if old is None else int((mask != old).sum()),
                          label_px_diff=None if old_lab is None else int((lab != old_lab).sum()),
                          silent=bool(sep.silent)))
        if _changed(v["ref_label"], v["ref_framed_share"], got, framed, LIVE_FRAMED_TOL):
            rows.append(table[-1])
    out = os.environ.get("OFS3_ROUTE_GATE_OUT")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "route_gate_live.json"), "w") as f:
            json.dump(dict(manifest_md5=manifest["_md5"], device=models["device"], seconds=round(time.time() - t0, 1),
                           views=len(table), label_changes=len(rows), rows=table), f, indent=1)
    assert not rows, _diff_message(rows)
