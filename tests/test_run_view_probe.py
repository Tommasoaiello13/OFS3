"""The view decision probe is not in the git tree (docs/DATA_AND_WEIGHTS.md, "Model weights"). Without it the run must still
complete, with a [FALLBACK ALERT], and it must never buy a frame before it knows whether the probe it has is the tested
one. Synthetic targets and label maps, no model, no frame, no network."""
import numpy as np
import pytest

from ofs3.orthophoto import owner
from ofs3.run import batch
from ofs3.view_class import model as view_class

H = W = 64


class _Answer:
    def __init__(self):
        self.labels = np.full((H, W), owner.IDS["building"], np.int16)


class _Reader:
    models = {"device": "cpu"}

    def read(self, path, pitch):
        return _Answer()


def _target():
    t = batch.Target("t", (0.0, 0.0))
    t.tiles = {"main": [("main_p0.jpg", 0.0), ("main_p35.jpg", 35.0)]}
    return t


def test_absent_probe_is_a_fallback_alert_not_an_error(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(view_class, "PROBE_FILE", str(tmp_path / "keep_probe_dino_cat.npz"))
    assert batch.view_probe_ready() is False
    assert "[FALLBACK ALERT] view decision probe not found" in capsys.readouterr().out


def test_a_probe_that_is_not_the_tested_file_raises(monkeypatch, tmp_path):
    wrong = tmp_path / "keep_probe_dino_cat.npz"
    wrong.write_bytes(b"not the tested probe")
    monkeypatch.setattr(view_class, "PROBE_FILE", str(wrong))
    with pytest.raises(ValueError, match="not the tested artefact"):
        batch.view_probe_ready()


def test_without_the_probe_the_decision_is_skipped_and_the_occlusion_class_still_runs(monkeypatch):
    def never(*a, **k):
        raise AssertionError("the view decision ran without the probe")

    monkeypatch.setattr(view_class, "decide", never)
    monkeypatch.setattr(batch, "reject_causes", never)
    t = _target()
    batch.models_group([t], _Reader(), view=False)
    steps = {e["step"]: e for e in t.log}
    assert steps["keep view"]["value"] is None and "probe absent" in steps["keep view"]["source"]
    assert t.occlusion["main"] == "LOW" and "occlusion height" in steps


def test_the_probe_check_comes_before_any_purchase(monkeypatch, tmp_path):
    def refuse():
        raise ValueError("not the tested artefact")

    class _Paid:
        bought = 0

        def buy(self, views):
            raise AssertionError("a frame was bought before the probe check")

    monkeypatch.setattr(batch, "view_probe_ready", refuse)
    monkeypatch.setattr(batch, "select_group", lambda *a: (_ for _ in ()).throw(AssertionError("select ran first")))
    with pytest.raises(ValueError, match="not the tested artefact"):
        batch.run_paid([_target()], None, _Paid(), tmp_path / "cache", tmp_path / "out", models={"device": "cpu"})
