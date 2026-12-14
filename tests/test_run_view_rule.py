"""The three way view rule c1 (the thesis) and its run toggle, and the routing of
alert lines into the records. Synthetic features, targets and label maps; the c1 file itself is used only where the test
says so and is skipped when absent (it is not in the git tree)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from ofs3 import config
from ofs3.orthophoto import owner
from ofs3.run import batch
from ofs3.view_class import model as view_class

H = W = 64
HAS_C1 = Path(view_class.C1_FILE).is_file()


class _Fixed:
    """A stand in fold model: returns the same probabilities for every row."""
    classes_ = np.array(["DROP", "HIDDEN", "KEEP"])

    def __init__(self, p):
        self.p = np.asarray(p, dtype=np.float64)

    def predict_proba(self, f):
        return np.tile(self.p, (len(f), 1))


def _feats(n=1):
    return np.zeros((n, view_class.FEATURE_DIM), np.float32)


@pytest.mark.parametrize("p, occ, action, override", [
    ((config.VIEW_C1_T_DROP, 0.0, 1 - config.VIEW_C1_T_DROP), "LOW", "NOT_MAIN", False),       # threshold reached
    ((np.nextafter(config.VIEW_C1_T_DROP, 0), 0.0, 0.5), "LOW", "MAIN", False),                # just below
    ((0.1, config.VIEW_C1_T_HID, 0.9 - config.VIEW_C1_T_HID), "TALL", "SECONDARY", False),
    ((0.5, 0.6, 0.0), "LOW", "SECONDARY", False),                                               # drop under, hidden over
    ((0.6, 0.6, 0.0), "LOW", "NOT_MAIN", False),                                                # drop wins over hidden
    ((0.1, 0.1, 0.8), "FULL", "NOT_MAIN", True),                                                # FULL overrides MAIN
    ((0.6, 0.1, 0.3), "FULL", "NOT_MAIN", False),                                               # already NOT_MAIN
])
def test_three_way_thresholds_and_full_override(p, occ, action, override):
    a = view_class.c1_decide(_feats(), [occ], models=[_Fixed(p)])[0]
    assert (a.action, a.full_override, a.occlusion) == (action, override, occ)
    assert (a.t_drop, a.t_hid) == (config.VIEW_C1_T_DROP, config.VIEW_C1_T_HID)


def test_the_folds_are_averaged():
    a = view_class.c1_decide(_feats(), ["LOW"], models=[_Fixed((1.0, 0.0, 0.0)), _Fixed((0.0, 0.0, 1.0))])[0]
    assert a.p_drop == 0.5 and a.action == "MAIN"


def test_shapes_are_checked():
    with pytest.raises(ValueError, match="features"):
        view_class.c1_proba(np.zeros((1, 5)), models=[_Fixed((1, 0, 0))])
    with pytest.raises(ValueError, match="occlusion classes"):
        view_class.c1_decide(_feats(2), ["LOW"], models=[_Fixed((1, 0, 0))])


def test_a_c1_file_that_is_not_the_tested_one_raises(tmp_path):
    wrong = tmp_path / "view_rule_c1_folds.npz"
    wrong.write_bytes(b"not the tested model")
    with pytest.raises(ValueError, match="not the tested artefact"):
        view_class.load_c1(str(wrong))


@pytest.mark.skipif(not HAS_C1, reason="c1 file not found")
def test_the_shipped_c1_file_loads_with_its_classes():
    models = view_class.load_c1()
    assert len(models) == 5 and all(tuple(m.classes_) == view_class.C1_CLASSES for m in models)


def test_view_rule_values(monkeypatch, capsys, tmp_path):
    with pytest.raises(ValueError, match="view rule"):
        batch.view_rule_ready("on")
    assert batch.view_rule_ready("off") is False
    monkeypatch.setattr(view_class, "C1_FILE", str(tmp_path / "absent.npz"))
    assert batch.view_rule_ready("log") is False
    assert "[FALLBACK ALERT] view rule c1 not found" in capsys.readouterr().out
    assert config.VIEW_RULE_DEFAULT == "log" and config.VIEW_RULE_DEFAULT in config.VIEW_RULES


class _Answer:
    def __init__(self, cls="building"):
        self.labels = np.full((H, W), owner.IDS[cls], np.int16)


class _Reader:
    models = {"device": "cpu"}

    def read(self, path, pitch):
        return _Answer()


def _target(name="t"):
    t = batch.Target(name, (0.0, 0.0))
    t.tiles = {"main": [("main_p0.jpg", 0.0)], "minus_t": [("minus_p0.jpg", 0.0)]}
    return t


def _run_group(monkeypatch, apply, p_main, p_side=(0.0, 0.0, 1.0)):
    monkeypatch.setattr(batch.Image, "open", lambda p: batch.Image.new("RGB", (8, 8)))
    monkeypatch.setattr(view_class, "embed", lambda ims, **k: _feats(len(ims)))
    rows = iter([p_main, p_side])
    monkeypatch.setattr(view_class, "c1_proba", lambda f, models=None: np.array([next(rows) for _ in range(len(f))]))
    t = _target()
    batch.models_group([t], _Reader(), view=False, c1=True, apply=apply)
    return t


def test_log_records_the_action_and_changes_nothing(monkeypatch):
    t = _run_group(monkeypatch, apply=False, p_main=(0.9, 0.0, 0.1))
    rule = [e for e in t.log if e["step"] == "view rule c1"]
    assert [(e["evidence"]["role"], e["value"], e["evidence"]["applied"]) for e in rule] == [
        ("main", "NOT_MAIN", False), ("minus_t", "MAIN", False)]
    assert t.status == "PENDING"


def test_apply_stops_a_main_judged_not_main(monkeypatch):
    t = _run_group(monkeypatch, apply=True, p_main=(0.9, 0.0, 0.1))
    assert t.status == "VIEW_NOT_MAIN" and "P(DROP) 0.900" in t.reason


def test_apply_keeps_a_target_whose_only_side_is_not_main(monkeypatch):
    t = _run_group(monkeypatch, apply=True, p_main=(0.0, 0.0, 1.0), p_side=(0.9, 0.0, 0.1))
    assert t.status == "PENDING"
    assert [e["value"] for e in t.log if e["step"] == "view rule c1"] == ["MAIN", "NOT_MAIN"]


def test_apply_keeps_a_secondary_main(monkeypatch):
    t = _run_group(monkeypatch, apply=True, p_main=(0.1, 0.9, 0.0))
    assert t.status == "PENDING"


def test_off_never_embeds(monkeypatch):
    monkeypatch.setattr(view_class, "embed", lambda *a, **k: (_ for _ in ()).throw(AssertionError("embedded")))
    t = _target()
    batch.models_group([t], _Reader(), view=False, c1=False)
    assert not [e for e in t.log if e["step"] == "view rule c1"] and t.occlusion["main"] == "LOW"


def test_the_probe_and_c1_read_one_embedding(monkeypatch):
    calls = []
    monkeypatch.setattr(batch.Image, "open", lambda p: batch.Image.new("RGB", (8, 8)))
    monkeypatch.setattr(view_class, "embed", lambda ims, **k: calls.append(len(ims)) or _feats(len(ims)))
    monkeypatch.setattr(view_class, "decide_features", lambda f: [
        view_class.ViewDecision(True, 0.9, 0.79, "", "", "") for _ in f])
    monkeypatch.setattr(view_class, "c1_proba", lambda f, models=None: np.tile([0.0, 0.0, 1.0], (len(f), 1)))
    batch.models_group([_target()], _Reader(), view=True, c1=True)
    assert calls == [2]


def test_alert_lines_reach_the_target_or_the_run():
    t = _target()
    with batch.routed_alerts([]) as run_alerts:
        print("[FALLBACK ALERT] group step")
        batch._alert_owner[batch.threading.get_ident()] = t
        try:
            print("[FALLBACK ALERT] extent: ", end="")
            print("columns kept")
            print("an ordinary line")
            print("[FALLBACK ALERT] on stderr", file=sys.stderr)
        finally:
            batch._alert_owner.pop(batch.threading.get_ident())
    assert run_alerts == ["[FALLBACK ALERT] group step"]
    assert t.alerts == ["[FALLBACK ALERT] extent: columns kept", "[FALLBACK ALERT] on stderr"]
    assert not isinstance(sys.stdout, batch.AlertTap) and not isinstance(sys.stderr, batch.AlertTap)


def test_compose_passes_the_alerts_to_the_record(monkeypatch, tmp_path):
    seen = {}

    class _Model:
        pass

    class _R:
        def serial_model(self):
            return _Model()

        def release(self):
            return 0

    def compose(*a):
        print("[FALLBACK ALERT] case: inside the composition")
        return dict(status="OK", foot_source=None)

    monkeypatch.setattr(batch.case_module, "build", lambda *a: {})
    monkeypatch.setattr(batch.pipeline, "compose_case", compose)
    monkeypatch.setattr(batch, "raised_top", lambda *a: None)
    monkeypatch.setattr(batch, "skyline_top", lambda *a: None)
    monkeypatch.setattr(batch.product, "save", lambda *a, **k: seen.update(k))
    t = _target()
    t.choice = type("C", (), {"stations": {}})()
    with batch.routed_alerts([]) as run_alerts:
        batch.compose_group([t], _R(), tmp_path, 1)
    assert t.status == "OK"
    assert seen["alerts"] == ["[FALLBACK ALERT] case: inside the composition"] and run_alerts == []
