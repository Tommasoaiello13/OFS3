"""Offline tests of the initial view decision (``view_class``): no weights, no network, no image pixels.

The fixture ``fixtures/view_class_train.npz`` holds the stored 768 value features of 12 TRAINING views (6 above the
threshold, 6 below; never a held out view) and the probability the probe gave them when it was fitted. The probe
artefact is the tested file, checked by SHA-256 and evaluated with numpy (no scikit-learn, no pickle).
"""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from ofs3 import config, weights
from ofs3 import view_class as V
from ofs3.view_class import model as M

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "view_class_train.npz"
# Both files are fitted on Street View frames and may be absent from a release copy; with them present nothing is skipped.
needs_probe = pytest.mark.skipif(not os.path.exists(M.PROBE_FILE), reason="probe artefact absent from this copy")
needs_fixture = pytest.mark.skipif(not FIXTURE.exists(), reason="training feature fixture absent from this copy")


@pytest.fixture(autouse=True)
def _fresh_cache():
    V.release()
    yield
    V.release()


@pytest.fixture
def train_rows():
    z = np.load(FIXTURE)
    return z["features"], z["probability"]


@needs_probe
def test_artefact_is_the_tested_file():
    assert weights.sha256_of(M.PROBE_FILE) == V.PROBE_SHA256 == config.WEIGHTS["view_probe"]["sha256"]


@needs_probe
@needs_fixture
def test_probe_reproduces_the_fitted_probabilities(train_rows):
    f, p = train_rows
    assert f.shape == (12, V.FEATURE_DIM) and f.dtype == np.float32
    assert np.abs(V.probability(f) - p).max() <= 1e-9


@needs_probe
@needs_fixture
def test_decisions_match_the_operating_point(train_rows):
    f, p = train_rows
    d = V.decide_features(f)
    assert [x.keep for x in d] == list(p >= 0.789984)
    assert sum(x.keep for x in d) == 6
    assert all(x.threshold == V.KEEP_THRESHOLD == 0.789984 for x in d)
    assert all(x.encoder_revision == V.ENCODER_REVISION and x.probe_sha256 == V.PROBE_SHA256 for x in d)


@needs_probe
@needs_fixture
def test_swapped_cls_and_mean_changes_the_answer(train_rows):
    """Mutant: the features in the wrong order (mean first) must not reproduce the fitted probabilities."""
    f, p = train_rows
    swapped = np.hstack([f[:, 384:], f[:, :384]])
    assert np.abs(V.probability(swapped) - p).max() > 1e-3


def test_logistic_forward_pass_matches_the_closed_form():
    """Two classes: logistic function of the one score; three classes: softmax of the scores; both after standardising."""
    rng = np.random.default_rng(3)
    mean, scale = rng.normal(size=768), rng.uniform(0.5, 2.0, size=768)
    x = rng.normal(size=(4, 768))
    xs = (x - mean) / scale
    c2, b2 = rng.normal(size=(1, 768)) * 0.05, np.array([0.3])
    got = M._Logistic(mean, scale, c2, b2, np.array(["0", "1"])).predict_proba(x)
    want = 1.0 / (1.0 + np.exp(-(xs @ c2.T + b2)[:, 0]))
    assert np.allclose(got[:, 1], want, atol=1e-12) and np.allclose(got.sum(axis=1), 1.0)
    c3, b3 = rng.normal(size=(3, 768)) * 0.05, rng.normal(size=3)
    got = M._Logistic(mean, scale, c3, b3, np.array(["a", "b", "c"])).predict_proba(x)
    z = xs @ c3.T + b3
    want = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    assert np.allclose(got, want, atol=1e-12)


def test_the_npz_files_load_without_pickle(tmp_path):
    bad = tmp_path / "probe.npz"
    np.savez(bad, mean=np.zeros(768), scale=np.ones(768), coef=np.zeros((1, 768)), intercept=np.zeros(1),
             classes=np.array([0, 1], dtype=object))
    with pytest.raises(ValueError):
        M._read_npz(bad, ("classes",))


def test_features_from_hidden_puts_cls_first_then_patch_mean():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(2, 5, 384)).astype(np.float64)
    f = V.features_from_hidden(h)
    assert f.shape == (2, 768) and f.dtype == np.float32
    assert np.allclose(f[:, :384], h[:, 0], atol=1e-6)
    assert np.allclose(f[:, 384:], h[:, 1:].mean(axis=1), atol=1e-6)


def test_features_from_hidden_refuses_a_cls_only_state():
    with pytest.raises(ValueError):
        V.features_from_hidden(np.zeros((1, 1, 384)))


def test_probability_refuses_the_wrong_width():
    with pytest.raises(ValueError):
        V.probability(np.zeros((1, 384), dtype=np.float32), probe=object())


@needs_probe
def test_a_changed_artefact_is_refused(tmp_path):
    bad = tmp_path / "probe.joblib"
    shutil.copyfile(M.PROBE_FILE, bad)
    with open(bad, "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(ValueError, match="not the tested artefact"):
        V.load_probe(path=str(bad))


def test_threshold_boundary_is_inclusive():
    class _Probe:
        def predict_proba(self, f):
            return np.array([[1 - V.KEEP_THRESHOLD, V.KEEP_THRESHOLD], [0.3, 0.7]])
    d = V.decide_features(np.zeros((2, V.FEATURE_DIM), dtype=np.float32), probe=_Probe())
    assert [x.keep for x in d] == [True, False]


def test_import_loads_no_heavy_runtime():
    import subprocess
    import sys
    root = Path(__file__).resolve().parent.parent.parent
    code = ("import sys; import ofs3.view_class; "
            "print(sorted(m for m in ('torch', 'transformers', 'sklearn', 'joblib') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


class _FakeLoaded:
    def to(self, device):
        return self

    def eval(self):
        return self


def _fake_transformers(calls):
    """A stand in for ``transformers`` that records every ``from_pretrained`` call (no weights, no network)."""
    import types

    def recorder(name):
        def from_pretrained(model_id, **kw):
            calls.append((name, model_id, kw))
            return _FakeLoaded()
        return types.SimpleNamespace(from_pretrained=from_pretrained)
    return types.SimpleNamespace(AutoImageProcessor=recorder("processor"), AutoModel=recorder("model"))


def _isolate_env(monkeypatch):
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(k, "0")      # recorded, so the teardown restores the original state even if it was absent
        monkeypatch.delenv(k)


def test_offline_load_pins_the_revision_and_reads_the_local_cache_only(monkeypatch):
    pytest.importorskip("torch")
    calls = []
    monkeypatch.setitem(__import__("sys").modules, "transformers", _fake_transformers(calls))
    _isolate_env(monkeypatch)
    V.load_encoder(device="cpu", offline=True)
    assert [c[0] for c in calls] == ["processor", "model"]
    for _, model_id, kw in calls:
        assert model_id == "facebook/dinov2-small"
        assert kw["revision"] == "ed25f3a31f01632728cabb09d1542f84ab7b0056"
        assert kw["local_files_only"] is True
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_online_load_still_pins_the_revision(monkeypatch):
    pytest.importorskip("torch")
    calls = []
    monkeypatch.setitem(__import__("sys").modules, "transformers", _fake_transformers(calls))
    _isolate_env(monkeypatch)
    V.load_encoder(device="cpu", offline=False)
    assert all(kw["revision"] == V.ENCODER_REVISION and "local_files_only" not in kw for _, _, kw in calls)
    assert "HF_HUB_OFFLINE" not in os.environ


def test_cuda_and_cuda0_share_one_cache_entry(monkeypatch):
    pytest.importorskip("torch")
    calls = []
    monkeypatch.setitem(__import__("sys").modules, "transformers", _fake_transformers(calls))
    _isolate_env(monkeypatch)
    a = V.load_encoder(device="cuda", offline=True)
    b = V.load_encoder(device="cuda:0", offline=True)
    assert a is b and len(calls) == 2


def test_embed_refuses_an_empty_list():
    with pytest.raises(ValueError, match="no images"):
        V.embed([])
