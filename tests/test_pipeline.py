"""Offline tests of ``pipeline``: no weights, no network. The modules' loaders and networks are replaced by stubs, so
what is checked is the wiring: one device for every model, module 2 before the separator, and the separator receiving
exactly the mask module 2 produced. The GPU parity on the design frames is a separate script
(the thesis)."""
import ast
from pathlib import Path

import numpy as np
import pytest

from ofs3 import pipeline as P
from ofs3 import segmentation, separation

PKG = Path(__file__).resolve().parents[1]


class _Seg:
    def __init__(self, device):
        self.device = device


def _stub_loaders(monkeypatch, calls, sep_device=None):
    def seg_load(device=None, offline=False):
        calls.append(("segmentation.load", device, offline))
        return _Seg(device)

    def sep_load(checkpoint=None, device=None):
        calls.append(("separation.load", device, checkpoint))
        return {"device": sep_device or device}

    monkeypatch.setattr(segmentation, "load", seg_load)
    monkeypatch.setattr(separation, "load", sep_load)
    monkeypatch.setattr(P, "ensure_hub_models", lambda: [])   # offline suite: the Hub cache is not consulted
    monkeypatch.setattr(separation.model, "check_checkpoint", lambda path: calls.append(("check_checkpoint", path)))


def test_load_puts_both_models_on_one_device(monkeypatch):
    calls = []
    _stub_loaders(monkeypatch, calls)
    models = P.load(separation_checkpoint="ck.pt", device="cuda:0")
    assert calls == [("check_checkpoint", "ck.pt"), ("segmentation.load", "cuda:0", True),
                     ("separation.load", "cuda:0", "ck.pt")]
    assert models["device"] == "cuda:0"


def test_checkpoint_path_argument_then_environment_then_env_file(monkeypatch, tmp_path):
    from ofs3.acquisition import http
    key = separation.CHECKPOINT_ENV
    monkeypatch.setattr(http, "_env_file_candidates", lambda: [tmp_path / ".env.local"])
    assert P.separation_checkpoint_path(env={}) is None
    (tmp_path / ".env.local").write_text(f"# local\n{key}='from_file.pt'\n", encoding="utf-8")
    assert P.separation_checkpoint_path(env={}) == "from_file.pt"
    assert P.separation_checkpoint_path(env={key: "from_env.pt"}) == "from_env.pt"
    assert P.separation_checkpoint_path("given.pt", env={key: "from_env.pt"}) == "given.pt"


def test_load_reads_the_checkpoint_from_the_env_file(monkeypatch, tmp_path):
    from ofs3.acquisition import http
    calls = []
    _stub_loaders(monkeypatch, calls)
    monkeypatch.delenv(separation.CHECKPOINT_ENV, raising=False)
    monkeypatch.setattr(http, "_env_file_candidates", lambda: [tmp_path / ".env.local"])
    (tmp_path / ".env.local").write_text(f"{separation.CHECKPOINT_ENV}=file.pt\n", encoding="utf-8")
    P.load(device="cuda:0")
    assert calls[0] == ("check_checkpoint", "file.pt") and calls[2] == ("separation.load", "cuda:0", "file.pt")


def test_load_refuses_two_devices(monkeypatch):
    _stub_loaders(monkeypatch, [], sep_device="cpu")
    with pytest.raises(RuntimeError, match="one device"):
        P.load(separation_checkpoint="ck.pt", device="cuda:0")


def test_run_frame_feeds_module_2_mask_to_the_separator(monkeypatch):
    rgb = np.zeros((4, 6, 3), np.uint8)
    prob = np.random.default_rng(0).random((4, 6)).astype(np.float32)
    tuned = (prob > 0.5).astype(np.uint8)
    order, seen = [], {}

    def bp(image, model, input_height=None):
        order.append("building_probability")
        assert image is rgb and input_height is None and model == "SEG"
        return prob

    def bmt(p):
        order.append("building_mask_tuned")
        assert p is prob
        return tuned

    def sep(image, building, models):
        order.append("separate")
        assert image is rgb
        seen["building"], seen["models"] = building, models
        return "RESULT"

    monkeypatch.setattr(segmentation, "building_probability", bp)
    monkeypatch.setattr(segmentation, "building_mask_tuned", bmt)
    monkeypatch.setattr(separation, "separate", sep)
    out = P.run_frame(rgb, {"segmentation": "SEG", "separation": "SEP"})
    assert out == "RESULT"
    assert order == ["building_probability", "building_mask_tuned", "separate"]
    assert seen["models"] == "SEP"
    assert seen["building"].dtype == bool and np.array_equal(seen["building"], tuned > 0)


def test_separation_never_imports_segmentation():
    for f in (PKG / "separation").glob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names = [a.name for a in node.names]
                assert "segmentation" not in names and "segmentation" not in (node.module or ""), f.name


def test_separate_refuses_a_mask_of_another_shape():
    with pytest.raises(ValueError, match="does not match"):
        separation.separate(np.zeros((4, 6, 3), np.uint8), np.ones((4, 5), bool), {})


def test_a_wrong_checkpoint_fails_before_module_2_loads(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(segmentation, "load", lambda **kw: calls.append("segmentation.load"))
    bad = tmp_path / "other.pt"
    bad.write_bytes(b"not the tested checkpoint")
    with pytest.raises(ValueError, match="not the tested checkpoint"):
        P.load(separation_checkpoint=str(bad), device="cuda:0")
    assert calls == []


def test_resolve_device_alerts_on_every_cpu_route(monkeypatch, capsys):
    import types
    import sys as _sys
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(_sys.modules, "torch", fake)
    assert P.resolve_device() == "cpu"
    assert "[FALLBACK ALERT]" in capsys.readouterr().out
    assert P.resolve_device("cpu") == "cpu"
    assert "[FALLBACK ALERT]" in capsys.readouterr().out
    assert P.resolve_device("cuda:0") == "cuda:0"
    assert capsys.readouterr().out == ""
    fake.cuda.is_available = lambda: True
    assert P.resolve_device() == "cuda"
    assert capsys.readouterr().out == ""


def test_ensure_hub_models_downloads_only_what_the_cache_lacks_and_alerts(monkeypatch, capsys):
    """A new machine has no Hub model in its cache and the run loads them offline: the missing files are fetched at
    the pinned revision through the trust store client, each with an alert; a cached file is left alone, silently."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    from ofs3.acquisition import http
    cached = {("org/a", "config.json")}
    calls, trust = [], []

    def fake_download(model_id, name, revision=None, local_files_only=False):
        calls.append((model_id, name, revision, local_files_only))
        if local_files_only and (model_id, name) not in cached:
            raise FileNotFoundError(name)
        return "path"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(http, "install_hub_trust_store", lambda: trust.append(1) or True)
    got = P.ensure_hub_models(models=[("org/a", "rev1")], files=("config.json", "model.safetensors"))
    assert got == [("org/a", "model.safetensors")]
    assert calls == [("org/a", "config.json", "rev1", True), ("org/a", "model.safetensors", "rev1", True),
                     ("org/a", "model.safetensors", "rev1", False)]
    assert trust == [1]
    out = capsys.readouterr().out
    assert out.count("[FALLBACK ALERT]") == 1 and "model.safetensors" in out and "rev1" in out


def test_hub_models_are_the_pinned_ones_the_loaders_use():
    from ofs3.view_class import model as view_model
    assert P.hub_models() == ((P.config.SEG_MODEL_ID, P.config.SEG_REVISION),
                              (view_model.ENCODER_ID, view_model.ENCODER_REVISION))
