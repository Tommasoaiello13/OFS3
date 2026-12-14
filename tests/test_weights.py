"""``weights.resolve``: every source in its order, the SHA-256 check at each one, and an alert on every fallback.

No real network: the Hugging Face and release sources are pointed at a local ``http.server`` on 127.0.0.1 serving a toy
weight, and the cache is a temporary folder (``conftest.isolated_weights``). Alerts and information go to stderr.
"""
import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ofs3 import config, weights

PAYLOAD = b"toy weight bytes " * 100
SHA = hashlib.sha256(PAYLOAD).hexdigest()
ALERT = "[FALLBACK ALERT] weights toy: "
HF_PATH = "/org/repo/resolve/rev1/toy.bin"
RELEASE_PATH = "/releases/download/v1/toy.bin"


class _Server:
    """Serves ``routes`` ({path: (status, body)}) and counts the requests per path."""

    def __init__(self, routes):
        self.routes, self.hits = routes, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.hits.append(self.path)
                status, body = outer.routes.get(self.path, (404, b"missing"))
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setitem(config.WEIGHTS, "toy", dict(filename="toy.bin", size=len(PAYLOAD), sha256=SHA, env="OFS3_TEST_TOY"))
    monkeypatch.delenv("OFS3_TEST_TOY", raising=False)


@pytest.fixture
def server(request):
    made = []

    def make(routes):
        made.append(_Server(routes))
        return made[-1]

    yield make
    for s in made:
        s.close()


def _point_at(monkeypatch, srv, hub=True, release=True):
    if hub:
        monkeypatch.setattr(config, "WEIGHTS_HF_ENDPOINT", srv.url)
        monkeypatch.setattr(config, "WEIGHTS_HF_REPO_ID", "org/repo")
        monkeypatch.setattr(config, "WEIGHTS_HF_REVISION", "rev1")
    if release:
        monkeypatch.setattr(config, "WEIGHTS_RELEASE_BASE_URL", srv.url + "/releases/download/v1")


def _alerts(err):
    return [line for line in err.splitlines() if line.startswith("[FALLBACK ALERT]")]


def test_explicit_path_wins_over_everything_and_is_verified(toy, tmp_path, capfd):
    f = tmp_path / "mine.bin"
    f.write_bytes(PAYLOAD)
    assert weights.resolve("toy", explicit=str(f)) == f
    out, err = capfd.readouterr()
    assert "[weights] toy from the argument" in err and not _alerts(err) and out == ""


def test_environment_variable_path_is_used_and_verified(toy, tmp_path, monkeypatch, capfd):
    f = tmp_path / "env.bin"
    f.write_bytes(PAYLOAD)
    monkeypatch.setenv("OFS3_TEST_TOY", str(f))
    assert weights.resolve("toy") == f
    assert "[weights] toy from OFS3_TEST_TOY" in capfd.readouterr().err


def test_a_named_file_with_another_sha256_is_refused_not_replaced(toy, tmp_path):
    f = tmp_path / "wrong.bin"
    f.write_bytes(PAYLOAD + b"x")
    with pytest.raises(ValueError, match="not the tested artefact"):
        weights.resolve("toy", explicit=str(f))


def test_a_named_file_that_does_not_exist_raises(toy, tmp_path):
    with pytest.raises(FileNotFoundError, match="not a file"):
        weights.resolve("toy", explicit=str(tmp_path / "absent.bin"))


def test_package_folder_file_is_an_information_line_not_an_alert(toy, tmp_path, capfd):
    f = tmp_path / "toy.bin"
    f.write_bytes(PAYLOAD)
    assert weights.resolve("toy", package_file=str(f)) == f
    err = capfd.readouterr().err
    assert "[weights] toy from package folder" in err and not _alerts(err)


def test_package_folder_file_with_another_sha256_raises(toy, tmp_path):
    f = tmp_path / "toy.bin"
    f.write_bytes(b"other")
    with pytest.raises(ValueError, match="not the tested artefact"):
        weights.resolve("toy", package_file=str(f))


def test_cache_hit_prints_the_information_line(toy, capfd):
    (weights.cache_dir()).mkdir(parents=True, exist_ok=True)
    (weights.cache_dir() / "toy.bin").write_bytes(PAYLOAD)
    p = weights.resolve("toy", package_file="absent")
    assert p == weights.cache_dir() / "toy.bin"
    err = capfd.readouterr().err
    assert "[weights] toy from cache" in err and not _alerts(err)


def test_hub_download_goes_to_the_cache_with_a_checked_hash(toy, server, monkeypatch, capfd):
    srv = server({HF_PATH: (200, PAYLOAD)})
    _point_at(monkeypatch, srv)
    p = weights.resolve("toy")
    assert p.read_bytes() == PAYLOAD and p.parent == weights.cache_dir()
    assert srv.hits == [HF_PATH]
    assert [x.name for x in p.parent.iterdir()] == ["toy.bin"]            # no temporary file left behind
    err = capfd.readouterr().err
    assert "Hugging Face Hub" in err and SHA in err and str(len(PAYLOAD)) in err
    assert len(_alerts(err)) == 1 and "cache not usable" in err and "trying Hugging Face Hub" in err


def test_the_download_goes_through_the_shared_trust_store_session(toy, server, monkeypatch):
    """A plain ``requests.get`` verifies against certifi and fails where an antivirus re-signs HTTPS (for example a clean
    clone): the download must use ``acquisition.http.make_session``, the session every other call uses."""
    from ofs3.acquisition import http
    srv = server({HF_PATH: (200, PAYLOAD)})
    _point_at(monkeypatch, srv)
    made = []
    real = http.make_session

    def spy(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(http, "make_session", spy)
    assert weights.resolve("toy").read_bytes() == PAYLOAD
    assert len(made) == 1 and srv.hits == [HF_PATH]


def test_the_hub_client_is_set_once_on_the_trust_store(monkeypatch):
    """``install_hub_trust_store`` hands huggingface_hub one client factory whose client verifies on a truststore
    context, and does it once per process."""
    pytest.importorskip("huggingface_hub")
    pytest.importorskip("truststore")
    import huggingface_hub
    from ofs3.acquisition import http
    factories = []
    monkeypatch.setattr(huggingface_hub, "set_client_factory", factories.append)
    monkeypatch.setattr(http, "_hub_trust_installed", False)
    assert http.install_hub_trust_store() and http.install_hub_trust_store()
    assert len(factories) == 1
    client = factories[0]()
    try:
        assert client.follow_redirects
        assert type(client._transport._pool._ssl_context).__module__.startswith("truststore")
    finally:
        client.close()


def test_release_is_the_fallback_when_the_hub_fails_and_each_step_alerts(toy, server, monkeypatch, capfd):
    srv = server({HF_PATH: (500, b"boom"), RELEASE_PATH: (200, PAYLOAD)})
    _point_at(monkeypatch, srv)
    p = weights.resolve("toy")
    assert p.read_bytes() == PAYLOAD
    out, err = capfd.readouterr()
    alerts = _alerts(err)
    assert len(alerts) == 2 and out == ""
    assert alerts[0].startswith(ALERT + "cache not usable") and "trying Hugging Face Hub" in alerts[0]
    assert alerts[1].startswith(ALERT + "Hugging Face Hub not usable (HTTP 500)") and "trying GitHub release" in alerts[1]
    assert "GitHub release" in err.splitlines()[-1]


def test_a_download_with_a_wrong_sha256_is_refused_and_leaves_no_cache_entry(toy, server, monkeypatch, capfd):
    srv = server({HF_PATH: (200, b"y" * len(PAYLOAD)), RELEASE_PATH: (200, b"z" * len(PAYLOAD))})
    _point_at(monkeypatch, srv)
    with pytest.raises(weights.WeightsUnavailable) as e:
        weights.resolve("toy")
    assert list(weights.cache_dir().iterdir()) == []                      # neither the file nor a .part
    msg = str(e.value)
    assert "cache:" in msg and "Hugging Face Hub: sha256" in msg and "GitHub release: sha256" in msg
    assert "OFS3_TEST_TOY" in msg
    assert len(_alerts(capfd.readouterr().err)) == 3


def test_a_download_larger_than_the_registered_size_is_refused(toy, server, monkeypatch):
    srv = server({HF_PATH: (200, PAYLOAD * 2), RELEASE_PATH: (200, PAYLOAD[:-1])})
    _point_at(monkeypatch, srv)
    with pytest.raises(weights.WeightsUnavailable) as e:
        weights.resolve("toy")
    assert "more than the registered" in str(e.value) and "bytes, registered" in str(e.value)
    assert list(weights.cache_dir().iterdir()) == []


def test_a_cache_entry_with_a_wrong_hash_is_reported_and_replaced(toy, server, monkeypatch, capfd):
    weights.cache_dir().mkdir(parents=True, exist_ok=True)
    (weights.cache_dir() / "toy.bin").write_bytes(b"stale")
    srv = server({HF_PATH: (200, PAYLOAD)})
    _point_at(monkeypatch, srv)
    p = weights.resolve("toy")
    assert p.read_bytes() == PAYLOAD
    assert "has sha256" in _alerts(capfd.readouterr().err)[0]


def test_placeholders_are_reported_as_not_configured_never_skipped_silently(toy, capfd):
    with pytest.raises(weights.WeightsUnavailable) as e:
        weights.resolve("toy")
    err = capfd.readouterr().err
    alerts = _alerts(err)
    assert len(alerts) == 3
    assert "Hugging Face Hub not usable (not configured" in alerts[1] and "GitHub release not usable (not configured" in alerts[2]
    assert alerts[2].endswith("no further source")
    assert "not configured" in str(e.value) and "README" in str(e.value)


def test_offline_never_touches_the_network_and_says_so(toy, server, monkeypatch, capfd):
    srv = server({HF_PATH: (200, PAYLOAD), RELEASE_PATH: (200, PAYLOAD)})
    _point_at(monkeypatch, srv)
    with pytest.raises(weights.WeightsUnavailable):
        weights.resolve("toy", offline=True)
    assert srv.hits == []
    err = capfd.readouterr().err
    assert err.count("not usable (offline)") == 2


def test_a_plain_http_source_that_is_not_loopback_is_refused(toy, monkeypatch):
    monkeypatch.setattr(config, "WEIGHTS_HF_ENDPOINT", "http://example.invalid")
    monkeypatch.setattr(config, "WEIGHTS_HF_REPO_ID", "org/repo")
    monkeypatch.setattr(config, "WEIGHTS_HF_REVISION", "rev1")
    with pytest.raises(weights.WeightsUnavailable) as e:
        weights.resolve("toy")
    assert "Hugging Face Hub: refusing a non-https URL" in str(e.value)


def test_an_unknown_weight_name_raises():
    with pytest.raises(KeyError, match="unknown weight"):
        weights.resolve("nonexistent")


def test_the_cache_directory_follows_the_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setenv(config.ENV_CACHE_DIR, str(tmp_path / "c"))
    assert weights.cache_dir() == tmp_path / "c"
    monkeypatch.delenv(config.ENV_CACHE_DIR)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "x"))
    assert weights.cache_dir() == tmp_path / "x" / "ofs3"


def _config_literals(*names):
    """Values written in ``config.py`` on disk: the autouse fixture of ``conftest.py`` replaces the Hub and release values
    with placeholders in memory, so the module attributes cannot be read here."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path(config.__file__).read_text(encoding="utf-8"))
    found = {t.id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             for t in node.targets if isinstance(t, ast.Name) and t.id in names}
    return [found[n] for n in names]


def test_the_hub_source_is_pinned_and_the_release_source_is_a_placeholder():
    """The weights are published on the Hugging Face Hub at one commit; the GitHub release stays unconfigured."""
    import re
    repo_id, revision, release = _config_literals("WEIGHTS_HF_REPO_ID", "WEIGHTS_HF_REVISION", "WEIGHTS_RELEASE_BASE_URL")
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo_id)
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    assert release.startswith("<") and release.endswith(">")


def test_the_suite_sees_placeholders_for_the_network_sources():
    """No test reaches the Hub or a release unless it points them at a local server itself (``conftest.py``)."""
    for placeholder in (config.WEIGHTS_HF_REPO_ID, config.WEIGHTS_HF_REVISION, config.WEIGHTS_RELEASE_BASE_URL):
        assert placeholder.startswith("<") and placeholder.endswith(">")


def test_the_registry_is_complete():
    for name, e in config.WEIGHTS.items():
        assert set(e) == {"filename", "size", "sha256", "env"}, name
        assert len(e["sha256"]) == 64 and int(e["sha256"], 16) >= 0 and e["size"] > 0 and e["env"].startswith("OFS3_")
    assert set(config.WEIGHTS) == {"view_probe", "view_c1", "separation_checkpoint"}
    assert len({e["env"] for e in config.WEIGHTS.values()}) == 3 and len({e["filename"] for e in config.WEIGHTS.values()}) == 3
    assert config.WEIGHTS["separation_checkpoint"]["env"] == "OFS3_SEPARATION_CHECKPOINT"


@pytest.mark.parametrize("name,package_file", [("view_probe", "keep_probe_dino_cat.npz"), ("view_c1", "view_rule_c1_folds.npz")])
def test_the_shipped_arrays_match_their_registry_entry(name, package_file):
    from pathlib import Path
    f = Path(__file__).resolve().parent.parent / "view_class" / "artefacts" / package_file
    if not f.is_file():
        pytest.skip("weight file absent from this copy")
    e = config.WEIGHTS[name]
    assert f.name == e["filename"] and f.stat().st_size == e["size"] and weights.sha256_of(f) == e["sha256"]
