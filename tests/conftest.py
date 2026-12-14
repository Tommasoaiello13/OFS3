"""Shared fixtures for the offline acquisition tests.

Nothing here touches the network: HTTP is a scripted fake session, images are
synthetic arrays encoded with Pillow (a runtime dependency of the package:
``fetch`` decodes the JPEG for the filter verdict), and ``tmp_path`` is the data directory.

The implementation under test is chosen by the environment variable
OFS3_ACQ_IMPL (default ``ofs3.acquisition``). The fixture imports
the four sub-modules ``metadata``, ``streetview``, ``filters`` and
``attribution`` from that package, lazily on first use. If an import fails the
test FAILS with the import error (not an error in fixture setup, never a
skip), so a missing module cannot read as a pass.
"""
import importlib
import io
import os
import threading
import time

import numpy as np
import pytest
import requests
from PIL import Image

# Deliberately not shaped like a Google key: secret scanners match the AIza pattern.
API_KEY = "TEST_KEY_NOT_A_REAL_KEY_0123456789abcdef"
SUBMODULES = ("metadata", "streetview", "filters", "attribution")


class _Acquisition:
    """Imports each sub-module on first use, so a missing module fails the
    test body (FAILED) and not the fixture setup (ERROR)."""

    def __init__(self, base):
        self.name = base

    def __getattr__(self, sub):
        if sub not in SUBMODULES:
            raise AttributeError(sub)
        try:
            module = importlib.import_module(f"{self.name}.{sub}")
        except Exception as exc:
            pytest.fail(f"cannot import {self.name}.{sub}: {type(exc).__name__}: {exc}", pytrace=False)
        setattr(self, sub, module)
        return module


REAL_SLEEP = time.sleep


@pytest.fixture(autouse=True)
def isolated_weights(monkeypatch, tmp_path_factory):
    """No test sees the developer's weight cache or weight variables: the cache directory is an empty temporary folder and
    the per weight environment variables are unset. The Hub and release sources are set back to placeholders here (the
    published values stay in ``config``), so no test reaches the network unless it points them at a local server itself."""
    from ofs3 import config
    for entry in config.WEIGHTS.values():
        monkeypatch.delenv(entry["env"], raising=False)
    monkeypatch.setattr(config, "WEIGHTS_HF_REPO_ID", "<HF_REPO_ID>")
    monkeypatch.setattr(config, "WEIGHTS_HF_REVISION", "<HF_COMMIT_SHA>")
    monkeypatch.setattr(config, "WEIGHTS_RELEASE_BASE_URL", "<GITHUB_RELEASE_BASE_URL>")
    monkeypatch.setenv(config.ENV_CACHE_DIR, str(tmp_path_factory.mktemp("weights_cache")))


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    """Retry back-off must not slow the suite; tests that need latency use ``REAL_SLEEP`` themselves."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)


@pytest.fixture
def acq():
    return _Acquisition(os.environ.get("OFS3_ACQ_IMPL", "ofs3.acquisition"))


@pytest.fixture
def api_key():
    return API_KEY


def jpeg_bytes(array, quality=90):
    """Encode an (H, W, 3) uint8 array to JPEG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def facade_array(seed=1, size=640):
    """Textured, facade-like synthetic frame: mean about 120, std about 50."""
    rng = np.random.default_rng(seed)
    base = np.linspace(60, 180, size)[None, :, None] * np.ones((size, 1, 3))
    stripes = 40 * np.sin(np.arange(size) / 7.0)[:, None, None]
    noise = rng.normal(0, 18, (size, size, 3))
    return np.clip(base + stripes + noise, 0, 255).astype(np.uint8)


def night_array(seed=2, size=640):
    """Dark textured frame: mean about 25, std about 12."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(25, 12, (size, size, 3)), 0, 255).astype(np.uint8)


class FakeResponse:
    def __init__(self, status_code=200, content=b"", payload=None, url=""):
        self.status_code = status_code
        self.content = content
        self._payload = payload
        self.url = url

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload

    def raise_for_status(self):
        # Same message shape as requests: it carries the FULL request URL, key included.
        if self.status_code >= 400:
            import requests
            kind = "Client" if self.status_code < 500 else "Server"
            raise requests.exceptions.HTTPError(f"{self.status_code} {kind} Error: Fake Reason for url: {self.url}")


class FakeSession:
    """Scripted stand-in for a requests session; records every call.

    ``metadata[pano_id]`` and ``location_metadata`` hold JSON dicts or
    exception instances. ``images[pano_id]`` is a list of outcomes consumed in
    order (the last one repeats): bytes, an int HTTP status, or an exception.
    A call whose URL ends with ``/metadata`` is free; any other call is paid.
    """

    def __init__(self, metadata=None, images=None, location_metadata=None):
        self.metadata = dict(metadata or {})
        self.images = {k: list(v) for k, v in (images or {}).items()}
        self.location_metadata = location_metadata
        self.calls = []
        self._lock = threading.Lock()

    @property
    def meta_calls(self):
        return [c for c in self.calls if c[0].endswith("/metadata")]

    @property
    def paid_calls(self):
        return [c for c in self.calls if not c[0].endswith("/metadata")]

    def get(self, url, params=None, timeout=None, **kwargs):
        params = dict(params or {})
        with self._lock:
            self.calls.append((url, params))
        full_url = requests.Request("GET", url, params=params).prepare().url
        if url.endswith("/metadata"):
            outcome = self.metadata.get(params.get("pano"), self.location_metadata)
            if outcome is None:
                outcome = {"status": "ZERO_RESULTS"}
            if isinstance(outcome, BaseException):
                raise outcome
            return FakeResponse(200, payload=outcome, url=full_url)
        with self._lock:
            queue = self.images.get(params.get("pano"))
            if not queue:
                raise AssertionError(f"unscripted paid request: {params.get('pano')}")
            outcome = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, int):
            return FakeResponse(outcome, content=b"", url=full_url)
        return FakeResponse(200, content=outcome, url=full_url)


def ok_metadata(pano_id, date="2026-09", copyright_text="© 2026 Google", lat=48.85, lng=2.35):
    return {"status": "OK", "pano_id": pano_id, "date": date,
            "copyright": copyright_text, "location": {"lat": lat, "lng": lng}}


@pytest.fixture
def make_session():
    return FakeSession
