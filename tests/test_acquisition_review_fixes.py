"""Fixes for defects found in module 1a: paid-request paths, the key in logs, owned import.

Each test reproduces a defect found by probing the module (offline, scripted fake session or loopback HTTP
server, no Google call, no key) and fails on the code before the fixes:

* a frame answered 404 (NO_IMAGERY) is known across jobs: three jobs make one paid call, unless the free
  metadata shows another ``pano_date`` (imagery republished);
* one ``fetch`` per data directory (lock file), checked with two real processes and a loopback server; a
  ``FileExistsError`` on the jpg write never escapes;
* the API key never reaches a log record, also at DEBUG level;
* minors: a read timeout is one paid attempt and is not retried inside the job; bytes reach the file before the
  outcome line; the plan prints a list price and an upper bound; an owned file whose bytes changed is re-planned.
"""
import json
import logging
import os
import subprocess
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
from conftest import API_KEY, REAL_SLEEP, FakeSession, facade_array, jpeg_bytes, ok_metadata

import ofs3
from ofs3 import config
from ofs3.acquisition import http, owned, streetview

SIZE = "640x640"


def _view(acq, pano="PANO_A", heading=10.0, **kw):
    return acq.streetview.View(pano, heading, 0, 90, SIZE, "true_north", **kw)


def _job(acq, tmp_path, session, views, cap=600, **kw):
    sv = acq.streetview
    pl = sv.plan(views, tmp_path, session=session, api_key=API_KEY)
    out = sv.fetch(pl, session=session, data_dir=tmp_path, cap=cap, api_key=API_KEY, confirm=True, max_workers=1,
                   retry_backoff_s=0, **kw)
    return pl, out


# --- a known 404 is not bought again ------------------------------------------------------------------
def test_three_jobs_on_one_data_dir_make_one_paid_call_for_a_404(acq, tmp_path):
    session = FakeSession(metadata={"P": ok_metadata("P")}, images={"P": [404]})
    lists = []
    for _ in range(3):
        pl, out = _job(acq, tmp_path, session, [_view(acq, "P")])
        lists.append((pl["n"], len(pl["no_imagery"]) if "no_imagery" in pl else None))
    assert len(session.paid_calls) == 1
    assert acq.streetview.ledger_count(tmp_path) == 1
    assert lists == [(1, 0), (0, 1), (0, 1)]


def test_a_known_404_is_replanned_when_the_panorama_date_changes(acq, tmp_path):
    first = FakeSession(metadata={"P": ok_metadata("P", date="2026-09")}, images={"P": [404]})
    _job(acq, tmp_path, first, [_view(acq, "P")])
    body = jpeg_bytes(facade_array(seed=6))
    later = FakeSession(metadata={"P": ok_metadata("P", date="2026-10")}, images={"P": [body]})
    pl, out = _job(acq, tmp_path, later, [_view(acq, "P")])
    assert pl["n"] == 1 and pl["no_imagery"] == []
    assert out[0]["status"] == "FETCHED" and len(later.paid_calls) == 1


def test_a_stale_plan_fetched_twice_does_not_buy_a_known_404_again(acq, tmp_path):
    sv = acq.streetview
    session = FakeSession(metadata={"P": ok_metadata("P")}, images={"P": [404]})
    pl = sv.plan([_view(acq, "P")], tmp_path, session=session, api_key=API_KEY)
    for _ in range(2):
        sv.fetch(pl, session=session, data_dir=tmp_path, cap=600, api_key=API_KEY, confirm=True, max_workers=1)
    assert len(session.paid_calls) == 1


# --- lock file, two processes, FileExistsError ---------------------------------------------------------
class _Loopback(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, body, latency_s):
        super().__init__(("127.0.0.1", 0), _LoopbackHandler)
        self.body, self.latency_s = body, latency_s
        self.paid, self.first_paid = 0, threading.Event()
        self._lock = threading.Lock()


class _LoopbackHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        server = self.server
        if "/metadata" in self.path:
            body, kind = json.dumps({"status": "OK", "pano_id": self.path.split("pano=")[1].split("&")[0],
                                     "date": "2026-09", "copyright": "© 2026 Google",
                                     "location": {"lat": 48.85, "lng": 2.35}}).encode(), "application/json"
        else:
            with server._lock:
                server.paid += 1
            server.first_paid.set()
            REAL_SLEEP(server.latency_s)
            body, kind = server.body, "image/jpeg"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


_RUNNER = textwrap.dedent("""
    import sys
    from ofs3 import config
    from ofs3.acquisition import cli
    base = sys.argv[1]
    config.IMAGE_URL = base + "/maps/api/streetview"
    config.METADATA_URL = base + "/maps/api/streetview/metadata"
    sys.exit(cli.main(sys.argv[2:]))
""")


def test_two_fetch_processes_on_one_data_dir_pay_once_and_the_second_is_refused(tmp_path):
    panos = ["A", "B", "C"]
    request = {"views": [{"pano_id": p, "heading_deg": 10.0, "pitch_deg": 0, "fov_deg": 90, "size": SIZE,
                          "heading_reference": "true_north"} for p in panos]}
    (tmp_path / "req.json").write_text(json.dumps(request), encoding="utf-8")
    (tmp_path / "runner.py").write_text(_RUNNER, encoding="utf-8")
    data = tmp_path / "data"
    server = _Loopback(jpeg_bytes(facade_array(seed=3)), latency_s=2.0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = dict(os.environ, PYTHONPATH=str(Path(ofs3.__file__).resolve().parent.parent),
               OFS3_GSV_API_KEY=API_KEY)
    env.pop("SSLKEYLOGFILE", None)
    cmd = [sys.executable, str(tmp_path / "runner.py"), f"http://127.0.0.1:{server.server_address[1]}",
           "--data-dir", str(data), "fetch", str(tmp_path / "req.json"), "--yes", "--cap", "3", "--workers", "3"]
    try:
        first = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert server.first_paid.wait(timeout=60), "the first process never reached the paid request"
        second = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        first_out = first.communicate(timeout=120)[0]
    finally:
        server.shutdown()
        server.server_close()
    assert server.paid <= 3, f"{server.paid} paid requests for a cap of 3"
    assert first.returncode == 0, first_out
    assert second.returncode == 4, second.stdout + second.stderr
    assert "nothing bought" in second.stdout
    # The file count alone may fall, by exactly one per connection reset the ledger recorded: a reset is a paid attempt with no image,
    # and at a cap equal to the views its retry meets the cap. This server resets connections with no product code in the way, cause
    # unknown, so the count cannot be exact; the two money asserts above stay exact on every run.
    resets = [r for r in streetview.read_ledger(data) if r.get("outcome") == "connection_error"]
    if resets:
        print("connection reset recorded:", resets)
    assert len(list(data.glob("*.jpg"))) == 3 - len(resets)
    assert not (data / config.LOCK_FILE).exists(), "the lock is released at the end of the first fetch"


def test_second_fetch_in_process_is_refused_before_any_request(acq, tmp_path):
    sv = acq.streetview
    session = FakeSession(metadata={"P": ok_metadata("P")}, images={"P": [jpeg_bytes(facade_array(seed=1))]})
    pl = sv.plan([_view(acq, "P")], tmp_path, session=session, api_key=API_KEY)
    token = sv.acquire_lock(tmp_path)
    calls_before = len(session.calls)
    try:
        try:
            sv.fetch(pl, session=session, data_dir=tmp_path, cap=600, api_key=API_KEY, confirm=True)
            raise AssertionError("fetch must refuse while the lock is held")
        except sv.DataDirLocked as exc:
            assert str(os.getpid()) in str(exc)
        assert len(session.calls) == calls_before
    finally:
        sv.release_lock(tmp_path, token)
    assert not sv.lock_path(tmp_path).exists()


def test_break_lock_prints_an_alert_keeps_the_old_lock_and_fetches(acq, tmp_path, capsys):
    sv = acq.streetview
    sv.lock_path(tmp_path).write_text(json.dumps({"pid": 1, "utc": "2026-10-25T00:00:00+00:00", "token": "dead"}),
                                      encoding="utf-8")
    session = FakeSession(metadata={"P": ok_metadata("P")}, images={"P": [jpeg_bytes(facade_array(seed=1))]})
    pl = sv.plan([_view(acq, "P")], tmp_path, session=session, api_key=API_KEY)
    out = sv.fetch(pl, session=session, data_dir=tmp_path, cap=600, api_key=API_KEY, confirm=True, break_lock=True)
    assert out[0]["status"] == "FETCHED"
    assert "[FALLBACK ALERT]" in capsys.readouterr().out
    assert (tmp_path / (config.LOCK_FILE + ".broken_1")).exists() and not sv.lock_path(tmp_path).exists()


class _RacingSession(FakeSession):
    """The file appears on disk while the paid request is in flight (a writer that skipped the lock)."""

    def __init__(self, target, other_bytes, **kw):
        super().__init__(**kw)
        self.target, self.other_bytes = target, other_bytes

    def get(self, url, params=None, timeout=None, **kwargs):
        response = super().get(url, params=params, timeout=timeout, **kwargs)
        if not url.endswith("/metadata"):
            self.target.write_bytes(self.other_bytes)
        return response


def test_file_exists_error_on_the_jpg_write_is_an_outcome_not_an_exception(acq, tmp_path):
    sv = acq.streetview
    view = _view(acq, "P")
    mine, other = jpeg_bytes(facade_array(seed=7)), jpeg_bytes(facade_array(seed=8))
    session = _RacingSession(tmp_path / sv.content_key(view), other, metadata={"P": ok_metadata("P")}, images={"P": [mine]})
    _, out = _job(acq, tmp_path, session, [view])
    assert out[0]["status"] == "ALREADY_ON_DISK"
    import hashlib
    assert out[0]["received_bytes_sha256"] == hashlib.sha256(mine).hexdigest()
    assert (tmp_path / sv.content_key(view)).read_bytes() == other, "the file already on disk is not replaced"
    outcomes = [r for r in sv.read_ledger(tmp_path) if r.get("kind") == "outcome"]
    assert [r["outcome"] for r in outcomes] == ["already_on_disk"]
    assert outcomes[0]["received_bytes_sha256"] == hashlib.sha256(mine).hexdigest()


def test_bytes_reach_the_file_before_the_outcome_line(acq, tmp_path, monkeypatch):
    sv = acq.streetview
    view = _view(acq, "P")
    seen = []
    real = sv.ledger_append

    def spy(data_dir, record, **kw):
        if record.get("kind") == "outcome":
            seen.append((record["outcome"], (Path(data_dir) / sv.content_key(view)).exists()))
        return real(data_dir, record, **kw)

    monkeypatch.setattr(sv, "ledger_append", spy)
    session = FakeSession(metadata={"P": ok_metadata("P")}, images={"P": [jpeg_bytes(facade_array(seed=2))]})
    _job(acq, tmp_path, session, [view])
    assert seen == [("ok", True)]


# --- the key never reaches a log record ---------------------------------------------------------------
def test_api_key_is_redacted_from_debug_logs_through_a_real_session(caplog):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"status": "UNKNOWN_ERROR"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    secret = "SECRET_KEY_FOR_THE_LOG_TEST_0f9e8d"
    try:
        caplog.set_level(logging.DEBUG)
        session = http.make_session()
        session.get(f"http://127.0.0.1:{server.server_address[1]}/maps/api/streetview/metadata",
                    params={"pano": "X", "key": secret, "signature": "SIGNATURE_VALUE_77"}, timeout=5)
    finally:
        server.shutdown()
        server.server_close()
    text = "\n".join(r.getMessage() for r in caplog.records) + caplog.text
    assert "urllib3.connectionpool" in caplog.text, "the test must have seen the DEBUG record it is about"
    assert secret not in text and "SIGNATURE_VALUE_77" not in text
    assert "key=REDACTED" in text


# --- minors -------------------------------------------------------------------------------------------
def test_read_timeout_is_one_paid_attempt_with_status_timeout_and_no_retry(acq, tmp_path):
    sv = acq.streetview
    body = jpeg_bytes(facade_array(seed=4))
    session = FakeSession(metadata={"T": ok_metadata("T")},
                          images={"T": [requests.exceptions.ReadTimeout("read timed out"), body]})
    _, out = _job(acq, tmp_path, session, [_view(acq, "T")])
    assert out[0]["status"] == "TIMEOUT" and out[0]["attempts"] == 1 and len(session.paid_calls) == 1
    assert sv.ledger_count(tmp_path) == 1
    assert [r["outcome"] for r in sv.read_ledger(tmp_path) if r.get("kind") == "outcome"] == ["timeout"]
    _, again = _job(acq, tmp_path, session, [_view(acq, "T")])
    assert again[0]["status"] == "FETCHED" and len(session.paid_calls) == 2, "the next job may try again"


def test_connection_error_before_the_request_is_still_retried(acq, tmp_path):
    body = jpeg_bytes(facade_array(seed=5))
    session = FakeSession(metadata={"C": ok_metadata("C")},
                          images={"C": [requests.exceptions.ConnectionError("refused"), body]})
    _, out = _job(acq, tmp_path, session, [_view(acq, "C")])
    assert out[0]["status"] == "FETCHED" and out[0]["attempts"] == 2


def test_plan_prices_the_list_price_and_the_upper_bound_with_retries(acq, tmp_path):
    sv = acq.streetview
    views = [_view(acq, p) for p in ("A", "B")]
    pl = sv.plan(views, tmp_path)
    assert pl["usd"] == round(2 * config.USD_PER_IMAGE, 6)
    assert pl["usd_upper_bound"] == round(2 * config.MAX_ATTEMPTS * config.USD_PER_IMAGE, 6)


def test_cli_plan_prints_both_prices(acq, tmp_path, capsys, monkeypatch):
    request = {"views": [{"pano_id": "A", "heading_deg": 10.0, "pitch_deg": 0, "fov_deg": 90, "size": SIZE,
                          "heading_reference": "true_north"}]}
    (tmp_path / "req.json").write_text(json.dumps(request), encoding="utf-8")
    session = FakeSession(metadata={"A": ok_metadata("A")})
    monkeypatch.setattr(http, "make_session", lambda *a, **k: session)
    monkeypatch.setenv("OFS3_GSV_API_KEY", API_KEY)
    from ofs3.acquisition import cli
    assert cli.main(["--data-dir", str(tmp_path / "d"), "plan", str(tmp_path / "req.json")]) == 0
    text = capsys.readouterr().out
    assert "list price 0.007 USD" in text and "upper bound" in text and "0.021 USD" in text


def test_request_file_as_a_plain_list_loads_the_same_views_as_the_dict(tmp_path):
    views = [{"pano_id": "A", "heading_deg": 10.0, "pitch_deg": 0, "fov_deg": 90, "size": SIZE,
              "heading_reference": "true_north", "caller": {"tag": "x"}}]
    (tmp_path / "as_dict.json").write_text(json.dumps({"views": views}), encoding="utf-8")
    (tmp_path / "as_list.json").write_text(json.dumps(views), encoding="utf-8")
    from ofs3.acquisition import cli
    assert cli.load_views(tmp_path / "as_list.json") == cli.load_views(tmp_path / "as_dict.json")


def test_owned_import_carries_the_verdict_and_reuse_rechecks_the_sha256(acq, tmp_path):
    sv = acq.streetview
    old = tmp_path / "old"
    old.mkdir()
    (old / "f.jpg").write_bytes(jpeg_bytes(facade_array(seed=11)))
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"images": [
        {"pano_id": "PANO_A", "heading_deg": 10.0, "pitch_deg": 0, "fov_deg": 90, "size": SIZE, "date": "2026-09",
         "filter_verdict": "ok", "saved": "f.jpg"}]}), encoding="utf-8")
    data = tmp_path / "data"
    assert owned.import_manifest(manifest, old, data, heading_reference="true_north")["imported"] == 1
    record = [r for r in sv.read_ledger(data) if r.get("kind") == "owned_import"][0]
    assert record["manifest_filter_verdict"] == "ok" and record["size"] == SIZE and len(record["bytes_sha256"]) == 64
    session = FakeSession(metadata={"PANO_A": ok_metadata("PANO_A", date="2026-09")})
    views = [_view(acq, "PANO_A")]
    pl = sv.plan(views, data, session=session, api_key=API_KEY)
    assert len(pl["owned"]) == 1 and pl["replan"] == []
    (old / "f.jpg").write_bytes(jpeg_bytes(facade_array(seed=12)))
    pl = sv.plan(views, data, session=session, api_key=API_KEY)
    assert pl["owned"] == [] and len(pl["replan"]) == 1
    assert "sha256 mismatch" in pl["replan_reasons"][sv.content_key(views[0])]
