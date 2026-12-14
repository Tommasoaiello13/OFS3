"""``daemon.stop`` signals a pid only when it is the map server this module started (not a process that reused the pid)."""
import json
import subprocess
import sys
import time

import pytest
from conftest import REAL_SLEEP

from ofs3.live_map import daemon, inputs


@pytest.fixture(autouse=True)
def own_inputs_file(monkeypatch, tmp_path):
    monkeypatch.setenv(inputs.ENV_VAR, str(tmp_path / "inputs" / "inputs.json"))


@pytest.fixture
def child():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield proc
    if proc.poll() is None:
        proc.terminate()
    proc.wait(timeout=20)


def lookalike(*words):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *words])
    return proc


def write_state(map_dir, **fields):
    map_dir.mkdir(parents=True, exist_ok=True)
    (map_dir / daemon.STATE_FILE).write_text(json.dumps(dict(port=1, **fields)), encoding="utf-8")


def test_a_live_process_that_is_not_the_server_is_not_stopped(tmp_path, child, capsys):
    write_state(tmp_path, pid=child.pid)
    assert daemon.stop(tmp_path) is False
    assert child.poll() is None and (tmp_path / daemon.STATE_FILE).exists()
    assert "stale" in capsys.readouterr().out


def test_a_reused_pid_with_another_creation_time_is_not_stopped(tmp_path, child):
    created = daemon._creation_time(child.pid)
    if created is None:
        pytest.skip("no way to read the creation time here")
    write_state(tmp_path, pid=child.pid, create_time=created - 3600)
    assert daemon.stop(tmp_path) is False
    assert child.poll() is None


def test_a_creation_time_mismatch_with_the_server_command_line_is_still_stopped(tmp_path):
    pytest.importorskip("psutil")
    proc = lookalike("ofs3.live_map", "daemon")
    try:
        created = daemon._creation_time(proc.pid)
        write_state(tmp_path, pid=proc.pid, create_time=created - 3600)
        assert daemon.is_map_server(daemon.read_state(tmp_path)) == (True, "command line matches")
        assert daemon.stop(tmp_path) is True
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=20)


def test_the_refusal_reason_does_not_carry_the_arguments_of_the_other_process(tmp_path):
    pytest.importorskip("psutil")
    proc = lookalike("--token=SECRET123")
    try:
        write_state(tmp_path, pid=proc.pid)
        ok, why = daemon.is_map_server(daemon.read_state(tmp_path))
        assert ok is False and "SECRET123" not in why and "time.sleep" not in why and "executable" in why
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def test_the_server_with_its_recorded_creation_time_is_stopped(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        created = daemon._creation_time(proc.pid)
        if created is None:
            pytest.skip("no way to read the creation time here")
        write_state(tmp_path, pid=proc.pid, create_time=created)
        assert daemon.stop(tmp_path) is True
        proc.wait(timeout=20)
        assert not (tmp_path / daemon.STATE_FILE).exists()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=20)


def test_an_older_state_file_without_creation_time_is_checked_by_command_line(tmp_path):
    pytest.importorskip("psutil")
    proc = lookalike("ofs3.live_map", "daemon")
    try:
        write_state(tmp_path, pid=proc.pid)
        assert daemon.stop(tmp_path) is True
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=20)


def test_a_check_that_cannot_be_made_prints_a_fallback_alert_and_stops_nothing(tmp_path, child, monkeypatch, capsys):
    monkeypatch.setattr(daemon, "_creation_time", lambda pid: None)
    monkeypatch.setattr(daemon, "_command_line", lambda pid: None)
    write_state(tmp_path, pid=child.pid, create_time=1.0)
    assert daemon.stop(tmp_path) is False
    assert child.poll() is None
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


def test_a_real_server_records_its_creation_time_and_is_stopped_through_it(tmp_path):
    map_dir = tmp_path / "map"
    map_dir.mkdir()
    (map_dir / "events.jsonl").write_text(json.dumps(dict(kind="run_end", seq=1)) + "\n", encoding="utf-8")
    daemon.start(map_dir, browser=False, idle_s=600, run_pid=None)
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and not daemon.alive(map_dir):
        REAL_SLEEP(0.1)
    state = daemon.read_state(map_dir)
    assert state is not None, (map_dir / daemon.LOG_FILE).read_text(encoding="utf-8", errors="replace")
    try:
        if daemon._creation_time(state["pid"]) is not None:
            assert state.get("create_time") is not None
            assert abs(state["create_time"] - daemon._creation_time(state["pid"])) < 1.0
        assert daemon.stop(map_dir) is True
    finally:
        if daemon.pid_alive(state["pid"]):
            daemon.os.kill(int(state["pid"]), daemon.signal.SIGTERM)
