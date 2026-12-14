"""The map server as a process of its own (``live_map/daemon.py``) and the checks that go with it.
The server tests start a real detached process on a free port (``--no-browser``, a short idle
time), on a temporary map folder; no model, no frame, no network, no purchase, no real browser.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import REAL_SLEEP

from ofs3.live_map import daemon, inputs, observe
from ofs3.live_map import server as live_map


@pytest.fixture(autouse=True)
def own_inputs_file(monkeypatch, tmp_path):
    monkeypatch.setenv(inputs.ENV_VAR, str(tmp_path / "inputs" / "inputs.json"))


def wait_for(condition, seconds=40.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        REAL_SLEEP(0.1)
    return False


def get(port, path="/"):
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path, headers={"Host": "127.0.0.1:%d" % port})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body


def finished_run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "events.jsonl").write_text(json.dumps(dict(kind="settings", seq=1)) + "\n" + json.dumps(dict(kind="run_end", seq=2)) + "\n",
                                         encoding="utf-8")
    return folder


# ------------------------------------------------------------------------------------------------- the process itself
def test_the_server_is_started_detached_with_its_output_in_a_file_and_no_pipe(tmp_path, monkeypatch):
    seen = {}

    def fake_popen(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return SimpleNamespace(pid=1)
    monkeypatch.setattr(daemon.subprocess, "Popen", fake_popen)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    info = daemon.start(tmp_path / "m", owned="idx.json", data_dir="frames", browser=False, port=8791, idle_s=5, run_pid=77)
    assert info == dict(port=8791, reused=False)
    kw = seen["kw"]
    if os.name == "nt":
        assert kw["creationflags"] & subprocess.DETACHED_PROCESS and kw["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert kw["start_new_session"] is True
    assert kw["stdin"] == subprocess.DEVNULL and kw["stderr"] == subprocess.STDOUT
    assert kw["env"]["OPENBLAS_NUM_THREADS"] == "1" and kw["env"]["MKL_NUM_THREADS"] == "1"      # a server that computes nothing
    assert kw["env"]["OMP_NUM_THREADS"] == "4"                                                    # the caller's own value is kept
    marked = kw["env"][daemon.THREADS_SET_VAR].split(",")           # only the variables this call added
    assert "OPENBLAS_NUM_THREADS" in marked and "OMP_NUM_THREADS" not in marked
    assert kw["stdout"] not in (subprocess.PIPE, None) and Path(kw["stdout"].name) == tmp_path / "m" / daemon.LOG_FILE
    assert seen["cmd"][1:5] == ["-m", "ofs3.live_map", "daemon", "--out"] and "--no-browser" in seen["cmd"]
    assert seen["cmd"][seen["cmd"].index("--run-pid") + 1] == "77" and seen["cmd"][seen["cmd"].index("--owned") + 1] == "idx.json"
    assert seen["cmd"][seen["cmd"].index("--idle-s") + 1] == "5" and seen["cmd"][seen["cmd"].index("--data-dir") + 1] == "frames"


def test_the_idle_stop_is_a_constant_of_the_config_with_its_reason():
    from ofs3 import config
    assert config.LIVE_MAP_IDLE_STOP_S == 1800
    text = (Path(config.__file__)).read_text(encoding="utf-8")
    assert "LIVE_MAP_IDLE_STOP_S = 1800" in text and "Chosen by the project (30 min)" in text


def test_the_run_is_over_when_run_end_is_in_the_events_or_its_process_is_gone(tmp_path):
    assert daemon.run_ended(tmp_path) is False                                  # no events yet
    (tmp_path / "events.jsonl").write_text(json.dumps(dict(kind="settings")) + "\n", encoding="utf-8")
    assert daemon.run_ended(tmp_path) is False and daemon.run_ended(tmp_path, os.getpid()) is False
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert daemon.run_ended(tmp_path, child.pid) is True and daemon.pid_alive(child.pid) is False
    finished_run(tmp_path)
    assert daemon.run_ended(tmp_path) is True and daemon.run_ended(tmp_path, os.getpid()) is True


def test_a_real_server_outlives_the_run_is_reused_and_stops_by_itself_when_idle(tmp_path):
    map_dir = finished_run(tmp_path / "run_map")
    run = subprocess.Popen([sys.executable, "-c", "pass"])      # the run: it is gone before the server looks
    run.wait()
    info = daemon.start(map_dir, browser=False, idle_s=6, run_pid=run.pid)
    assert info["reused"] is False
    assert wait_for(lambda: daemon.alive(map_dir)), (map_dir / daemon.LOG_FILE).read_text(encoding="utf-8", errors="replace")
    state = daemon.read_state(map_dir)
    assert state["port"] == info["port"] and daemon.pid_alive(state["pid"]) and state["pid"] != os.getpid()
    status, body = get(state["port"])
    assert status == 200 and b"Live map" in body
    again = daemon.start(map_dir, browser=False, idle_s=6, run_pid=run.pid)       # the folder has a live server: no second one
    assert again == dict(port=state["port"], reused=True)
    assert wait_for(lambda: not daemon.pid_alive(state["pid"]), 60), "the server did not stop by itself after its idle time"
    assert daemon.read_state(map_dir) is None or not daemon.pid_alive(daemon.read_state(map_dir)["pid"])
    assert "idle for 6 s after the run; stopped" in (map_dir / daemon.LOG_FILE).read_text(encoding="utf-8", errors="replace")


def test_the_stop_command_ends_the_server_of_a_run(tmp_path, capsys):
    run_dir = tmp_path / "out"
    map_dir = finished_run(live_map.default_map_dir(run_dir))
    daemon.start(map_dir, browser=False, idle_s=600, run_pid=os.getpid())
    assert wait_for(lambda: daemon.alive(map_dir))
    pid = daemon.read_state(map_dir)["pid"]
    assert live_map.main(["show", "--run", str(run_dir), "--stop"]) == 0
    assert "stopped" in capsys.readouterr().out
    assert wait_for(lambda: not daemon.pid_alive(pid), 20) and daemon.read_state(map_dir) is None
    assert live_map.main(["show", "--run", str(run_dir), "--stop"]) == 0 and "not stopped" in capsys.readouterr().out


def test_a_server_started_for_a_busy_port_says_so_in_its_log_and_exits(tmp_path):
    import socket
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    try:
        busy = blocker.getsockname()[1]
        assert daemon.serve(tmp_path / "m", busy, browser=False) == 1
    finally:
        blocker.close()


def test_the_page_children_are_detached_with_their_output_in_a_file(tmp_path, monkeypatch):
    seen = []

    class Child:
        def __init__(self, cmd, **kw):
            seen.append(kw)
            kw["stdout"].write(b"run finished\n")
            kw["stdout"].flush()

        def poll(self):
            return 0

        def wait(self):
            return 0
    monkeypatch.setattr(live_map.subprocess, "Popen", Child)
    monkeypatch.setenv("OFS3_GSV_API_KEY", "test-key-not-real")
    launcher = live_map.Launcher(tmp_path, owned=tmp_path / "idx.json")
    launcher.start(dict(kind="points", targets="48.85,2.35"))
    kw = seen[0]
    if os.name == "nt":
        assert kw["creationflags"] & subprocess.DETACHED_PROCESS
    else:
        assert kw["start_new_session"] is True
    assert kw["stdout"] not in (subprocess.PIPE, None) and Path(kw["stdout"].name).name == "child_1.log"
    assert kw["stdin"] == subprocess.DEVNULL


# ------------------------------------------------------------------------------------------------------ environment
def test_importing_the_map_server_changes_no_environment_variable():
    env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}
    code = ("import os; before = dict(os.environ); import ofs3.live_map.server, ofs3.live_map.observe, ofs3.live_map.daemon; "
            "print(before == dict(os.environ), [k for k in os.environ if k.endswith('NUM_THREADS')])")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "True []", out.stdout + out.stderr


# ------------------------------------------------------------------------------------------------------ the saved file
def test_a_read_error_is_never_taken_for_an_empty_file(tmp_path, capsys, monkeypatch):
    file = tmp_path / "inputs.json"
    first = inputs.save(dict(kind="points", targets=["48.85,2.35"]), "page", file=file)
    before = file.read_bytes()
    real = Path.read_text

    def locked(self, *a, **k):
        if self == file:
            raise PermissionError("locked by an indexer")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", locked)
    assert inputs.save(dict(kind="points", targets=["1.0,2.0"]), "page", file=file) is None
    assert inputs.load(file) == []                                              # nothing listed, but nothing touched
    monkeypatch.setattr(Path, "read_text", real)
    assert file.read_bytes() == before and inputs.load(file)[0]["id"] == first["id"]
    text = capsys.readouterr().out
    assert "[FALLBACK ALERT] saved inputs:" in text and "cannot be read (PermissionError)" in text
    copies = [p for p in tmp_path.iterdir() if ".broken_" in p.name]
    assert len(copies) >= 1 and copies[0].read_bytes() == before


def test_two_processes_saving_together_both_end_up_in_the_file(tmp_path):
    file = tmp_path / "inputs.json"
    code = ("import sys; from ofs3.live_map import inputs\n"
            "for i in range(8): inputs.save(dict(kind='points', targets=['%s,%d.0,2.0' % (sys.argv[1], i)]), 'cli')\n")
    code = code.replace("'%s,%d.0,2.0' % (sys.argv[1], i)", "'4%s.%d,2.0' % (sys.argv[1], i)")
    env = dict(os.environ, **{inputs.ENV_VAR: str(file)})
    procs = [subprocess.Popen([sys.executable, "-c", code, str(k)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) for k in range(3)]
    outputs = [p.communicate(timeout=180)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), outputs
    assert len(inputs.load(file)) == 24, outputs
    assert sorted(p.name for p in tmp_path.iterdir()) == ["inputs.json"]       # no temporary file and no lock left


def test_each_write_has_its_own_temporary_name_and_a_lock_file(tmp_path, monkeypatch):
    file = tmp_path / "inputs.json"
    names, real = [], os.replace
    monkeypatch.setattr(inputs.os, "replace", lambda src, dst: (names.append(Path(src).name), real(src, dst))[1])
    inputs.save(dict(kind="points", targets=["48.85,2.35"]), "page", file=file)
    inputs.save(dict(kind="points", targets=["48.86,2.35"]), "page", file=file)
    assert len(set(names)) == 2 and all(n.startswith("inputs.json.%d." % os.getpid()) and n.endswith(".tmp") for n in names)


def test_a_fresh_lock_blocks_a_save_and_a_stale_lock_is_taken_over(tmp_path, capsys, monkeypatch):
    file = tmp_path / "inputs.json"
    lock = tmp_path / "inputs.json.lock"
    lock.write_text("", encoding="utf-8")
    monkeypatch.setattr(inputs, "LOCK_WAIT_S", 0.3)
    assert inputs.save(dict(kind="points", targets=["48.85,2.35"]), "page", file=file) is None
    assert not file.exists() and "held by another process" in capsys.readouterr().out and lock.exists()
    old = time.time() - inputs.LOCK_STALE_S - 5
    os.utime(lock, (old, old))
    assert inputs.save(dict(kind="points", targets=["48.85,2.35"]), "page", file=file) is not None
    assert file.exists() and not lock.exists()


def test_the_file_is_capped_and_the_dropped_entries_are_kept_aside(tmp_path, capsys, monkeypatch):
    file = tmp_path / "inputs.json"
    monkeypatch.setattr(inputs, "MAX_ENTRIES", 3)
    for i in range(5):
        inputs.save(dict(kind="points", targets=["4%d.0,2.0" % i]), "page", file=file)
    kept = json.loads(file.read_text(encoding="utf-8"))["entries"]
    assert [e["targets"] for e in kept] == [["42.0,2.0"], ["43.0,2.0"], ["44.0,2.0"]]
    dropped = [json.loads(line) for line in (tmp_path / "inputs.json.dropped").read_text(encoding="utf-8").splitlines()]
    assert [e["targets"] for e in dropped] == [["40.0,2.0"], ["41.0,2.0"]]
    assert capsys.readouterr().out.count("least recently used were moved to inputs.json.dropped") == 2


def test_pick_without_inputs_is_a_usage_error(monkeypatch, capsys):
    from ofs3.run import __main__ as cli
    ran = []
    monkeypatch.setattr(cli, "main", lambda argv, record=False: ran.append(argv) or 0)
    assert cli.cli(["--pick", "abc123", "--out", "o", "--", "1,2"]) == 2 and ran == []
    assert "--pick needs --inputs" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------------ the writer
def test_one_bad_case_end_payload_is_one_event_with_an_error_and_the_writer_goes_on(tmp_path, capsys):
    with observe.Observer(tmp_path, background=True, film=False) as obs:
        def bad():
            raise ValueError("half written run_record.json")
        obs.emit_lazy("case_end", "C1", bad)
        obs.emit_lazy("case_end", "C2", lambda: dict(grade="PA"))
        obs.emit("probe", "C3")
    events = live_map.all_events(tmp_path)
    kinds = [(e["kind"], e.get("case")) for e in events]
    assert kinds == [("settings", None), ("case_end", "C1"), ("case_end", "C2"), ("probe", "C3"), ("run_end", None)]
    assert events[1]["payload"] is None and events[1]["error"] == "ValueError" and events[2]["payload"] == dict(grade="PA")
    text = capsys.readouterr().out
    assert text.count("[FALLBACK ALERT] live map: the case_end payload of C1 could not be built (ValueError)") == 1
    assert not obs.disabled


# ------------------------------------------------------------------------------------------------------ the cost
def test_the_time_to_start_the_server_is_part_of_the_observer_cost(tmp_path, monkeypatch):
    from ofs3.run import batch
    monkeypatch.setattr(batch, "run_owned", lambda *a, **k: None)
    monkeypatch.setattr(daemon, "start", lambda map_dir, **kw: (REAL_SLEEP(0.1), dict(port=8799, reused=False))[1])
    observe.auto_map(["--owned", "i", "--out", str(tmp_path / "r")],
                     lambda a: batch.run_owned([], None, None, "c", "o") or 0, port=0)
    end = [e for e in live_map.all_events(tmp_path / "r_map") if e["kind"] == "run_end"][0]
    assert end["observer_cost_s"]["start_server"]["seconds"] >= 0.09 and end["observer_cost_s"]["start_server"]["calls"] == 1


def test_the_follow_line_and_the_run_line_carry_the_two_addresses():
    line = observe.map_line("http://ofs3.localhost:8765/", False, "http://127.0.0.1:8765/", keeps=True)
    assert "(also http://127.0.0.1:8765/)" in line and "frame film off (--map-film to turn it on)" in line
    assert line.endswith("the map keeps running after the run; it stops after 30 min idle")
    assert "keeps running" not in observe.map_line("http://x/", True) and "(also" not in observe.map_line("http://x/", True)


# ------------------------------------------------------------------------------------ the replay of a paid run and the idle stop
def _run_chain(launcher, seconds=10.0):
    """Wait for the replay child of a paid run to print its address, then join its reader (no thread outlives the test)."""
    deadline = time.monotonic() + seconds
    while launcher.info()["url"] is None and time.monotonic() < deadline:
        REAL_SLEEP(0.02)
    assert launcher.info()["url"] is not None, launcher.info()
    launcher._reader.join(seconds)
    assert not launcher._reader.is_alive()


def test_show_stops_by_itself_after_its_idle_time_and_a_real_one_is_not_left_running(tmp_path):
    from ofs3 import config
    map_dir = finished_run(tmp_path / "m")
    port = daemon.free_port(live_map.DEFAULT_PORT, live_map.PORT_TRIES)
    log = open(tmp_path / "show.log", "wb")
    try:
        proc = subprocess.Popen([sys.executable, "-m", "ofs3.live_map", "show", "--run", str(tmp_path / "run"), "--out", str(map_dir),
                                 "--port", str(port), "--no-browser", "--idle-s", "3"], cwd=str(live_map.PACKAGE_ROOT),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            assert wait_for(lambda: daemon.answers(port), 60), (tmp_path / "show.log").read_text(encoding="utf-8", errors="replace")
            status, _ = get(port)
            assert status == 200
            assert wait_for(lambda: proc.poll() is not None, 60), "show did not stop by itself after its idle time"
            assert proc.returncode == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    finally:
        log.close()
    assert "idle for 3 s; stopped" in (tmp_path / "show.log").read_text(encoding="utf-8", errors="replace")
    assert config.LIVE_MAP_IDLE_STOP_S == 1800 and daemon.answers(port) is False


def test_a_replay_that_exits_by_itself_after_its_address_is_not_a_failure(monkeypatch, tmp_path):
    from ofs3 import config
    started = []

    class Child:
        def __init__(self, cmd, **kw):
            started.append(cmd)
            kw["stdout"].write(b"live map at http://ofs3.localhost:8767/ (also http://127.0.0.1:8767/)\n" if "show" in cmd
                               else b"12 frames bought\n")
            kw["stdout"].flush()

        def poll(self):
            return 0

        def wait(self):
            return 0

        def terminate(self):
            pass
    monkeypatch.setattr(live_map.subprocess, "Popen", Child)
    monkeypatch.setenv("OFS3_GSV_API_KEY", "test-key-not-real")
    launcher = live_map.Launcher(tmp_path)
    answer = dict(ok=True, numbers=dict(lo=12, hi=15, usd_lo=0.084, usd_hi=0.105, survey=0, usd_survey=0.0))
    launcher.quote(dict(kind="points", targets=["48.85,2.35"]), answer)
    assert launcher.start(dict(token=answer["run_token"], confirm=True))["ok"]
    _run_chain(launcher)
    show = started[1]
    assert show[1:4] == ["-m", "ofs3.live_map", "show"] and show[show.index("--idle-s") + 1] == str(config.LIVE_MAP_IDLE_STOP_S)
    info = launcher.info()
    assert info["finished"] is True and info["error_code"] is None and info["url"] == "http://ofs3.localhost:8767/"
    assert not any("no map" in line for line in info["lines"]), info["lines"]


def test_follow_hands_its_map_to_the_daemon_on_the_same_port_and_frees_the_port(monkeypatch, tmp_path, capsys):
    import socket
    from ofs3.run import __main__ as run_main
    calls = []
    monkeypatch.setattr(run_main, "main", lambda argv, record=False: 0)
    monkeypatch.setattr(daemon, "start", lambda map_dir, **kw: calls.append((Path(map_dir), kw)) or dict(port=kw["port"], reused=False))
    t0 = time.monotonic()
    assert observe.follow(tmp_path / "f", ["--owned", "i", "--out", "o", "--", "1,2"], port=0, serve=True) == 0
    assert time.monotonic() - t0 < 30, "follow must not idle in this process after its run"
    assert len(calls) == 1
    map_dir, kw = calls[0]
    assert map_dir == tmp_path / "f" and kw["port"] > 0 and kw["browser"] is False
    out = capsys.readouterr().out
    assert "http://%s:%d/" % (live_map.LOCAL_NAME, kw["port"]) in out and "process of its own" in out
    probe = socket.socket()
    try:
        probe.bind(("127.0.0.1", kw["port"]))
    finally:
        probe.close()


def test_follow_says_so_when_the_daemon_cannot_start(monkeypatch, tmp_path, capsys):
    from ofs3.run import __main__ as run_main
    monkeypatch.setattr(run_main, "main", lambda argv, record=False: 3)

    def refuse(map_dir, **kw):
        raise OSError("no process")
    monkeypatch.setattr(daemon, "start", refuse)
    assert observe.follow(tmp_path / "f", ["--owned", "i", "--out", "o", "--", "1,2"], port=0, serve=True) == 3
    assert "[FALLBACK ALERT] live map: the map could not be handed" in capsys.readouterr().out


def test_a_new_run_stops_the_map_process_the_previous_run_left(monkeypatch, tmp_path):
    stopped = []
    monkeypatch.setattr(daemon, "stop", lambda map_dir: stopped.append(Path(map_dir)) or True)
    launcher = live_map.Launcher(tmp_path)
    first = launcher._fresh()
    second = launcher._fresh()
    assert len(stopped) == 2 and stopped[0] == tmp_path.resolve() / "runs" / "map" and stopped[1] == first / "map" and second.name


@pytest.mark.skipif(not shutil.which("node"), reason="node not on the path")
def test_the_header_says_live_while_the_run_goes_and_replay_only_for_a_replay(tmp_path):
    page = live_map.page_text()
    block = page.split("// BEGIN pure")[1].split("// END pure")[0]
    script = tmp_path / "m.js"
    script.write_text(block + "\nconst r = [[false, false, false], [false, false, true], [false, true, true], [true, false, true],"
                      " [true, true, true]].map(a => modeLabel(...a));\nconsole.log(JSON.stringify(r));\n", encoding="utf-8")
    done = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == ["Live run", "Run ended", "Run ended", "Replay of a finished run",
                                       "Replay of a finished run, ended"]
    assert "modeLabel(REPLAY, st.ended, RUN_ENDED)" in page and "REPLAY = RUN_ENDED;" in page
    assert "$('mode').textContent = 'Replay of a finished run'" not in page


def test_a_run_started_from_the_page_does_not_inherit_the_servers_one_thread_limit(tmp_path, monkeypatch):
    seen = []

    class Child:
        def __init__(self, cmd, **kw):
            seen.append(kw["env"])
            kw["stdout"].write(b"live map at http://ofs3.localhost:8766/, following the run\nrun finished\n")
            kw["stdout"].flush()

        def poll(self):
            return 0

        def wait(self):
            return 0
    monkeypatch.setattr(live_map.subprocess, "Popen", Child)
    monkeypatch.setenv("OFS3_GSV_API_KEY", "test-key-not-real")
    monkeypatch.setenv(daemon.THREADS_SET_VAR, "OPENBLAS_NUM_THREADS,MKL_NUM_THREADS")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    launcher = live_map.Launcher(tmp_path, owned=tmp_path / "idx.json")
    assert launcher.start(dict(kind="points", targets="48.85,2.35"))["ok"]
    env = seen[0]
    assert "OPENBLAS_NUM_THREADS" not in env and "MKL_NUM_THREADS" not in env and daemon.THREADS_SET_VAR not in env
    assert env["OMP_NUM_THREADS"] == "4"
    launcher._reader.join(10)
