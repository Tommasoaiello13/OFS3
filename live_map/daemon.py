"""The map server as a process of its own, detached from the run that starts it.

``ofs3.run`` writes the events of the map (``observe.py``) and starts this server once, when the run first calls ``run_owned``
or ``run_paid``. The run never serves, never waits for the server and never sleeps for it: at its end it drains its writer
and exits with its own code. The server goes on serving after the run, and stops by itself when the run has ended and no
HTTP request has come for ``config.LIVE_MAP_IDLE_STOP_S`` seconds, or on ``ofs3-map --stop --run OUT``.

Detached means: Windows ``CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS`` (no console, so a Ctrl+C of the run's console or the
end of the run never reaches it), POSIX ``start_new_session=True``; stdin is null and stdout and stderr go to ``server.log`` in
the map folder (no pipe: a pipe would break when the run exits). The folder holds ``server.json`` (``pid``, ``port``) while a
server is alive; a second start for the same folder finds it, checks that the pid lives and the port answers, and reuses it.
``stop`` signals the pid only after checking that it is this server (creation time recorded in ``server.json``, else command line).
"""
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from .. import config

STATE_FILE = "server.json"
LOG_FILE = "server.log"
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
THREADS_SET_VAR = "OFS3_MAP_THREADS_SET"             # names of the thread variables ``start`` added to the server's environment
POLL_S = 1.0                        # how often the server looks at the clock, ours
TAIL_BYTES = 64 * 1024              # how much of the end of events.jsonl is read to find ``run_end``, ours


def detached_kwargs():
    """The ``subprocess.Popen`` arguments that start a child in its own process group and session, with no console."""
    if os.name == "nt":
        return dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS)
    return dict(start_new_session=True)


def pid_alive(pid):
    """True when a process with this pid is running."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _creation_time(pid):
    """Creation time of the process (seconds since the epoch) or ``None`` when it cannot be read. It is read with psutil when
    that is installed, else through ``GetProcessTimes`` on Windows; on other systems without psutil it is ``None``."""
    try:
        import psutil
        return float(psutil.Process(int(pid)).create_time())
    except ImportError:
        pass
    except Exception:
        return None
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)           # its own function objects: pid_alive keeps the defaults
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    handle = kernel32.OpenProcess(0x1000, False, int(pid))              # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        created, ended, kernel, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(ended), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return ((created.dwHighDateTime << 32) | created.dwLowDateTime) / 1e7 - 11644473600.0     # FILETIME: 100 ns since 1601-01-01
    finally:
        kernel32.CloseHandle(handle)


def _command_line(pid):
    """Command line of the process as a list, or ``None`` when it cannot be read (psutil, else ``/proc`` on Linux)."""
    try:
        import psutil
        return list(psutil.Process(int(pid)).cmdline())
    except ImportError:
        pass
    except Exception:
        return None
    try:
        return [part for part in Path("/proc/%d/cmdline" % int(pid)).read_bytes().decode("utf-8", errors="replace").split("\0") if part]
    except OSError:
        return None


def is_map_server(state):
    """``(ok, why)``: whether the pid of ``state`` is the map server this module started. A pid in a state file can outlive its
    server and be given to another process, which must never be stopped. With ``create_time`` in the state file (written by
    the server itself) a matching creation time is enough; without it (an older state file) or when it differs, the command line
    must be that of ``python -m ofs3.live_map daemon``. ``ok`` is False when that check fails or cannot be made."""
    pid, recorded = state["pid"], state.get("create_time")
    if recorded is not None:
        actual = _creation_time(pid)
        if actual is not None:
            if abs(actual - float(recorded)) < 1.0:
                return True, "creation time matches"
            # A step of the wall clock moves the creation time psutil reports on Linux: a mismatch alone is not proof that
            # the pid was reused, so the command line decides.
    cmd = _command_line(pid)
    if cmd is None:
        print("[FALLBACK ALERT] live map: pid %s cannot be checked (no creation time or command line available; install psutil); "
              "it is not stopped" % pid, flush=True)
        return False, "pid %s cannot be checked" % pid
    if "ofs3.live_map" in cmd and "daemon" in cmd:
        return True, "command line matches"
    # Only the executable name is reported: the arguments of another process can carry secrets and the reason goes to server.log.
    return False, "pid %s is not the live map server (executable: %s)" % (pid, os.path.basename(cmd[0]) if cmd else "unknown")


def read_state(map_dir):
    """``dict(pid, port, ...)`` of the server of ``map_dir``, or ``None`` when the folder has no readable state file."""
    try:
        state = json.loads((Path(map_dir) / STATE_FILE).read_text(encoding="utf-8"))
        return state if isinstance(state, dict) and "pid" in state and "port" in state else None
    except (OSError, ValueError):
        return None


def answers(port, timeout=2.0):
    """True when the server on ``port`` answers a request for its page."""
    try:
        conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
        try:
            conn.request("GET", "/", headers={"Host": "127.0.0.1:%d" % int(port)})
            return conn.getresponse().status == 200
        finally:
            conn.close()
    except (OSError, ValueError):
        return False


def alive(map_dir):
    """The state of the server of ``map_dir`` when it is alive (its pid runs and its port answers), else ``None``."""
    state = read_state(map_dir)
    if state and pid_alive(state["pid"]) and answers(state["port"]):
        return state
    return None


def free_port(first, tries):
    """The first port from ``first`` that can be bound on 127.0.0.1, or ``None``. It is only a probe: the server binds it
    itself a moment later, and says so in ``server.log`` if it cannot."""
    for port in range(first, first + tries):
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind(("127.0.0.1", port))
            return port
        except OSError:
            continue
        finally:
            probe.close()
    return None


def start(map_dir, owned=None, data_dir=None, browser=True, port=None, idle_s=None, run_pid=None):
    """Start the server of ``map_dir`` in its own process, or reuse the one that is alive for the folder. Returns at once, the
    caller does not wait for the server: ``dict(port=..., reused=...)``. Raises ``OSError`` when no port is free or the process
    cannot be started. ``run_pid``: the run the map follows (default: this process); the server counts the run as ended when
    ``events.jsonl`` holds ``run_end`` or that process is gone."""
    from . import server
    map_dir = Path(map_dir)
    map_dir.mkdir(parents=True, exist_ok=True)
    state = alive(map_dir)
    if state:
        return dict(port=int(state["port"]), reused=True)
    port = port or free_port(server.DEFAULT_PORT, server.PORT_TRIES)
    if port is None:
        raise OSError("no free port from %d" % server.DEFAULT_PORT)
    cmd = [sys.executable, "-m", "ofs3.live_map", "daemon", "--out", str(map_dir), "--port", str(port),
           "--run-pid", str(os.getpid() if run_pid is None else run_pid)]
    if owned:
        cmd += ["--owned", str(owned)]
    if data_dir:
        cmd += ["--data-dir", str(data_dir)]
    if idle_s is not None:
        cmd += ["--idle-s", str(idle_s)]
    if not browser:
        cmd.append("--no-browser")
    # The server only serves files and never computes, but numpy sizes one buffer per core when it is imported
    # (measured on this machine: 628 MB private for the import alone, 25 MB with one thread). One thread each unless the caller's
    # environment already says otherwise.
    env = dict(os.environ)
    set_here = [name for name in THREAD_VARS if name not in env]
    for name in set_here:
        env[name] = "1"
    env[THREADS_SET_VAR] = ",".join(set_here)          # the runs this server starts for the page (Launcher._spawn) get the old values back
    log = open(map_dir / LOG_FILE, "ab")
    try:
        subprocess.Popen(cmd, cwd=str(server.PACKAGE_ROOT), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         close_fds=True, env=env, **detached_kwargs())
    finally:
        log.close()
    return dict(port=port, reused=False)


def stop(map_dir):
    """Stop the server of ``map_dir``. True when one was running and was asked to end."""
    state = read_state(map_dir)
    if not state or not pid_alive(state["pid"]):
        return False
    ours, why = is_map_server(state)
    if not ours:
        print("live map: state file of %s is stale, nothing stopped (%s)" % (map_dir, why), flush=True)
        return False
    os.kill(int(state["pid"]), signal.SIGTERM)         # Windows: TerminateProcess
    try:
        (Path(map_dir) / STATE_FILE).unlink()
    except OSError:
        pass
    return True


def run_ended(map_dir, run_pid=None):
    """True when the run the map follows is over: ``events.jsonl`` holds ``run_end`` in its last ``TAIL_BYTES``, or the run
    process is gone."""
    if run_pid is not None and not pid_alive(run_pid):
        return True
    try:
        with open(Path(map_dir) / "events.jsonl", "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - TAIL_BYTES))
            tail = f.read().decode("utf-8", errors="ignore")
    except OSError:
        return False
    for line in reversed(tail.splitlines()):
        try:
            if json.loads(line).get("kind") == "run_end":
                return True
        except ValueError:
            continue
    return False


def track_requests(srv):
    """Make ``srv`` note the time of every request it accepts; returns the one item list that holds the last time
    (``time.monotonic()``, the creation of the server until the first request)."""
    last = [time.monotonic()]
    process_request = srv.process_request

    def counted(request, client_address):
        last[0] = time.monotonic()
        process_request(request, client_address)
    srv.process_request = counted
    return last


def serve(map_dir, port, owned=None, data_dir=None, browser=True, idle_s=None, run_pid=None):
    """The body of the server process: serve ``map_dir`` on ``port`` (that one only), write ``server.json``, open the browser
    once, and return when the map has been idle for ``idle_s`` seconds after the run ended. A run started from the page
    (``Launcher``) counts as activity. Returns 0, or 1 when the port cannot be bound."""
    from . import server
    idle_s = config.LIVE_MAP_IDLE_STOP_S if idle_s is None else idle_s
    map_dir = Path(map_dir)
    try:
        srv = server.make_server(map_dir, port, tries=1, owned=owned, data_dir=data_dir, use_inputs=True)
    except OSError as exc:
        print("[FALLBACK ALERT] live map: server not started (%s)" % type(exc).__name__, flush=True)
        return 1
    last = track_requests(srv)
    state = map_dir / STATE_FILE
    tmp = map_dir / (STATE_FILE + ".%d" % os.getpid())
    tmp.write_text(json.dumps(dict(pid=os.getpid(), port=srv.server_address[1], started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                      create_time=_creation_time(os.getpid()))),
                   encoding="utf-8")
    os.replace(tmp, state)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://%s:%d/" % (server.LOCAL_NAME, srv.server_address[1])
    print("live map at %s (also http://127.0.0.1:%d/), folder %s" % (url, srv.server_address[1], map_dir.resolve()), flush=True)
    if browser:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception as exc:
            print("[FALLBACK ALERT] live map: browser not opened (%s); open %s" % (type(exc).__name__, url), flush=True)
    ended_at = None
    try:
        while True:
            time.sleep(POLL_S)
            if ended_at is None and run_ended(map_dir, run_pid):
                ended_at = time.monotonic()
            if srv.launcher.running():
                last[0] = time.monotonic()
            if ended_at is not None and time.monotonic() - max(last[0], ended_at) > idle_s:
                print("live map: idle for %g s after the run; stopped" % idle_s, flush=True)
                return 0
    except KeyboardInterrupt:
        return 0
    finally:
        srv.shutdown()
        srv.server_close()
        current = read_state(map_dir)
        if current and current.get("pid") == os.getpid():
            try:
                state.unlink()
            except OSError:
                pass
