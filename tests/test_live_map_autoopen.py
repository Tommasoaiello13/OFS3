"""The live map that opens with every run (``live_map/observe.py`` ``auto_map``, ``run/__main__.py`` ``cli``) and the observer
that never fails a run. Fake ``main`` functions and fake attributes only: no model, no frame, no network, no purchase, and no
real browser (``webbrowser.open`` is replaced). Saved inputs go to a temporary file.
"""
import http.client
import json
import re
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import REAL_SLEEP

from ofs3.live_map import inputs, observe
from ofs3.live_map import server as live_map


@pytest.fixture(autouse=True)
def own_inputs_file(monkeypatch, tmp_path):
    monkeypatch.setenv(inputs.ENV_VAR, str(tmp_path / "inputs" / "inputs.json"))


@pytest.fixture(autouse=True)
def no_real_run(monkeypatch):
    """``run_owned`` and ``run_paid`` do nothing here: the tests that need the run to start call them through ``begins``."""
    from ofs3.run import batch
    monkeypatch.setattr(batch, "run_owned", lambda *a, **k: None)
    monkeypatch.setattr(batch, "run_paid", lambda *a, **k: None)


def begins(main):
    """A fake ``main`` that, like the real one after its command line and key have passed, starts the run first."""
    def run(argv):
        from ofs3.run import batch
        batch.run_owned([], None, None, "cache", "out")
        return main(argv)
    return run


@pytest.fixture
def browser(monkeypatch):
    """No server process is started: ``daemon.start`` records its arguments (the map folder, the frames, whether the server
    opens the browser) and answers a port. The real process is tested in ``tests/test_live_map_daemon.py``."""
    from ofs3.live_map import daemon
    calls = []

    def fake(map_dir, **kw):
        calls.append(dict(kw, map_dir=Path(map_dir)))
        return dict(port=kw.get("port") or 8799, reused=False)
    monkeypatch.setattr(daemon, "start", fake)
    return calls


def port_of(text):
    return int(re.search(r"live map at http://\S+:(\d+)/", text).group(1))


def get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


# ------------------------------------------------------------------------------------------------------ run options
def test_run_options_read_the_few_flags_the_map_needs_and_never_the_targets():
    o = observe.run_options(["--owned", "idx.json", "--out", "o", "--workers", "4", "--", "--buy", "1,2"])
    assert o.owned == "idx.json" and o.out == "o" and o.buy is False and o.data_dir is None
    o = observe.run_options(["street", "--owned-data", "D", "--out=o", "--from=1,2"])
    assert o.owned_data == "D" and o.out == "o" and o.owned is None
    assert observe.run_options(["--out"]) is None


def test_the_map_folder_is_next_to_the_output_and_never_reuses_a_map_that_has_events(tmp_path):
    out = tmp_path / "run"
    first = observe.fresh_map_dir(out)
    assert first == tmp_path / "run_map"
    first.mkdir()
    (first / "events.jsonl").write_text("", encoding="utf-8")
    assert observe.fresh_map_dir(out) == first                          # an empty file is no map yet
    (first / "events.jsonl").write_text('{"kind": "run_end"}\n', encoding="utf-8")
    assert observe.fresh_map_dir(out) == tmp_path / "run_map_2"
    (tmp_path / "run_map_2").mkdir()
    (tmp_path / "run_map_2" / "events.jsonl").write_text("x\n", encoding="utf-8")
    assert observe.fresh_map_dir(out) == tmp_path / "run_map_3"


# ----------------------------------------------------------------------------------------------------------- auto map
def test_a_composing_run_starts_its_map_server_once_never_serves_and_leaves_the_result_alone(tmp_path, capsys, monkeypatch, browser):
    from ofs3.run import batch
    out = tmp_path / "run"
    argv = ["--owned", str(tmp_path / "idx.json"), "--out", str(out), "--workers", "3", "--", "48.85,2.35"]
    during = {}
    slept = []
    monkeypatch.setattr(time, "sleep", lambda s: slept.append(s))

    def main(a):
        during["text"] = capsys.readouterr().out
        during["patched"] = batch.run_owned is not during.get("original")
        during["argv"] = list(a)
        return 7
    original = batch.run_owned
    during["original"] = original
    assert observe.auto_map(argv, begins(main), port=0) == 7
    assert during["argv"] == argv                                       # no flag added, the user's --workers kept
    assert during["patched"] and batch.run_owned is original            # the observer restored the package
    assert len(browser) == 1 and browser[0]["map_dir"] == tmp_path / "run_map" and browser[0]["browser"] is True
    assert "live map at http://ofs3.localhost:" in during["text"] and "(also http://127.0.0.1:" in during["text"]
    assert "the map keeps running after the run; it stops after 30 min idle" in during["text"]
    text = capsys.readouterr().out
    assert "keeps running" in text and "ofs3-map --run %s" % out in text and "ofs3-map --stop --run %s" % out in text
    assert "Ctrl+C" not in text and slept == []                          # the run never sleeps for the map
    events = [json.loads(line) for line in (tmp_path / "run_map" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["kind"] for e in events] == ["settings", "run_end"] and events[0]["film"] is False
    assert not hasattr(observe, "_interactive") and not hasattr(observe, "_answers")


def test_a_console_attached_script_is_never_held_back_by_the_map(tmp_path, capsys, monkeypatch, browser):
    """Regression: with stdin and stdout both terminals the run's process used to keep serving until Ctrl+C."""
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("sys.stdout", SimpleNamespace(isatty=lambda: True, write=lambda s: len(s), flush=lambda: None))
    t0 = time.perf_counter()
    assert observe.auto_map(["--owned", "i", "--out", str(tmp_path / "r")], begins(lambda a: 9), port=0) == 9
    assert time.perf_counter() - t0 < 5


def test_the_server_gets_the_frames_of_the_run_so_the_run_button_works_on_them(tmp_path, browser):
    observe.auto_map(["--owned", "idx.json", "--data-dir", "frames", "--out", str(tmp_path / "a")], begins(lambda a: 0), port=0)
    observe.auto_map(["street", "--owned-data", "street_frames", "--out", str(tmp_path / "b")], begins(lambda a: 0), port=0)
    assert (browser[0]["owned"], browser[0]["data_dir"]) == ("idx.json", "frames")
    assert (browser[1]["owned"], browser[1]["data_dir"]) == (None, "street_frames")


def test_a_purchase_run_is_observed_too_and_a_survey_or_a_usage_error_is_not(tmp_path, capsys, browser):
    calls = []
    argv = ["--buy", "--cap-frames", "9", "--data-dir", "d", "--out", str(tmp_path / "paid"), "--", "1,2"]
    assert observe.auto_map(argv, begins(lambda a: calls.append(a) or 0), port=0) == 0
    assert (tmp_path / "paid_map" / "events.jsonl").is_file() and len(browser) == 1
    for plain in (["--out", str(tmp_path / "survey"), "--", "1,2"], ["--owned", "idx.json"], ["--out"]):
        assert observe.auto_map(plain, lambda a: calls.append(a) or 0, port=0) == 0
    assert not (tmp_path / "survey_map").exists() and len(browser) == 1 and len(calls) == 4


def test_a_second_run_into_the_same_folder_gets_its_own_map_and_says_how_to_show_it(tmp_path, capsys, browser):
    argv = ["--owned", "i", "--out", str(tmp_path / "r")]
    observe.auto_map(argv, begins(lambda a: 0), port=0)
    capsys.readouterr()
    observe.auto_map(argv, begins(lambda a: 0), port=0)
    text = capsys.readouterr().out
    assert (tmp_path / "r_map_2" / "events.jsonl").is_file() and "--out %s" % (tmp_path / "r_map_2") in text


def test_no_server_process_is_a_fallback_alert_and_the_run_goes_on(tmp_path, capsys, monkeypatch, browser):
    from ofs3.live_map import daemon
    monkeypatch.setattr(daemon, "start", lambda *a, **k: (_ for _ in ()).throw(OSError("no process")))
    assert observe.auto_map(["--owned", "i", "--out", str(tmp_path / "r")], begins(lambda a: 3), port=0) == 3
    text = capsys.readouterr().out
    assert "[FALLBACK ALERT] live map: server not started (OSError)" in text and "keeps running" not in text
    assert (tmp_path / "r_map" / "events.jsonl").is_file()


def test_an_observer_that_cannot_start_leaves_the_package_as_it_was(tmp_path, capsys, monkeypatch, browser):
    from ofs3.run import batch, decisions, select
    before = [batch.run_owned, select.choose, decisions.write]
    count = []
    real = observe.Observer._patch

    def third_fails(self, owner, name, make):
        count.append(name)
        if len(count) == 3:
            raise RuntimeError("cannot patch")
        real(self, owner, name, make)
    monkeypatch.setattr(observe.Observer, "_patch", third_fails)
    assert observe.auto_map(["--owned", "i", "--out", str(tmp_path / "r")], lambda a: 5, port=0) == 5
    assert "[FALLBACK ALERT] live map: observer not started (RuntimeError)" in capsys.readouterr().out
    assert [batch.run_owned, select.choose, decisions.write] == before and browser == []


def test_every_child_the_map_starts_carries_no_map_flag_and_the_shown_command_does_not(tmp_path):
    flag = "--no-map"
    out = tmp_path / "m"
    lists = [live_map.estimate_argv(["1,2"], out), live_map.street_argv("1,2", "1,3", "left", out),
             live_map.street_argv("1,2", "1,3", "left", out, 80), live_map.area_argv("Rue X", 200, out),
             live_map.paid_argv(dict(kind="street", cap=9, a="1,2", b="1,3", side="left"), out / "run", out / "f"),
             live_map.paid_argv(dict(kind="points", cap=9, targets=["1,2", "--x"]), out / "run", out / "f")]
    for argv in lists:
        assert argv.count(flag) == 1 and argv.count("--no-save") == 1, argv
        if "--" in argv:
            assert argv.index(flag) < argv.index("--")                     # a target is never read as the flag
    assert flag not in live_map._shown(lists[0]) and flag not in live_map._shown(lists[3])
    assert live_map._shown(lists[1]).startswith("python -m ofs3.run street --from=1,2 --to=1,3 --side left --out ")


def test_follow_tells_the_run_not_to_open_a_second_map(tmp_path, monkeypatch):
    from ofs3.run import __main__ as run_main
    got = []
    monkeypatch.setattr(run_main, "main", lambda argv, record=False: got.append(list(argv)) or 0)
    assert observe.follow(tmp_path / "a", ["--owned", "i", "--out", "o", "--", "1,2"], serve=False) == 0
    assert observe.follow(tmp_path / "b", ["street", "--owned-data", "D", "--out", "o"], serve=False) == 0
    assert got[0] == ["--owned", "i", "--out", "o", "--workers", "1", "--no-map", "--", "1,2"]
    assert got[1] == ["street", "--owned-data", "D", "--out", "o", "--workers", "1", "--no-map"]


def test_cli_opens_the_map_by_default_and_no_map_turns_it_off(monkeypatch):
    from ofs3.run import __main__ as cli
    mapped, plain = [], []
    monkeypatch.setattr(observe, "auto_map", lambda argv, main, film=False: mapped.append(list(argv)) or 0)
    monkeypatch.setattr(cli, "main", lambda argv, record=False, saved=None: plain.append((list(argv), record)) or 0)
    assert cli.cli(["--owned", "i", "--out", "o", "--", "1,2"]) == 0
    assert mapped == [["--owned", "i", "--out", "o", "--", "1,2"]] and plain == []
    assert cli.cli(["--owned", "i", "--no-map", "--out", "o", "--", "1,2"]) == 0
    assert mapped[1:] == [] and plain == [(["--owned", "i", "--out", "o", "--", "1,2"], True)]
    assert cli.cli(["--out", "o", "--", "--no-map"]) == 0                # after the double dash it is a target
    assert mapped[-1] == ["--out", "o", "--", "--no-map"] and len(plain) == 1


def test_main_ignores_the_flag_so_every_entry_point_accepts_it(monkeypatch):
    from ofs3.run import __main__ as cli
    assert cli.split_flags(["--no-map", "--out", "o", "--", "--no-map"]) == (["--out", "o", "--", "--no-map"], {"--no-map"})
    assert cli.split_flags(["--out", "o", "--", "--no-map"]) == (["--out", "o", "--", "--no-map"], set())
    seen = []
    from ofs3.run import street
    monkeypatch.setattr(street, "main", lambda argv: seen.append(list(argv)) or 0)
    assert cli.main(["street", "--no-map", "--side", "left"]) == 0 and seen == [["--side", "left"]]


# ------------------------------------------------------------------------------------------------------ the observer
def fake_run_environment(monkeypatch):
    from ofs3.run import batch, select
    from ofs3.run.decisions import note as real_note
    seen = {}

    def fake_choose(lookup, target, log, owned=()):
        seen["answer"] = lookup(target[0], target[1], 4.0)
        batch.note(log, "main station", "pano1", "fake")
        return SimpleNamespace(status="OK", pool=[dict(pano_id="pano1", s_m=0.0, d_m=12.0, lat=1.0, lon=2.0)],
                               stations={"main": dict(pano_id="pano1")})

    def fake_run_owned(targets, lookup, *a, **k):
        for t in targets:
            t.choice = select.choose(lookup, t.point, t.log)
        return "table"
    monkeypatch.setattr(select, "choose", fake_choose)
    monkeypatch.setattr(batch, "run_owned", fake_run_owned)
    monkeypatch.setattr(batch, "note", real_note)
    return batch, seen


def test_a_failing_observer_changes_nothing_in_the_run_and_alerts_once(tmp_path, capsys, monkeypatch):
    batch, seen = fake_run_environment(monkeypatch)
    answer = dict(status="OK", pano_id="pano1", lat=48.5, lon=2.5)
    t = batch.Target("C1", (48.0, 2.0))
    with observe.Observer(tmp_path) as obs:
        def emit(kind, case=None, **fields):
            raise OSError("disk full")
        monkeypatch.setattr(obs, "emit", emit)
        assert batch.run_owned([t], lambda la, lo, r: dict(answer)) == "table"
        assert obs.disabled
        assert batch.run_owned([batch.Target("C2", (48.1, 2.1))], lambda la, lo, r: dict(answer)) == "table"
    assert seen["answer"] == answer and t.choice.status == "OK" and t.log[-1]["step"] == "main station"
    text = capsys.readouterr().out
    assert text.count("[FALLBACK ALERT] live map:") == 1 and "run_owned: OSError" in text


class BadCase(dict):
    def get(self, *a):
        raise ZeroDivisionError("x")


@pytest.mark.parametrize("method", ["_after_query", "_after_choose", "_after_note", "_after_tiles", "_after_read",
                                    "_begin_pass", "_after_stage", "_after_merge", "_after_write", "_before_run",
                                    "_settings", "_run_end"])
def test_every_piece_of_the_observers_own_code_is_guarded(tmp_path, capsys, monkeypatch, method):
    obs = observe.Observer(tmp_path)
    boom = lambda *a, **k: (_ for _ in ()).throw(ZeroDivisionError("x"))     # noqa: E731
    monkeypatch.setattr(obs, "emit", boom)
    monkeypatch.setattr(obs, "_film", boom)
    monkeypatch.setattr(obs, "_emit", boom)
    monkeypatch.setattr(obs, "_frame_events", boom)
    target = SimpleNamespace(log=[dict(step="s")], name="C1", point=(1.0, 2.0), label=None, tiles={"main": [("p.jpg", 0)]},
                             choice=SimpleNamespace(stations={"main": dict(pano_id="p")}), heading=0.0)
    obs._cases[id(target.log)] = "C1"
    obs._paths["p.jpg"] = dict(case="C1", role="main", pano="p", heading=0.0, pitch=0.0)
    calls = dict(_after_query=("C1", 1, 2, 3, dict(pano_id="p")), _after_choose=("C1", SimpleNamespace(pool=[], stations={})),
                 _after_note=(target.log,), _after_tiles=([target],), _after_read=("p.jpg", object()), _begin_pass=(BadCase(name="C1"),),
                 _after_stage=({}, None), _after_merge=((), {}, None), _after_write=(target.log, tmp_path / "x" / "y"),
                 _before_run=([target],), _settings=(), _run_end=())
    obs._local.case, obs._local.n = "C1", 1
    if method == "_after_stage":
        calls[method] = ({"status": "OK"}, None)
    if method == "_after_merge":
        calls[method] = ((), {}, dict(mosaic=[[0]], owner=[[0]]))
    assert getattr(obs, method)(*calls[method]) is None
    assert obs.disabled and capsys.readouterr().out.count("[FALLBACK ALERT] live map:") == 1
    assert getattr(obs, method)(*calls[method]) is None and "[FALLBACK ALERT]" not in capsys.readouterr().out


def test_the_observers_events_and_results_are_what_they_were(tmp_path, monkeypatch):
    batch, seen = fake_run_environment(monkeypatch)
    answer = dict(status="OK", pano_id="pano1", lat=48.5, lon=2.5)
    t = batch.Target("C1", (48.0, 2.0))
    with observe.Observer(tmp_path):
        assert batch.run_owned([t], lambda la, lo, r: dict(answer)) == "table"
    assert [e["kind"] for e in live_map.all_events(tmp_path)] == ["settings", "case_start", "query", "decision", "pool", "run_end"]


# --------------------------------------------------------------------------------- the film is opt in, the writer is a queue
def a_frame():
    import numpy as np
    labels = np.full((64, 64), 2, np.int16)
    ins = np.zeros((64, 64), np.int32)
    ins[:, 10:30], ins[:, 30:50] = 1, 2
    return SimpleNamespace(labels=labels, instances=ins, central=ins == 1, silent=False, k=2, verdict="COMPLETE")


def test_with_the_film_off_nothing_of_a_frame_is_read_copied_queued_or_written(tmp_path, monkeypatch):
    obs = observe.Observer(tmp_path, background=True, film=False)
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("film work with the film off"))     # noqa: E731
    monkeypatch.setattr(obs, "_film", boom)
    monkeypatch.setattr(obs, "_frame_events", boom)
    obs._paths["x.jpg"] = dict(case="C", role="main", pano="p", heading=1.0, pitch=0.0)
    obs._local.case, obs._local.n = "C", 1
    obs._after_read("x.jpg", a_frame())
    obs._after_stage({"status": "OK"}, dict(names=["main"], warped=[([[0]], [[True]])]))
    obs._after_merge((), {}, dict(mosaic=[[0]], owner=[[0]]))
    obs._settings()
    obs.close()
    kinds = [e["kind"] for e in live_map.all_events(tmp_path)]
    assert kinds == ["register", "settings"] and not obs.disabled
    assert live_map.all_events(tmp_path)[1]["film"] is False
    assert not (tmp_path / "cases").exists()


def test_with_the_film_on_the_pictures_are_written_by_the_writer_thread(tmp_path):
    obs = observe.Observer(tmp_path, background=True, film=True)
    obs._frame_events(dict(case="C", role="main", pitch=31.0, pano="p", heading=10.0), "x.jpg", a_frame())
    obs.close()
    events = live_map.all_events(tmp_path)
    assert [e["kind"] for e in events] == ["frame", "mask", "separation"]
    assert (tmp_path / events[1]["file"]).is_file() and (tmp_path / events[2]["file"]).is_file()


def test_the_default_map_of_the_run_has_the_film_off_and_map_film_turns_it_on(tmp_path, monkeypatch, browser):
    from ofs3.run import __main__ as cli
    films = []
    real_auto_map = observe.auto_map
    monkeypatch.setattr(observe, "auto_map", lambda argv, main, film=False: films.append((list(argv), film)) or 0)
    monkeypatch.setattr(cli, "main", lambda argv, record=False, saved=None: 0)
    assert cli.cli(["--owned", "i", "--out", "o"]) == 0 and cli.cli(["--map-film", "--owned", "i", "--out", "o"]) == 0
    assert films == [(["--owned", "i", "--out", "o"], False), (["--owned", "i", "--out", "o"], True)]
    seen = []
    real = observe.Observer
    monkeypatch.setattr(observe, "auto_map", real_auto_map)
    monkeypatch.setattr(observe, "Observer", lambda *a, **k: seen.append(k.get("film")) or real(*a, **k))
    observe.auto_map(["--owned", "i", "--out", str(tmp_path / "a")], begins(lambda a: 0), port=0)
    observe.auto_map(["--owned", "i", "--out", str(tmp_path / "b")], begins(lambda a: 0), port=0, film=True)
    assert seen == [False, True]
    observe_text = []
    monkeypatch.setattr(observe, "Observer", real)
    from ofs3.run import __main__ as run_main
    monkeypatch.setattr(run_main, "main", lambda argv, record=False: observe_text.append(list(argv)) or 0)
    observe.follow(tmp_path / "f", ["--map-film", "--owned", "i", "--out", "o"], serve=False)
    assert "--map-film" not in observe_text[0] and live_map.all_events(tmp_path / "f")[0]["film"] is True


def test_the_line_printed_when_the_map_opens_says_what_it_shows_and_how_to_get_the_film(tmp_path, capsys, browser):
    observe.auto_map(["--owned", "i", "--out", str(tmp_path / "r")], begins(lambda a: 0), port=0)
    text = capsys.readouterr().out
    assert "results, decisions and stations in real time; frame film off (--map-film to turn it on); --no-map to run without it" in text
    observe.auto_map(["--owned", "i", "--out", str(tmp_path / "s")], begins(lambda a: 0), port=0, film=True)
    assert "the film of the frames in real time" in capsys.readouterr().out
    assert "Film of the frames off: run with --map-film to see each frame, its masks and the warped views." in live_map.page_text()


def test_a_usage_error_or_a_missing_key_opens_no_browser_and_prints_no_address(tmp_path, capsys, browser):
    assert observe.auto_map(["--owned", "i", "--out", str(tmp_path / "r")], lambda a: 2, port=0) == 2
    text = capsys.readouterr().out
    assert browser == [] and "live map at" not in text and "ofs3-map" not in text and "Ctrl+C" not in text


def test_a_slow_disk_never_slows_a_wrapped_call_of_the_run(tmp_path, monkeypatch):
    batch, seen = fake_run_environment(monkeypatch)
    delay = 0.5
    real = live_map.append_event
    monkeypatch.setattr(live_map, "append_event", lambda path, event: (REAL_SLEEP(delay), real(path, event)))
    answer = dict(status="OK", pano_id="pano1", lat=48.5, lon=2.5)
    t = batch.Target("C1", (48.0, 2.0))
    with observe.Observer(tmp_path, background=True, film=False) as obs:
        t0 = time.perf_counter()
        assert batch.run_owned([t], lambda la, lo, r: dict(answer)) == "table"
        run_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        for i in range(5):
            obs.emit("probe", "C1", i=i)
        emit_s = time.perf_counter() - t0
        assert t.choice.status == "OK" and t.log[-1]["step"] == "main station"
    assert run_s < 0.05 and emit_s < 0.05, (run_s, emit_s)
    kinds = [e["kind"] for e in live_map.all_events(tmp_path)]
    assert kinds[0] == "settings" and kinds[-1] == "run_end" and kinds.count("probe") == 5


def test_a_slow_disk_never_slows_a_picture_and_a_full_queue_drops_and_counts(tmp_path, capsys, monkeypatch):
    import cv2
    real = cv2.imwrite
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: (REAL_SLEEP(0.3), real(*a, **k))[1])
    monkeypatch.setattr(observe, "PICTURE_QUEUE_MAX", 2)
    import numpy as np
    files = []
    with observe.Observer(tmp_path, background=True, film=True) as obs:
        t0 = time.perf_counter()
        for i in range(6):
            files.append(obs._film("C", "p%d.png" % i, lambda a: np.zeros((4, 4, 3), np.uint8) + a.astype(np.uint8), np.ones((4, 4, 3))))
        assert time.perf_counter() - t0 < 0.05
        assert files.count(None) == 4 and obs.dropped == 4
    end = [e for e in live_map.all_events(tmp_path) if e["kind"] == "run_end"][0]
    assert end["observer_dropped_pictures"] == 4
    text = capsys.readouterr().out
    assert text.count("[FALLBACK ALERT] live map: 4 pictures were dropped") == 1
    assert sorted(p.name for p in (tmp_path / "cases" / "C" / "film").iterdir()) == ["p0.png", "p1.png"]


def test_a_dropped_picture_leaves_no_event_for_the_page_to_ask_for(tmp_path, monkeypatch):
    obs = observe.Observer(tmp_path, background=True, film=True)
    monkeypatch.setattr(obs, "_film", lambda *a, **k: None)
    obs._frame_events(dict(case="C", role="main", pitch=0.0, pano="p", heading=1.0), "x.jpg", a_frame())
    obs.close()
    assert [e["kind"] for e in live_map.all_events(tmp_path)] == ["frame"]


def test_the_events_of_many_threads_are_written_in_the_order_they_were_numbered(tmp_path):
    import threading
    with observe.Observer(tmp_path, background=True, film=False) as obs:
        def work(k):
            for i in range(40):
                obs.emit("probe", "C%d" % k, i=i)
        threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    seqs = [e["seq"] for e in live_map.all_events(tmp_path)]
    assert seqs == sorted(seqs) and len(seqs) == 1 + 160 + 1


def test_a_purchase_run_is_recorded_through_its_own_functions(tmp_path, monkeypatch):
    from ofs3.run import batch, select
    from ofs3.run.decisions import note as real_note
    monkeypatch.setattr(batch, "note", real_note)
    monkeypatch.setattr(select, "choose", lambda lookup, target, log, owned=(): SimpleNamespace(
        status="OK", pool=[dict(pano_id="pano1", s_m=0.0, d_m=12.0, lat=1.0, lon=2.0)], stations={"main": dict(pano_id="pano1")}))
    bought = []

    class FakePaid:
        def buy(self, views):
            bought.extend(views)
            return {v: "frame_%s.jpg" % v for v in views}

    def fake_run_paid(targets, lookup, paid, cache, out, **k):
        for t in batch.live(targets):
            t.choice = select.choose(lookup, t.point, t.log)
            t.heading = 12.0
        batch.buy_round(targets, paid, lambda t: [("main", 0.0, "v0"), ("main", 31.0, "v31")])
        batch.buy_round(targets, paid, lambda t: [])
        return "table"
    monkeypatch.setattr(batch, "run_paid", fake_run_paid)
    t = batch.Target("C1", (48.0, 2.0))
    stopped = batch.Target("C0", (48.1, 2.1), status="MAIN_NOT_OWNED")
    stopped.tiles = {"main": [("p.jpg", 0.0)]}
    with observe.Observer(tmp_path, background=True, film=False) as obs:
        assert batch.run_paid([stopped, t], lambda la, lo, r: dict(status="OK"), FakePaid(), "c", "o") == "table"
        assert not obs.disabled
    events = live_map.all_events(tmp_path)
    assert [e["kind"] for e in events].count("stations") == 1 and events[-1]["kind"] == "run_end"     # a round buying nothing adds none
    stations = [e for e in events if e["kind"] == "stations"][0]
    assert stations["chosen"] == {"main": "pano1"} and stations["frames"] == {"main": [0.0, 31.0]} and bought == ["v0", "v31"]
    assert not (tmp_path / "cases").exists()
