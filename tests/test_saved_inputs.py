"""Saved inputs (``live_map/inputs.py``): what the page and the run CLI save, how the file is read, and ``ofs3.run --inputs``.

The file is always a temporary one (``OFS3_INPUTS`` set by the autouse fixture): no test reads or writes the home file of the
person who runs the suite. No network, no browser, no process is started.
"""
import http.client
import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

from ofs3.live_map import inputs
from ofs3.live_map import server as live_map


@pytest.fixture(autouse=True)
def own_file(monkeypatch, tmp_path):
    file = tmp_path / "home" / ".ofs3" / "inputs.json"
    monkeypatch.setenv(inputs.ENV_VAR, str(file))
    return file


POINTS = dict(kind="points", targets=["48.85,2.35", "1 rue Cler, Paris"])
STREET = {"kind": "street", "from": "48.850000,2.350000", "to": "48.851000,2.352000", "sides": ["left", "right"]}
AREA = dict(kind="area", name="Rue Cler, Paris", radius_m=250)


def test_the_file_is_the_environment_variable_or_the_home_folder(monkeypatch, tmp_path):
    assert inputs.path() == tmp_path / "home" / ".ofs3" / "inputs.json"
    monkeypatch.delenv(inputs.ENV_VAR)
    assert inputs.path().parts[-2:] == (".ofs3", "inputs.json")


def test_a_missing_file_is_an_empty_list_and_nothing_is_created(own_file):
    assert inputs.load() == [] and inputs.pick("last") is None and not own_file.exists()


def test_save_writes_the_bookkeeping_and_leaves_no_temporary_file(own_file):
    e = inputs.save(POINTS, "page")
    assert e["kind"] == "points" and e["targets"] == POINTS["targets"] and e["source"] == "page"
    assert len(e["id"]) == 10 and e["saved_at"] == e["last_used"]
    assert "python -m ofs3.run --out OUT -- " in e["command"] and '"1 rue Cler, Paris"' in e["command"]
    assert json.loads(own_file.read_text(encoding="utf-8"))["entries"] == [e]
    assert sorted(p.name for p in own_file.parent.iterdir()) == ["inputs.json"]


def test_the_same_content_is_one_entry_whatever_the_way_it_was_typed(monkeypatch):
    stamps = iter(["2026-12-08T10:00:00", "2026-12-08T11:00:00", "2026-12-08T12:00:00"])
    monkeypatch.setattr(inputs, "time", SimpleNamespace(strftime=lambda fmt: next(stamps)))
    first = inputs.save(dict(kind="points", targets=["48.85,2.35", "Rue Cler  Paris"]), "page")
    again = inputs.save(dict(kind="points", targets=["48.850000, 2.350000", "rue cler paris"]), "cli")
    assert again["id"] == first["id"] and again["source"] == "page" and again["saved_at"] == "2026-12-08T10:00:00"
    assert again["last_used"] == "2026-12-08T11:00:00"
    assert again["targets"] == ["48.85,2.35", "Rue Cler  Paris"]      # stored as it was first typed
    assert len(inputs.load()) == 1
    other = inputs.save(dict(kind="points", targets=["48.85,2.35"]), "page")
    assert other["id"] != first["id"] and len(inputs.load()) == 2


def test_street_sides_and_area_radius_count_in_the_content():
    a = inputs.save(STREET)
    b = inputs.save(dict(STREET, sides=["left"]))
    c = inputs.save(dict(STREET, sides=["right", "left"]))
    assert a["id"] == c["id"] != b["id"]
    d, e = inputs.save(AREA), inputs.save(dict(AREA, radius_m=300))
    assert d["id"] != e["id"] and len(inputs.load()) == 4


def test_load_lists_the_most_recently_used_first_and_pick_reads_last_or_an_id(monkeypatch):
    stamps = iter(["2026-12-08T10:00:00", "2026-12-08T11:00:00", "2026-12-08T12:00:00"])
    monkeypatch.setattr(inputs, "time", SimpleNamespace(strftime=lambda fmt: next(stamps)))
    p, s = inputs.save(POINTS), inputs.save(STREET)
    inputs.save(POINTS)                                  # used again: it is now the last one
    assert [e["id"] for e in inputs.load()] == [p["id"], s["id"]]
    assert inputs.pick("last")["id"] == p["id"] and inputs.pick(s["id"])["kind"] == "street" and inputs.pick("nope") is None


def test_what_is_not_an_input_is_not_saved(own_file):
    for bad in (None, "x", {}, dict(kind="points", targets=[]), dict(kind="points", targets=[3]),
                dict(kind="street", **{"from": "1,2"}, sides=["left"]), {"kind": "street", "from": "1,2", "to": "1,3", "sides": ["up"]},
                dict(kind="area", name="", radius_m=10), dict(kind="area", name="X", radius_m=0), dict(kind="area", name="X"),
                dict(kind="buy")):
        assert inputs.save(bad) is None, bad
    assert not own_file.exists()


def test_a_broken_file_is_renamed_never_deleted_and_an_alert_is_printed(own_file, capsys):
    own_file.parent.mkdir(parents=True)
    own_file.write_text("{not json", encoding="utf-8")
    assert inputs.load() == []
    assert "[FALLBACK ALERT] saved inputs" in capsys.readouterr().out
    kept = [p for p in own_file.parent.iterdir() if ".broken_" in p.name]
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "{not json" and not own_file.exists()
    own_file.write_text(json.dumps(dict(version=1, entries="oops")), encoding="utf-8")
    assert inputs.save(POINTS)["kind"] == "points"
    assert len([p for p in own_file.parent.iterdir() if ".broken_" in p.name]) == 2 and len(inputs.load()) == 1


def test_a_file_that_cannot_be_written_never_raises_and_says_so(own_file, capsys, monkeypatch):
    def refuse(*a, **k):
        raise PermissionError("no")
    monkeypatch.setattr(inputs.os, "replace", refuse)
    assert inputs.save(POINTS) is None
    assert "[FALLBACK ALERT] saved inputs: not saved (PermissionError)" in capsys.readouterr().out


def test_take_flags_reads_inputs_and_pick_before_the_double_dash_only():
    assert inputs.take_flags(["--out", "o"]) == (["--out", "o"], None, None)
    assert inputs.take_flags(["--inputs", "f.json", "--pick", "abc", "--out", "o"]) == (["--out", "o"], "f.json", "abc")
    assert inputs.take_flags(["--inputs", "--out", "o"]) == (["--out", "o"], "", None)
    assert inputs.take_flags(["--inputs=f.json", "--pick=last"]) == ([], "f.json", "last")
    assert inputs.take_flags(["--out", "o", "--", "--inputs", "x"]) == (["--out", "o", "--", "--inputs", "x"], None, None)


# ---------------------------------------------------------------------------------------------------- the server saves
def test_the_selection_entries_are_the_selections_the_run_could_take():
    s = live_map.selection_entry
    assert s(dict(kind="points", lines=["48.85,2.35", "bad \"q\""])) == dict(kind="points", targets=["48.85,2.35"])
    assert s(dict(kind="points", targets="48.85,2.35\n-1,2")) == dict(kind="points", targets=["48.85,2.35", "-1,2"])
    assert s(dict(kind="points", targets=" ")) is None
    ok = s(dict(kind="street", **{"from": [48.85, 2.35], "to": [48.851, 2.352]}, sides=["left"]))
    assert ok == {"kind": "street", "from": "48.850000,2.350000", "to": "48.851000,2.352000", "sides": ["left"]}
    assert s(dict(kind="street", **{"from": [48.85, 2.35], "to": [48.85, 2.35]}, sides=["left"])) is None
    assert s(dict(kind="street", **{"from": [48.85, 2.35], "to": [48.86, 2.35]}, sides=["left", "left"])) is None
    assert s(dict(kind="area", name="Rue Cler, Paris", radius_m=250)) == dict(kind="area", name="Rue Cler, Paris", radius_m=250.0)
    assert s(dict(kind="area", name="Rue Cler, Paris", radius_m=5000)) is None
    assert s(dict(kind="area", name='bad "name"', radius_m=10)) is None and s(dict(kind="buy")) is None and s([]) is None
    assert live_map.quote_entry(dict(kind="street", a="1.000000,2.000000", b="1.000000,3.000000", side="right")) == {
        "kind": "street", "from": "1.000000,2.000000", "to": "1.000000,3.000000", "sides": ["right"]}
    assert live_map.quote_entry(dict(kind="points", targets=["1,2"])) == dict(kind="points", targets=["1,2"])
    assert live_map.quote_entry(None) is None


@pytest.fixture
def served(tmp_path, monkeypatch):
    out = tmp_path / "map"
    out.mkdir()
    launcher = live_map.Launcher(out)
    server = live_map.ExclusiveServer(("127.0.0.1", 0), live_map.make_handler(out, live_map.page_text, launcher=launcher,
                                                                                 use_inputs=True))
    server.daemon_threads = True
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, method="GET", body=None, ctype="text/plain"):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, body=body, headers={"Content-Type": ctype})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data)
    yield call, launcher
    server.shutdown()
    server.server_close()


def test_every_post_of_the_page_saves_its_selection_and_get_inputs_lists_them(served, monkeypatch, tmp_path):
    call, launcher = served
    line = ("1 addresses, 0 street sides: 0 survey frames, 0.0 USD to find the buildings; then 12 to 15 frames for each "
            "building found; addresses alone 12 to 15 frames, 0.084 to 0.105 USD")
    street = ("40 points, 12 stations of pass 2024-06, 9 compositions after 3 duplicate mains; 108 to 135 frames, "
              "0.756 to 0.945 USD if none is owned")
    monkeypatch.setattr(live_map.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(
        argv, 0, stdout=(street if "street" in argv else line) + "\nnothing bought\n", stderr=""))
    from ofs3.run import geocode
    monkeypatch.setattr(geocode, "search", lambda text, session: dict(lat=48.86, lon=2.34, label="Rue X", kind="street", score=0.9))
    assert call("/inputs") == (200, dict(ok=True, inputs=[], file=str(inputs.path())))
    call("/targets?mode=lines", "POST", "48.85,2.35\n")                       # the validate button
    call("/estimate?mode=lines", "POST", "48.86,2.36\n")                      # a plain estimate
    call("/estimate", "POST", json.dumps(dict(kind="points", lines=["48.87,2.37"])), "application/json")
    call("/estimate", "POST", json.dumps(dict(kind="street", **{"from": [48.85, 2.35], "to": [48.851, 2.352]},
                                              sides=["left", "right"])), "application/json")
    call("/estimate", "POST", json.dumps(dict(kind="area", name="Rue Cler, Paris", radius_m=250)), "application/json")
    call("/estimate", "POST", json.dumps(dict(kind="area", name="Rue Cler, Paris", radius_m=99999)), "application/json")
    status, got = call("/inputs")
    kinds = sorted((e["kind"], e["source"]) for e in got["inputs"])
    assert status == 200 and kinds == [("area", "page"), ("points", "page"), ("points", "page"), ("points", "page"),
                                       ("street", "page")]
    assert (tmp_path / "map" / "targets.csv").is_file()                      # the old file is still written


def test_run_saves_the_selection_and_a_paid_run_only_once_the_payment_is_confirmed(served, monkeypatch, tmp_path):
    call, launcher = served
    monkeypatch.setattr(launcher, "start", lambda body: dict(ok=False, error="not started in this test"))
    call("/run", "POST", json.dumps(dict(kind="points", targets="48.85,2.35")), "application/json")
    call("/run", "POST", json.dumps(dict(kind="street", **{"from": [48.85, 2.35], "to": [48.86, 2.36]}, sides=["right"])),
         "application/json")
    call("/run", "POST", json.dumps(dict(kind="area", name="X", radius_m=100)), "application/json")     # kept: a saved area
    call("/run", "POST", json.dumps(dict(kind="street", sides=["left"])), "application/json")           # no ends: not saved
    assert sorted(e["kind"] for e in inputs.load()) == ["area", "points", "street"]
    launcher.quotes["tok"] = dict(kind="points", targets=["48.9,2.4"], cap=15, usd_hi=0.1)
    call("/run", "POST", json.dumps(dict(token="tok")), "application/json")                              # not confirmed
    assert len(inputs.load()) == 3
    call("/run", "POST", json.dumps(dict(token="tok", confirm=True)), "application/json")        # the start refused it (ok False)
    assert len(inputs.load()) == 3, "a paid input is saved only after the start accepted the run"
    monkeypatch.setattr(launcher, "start", lambda body: dict(ok=True, paid=True))
    call("/run", "POST", json.dumps(dict(token="tok", confirm=True)), "application/json")
    assert len(inputs.load()) == 4 and inputs.load()[0]["targets"] == ["48.9,2.4"]


def test_the_page_lists_the_saved_inputs_and_loads_one_into_the_card():
    page = live_map.page_text()
    for part in ('id="savedbox"', 'id="saved"', "Saved inputs", "fetch('/inputs'", "function useSaved(", "function loadSaved("):
        assert part in page, part
    assert page.count("fetch('/run', {method: 'POST'") == 2     # the two posts that were there: no purchase path of its own


# ------------------------------------------------------------------------------------------------- the run CLI saves
def test_the_cli_saves_the_inputs_it_is_given_only_when_asked_to(monkeypatch, tmp_path):
    from ofs3.acquisition import http as gsv_http, metadata
    from ofs3.run import __main__ as cli, geocode

    class NoNetwork:
        def get(self, *a, **k):
            raise AssertionError("no call expected")

        def close(self):
            pass
    monkeypatch.setattr(gsv_http, "make_session", lambda: NoNetwork())
    monkeypatch.setattr(gsv_http, "require_api_key", lambda: "k")
    monkeypatch.setattr(metadata, "lookup", lambda *a, **k: {"status": "ZERO_RESULTS"})
    monkeypatch.setattr(geocode, "search", lambda text, session: dict(lat=48.85, lon=2.35, label="1 Rue Test",
                                                                      kind="housenumber", score=0.9, city="Paris"))
    assert cli.main(["1 rue test", "--out", str(tmp_path / "o")]) == 0
    assert inputs.load() == []
    assert cli.main(["1 rue test", "48.80,2.30", "--out", str(tmp_path / "o")], record=True) == 0
    got = inputs.load()
    assert len(got) == 1 and got[0]["source"] == "cli" and got[0]["targets"] == ["1 rue test", "48.80,2.30"]


def test_the_cli_saves_a_street_side_from_its_own_arguments(own_file):
    from ofs3.run import __main__ as cli
    cli.save_street_input(["--from=48.85,2.35", "--to", "48.851,2.352", "--side", "left", "--out", "o"])
    cli.save_street_input(["--out", "o"])                                    # nothing usable: nothing saved, no crash
    got = inputs.load()
    assert len(got) == 1 and got[0]["kind"] == "street" and got[0]["sides"] == ["left"] and got[0]["from"] == "48.85,2.35"


def test_inputs_runs_the_saved_input_as_the_page_would(monkeypatch, tmp_path, capsys):
    from ofs3.run import __main__ as cli
    seen = []
    monkeypatch.setattr(cli, "main", lambda argv, record=False, saved=None: seen.append((argv, record)) or 0)
    assert cli.cli(["--inputs", "--no-map", "--out", "o"]) == 2                          # nothing saved yet
    assert "no saved input" in capsys.readouterr().out and seen == []
    p = inputs.save(POINTS)
    s = inputs.save(STREET)
    a = inputs.save(AREA)
    assert cli.cli(["--inputs", "--pick", p["id"], "--no-map", "--owned", "idx.json", "--out", "o"]) == 0
    assert seen[-1] == (["--owned", "idx.json", "--out", "o", "--"] + POINTS["targets"], True)
    before = len(seen)
    assert cli.cli(["--inputs", "--pick", a["id"], "--no-map", "--out", "o"]) == 2          # an area runs only with --buy
    assert "An area runs from a terminal" in capsys.readouterr().out and len(seen) == before
    assert cli.cli(["--inputs", "--pick", a["id"], "--no-map", "--buy", "--cap-frames", "9", "--out", "o"]) == 0
    assert seen[-1][0] == ["--buy", "--cap-frames", "9", "--out", "o", "--radius-m", "250", "--", "Rue Cler, Paris"]
    assert cli.cli(["--inputs", "--pick", s["id"], "--no-map", "--out", "o"]) == 2          # both sides: one must be named
    assert "both sides" in capsys.readouterr().out
    assert cli.cli(["--inputs", "--pick", s["id"], "--no-map", "--side", "left", "--owned-data", "D", "--out", "o"]) == 0
    assert seen[-1][0] == ["street", "--from=48.850000,2.350000", "--to=48.851000,2.352000", "--side", "left",
                           "--owned-data", "D", "--out", "o"]
    only = inputs.save(dict(STREET, sides=["right"]))
    assert cli.cli(["--inputs", "--pick", only["id"], "--no-map", "--out", "o"]) == 0
    assert seen[-1][0][:6] == ["street", "--from=48.850000,2.350000", "--to=48.851000,2.352000", "--side", "right", "--out"]
    assert cli.cli(["--inputs", "--no-map", "--out", "o"]) == 0                              # the default pick is the last one
    assert seen[-1][0][0] == "street" and inputs.pick("last")["id"] == only["id"]
    assert cli.cli(["--inputs", "--no-map", "--out", "o", "--", "1,2"]) == 2                 # targets given twice
    assert cli.cli(["--inputs", "--pick", "unknown", "--no-map", "--out", "o"]) == 2
    other = tmp_path / "other.json"
    inputs.save(dict(kind="points", targets=["1,2"]), file=other)
    assert cli.cli(["--inputs", str(other), "--no-map", "--out", "o"]) == 0 and seen[-1][0][-1] == "1,2"


def test_inputs_runs_every_target_of_a_csv_or_text_file(monkeypatch, tmp_path, capsys):
    from ofs3.run import __main__ as cli
    seen = []
    monkeypatch.setattr(cli, "main", lambda argv, record=False, saved=None: seen.append((argv, saved)) or 0)
    table = tmp_path / "points.csv"
    table.write_text("﻿id,lat,lon\n1,48.85,2.35\n2,x,2.36\n3,48.86,2.37\n", encoding="utf-8")
    assert cli.cli(["--inputs", str(table), "--no-map", "--out", "o"]) == 0
    assert seen[-1] == (["--out", "o", "--", "48.85,2.35", "48.86,2.37"], None)
    out = capsys.readouterr().out
    assert "target 2 of" in out and "2 targets read" in out
    lines = tmp_path / "points.txt"
    lines.write_text("48.85,2.35\n10 rue Cler, Paris\n", encoding="utf-8")
    assert cli.cli(["--inputs", str(lines), "--no-map", "--out", "o"]) == 0
    assert seen[-1][0][-2:] == ["48.85,2.35", "10 rue Cler, Paris"]
    before = len(seen)
    assert cli.cli(["--inputs", str(lines), "--pick", "last", "--no-map", "--out", "o"]) == 2    # --pick is for saved inputs
    assert cli.cli(["--inputs", str(tmp_path / "missing.csv"), "--no-map", "--out", "o"]) == 2
    (tmp_path / "empty.csv").write_text("lat,lon\n", encoding="utf-8")
    assert cli.cli(["--inputs", str(tmp_path / "empty.csv"), "--no-map", "--out", "o"]) == 2
    assert len(seen) == before


def test_a_server_made_without_use_inputs_never_touches_the_per_user_file(tmp_path):
    out = tmp_path / "map"
    out.mkdir()
    server = live_map.ExclusiveServer(("127.0.0.1", 0), live_map.make_handler(out, live_map.page_text,
                                                                               launcher=live_map.Launcher(out)))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/targets?mode=lines", body="48.85,2.35\n", headers={"Content-Type": "text/plain"})
    assert c.getresponse().status == 200
    c.close()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/inputs")
    assert json.loads(c.getresponse().read())["inputs"] == []
    c.close()
    server.shutdown()
    server.server_close()
    assert not inputs.path().exists()


def test_the_children_of_the_map_server_record_nothing_and_a_typed_no_map_run_does(monkeypatch):
    from ofs3.run import __main__ as cli
    seen = []
    monkeypatch.setattr(cli, "main", lambda argv, record=False, saved=None: seen.append((argv, record)) or 0)
    assert cli.cli(["--no-map", "--no-save", "--out", "o", "--", "1,2"]) == 0
    assert seen[-1] == (["--out", "o", "--", "1,2"], False)
    assert cli.cli(["--no-map", "--out", "o", "--", "1,2"]) == 0
    assert seen[-1] == (["--out", "o", "--", "1,2"], True)
    children = [live_map.estimate_argv(["1,2"], "out"), live_map.street_argv("48.85,2.35", "48.86,2.36", "left", "out"),
                live_map.area_argv("Rue Cler, Paris", 250, "out"),
                live_map.paid_argv(dict(kind="points", targets=["1,2"], cap=9), "run", "frames")]
    for argv in children:
        assert "--no-map" in argv and "--no-save" in argv, argv
        assert "--no-map" not in live_map._shown(argv) and "--no-save" not in live_map._shown(argv)
