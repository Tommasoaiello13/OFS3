"""No frame is bought unless the run was told to, with a ceiling; the key comes from the files and never reaches the output."""
import json

import pytest

from ofs3.acquisition import http, metadata, streetview
from ofs3.run import __main__ as cli
from ofs3.run import batch, geocode, sources, walk

SECRET = "SECRET_KEY_VALUE_NOT_REAL_123456"


class NoNetwork:
    def get(self, *a, **k):
        raise AssertionError("no call expected")

    def close(self):
        pass


def install(monkeypatch, place):
    monkeypatch.setattr(http, "make_session", lambda: NoNetwork())
    monkeypatch.setattr(http, "require_api_key", lambda: SECRET)
    monkeypatch.setattr(geocode, "search", lambda text, session: place)
    monkeypatch.setattr(metadata, "lookup", lambda *a, **k: {"status": "ZERO_RESULTS"})
    def no_purchase(*a, **k):
        raise AssertionError("a frame was bought")
    monkeypatch.setattr(streetview, "fetch", no_purchase)
    monkeypatch.setattr(batch, "run_paid", no_purchase)
    monkeypatch.setattr(batch, "run_owned", no_purchase)


ADDRESS = dict(lat=48.85, lon=2.35, label="1 Rue Test", kind="housenumber", score=0.9, city="Paris")
STREET = dict(ADDRESS, label="Rue Test", kind="street")


def test_no_flag_buys_nothing_and_prints_the_cost(monkeypatch, capsys, tmp_path):
    install(monkeypatch, ADDRESS)
    assert cli.main(["1 rue test", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "1 addresses" in out and "0.14" in out and "nothing bought" in out
    assert SECRET not in out


def test_a_zone_prints_its_survey_cost_and_buys_nothing(monkeypatch, capsys, tmp_path):
    install(monkeypatch, STREET)
    side = walk.Side(0.0, (48.85, 2.35), "d", [dict(pano_id="a"), dict(pano_id="b")])
    monkeypatch.setattr(walk, "survey", lambda *a: [side, side])
    assert cli.main(["rue test", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "2 street sides: 4 survey frames, 0.028 USD" in out and "nothing bought" in out


def test_buy_needs_a_ceiling_and_a_folder(monkeypatch, tmp_path):
    install(monkeypatch, ADDRESS)
    with pytest.raises(SystemExit):
        cli.main(["1 rue test", "--out", str(tmp_path), "--buy"])
    with pytest.raises(SystemExit):
        cli.main(["1 rue test", "--out", str(tmp_path), "--buy", "--cap-frames", "5"])


def test_paid_passes_its_ceiling_and_counts(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(sources, "estimate", lambda views, *a: dict(n=len(views), usd=0.0))

    def fetch(found, **k):
        seen.update(k)

    monkeypatch.setattr(streetview, "fetch", fetch)
    paid = sources.Paid(tmp_path, NoNetwork(), SECRET, 7)
    monkeypatch.setattr(paid, "_path", lambda v: None)
    paid.buy(["a", "b"])
    assert seen["cap"] == 7 and seen["confirm"] is True and paid.bought == 2


def test_nothing_to_buy_never_reaches_fetch(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "estimate", lambda views, *a: dict(n=0, usd=0.0))
    def no_purchase(*a, **k):
        raise AssertionError("a frame was bought")
    monkeypatch.setattr(streetview, "fetch", no_purchase)
    paid = sources.Paid(tmp_path, NoNetwork(), SECRET, 7)
    monkeypatch.setattr(paid, "_path", lambda v: "owned.jpg")
    assert paid.buy(["a"]) == {"a": "owned.jpg"}


def test_budget_prices_the_list():
    b = sources.budget(2, 10)
    assert (b["frames_low"], b["frames_high"], b["usd_survey"]) == (42, 64, 0.07)


def frame90(pano, heading, pitch, path="x.jpg"):
    return dict(pano_id=pano, heading_deg=heading, pitch_deg=pitch, fov_deg=90, path=path, yaw_deg=None, heading_ref_deg=None)


def owned_with(*frames):
    return sources.Owned([dict(pano_id=f["pano_id"], lat=0.0, lon=0.0, date="d") for f in frames], frames)


def choice(stations, pool=()):
    return batch.select.Choice("OK", heading_deg=100.0, stations=stations, pool=list(pool))


def st(name, s=0.0):
    return dict(pano_id=name.ljust(22, "x"), date="d", s_m=s, d_m=0.0)


def test_main_not_owned_stops_with_the_panorama_named():
    t = batch.Target("c", (0, 0), choice=choice(dict(main=st("m"))))
    batch.owned_tiles_group([t], owned_with(frame90("other", 100.0, 0.0)))
    assert t.status == "MAIN_NOT_OWNED" and st("m")["pano_id"] in t.reason


def test_a_neighbour_at_another_heading_leaves_the_composition():
    m, n = st("m"), st("n", 10.0)
    t = batch.Target("c", (0, 0), choice=choice(dict(main=m, plus_t=n), [m, n]))
    batch.owned_tiles_group([t], owned_with(frame90(m["pano_id"], 100.0, 0.0), frame90(n["pano_id"], 140.0, 0.0)))
    assert "plus_t" not in t.tiles and "plus_t" not in t.choice.stations
    assert t.status == "PENDING"


def test_an_owned_neighbour_replaces_a_chosen_one_not_owned():
    m, new, have = st("m"), st("new", 5.0), st("have", 10.0)
    t = batch.Target("c", (0, 0), choice=choice(dict(main=m, plus_t=new), [m, new, have]))
    batch.owned_tiles_group([t], owned_with(frame90(m["pano_id"], 100.0, 0.0), frame90(have["pano_id"], 100.0, 0.0)))
    assert t.choice.stations["plus_t"]["pano_id"] == have["pano_id"]
    assert any(line["step"] == "plus_t" and line["evidence"].get("replaces") == new["pano_id"] for line in t.log)


def test_stored_choices_are_not_read():
    # The index carries the stored stations; a record without them must read the same.
    assert "stored" not in json.dumps(sorted(vars(sources.Owned([], [])).keys()))


def test_key_from_dot_env_after_dot_env_local(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(http.config.ENV_API_KEY, raising=False)
    (tmp_path / ".env").write_text(f"{http.config.ENV_API_KEY}=from_env\n", encoding="utf-8")
    assert http.get_api_key(env={}) == "from_env"
    (tmp_path / http.config.ENV_FILE_NAME).write_text(f"{http.config.ENV_API_KEY}=from_local\n", encoding="utf-8")
    assert http.get_api_key(env={}) == "from_local"


def test_the_environment_goes_before_the_files(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(f"{http.config.ENV_API_KEY}=from_env\n", encoding="utf-8")
    assert http.get_api_key(env={http.config.ENV_API_KEY: "from_process"}) == "from_process"


def test_missing_key_message_holds_no_value(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(http, "_env_file_candidates", lambda: [tmp_path / "absent"])
    monkeypatch.delenv(http.config.ENV_API_KEY, raising=False)
    with pytest.raises(ValueError) as e:
        http.require_api_key()
    assert http.config.ENV_API_KEY in str(e.value)


# The survey ends with the command that buys what it priced, ready to paste (after the free survey the user
# did not know the next step, and a bare line asked for an N and a PATH to be guessed).
def _paste_line(out):
    lines = out.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith("nothing bought. To buy and compose"))
    return lines[i + 1].strip()


def test_survey_prints_the_buy_command_for_an_address(monkeypatch, capsys, tmp_path):
    install(monkeypatch, ADDRESS)
    monkeypatch.setenv("OFS3_DATA_DIR", str(tmp_path / "frames"))
    assert cli.main(["48.85,2.35", "--out", "OUT"]) == 0
    line = _paste_line(capsys.readouterr().out)
    assert '-m ofs3 "48.85,2.35" --out OUT --buy --cap-frames 40 --data-dir ' in line
    assert line.endswith(str(tmp_path / "frames")) or line.endswith('"' + str(tmp_path / "frames") + '"')
    assert SECRET not in line


def test_survey_names_the_folder_to_choose_when_none_is_set(monkeypatch, capsys, tmp_path):
    install(monkeypatch, ADDRESS)
    monkeypatch.delenv("OFS3_DATA_DIR", raising=False)
    monkeypatch.setattr(http, "_env_file_candidates", lambda: [tmp_path / "absent"])
    assert cli.main(["48.85,2.35", "--out", "OUT"]) == 0
    assert _paste_line(capsys.readouterr().out).endswith("--data-dir FOLDER_FOR_BOUGHT_FRAMES")


def test_survey_of_a_street_gives_a_runnable_cap_and_says_how_to_raise_it(monkeypatch, capsys, tmp_path):
    install(monkeypatch, STREET)
    monkeypatch.setenv("OFS3_DATA_DIR", str(tmp_path))
    side = walk.Side(0.0, (48.85, 2.35), "d", [dict(pano_id="a"), dict(pano_id="b")])
    monkeypatch.setattr(walk, "survey", lambda *a: [side, side])
    assert cli.main(["rue test", "--out", "OUT"]) == 0
    out = capsys.readouterr().out
    assert "raise it by 32 for each further building of the 2 street sides" in out
    assert "--cap-frames 40 " in _paste_line(out)


def test_the_printed_command_parses(monkeypatch, capsys, tmp_path):
    import shlex
    install(monkeypatch, ADDRESS)
    monkeypatch.setenv("OFS3_DATA_DIR", str(tmp_path))
    assert cli.main(["48.85,2.35", "--out", "OUT"]) == 0
    words = shlex.split(_paste_line(capsys.readouterr().out), posix=False)
    argv = [w.strip('"') for w in words[words.index("ofs3") + 1:]]
    calls = {}
    monkeypatch.setattr(sources, "Paid", lambda *a, **k: calls.setdefault("paid", a))
    monkeypatch.setattr(batch, "view_probe_ready", lambda: None)
    monkeypatch.setattr(batch, "view_rule_ready", lambda rule: None)
    monkeypatch.setattr(cli.pipeline, "load", lambda: None)
    monkeypatch.setattr(batch, "survey_targets", lambda *a, **k: [])
    def run_paid(targets, *a, **k):   # the stubbed run composes every target, so the exit code is 0
        calls["run_paid"] = True
        for t in targets:
            t.status = "OK"
    monkeypatch.setattr(batch, "run_paid", run_paid)
    monkeypatch.setattr(cli.frames, "Reader", lambda *a, **k: None)
    assert cli.main(argv) == 0
    assert calls["paid"][3] == 40 and calls["run_paid"]


# The command printed after a free survey must run the station rule that was priced, and its
# cap must leave room for one retried frame even when the high count is already a multiple of ten.
def test_the_printed_command_carries_the_principal_rule_and_a_cap_above_its_high_count(monkeypatch, capsys, tmp_path):
    install(monkeypatch, ADDRESS)
    monkeypatch.setenv("OFS3_DATA_DIR", str(tmp_path))
    assert cli.main(["48.85,2.35", "--out", "OUT", "--station-rule", "principal"]) == 0
    line = _paste_line(capsys.readouterr().out)
    assert line.endswith(" --station-rule principal")
    cap = int(line.split("--cap-frames ")[1].split()[0])
    assert cap > sources.FRAMES_PER_TARGET_PRINCIPAL[1] and cap == 60


def test_the_printed_command_names_no_rule_for_the_default(monkeypatch, capsys, tmp_path):
    install(monkeypatch, ADDRESS)
    monkeypatch.setenv("OFS3_DATA_DIR", str(tmp_path))
    assert cli.main(["48.85,2.35", "--out", "OUT"]) == 0
    assert "--station-rule" not in _paste_line(capsys.readouterr().out)
