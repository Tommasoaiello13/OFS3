"""run/__main__.py: a run from a saved grid prints a buy command that names the saved entry, not every point.

A grid of hundreds of points written out would pass the Windows command line limit (8191 characters, about 370 points),
so ``next_step`` prints ``--inputs FILE --pick ID`` for a run from ``--inputs``. The free survey runs in process with the
key stubbed (it is read before the plan); lat,lon targets make no network call. No key is read, none is printed.
"""
import shlex

from ofs3.live_map import inputs
from ofs3.run import __main__ as run_main
from ofs3.run import grid_points

CENTRE = (48.838921, 2.350996)
WINDOWS_LINE_MAX = 8191
N_POINTS = 400


def _grid_file(folder):
    """A saved inputs file holding one points entry of ``N_POINTS`` grid points; ``(file, entry)``."""
    points = grid_points.grid(CENTRE[0], CENTRE[1], 1200.0, 100.0)[:N_POINTS]
    assert len(points) == N_POINTS
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "grid.json"
    entry = inputs.save(dict(kind="points", targets=points), "cli", file=str(file))
    assert entry is not None
    return file, entry


def _free_run(monkeypatch, capsys, argv):
    monkeypatch.setattr(run_main.http, "cli_api_key", lambda: "stub")
    assert run_main.cli(argv) == 0
    return capsys.readouterr().out.splitlines()


def _buy_line(lines):
    i = next(k for k, line in enumerate(lines) if line.startswith("nothing bought. To buy and compose"))
    return lines[i + 1].strip()


def test_buy_line_names_the_saved_entry(tmp_path, monkeypatch, capsys):
    """400 points through ``--inputs`` (a folder with a space): the buy line is short, quotes the file, names the id."""
    file, entry = _grid_file(tmp_path / "my grids")
    lines = _free_run(monkeypatch, capsys, ["--inputs", str(file), "--out", str(tmp_path / "OUT"), "--no-map", "--no-save"])
    buy = _buy_line(lines)
    assert len(buy) < WINDOWS_LINE_MAX
    assert '--inputs "%s" --pick %s ' % (file, entry["id"]) in buy
    assert entry["targets"][0] not in buy
    saved = next(line for line in lines if line.startswith("saved input "))
    assert "(%d points)" % N_POINTS in saved and len(saved) < 400


def test_buy_line_runs_the_same_targets(tmp_path, monkeypatch, capsys):
    """The arguments of the printed buy line, read back by ``take_flags`` and ``saved_argv``, give the same targets in the
    same order, and keep --buy, --cap-frames and --data-dir."""
    file, entry = _grid_file(tmp_path / "my grids")
    lines = _free_run(monkeypatch, capsys, ["--inputs", str(file), "--out", str(tmp_path / "OUT"), "--no-map", "--no-save"])
    words = [w[1:-1] if len(w) > 1 and w[0] == w[-1] == '"' else w for w in shlex.split(_buy_line(lines), posix=False)]
    args = words[words.index("ofs3") + 1:]
    rest, got_file, which = inputs.take_flags(args)
    assert got_file == str(file) and which == entry["id"]
    argv = run_main.saved_argv(rest, got_file, which)
    assert argv[argv.index("--") + 1:] == entry["targets"]
    assert "--buy" in rest and "--cap-frames" in rest and "--data-dir" in rest


def test_pick_last_is_printed_as_the_id(tmp_path, monkeypatch, capsys):
    """``--inputs FILE`` without ``--pick`` (it means ``last``) prints the id of that entry, not ``last``."""
    file, entry = _grid_file(tmp_path / "grids")
    lines = _free_run(monkeypatch, capsys, ["--inputs", str(file), "--out", str(tmp_path / "OUT"), "--no-map", "--no-save"])
    buy = _buy_line(lines)
    assert "--inputs %s --pick %s " % (file, entry["id"]) in buy and "--pick last" not in buy


def test_default_file_prints_inputs_alone():
    """A saved input of the default file (``--inputs`` with no file) prints ``--inputs --pick ID``."""
    plan = dict(per_target=(10, 32), survey_frames=0, frames_high=32, usd_high=0.22)
    text = run_main.next_step(["48.838921,2.350996"], "OUT", plan, 0, data_dir="D", saved=("", "abc1234567"))
    assert " -m ofs3 --inputs --pick abc1234567 --out OUT --buy " in text


def test_typed_targets_unchanged():
    """Typed targets (no ``--inputs``) are still written out in quotes, as before."""
    plan = dict(per_target=(10, 32), survey_frames=0, frames_high=32, usd_high=0.22)
    text = run_main.next_step(["48.838921,2.350996", "48.84,2.35"], "OUT", plan, 0, data_dir="D")
    assert ' -m ofs3 "48.838921,2.350996" "48.84,2.35" --out OUT --buy --cap-frames 40 --data-dir D' in text


def test_short_saved_command_shown_whole():
    """A saved points entry of a few targets is shown whole on the ``saved input`` line, as before."""
    entry = dict(kind="points", targets=["48.1,2.3", "48.2,2.4"], command='python -m ofs3.run --out OUT -- "48.1,2.3" "48.2,2.4"')
    assert run_main.shown_command(entry) == entry["command"]
