"""``python -m ofs3.run "<address, street, neighbourhood or lat,lon>" ...``

With no other flag: prints the frames and the dollars the run would cost, buys nothing. A street or a neighbourhood is
walked on the free metadata first, so its price counts its stations' survey frames; a ``lat,lon`` target is priced as given, no
network call and no coverage check.
``--owned index.json``: composes from frames already bought.
``--buy --cap-frames N``: buys through ``acquisition``, never past ``N`` frames in the ledger of ``--data-dir``.
The API key is read by ``acquisition.http`` from the environment, ``.env.local`` or ``.env``; it is never printed.
A run that composes (``--owned``, ``--buy``) opens its live map by itself (``live_map/observe.py`` ``auto_map``); ``--no-map``
turns that off. The inputs of every run are saved (``live_map/inputs.py``); ``--inputs [FILE] [--pick ID|last]`` runs one.
"""
import argparse
import contextlib
import io
import os
import re
import sys
from pathlib import Path

from .. import config, pipeline
from ..acquisition import http, metadata
from ..geometry import street_direction as sd
from . import batch, frames, geocode, sources, walk

NUMERIC_THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
LAT_LON = re.compile(r"^\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*$")
ADDRESS_KINDS = ("housenumber",)
# A typed house number: 1 to 4 digits, an optional bis / ter / quater or letter, then the street name. Five digits are a
# postcode ("75007 Paris"), not a house number.
HOUSE_NUMBER = re.compile(r"^\s*\d{1,4}(?:\s*(?:bis|ter|quater|[a-z]))?[\s,]+\D", re.IGNORECASE)
# The "saved input" line of a run from --inputs shows a points entry whole up to SHOWN_POINTS_MAX targets; a longer
# one (a grid) shows its first SHOWN_POINTS and the count, so the line stays readable.
SHOWN_POINTS_MAX = 10
SHOWN_POINTS = 3


def one_building(text, place):
    """``(True, reason)`` when ``text`` and the geocoder answer ``place`` ask for one building, else ``(False, "")``.

    A ``housenumber`` answer is one building. A text that starts with a house number answered only by its ``street``
    (the service knows the street but not that number) is also one building, at the point the service gives for the
    street: the user asked for an address, never for the survey of every side of the street. The nearest known house
    number is not used, because it can stand on another street (measured on "12 rue Cler, Paris": the
    reverse lookup at the street point answers a number of rue Bosquet). ``reason`` is non empty in that fallback.
    """
    if place.get("kind") in ADDRESS_KINDS:
        return True, ""
    if place.get("kind") == "street" and HOUSE_NUMBER.match(text):
        return True, (f"{text!r}: the geocoder knows no such house number, only {place.get('label')!r}; one building at "
                      f"the point it gives for that street is composed, which may not be the address asked; pass "
                      f"\"lat,lon\" for the exact building")
    return False, ""


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60] or "target"


def _python_command():
    """How to call this interpreter again from the current folder: the project's ``.venv`` relative to it when the run
    uses that environment (``.\\.venv\\Scripts\\python`` on Windows), else the interpreter's full path."""
    exe = Path(sys.executable)
    try:
        rel = exe.relative_to(Path.cwd())
    except ValueError:
        return f'"{exe}"' if " " in str(exe) else str(exe)
    text = str(rel.with_suffix("")) if exe.suffix.lower() == ".exe" else str(rel)
    return (".\\" + text) if os.name == "nt" else ("./" + text)


def next_step(inputs, out, plan, n_sides, data_dir=None, station_rule=config.STATION_RULE, saved=None):
    """The command that buys and composes what the free survey just priced, ready to paste.

    ``saved``: ``(file, id)`` when the targets came from a saved input (``--inputs``); the command then names that entry
    (``--inputs FILE --pick ID``, ``--inputs --pick ID`` for the default file) instead of repeating every target, so a
    grid of thousands of points stays one short line (the Windows command line stops at 8191 characters, about 370
    points written out). The id, not ``last``, because a later save changes which entry is last.

    The cap is the survey frames plus the high frame count of every address, rounded up to the next ten strictly above
    that count so a retried frame does not stop the last building (a high count already a multiple of ten, such as
    40, gets the next ten); ``--cap-frames`` counts every paid attempt in the ledger of
    the data folder, so a folder holding earlier purchases needs them added. A street or a zone finds its buildings only
    during the run: the command then carries the survey frames plus one building of the high count, and says by how
    much to raise it for each further building. A station rule other than the default is carried into the command, so
    the purchase runs the rule that was priced.
    """
    import math
    try:
        folder = str(http.get_data_dir(data_dir))
    except ValueError:
        folder = "FOLDER_FOR_BOUGHT_FRAMES"
    if saved:
        file, entry_id = saved
        file_arg = (f'"{file}" ' if " " in file else f"{file} ") if file else ""
        quoted = f"--inputs {file_arg}--pick {entry_id}"
    else:
        quoted = " ".join(f'"{t}"' for t in inputs)
    high = plan["per_target"][1]
    if n_sides:
        cap = str(int(math.ceil((plan["survey_frames"] + high + 1) / 10.0) * 10))
        note = (f"; the cap below stops after the survey and one building, raise it by {high} for each further "
                f"building of the {n_sides} street sides")
    else:
        cap = str(int(math.ceil((plan["survey_frames"] + plan["frames_high"] + 1) / 10.0) * 10))
        note = ""
    folder_arg = f'"{folder}"' if " " in folder else folder
    rule_arg = f" --station-rule {station_rule}" if station_rule != config.STATION_RULE else ""
    return (f"To buy and compose (paid, at most {plan['usd_high']} USD for the addresses{note}):\n"
            f"  {_python_command()} -m ofs3 {quoted} --out {out} --buy --cap-frames {cap} --data-dir {folder_arg}{rule_arg}")


def read_input(text, session, lookup, radius_m, log):
    """``(targets, sides)``: an address or a point is one target; a street or a zone gives the sides of its survey."""
    match = LAT_LON.match(text)
    if match:
        return [batch.Target(slug(text), (float(match[1]), float(match[2])), text)], []
    place = geocode.search(text, session)
    print(f"{text!r}: {place['label']} ({place['kind']}, score {place['score']:.2f})", flush=True)
    single, reason = one_building(text, place)
    if reason:
        print(f"[FALLBACK ALERT] {reason}", flush=True)
    if single:
        return [batch.Target(slug(place["label"]), (place["lat"], place["lon"]), place["label"])], []
    return [], walk.survey(place, lookup, radius_m, log)


CLI_FLAGS = ("--no-map", "--no-save", "--map-film")      # read by ``cli`` only; ``main`` drops them, so every entry point accepts them


def split_flags(argv):
    """``(argv without the CLI_FLAGS, the set of those given)``. Only before the ``--`` that ends the options: a target is
    never read as a flag. ``--no-map``: no live map. ``--no-save``: the inputs of this command are not saved (the processes
    the map server starts itself carry it, the page having saved the selection). ``--map-film``: the live map also records
    the film of the frames (masks, separations, warped views); off by default (``live_map/observe.py``)."""
    end = argv.index("--") if "--" in argv else len(argv)
    return [a for a in argv[:end] if a not in CLI_FLAGS] + list(argv[end:]), {a for a in argv[:end] if a in CLI_FLAGS}


def save_street_input(argv):
    """Save the street side of ``ofs3.run street`` ``argv`` as an input (``live_map/inputs.py``); anything the street command
    would refuse is left to it."""
    from ..live_map import inputs
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--from", dest="a")
    ap.add_argument("--to", dest="b")
    ap.add_argument("--side")
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            args = ap.parse_known_args(argv)[0]
    except SystemExit:
        return
    inputs.save({"kind": "street", "from": args.a, "to": args.b, "sides": [args.side]}, "cli")


def main(argv=None, record=False, saved=None):
    """The run. ``record``: save the inputs of this command (``live_map/inputs.py``); ``cli`` sets it, so a call from another
    program or a test writes no file. ``saved``: ``(file, id)`` of the saved input the targets came from (``cli`` with
    ``--inputs``), passed to ``next_step``."""
    argv = sys.argv[1:] if argv is None else argv
    argv, _ = split_flags(argv)
    if argv and argv[0] == "street":                  # one side of a street as one strip, from a network of points
        from . import street
        if record:
            save_street_input(argv[1:])
        return street.main(argv[1:])
    ap = argparse.ArgumentParser(prog="ofs3.run", description=__doc__.splitlines()[0],
                                 epilog="Also: --no-map (no live map), --map-film (the map shows the film of the frames too), --no-save (save no input), --inputs [FILE] [--pick ID|last] "
                                        "(run a saved input), --inputs points.csv (run every lat,lon or address of a .csv or .txt file).")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True, help="output folder of the run")
    ap.add_argument("--cache", help="frame answers cache, default <out>/cache")
    ap.add_argument("--owned", help="frames index: compose from frames already bought")
    ap.add_argument("--buy", action="store_true", help="buy through acquisition; needs --cap-frames and --data-dir")
    ap.add_argument("--cap-frames", type=int)
    ap.add_argument("--data-dir")
    ap.add_argument("--radius-m", type=float, default=walk.ZONE_RADIUS_M, help="half width of a zone")
    ap.add_argument("--workers", type=int, default=batch.COMPOSE_WORKERS, help="compositions at once")
    ap.add_argument("--no-compose", action="store_true")
    ap.add_argument("--view-rule", choices=config.VIEW_RULES, default=config.VIEW_RULE_DEFAULT,
                    help="three way view rule c1: off, log (default: logged, nothing changes) or apply (a main station judged NOT_MAIN ends its target before its FOV 30 tiles)")
    ap.add_argument("--station-rule", choices=config.STATION_RULES, default=config.STATION_RULE,
                    help="how the stations are chosen: neighbours (default, the thesis rule: two neighbours, one move each, up to 32 frames) "
                         "or principal (the central building of the main frame decides the sides and how far, up to 56 frames)")
    ap.add_argument("--rung-selection", help="folder of plane_check.json files (<dir>/<case>/plane_check.json): compose each suspect case at the rung the selector chose")
    args = ap.parse_args(argv)
    batch.RUNG_SELECTION_DIR = Path(args.rung_selection) if args.rung_selection else None
    for name in NUMERIC_THREADS:
        os.environ.setdefault(name, "1")
    if args.buy and (args.cap_frames is None or not args.data_dir):
        ap.error("--buy needs --cap-frames and --data-dir")

    session = http.make_session()
    key = http.cli_api_key()
    lookup = sd.LookupMemo(lambda la, lo, r: metadata.lookup(la, lo, r, session, api_key=key))
    log = []
    targets, sides, typed, areas = [], [], [], []
    for text in args.inputs:
        found, around = read_input(text, session, lookup, args.radius_m, log)
        targets += found
        sides += around
        (typed if found else areas).append(text)
    if record:
        from ..live_map import inputs
        if typed:
            inputs.save(dict(kind="points", targets=typed), "cli")
        for text in areas:
            inputs.save(dict(kind="area", name=text, radius_m=args.radius_m), "cli")
    plan = sources.budget(len(targets), sum(len(s.stations) for s in sides),
                          sources.FRAMES_PER_TARGET_PRINCIPAL if args.station_rule == "principal" else sources.FRAMES_PER_TARGET)
    print(f"{plan['targets']} addresses, {len(sides)} street sides: {plan['survey_frames']} survey frames, "
          f"{plan['usd_survey']} USD to find the buildings; then {plan['per_target'][0]} to {plan['per_target'][1]} frames "
          f"for each building found; addresses alone {plan['frames_low']} to {plan['frames_high']} frames, "
          f"{plan['usd_low']} to {plan['usd_high']} USD", flush=True)

    out = Path(args.out)
    cache = args.cache or out / "cache"
    if args.owned:
        batch.run_owned(targets, lookup, sources.Owned.from_index(args.owned), cache, out, workers=args.workers,
                        compose=not args.no_compose, view_rule=args.view_rule, rule=args.station_rule)
    elif args.buy:
        view = batch.view_probe_ready()               # before the survey frames are bought
        c1 = batch.view_rule_ready(args.view_rule)
        paid = sources.Paid(http.get_data_dir(args.data_dir), session, key, args.cap_frames)
        models = pipeline.load()
        targets += batch.survey_targets(sides, paid, frames.Reader(cache, models), log)
        batch.run_paid(targets, lookup, paid, cache, out, models=models, workers=args.workers, view=view, c1=c1,
                       view_rule=args.view_rule, rule=args.station_rule)
    else:
        print("nothing bought. " + next_step(args.inputs, args.out, plan, len(sides), args.data_dir, args.station_rule,
                                             saved=saved),
              flush=True)
        return 0
    for t in targets:
        print(f"{t.name}: {t.status} {t.reason}".rstrip(), flush=True)
    return exit_code(targets, composed=not (args.owned and args.no_compose))


def shown_command(entry):
    """The stored command of ``entry`` on one line, for the ``saved input`` line. A points entry of more than
    ``SHOWN_POINTS_MAX`` targets shows its first ``SHOWN_POINTS`` and the count (a grid writes thousands); the stored
    command itself is kept whole in the file."""
    text = entry["command"].replace("\n", " | ")
    targets = entry.get("targets") or []
    if entry.get("kind") != "points" or len(targets) <= SHOWN_POINTS_MAX or " -- " not in text:
        return text
    head = " ".join('"%s"' % t for t in targets[:SHOWN_POINTS])
    return "%s -- %s ... (%d points)" % (text.split(" -- ", 1)[0], head, len(targets))


def saved_argv(rest, file, which):
    """The ``ofs3.run`` arguments of the saved input ``which`` (an id, or ``last``) of ``file`` (the default file when empty),
    added to ``rest``, the other options of the command: points and names after ``--``, a street side as ``street``, an
    area with ``--radius-m``. ``None`` (and a line saying why) when the input cannot be run as typed. An area is refused
    without ``--buy``, as the page refuses it (``errors`` ``area_terminal``): it starts with a paid survey, so it runs only
    when the command says it buys."""
    from ..live_map import errors, inputs
    entry = inputs.pick(which, file or None)
    if entry is None:
        print("no saved input %r in %s" % (which, file or inputs.path()), flush=True)
        return None
    if "--" in rest:
        print("--inputs gives the targets: remove the targets after -- from the command", flush=True)
        return None
    if entry["kind"] == "area" and "--buy" not in rest:
        print(errors.terminal_text("area_terminal", "add --buy --cap-frames N --data-dir DIR to run the saved area"), flush=True)
        return None
    print("saved input %s: %s" % (entry["id"], shown_command(entry)), flush=True)
    if entry["kind"] == "points":
        return list(rest) + ["--"] + list(entry["targets"])
    if entry["kind"] == "area":
        return list(rest) + ["--radius-m", "%g" % float(entry["radius_m"]), "--", entry["name"]]
    given = [a for a in rest if a == "--side" or a.startswith("--side=")]
    if len(entry["sides"]) == 1 and not given:
        side = ["--side", entry["sides"][0]]
    elif given:
        side = []
    else:
        print("this saved street has both sides: add --side left or --side right to run one", flush=True)
        return None
    return ["street", "--from=" + entry["from"], "--to=" + entry["to"]] + side + list(rest)


# A file given to --inputs with one of these suffixes is a list of targets (one per row, read as the map's "Load CSV"
# reads it), not a saved inputs file.
TARGET_FILE_SUFFIXES = (".csv", ".txt")


def targets_file_argv(rest, file, which):
    """The ``ofs3.run`` arguments that run every target of a CSV or text file, added to ``rest``: one target per row,
    ``lat,lon`` or an address (``live_map.server.parse_targets``, the reader of the map): a ``.csv`` as the map's
    "Load CSV", with the columns named by a header row when there is one; a ``.txt`` as the map's text box, one per line. Rejected rows are printed and skipped. ``None`` (and a line saying why) when the
    file cannot be read or holds no target."""
    from ..live_map.server import parse_targets
    if which is not None:
        print("--pick names a saved input: a CSV or text file is run whole", flush=True)
        return None
    if "--" in rest:
        print("--inputs gives the targets: remove the targets after -- from the command", flush=True)
        return None
    try:
        text = Path(file).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        print("cannot read %s (%s)" % (file, type(exc).__name__), flush=True)
        return None
    # A .txt file is read line by line, as the map's text box: an address keeps its commas ("10 rue Cler, Paris").
    # A .csv file is read as CSV, as the map's "Load CSV": an address with commas is quoted there.
    accepted, rejected = parse_targets(text, "csv" if Path(file).suffix.lower() == ".csv" else "lines")
    for bad in rejected:
        print("target %d of %s skipped: %s (%s)" % (bad["row"], file, bad["text"], bad["reason"]), flush=True)
    if not accepted:
        print("no target in %s: one lat,lon or address per row" % file, flush=True)
        return None
    print("%d targets read from %s" % (len(accepted), file), flush=True)
    return list(rest) + ["--"] + accepted


def cli(argv=None):
    """``python -m ofs3.run``: ``main`` with the live map (``--no-map`` turns it off) and the saved inputs (``--inputs``)."""
    from ..live_map import inputs
    argv = sys.argv[1:] if argv is None else list(argv)
    argv, flags = split_flags(argv)
    argv, file, which = inputs.take_flags(argv)
    if file is None and which is not None:
        print("--pick needs --inputs: it names one of the saved inputs", flush=True)
        return 2
    saved = None
    if file and Path(file).suffix.lower() in TARGET_FILE_SUFFIXES:
        argv = targets_file_argv(argv, file, which)
        if argv is None:
            return 2
    elif file is not None:
        # Resolve "last" to the entry id once, so the targets run and the buy command printed name the same entry.
        entry = inputs.pick(which or "last", file or None)
        argv = saved_argv(argv, file, entry["id"] if entry else which or "last")
        if argv is None:
            return 2
        saved = (file, entry["id"])
    record = "--no-save" not in flags
    if "--no-map" in flags:
        return main(argv, record=record, saved=saved)
    from ..live_map import observe
    return observe.auto_map(argv, lambda a: main(a, record=record, saved=saved), film="--map-film" in flags)


def exit_code(targets, composed=True):
    """0 when at least one target ended ``OK`` (an orthophoto was written), else 1, so a calling script can tell a run
    that produced something from one that produced nothing. The survey without ``--buy`` returns 0 before this. With
    ``--owned --no-compose`` no target is composed, so a target that passed every reading step (``PENDING``) counts too."""
    done = ("OK",) if composed else ("OK", "PENDING")
    return 0 if any(t.status in done for t in targets) else 1


if __name__ == "__main__":
    raise SystemExit(cli())
