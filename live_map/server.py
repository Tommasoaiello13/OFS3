"""Live map of an OFS3 run (the page and its server): ``python -m ofs3.live_map serve --out DIR`` and ``replay``.

One event format, and the page reads only that. ``DIR/events.jsonl`` holds one json object per line; every event carries
``kind``, ``seq`` (integer, global order) and ``t`` (seconds since the run started), and ``case`` when it belongs to one:

* ``{"kind": "case_start", "case", "point": [lat, lon], "seq", "t"}`` (the observer adds ``label``)
* ``{"kind": "decision", "case", "seq", "t", "step", "value", "source", "score", "evidence"}``, the dict of
  ``run/decisions.py:note`` plus ``case``, ``seq`` and ``t``
* ``{"kind": "case_end", "case", "payload": <case_end_payload>, "seq", "t"}``
* ``{"kind": "run_end", "seq", "t"}``

``replay`` writes these from a finished v3 run folder. ``observe.Observer`` writes the same lines while a run goes on, plus
``settings``, ``query``, ``pool``, ``stations``, ``register`` and, with the film on, ``frame``, ``mask``, ``separation``,
``warp`` and ``merge`` (``observe.py``); the page reads both the same way.

The server's own network calls are the free Street View metadata of the station pano ids, held in memory (``/stations``,
``StationPositions``), and, for an area estimate, the geocoder the run CLI uses. It writes ``targets.csv`` and the saved
inputs (``inputs.py``), and starts a child process only on a request of the page: the free estimate (the run CLI with no
purchase flag), and a Run (``follow`` on owned frames, or a confirmed paid run on a quote of this server followed by
``show``). The dry-run and purchase commands shown to the user are texts to copy, never executed.

Reused as they are, from ``ofs3.report`` (read only, relative import): ``web_map.case_payload``
and its constants (``LEAFLET``, ``TILES``, ``TILES_AERIAL``, ``GRADE_COLOUR``, ``GRADE_NAME``, ``COMPOSED``,
``LEFT_OUT``), ``progress.estimate`` and ``progress.write``, ``readers.case_dirs``. Page style and role words follow
``report/web_map.py``.
"""
import argparse
import csv
import errno
import io
import json
import math
import mimetypes
import os
import shutil
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from ..report import progress, readers, web_map
from . import errors, inputs

# Importing this module changes no environment variable: the BLAS and OpenMP thread variables are left as they are, so a
# run with the map and a run with --no-map use the same threads. Only the detached map server is limited to one thread
# (daemon.start, for each variable the caller has not set), and the runs it starts get the caller's values back
# (Launcher._spawn).

PAGE_FILE = Path(__file__).with_name("page.html")
DEFAULT_PORT = 8765                 # first port tried on 127.0.0.1; an unprivileged port, ours
# The name the page is opened at. Browsers resolve every ``*.localhost`` name to the loopback address themselves, never
# through DNS (RFC 6761 section 6.3), so it needs no hosts file entry and a DNS rebinding page cannot take it.
LOCAL_NAME = "ofs3.localhost"
PORT_TRIES = 50                     # how many consecutive ports are tried before giving up, ours
CHUNK_BYTES = 8 * 1024 * 1024       # most bytes of events.jsonl sent in one /events answer, ours
MAX_BODY = 1024 * 1024              # largest POST body accepted (/targets, /estimate, /run; 1 MiB), ours
MAX_TARGET_CHARS = 200              # longest accepted target text (an address fits), ours
# Words of the page for the roles of a station and for the classes of a frame; ours, the wording of the report page of
# report/web_map.py (checked by tests/test_live_map.py when a copy of that wording is supplied).
ROLE_WORDS = {"main": "main", "plus_t": "next", "minus_t": "previous", "out_plus": "outer next", "out_minus": "outer previous",
              "out2_plus": "second outer next", "out2_minus": "second outer previous",     # the chain beyond the near station
              "out3_plus": "third outer next", "out3_minus": "third outer previous"}
CLASS_WORDS = {"A": "seen front on", "B": "front not confirmed", "C": "in perspective or curved", "X": "discarded"}


_APPEND_LOCK = threading.Lock()
_WRITE_PIECE = 64 * 1024


def append_event(path, event):
    """Append one event as one whole line and flush; an OSError is swallowed so a full disk or a locked file never stops the
    caller. ``replay`` and ``observe.Observer`` both write through it."""
    try:
        line = json.dumps(event, ensure_ascii=False, default=str) + "\n"
    except (TypeError, ValueError):
        return
    with _APPEND_LOCK:
        try:
            with open(path, "a", encoding="utf-8", newline="\n") as out:
                out.write(line)
                out.flush()
        except OSError:
            pass


def read_events(path, offset=0, limit=CHUNK_BYTES):
    """``(events, next_offset, reset)`` read from byte ``offset``: only lines ending in a newline, so a last line still being
    written is left for the next call. Seeks, so the cost follows the new bytes only. ``reset`` is true when the file is
    shorter than ``offset`` (replaced); the read then restarts at byte 0."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return [], 0, offset > 0
    reset = offset > size
    if reset:
        offset = 0
    if offset == size:
        return [], offset, reset
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            raw = fh.read(limit)
    except OSError:
        return [], offset, reset
    cut = raw.rfind(b"\n")
    if cut < 0:
        return [], offset, reset
    events = []
    for line in raw[:cut + 1].split(b"\n"):
        if not line.strip():
            continue
        try:
            # NaN and Infinity are valid for Python's json but not for the browser's JSON.parse (RFC 8259, section 6):
            # read them as null so one non finite number cannot stop the page.
            events.append(json.loads(line.decode("utf-8"), parse_constant=lambda _token: None))
        except (ValueError, UnicodeDecodeError):
            continue
    return events, offset + cut + 1, reset


# Punctuation an address or a coordinate pair needs. None of it ends a double quoted string or expands inside one in
# cmd.exe, PowerShell or a POSIX shell; the typographic apostrophe U+2019 is a single quote, literal inside double quotes.
TARGET_PUNCTUATION = frozenset(" ,.'’-+/()#°")


def _bad_char(text):
    """True when ``text`` holds a character outside the allowlist: letters, combining marks, digits and
    ``TARGET_PUNCTUATION``. An allowlist, not a blocklist: PowerShell also closes a double quoted string on the curly
    quotes U+201C, U+201D and U+201E, so a list of known dangerous characters cannot be complete."""
    return any(not (unicodedata.category(c)[0] in "LMN" or c in TARGET_PUNCTUATION) for c in text)


def _target_from_text(text):
    """``(target, reason)``: ``target`` is ``"lat,lon"`` normalised, or the free text; ``reason`` is set when rejected."""
    text = text.strip()
    if not text:
        return None, "empty"
    if len(text) > MAX_TARGET_CHARS:
        return None, "longer than %d characters" % MAX_TARGET_CHARS
    if _bad_char(text):
        return None, "holds a character other than letters, digits, spaces and , . ' - + / ( ) # °"
    parts = [p.strip() for p in text.split(",")]
    if len(parts) == 2:
        try:
            lat, lon = float(parts[0]), float(parts[1])
        except ValueError:
            return text, None
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None, "latitude or longitude out of range"
        return "%s,%s" % (parts[0], parts[1]), None
    return text, None


# Column names a CSV header row may carry, compared lower case. A first row with a latitude and a longitude column, or
# with a target column, is a header: it is not a target, and the named columns are read in every row after it.
CSV_LAT_NAMES = ("lat", "latitude")
CSV_LON_NAMES = ("lon", "lng", "long", "longitude")
CSV_TEXT_NAMES = ("target", "address", "addr")


def _header_columns(cells):
    """``(lat, lon, text)`` column indexes named by a CSV header row (``lat`` and ``lon``, or ``text`` alone, the other
    two ``None``), or ``None`` when the row is not a header."""
    names = [c.strip().lower() for c in cells]

    def find(options):
        return next((i for i, n in enumerate(names) if n in options), None)

    lat, lon, text = find(CSV_LAT_NAMES), find(CSV_LON_NAMES), find(CSV_TEXT_NAMES)
    if lat is not None and lon is not None:
        return lat, lon, None
    if text is not None:
        return None, None, text
    return None


def _cell(cells, i):
    return cells[i].strip() if i < len(cells) else ""


def parse_targets(text, mode="lines"):
    """``(accepted, rejected)`` from a form text (``mode`` ``lines``: one target per line) or a CSV text (``csv``: one target per
    row, the first column, or the first two when they are two numbers; with a header row naming a latitude and a longitude
    column, or a target or address column, those columns). ``rejected`` is a list of ``{"row", "text", "reason"}``."""
    accepted, rejected = [], []
    if mode == "csv":
        rows, header = [], None
        for cells in csv.reader(io.StringIO(text)):
            if not cells or not any(c.strip() for c in cells):
                continue
            if not rows and header is None:
                header = _header_columns(cells) or ()
                if header:
                    continue
            if header and header[2] is None:
                pair = [_cell(cells, header[0]), _cell(cells, header[1])]
                rows.append(",".join(pair) if _is_pair(pair) else (",".join(pair), "latitude or longitude is not a number"))
            elif header:
                rows.append(_cell(cells, header[2]))
            elif len(cells) >= 2 and _is_pair(cells[:2]):
                rows.append(",".join(c.strip() for c in cells[:2]))
            else:
                rows.append(cells[0])
    else:
        rows = [ln for ln in text.splitlines() if ln.strip()]
    for number, row in enumerate(rows, 1):
        if isinstance(row, tuple):                  # a header named the columns and this row's pair is not two numbers
            (row, reason), target = row, None
        else:
            target, reason = _target_from_text(row)
        if reason:
            rejected.append(dict(row=number, text=row[:60], reason=reason))
        else:
            accepted.append(target)
    return accepted, rejected


def _is_pair(cells):
    try:
        float(cells[0]), float(cells[1])
    except (ValueError, IndexError):
        return False
    return True


def dry_run_command(targets, out_dir):
    """The text of the free metadata walk for ``targets``; shown to the user, never executed.

    The targets follow ``--``, the end of options for ``argparse``: a target that starts with ``-`` (the purchase flag,
    a negative latitude) is then read as a target, never as a flag, so a pasted command cannot turn into a purchase."""
    return 'python -m ofs3.run --out "%s" -- ' % out_dir + " ".join('"%s"' % t for t in targets)


def write_targets(out_dir, targets):
    path = Path(out_dir) / "targets.csv"
    tmp = path.with_name("targets.csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows([["target"]] + [[t] for t in targets])
    os.replace(tmp, path)
    return path


# The budget line the run CLI prints before anything is bought (run/__main__.py, ``plan`` of ``sources.budget``).
BUDGET_RE = re.compile(r"(?P<targets>\d+) addresses, (?P<sides>\d+) street sides: (?P<survey>\d+) survey frames, "
                       r"(?P<usd_survey>[\d.]+) USD to find the buildings; then (?P<per_lo>\d+) to (?P<per_hi>\d+) frames "
                       r"for each building found; addresses alone (?P<lo>\d+) to (?P<hi>\d+) frames, "
                       r"(?P<usd_lo>[\d.]+) to (?P<usd_hi>[\d.]+) USD")
ESTIMATE_TIMEOUT_S = 600            # longest free estimate waited for; a long street walks many metadata points, ours
PACKAGE_ROOT = Path(__file__).resolve().parents[2]     # the folder that holds the ofs3 package: the cwd of the estimate


def estimate_argv(targets, out_dir):
    """The free estimate of ``targets`` as an argument list: the run CLI with no ``--owned`` and no purchase flag, which walks
    the free metadata, prints frames and USD and buys nothing (run/__main__.py). Targets follow ``--``."""
    return [sys.executable, "-m", "ofs3.run", "--out", str(Path(out_dir) / "estimate"), "--no-map", "--no-save", "--"] + list(targets)


def purchase_command(targets, out_dir, cap_frames):
    """The purchase as a text to copy into a terminal, never executed here: buying stays a typed act of the user, who
    sees the frame count and the USD first. ``DATA_DIR`` is the folder of the bought frames, filled in by the user."""
    return ('python -m ofs3.run --buy --cap-frames %d --data-dir "DATA_DIR" --out "%s" -- '
            % (cap_frames, Path(out_dir) / "run") + " ".join('"%s"' % t for t in targets))


def run_estimate(targets, out_dir):
    """Run the free estimate and read its budget line: ``dict(ok, line, numbers, purchase, log)``."""
    text = errors.redact(_cli_text(estimate_argv(targets, out_dir)))
    match = BUDGET_RE.search(text)
    tail = "\n".join(text.strip().splitlines()[-12:])
    if not match:
        return errors.fail(errors.classify(text, "estimate_failed"), line=None, numbers=None, purchase=None, log=tail)
    n = {k: (float(v) if "." in v else int(v)) for k, v in match.groupdict().items()}
    cap = int(n["survey"]) + int(n["hi"])
    return dict(ok=True, line=match.group(0), numbers=n, purchase=purchase_command(targets, out_dir, cap), log=tail)


# ------------------------------------------------------------------------------------------------ selection by clicks
# The selection view of the page sends a JSON body to /estimate: a point list (the run CLI, as the text form), one street
# (``python -m ofs3.run street``, run/street.py main) or an area (the run CLI with ``--radius-m``). Every argv built here
# carries no purchase flag; the purchase is a text to copy, as ``purchase_command``.
# The budget line run/street.py main prints before anything is bought.
STREET_BUDGET_RE = re.compile(r"(?P<points>\d+) points, (?P<stations>\d+) stations of pass (?P<pass_date>\S*), "
                              r"(?P<targets>\d+) compositions after (?P<duplicates>\d+) duplicate mains; (?P<lo>\d+) to "
                              r"(?P<hi>\d+) frames, (?P<usd_lo>[\d.]+) to (?P<usd_hi>[\d.]+) USD if none is owned")
STREET_SIDES = ("left", "right")    # run/street.py --side choices, travelling from --from
MAX_RADIUS_M = 1000.0               # widest area the page may ask for, ours: a wider one walks thousands of metadata points
_ESTIMATE_LOCK = threading.Lock()   # one estimate at a time: each one walks free metadata calls for minutes


def _point(value):
    """``"lat,lon"`` from a ``[lat, lon]`` pair of numbers in range, else ``None``."""
    try:
        lat, lon = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if len(value) != 2 or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return "%.6f,%.6f" % (lat, lon)


def street_argv(a, b, side, out_dir, length_m=None):
    """The free estimate of one side of a street: ``python -m ofs3.run street`` with no ``--owned-data`` and no purchase
    flag, which prints the stations and the budget and buys nothing. ``--from=`` and ``--to=`` carry the value in the same
    argument, so a negative latitude is never read as an option."""
    argv = [sys.executable, "-m", "ofs3.run", "street", "--from=" + a, "--to=" + b, "--side", side,
            "--out", str(Path(out_dir) / "estimate" / ("street_" + side)), "--no-map", "--no-save"]
    return argv + (["--length-m", "%g" % length_m] if length_m else [])


def street_purchase_command(a, b, side, out_dir, cap_frames):
    """The purchase of one street side as a text to copy, never executed here (see ``purchase_command``)."""
    return ('python -m ofs3.run street --buy --cap-frames %d --data-dir "DATA_DIR" --from=%s --to=%s --side %s --out "%s"'
            % (cap_frames, a, b, side, Path(out_dir) / "run" / ("street_" + side)))


def area_argv(name, radius_m, out_dir):
    """The free estimate of an area: the run CLI on a typed street or neighbourhood name, with ``--radius-m`` set from the
    circle drawn on the map. The CLI geocodes the name and walks its own centre: the clicked centre is only drawn."""
    return [sys.executable, "-m", "ofs3.run", "--out", str(Path(out_dir) / "estimate"), "--radius-m", "%g" % radius_m,
            "--no-map", "--no-save", "--", name]


# A station farther than this from the straight line between the two clicks is reported as possibly on another street.
# Display threshold, not a measurement: WALK_FALLBACK_M (run/select.py, 10 m) is how far a point may snap, plus 2 m.
OFF_LINE_WARN_M = 12.0


def street_rules():
    """The numbers the page needs to draw what the street command will walk before any estimate, read from the modules
    that use them: the spacing of the points (``run/street.py`` STEP_M) and the two snap radii (``run/select.py`` SNAP_M,
    WALK_FALLBACK_M). Read from ``config``, where those modules take them from, so serving the page does
    not import the pipeline, cv2 or the model code."""
    from .. import config
    return dict(step_m=config.STREET_STEP_M, snap_m=config.STREET_SNAP_M, walk_fallback_m=config.STREET_WALK_FALLBACK_M,
                warn_off_line_m=OFF_LINE_WARN_M)


def street_network(path, a, b):
    """What the street estimate found, read from its ``network.json`` (``run/street.py`` main) for the page only: the
    stations as ``[lat, lon]``, how many of the 5 m points found no panorama, and the largest distance of a station from
    the line between the clicks. ``None`` when the file is missing or unreadable. Positions are returned, never written."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    (la, oa), (lb, ob) = (map(float, p.split(",")) for p in (a, b))
    kx = 111320.0 * math.cos(math.radians(la))
    bx, by = (ob - oa) * kx, (lb - la) * 111320.0
    seg = (bx * bx + by * by) ** 0.5 or 1.0

    def off(lat, lon):     # distance in metres from the line through the clicks (local flat frame, metres per degree)
        x, y = (lon - oa) * kx, (lat - la) * 111320.0
        return abs(x * by - y * bx) / seg

    stations = [[s["lat"], s["lon"]] for s in d.get("stations") or [] if s.get("lat") is not None and s.get("lon") is not None]
    points = d.get("points") or []
    return dict(stations=stations, points=len(points), points_without_panorama=sum(1 for p in points if not p.get("pano_id")),
                max_off_line_m=round(max((off(*s) for s in stations), default=0.0), 1), warn_off_line_m=OFF_LINE_WARN_M)


def _run_cli(argv, pattern):
    """Run one estimate argv and read its budget line with ``pattern``: ``(match or None, log tail)``."""
    text = errors.redact(_cli_text(argv))
    return pattern.search(text), "\n".join(text.strip().splitlines()[-12:])


def _cli_text(argv):
    """Everything one estimate argv prints. A run past ``ESTIMATE_TIMEOUT_S`` is stopped by ``subprocess.run`` and
    answers a ``TimeoutExpired`` line, which ``errors.classify`` reads as ``estimate_timeout``."""
    try:
        proc = subprocess.run(argv, cwd=str(PACKAGE_ROOT), capture_output=True, text=True, timeout=ESTIMATE_TIMEOUT_S,
                              encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return "TimeoutExpired: the estimate was stopped after %d s" % ESTIMATE_TIMEOUT_S
    return (proc.stdout or "") + (proc.stderr or "")


def _shown(argv):
    """An estimate argv as the command text shown to the user: ``python`` for the interpreter, spaced arguments quoted.
    ``--no-map`` and ``--no-save`` (the server's own children never open a map and never save an input: the page saved it)
    are left out: a typed command should do both."""
    return " ".join(["python"] + ['"%s"' % a if " " in a else a for a in argv[1:] if a not in ("--no-map", "--no-save")])


def _numbers(match):
    return {k: (float(v) if "." in v else int(v)) if re.fullmatch(r"[\d.]+", v) else v
            for k, v in match.groupdict().items()}


def selection_entry(body):
    """The saved input (``inputs.py``) of a selection body of ``/estimate`` or ``/run``, or ``None`` when the body holds no
    valid selection. The same checks as ``selection_estimate`` and ``Launcher.run_argv``: only what the run could take."""
    if not isinstance(body, dict):
        return None
    kind = body.get("kind")
    if kind == "points":
        lines = body.get("lines")
        if lines is None:
            lines = str(body.get("targets") or "").splitlines()
        accepted, _ = parse_targets("\n".join(str(p) for p in lines), "lines")
        return dict(kind=kind, targets=accepted) if accepted else None
    if kind == "street":
        a, b, sides = _point(body.get("from")), _point(body.get("to")), body.get("sides")
        if not a or not b or a == b or not isinstance(sides, list) or not sides:
            return None
        if any(s not in STREET_SIDES for s in sides) or len(set(sides)) != len(sides):
            return None
        return {"kind": kind, "from": a, "to": b, "sides": list(sides)}
    if kind == "area":
        name = body.get("name")
        try:
            radius = float(body.get("radius_m"))
        except (TypeError, ValueError):
            return None
        if not isinstance(name, str) or not (0 < radius <= MAX_RADIUS_M):
            return None
        target, reason = _target_from_text(name)
        return None if reason else dict(kind=kind, name=target, radius_m=radius)
    return None


def quote_entry(spec):
    """The saved input of the paid run a quote of ``Launcher.quote`` stands for (a points list or one street side)."""
    if not isinstance(spec, dict):
        return None
    if spec.get("kind") == "points":
        return dict(kind="points", targets=list(spec.get("targets") or []))
    if spec.get("kind") == "street":
        return {"kind": "street", "from": spec.get("a"), "to": spec.get("b"), "sides": [spec.get("side")]}
    return None


def selection_estimate(body, out_dir):
    """The free estimate of a selection made on the map (``body``, parsed JSON). Returns
    ``dict(ok, kind, command, results=[dict(ok, line, numbers, purchase, log, side?)], error?)``; ``command`` is the CLI
    text shown to the user. Raises nothing for a bad body: it answers ``ok=False`` with the reason."""
    kind = body.get("kind") if isinstance(body, dict) else None
    if kind == "street":
        a, b = _point(body.get("from")), _point(body.get("to"))
        sides = body.get("sides")
        if not a or not b or a == b:
            return errors.fail("bad_selection", "two different street ends are needed", kind=kind)
        if not isinstance(sides, list) or not sides or any(s not in STREET_SIDES for s in sides) or len(set(sides)) != len(sides):
            return errors.fail("bad_selection", "side must be left, right or both", kind=kind)
        runs = []
        for side in sides:
            # run/street.py writes network.json (every panorama with its position) and its metadata cache into --out on
            # every run, the free estimate included. Panorama positions may not be stored (acquisition/metadata.py,
            # Memo), so the estimate runs in a temporary folder, read and removed before this answer is sent. The
            # stations go to the page in this answer only.
            with tempfile.TemporaryDirectory(prefix="ofs3_street_estimate_") as tmp:
                match, log = _run_cli(street_argv(a, b, side, tmp), STREET_BUDGET_RE)
                network = street_network(Path(tmp) / "estimate" / ("street_" + side) / "network.json", a, b)
            if match and not _numbers(match)["stations"]:
                # The walk found no panorama on this side: nothing to buy, so no purchase text and no quote.
                runs.append(errors.fail("no_panorama", side=side, line=match.group(0), numbers=_numbers(match),
                                        purchase=None, log=log, network=network))
            elif match:
                n = _numbers(match)
                runs.append(dict(ok=True, side=side, line=match.group(0), numbers=n, log=log, network=network,
                                 purchase=street_purchase_command(a, b, side, out_dir, int(n["hi"]))))
            else:
                runs.append(errors.fail(errors.classify(log, "estimate_failed"), side=side, line=None, numbers=None,
                                        purchase=None, log=log, network=network))
        command = "\n".join(_shown(street_argv(a, b, s, out_dir)) for s in sides)
        return dict(ok=all(r["ok"] for r in runs), kind=kind, command=command, results=runs)
    if kind == "area":
        name = body.get("name")
        try:
            radius = float(body.get("radius_m"))
        except (TypeError, ValueError):
            radius = float("nan")
        if not isinstance(name, str) or not name.strip():
            return errors.fail("bad_selection", "type the name of the street or neighbourhood: the run geocodes a name, "
                                                "not a circle", kind=kind)
        target, reason = _target_from_text(name.strip())
        if reason:
            return errors.fail("bad_selection", reason, kind=kind)
        if not (0 < radius <= MAX_RADIUS_M):
            return errors.fail("bad_selection", "radius must be above 0 and at most %g m" % MAX_RADIUS_M, kind=kind)
        # Where the run will centre the area: the same geocoder call run/__main__.py read_input makes (free, public), so the
        # page draws it next to the clicked circle. An address answer means one building: the radius is then not used.
        from ..acquisition import http
        from ..run import __main__ as run_cli, geocode
        try:
            place = geocode.search(target, http.make_session())
            centre = dict(lat=place["lat"], lon=place["lon"], label=place.get("label"), kind=place.get("kind"),
                          one_building=run_cli.one_building(target, place)[0])
        except Exception as exc:                     # the CLI below meets the same failure and its log says why
            centre = errors.fail(errors.classify(type(exc).__name__ + ": " + errors.redact(str(exc)), "internal"),
                                 type(exc).__name__)
        argv = area_argv(target, radius, out_dir)
        match, log = _run_cli(argv, BUDGET_RE)
        command = _shown(argv)
        if not match:
            return dict(ok=False, kind=kind, command=command, centre=centre, results=[
                errors.fail(errors.classify(log, "estimate_failed"), line=None, numbers=None, purchase=None, log=log)])
        n = _numbers(match)
        purchase = purchase_command([target], out_dir, int(n["survey"]) + int(n["hi"])).replace(
            "python -m ofs3.run ", "python -m ofs3.run --radius-m %g " % radius, 1)
        return dict(ok=True, kind=kind, command=command, centre=centre,
                    results=[dict(ok=True, line=match.group(0), numbers=n, purchase=purchase, log=log)])
    if kind == "points":
        accepted, rejected = parse_targets("\n".join(str(p) for p in (body.get("lines") or [])), "lines")
        if not accepted:
            return errors.fail("bad_selection", "no valid point", kind=kind, rejected=rejected)
        r = run_estimate(accepted, out_dir)
        return dict(ok=r["ok"], kind=kind, command=dry_run_command(accepted, out_dir), results=[r], rejected=rejected)
    return errors.fail("bad_selection", "kind must be points, street or area", kind=kind)


# Runs started from the map: a Run button, paid runs included. A paid run asks to confirm the payment, then runs to the
# end; the repository runs on other people's machines, so no path of the author's machine is used.
# Free run: `follow` on frames already owned, in a child process that serves its own live map; the page moves there.
# Paid run: only on a quote the server made at a successful free estimate (token, frame cap = the estimate's upper bound,
# never a number from the page), only after the page sends the confirmation; the run CLI buys and composes to the end,
# then `show` replays the run folder into a map and serves it. One run at a time; a paid run does not start while an
# estimate goes on.
RUN_TAIL_LINES = 200                # last lines of the child's output kept for the page, ours
RUN_EXIT_GRACE_S = 2.0              # wait for the reader of an exited child to read its last lines, ours
RUN_URL_WAIT_S = 60.0               # longest wait for a free run's child to print its address (models load after), ours
MAX_QUOTES = 20                     # newest estimate quotes kept for a paid run, ours
_RUN_URL_RE = re.compile(r"live map at (http://\S+?/)")


def paid_argv(quote, run_dir, data_dir):
    """The run CLI of a quoted purchase as an argument list: the same command as the text to copy of the estimate
    (``purchase_command`` / ``street_purchase_command``), with the server's cap, the frames folder and the run folder."""
    if quote["kind"] == "street":
        return [sys.executable, "-m", "ofs3.run", "street", "--buy", "--cap-frames", str(quote["cap"]), "--data-dir",
                str(data_dir), "--from=" + quote["a"], "--to=" + quote["b"], "--side", quote["side"], "--out", str(run_dir),
                "--no-map", "--no-save"]
    return ([sys.executable, "-m", "ofs3.run", "--buy", "--cap-frames", str(quote["cap"]), "--data-dir", str(data_dir),
             "--out", str(run_dir), "--no-map", "--no-save", "--"] + list(quote["targets"]))


class Refusal(ValueError):
    """A run the map refuses before starting anything: ``code`` is the ``errors.CATALOGUE`` entry, the text the detail."""

    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


class Launcher:
    """One run at a time, started from the map.

    ``owned`` is a frames index (``sources.Owned.from_index``) for free points runs; ``data_dir`` an acquisition data dir:
    the frames a free street run composes, and where a paid run stores what it buys. With no ``data_dir`` a paid run
    stores its frames in ``<map folder>/frames``, so the map works on any machine with no path of ours."""

    def __init__(self, out_dir, owned=None, data_dir=None):
        self.out_dir = Path(out_dir).resolve()
        self.owned = str(Path(owned).resolve()) if owned else None
        self.data_dir = str(Path(data_dir).resolve()) if data_dir else None
        self._lock = threading.Lock()
        self.quotes = {}
        self.proc = None
        self.url = None
        self.finished = False
        self.paid = False
        self.lines = []
        self.error_code = None
        self._url_seen = threading.Event()
        self._reader = None
        self._base = self.out_dir / "runs"
        self._children = 0

    def frames_dir(self):
        return Path(self.data_dir) if self.data_dir else self.out_dir / "frames"

    def info(self):
        return dict(points=bool(self.owned), street=bool(self.data_dir), running=self.running(), url=self.url,
                    finished=self.finished, paid=self.paid, code=None if self.proc is None else self.proc.poll(),
                    lines=self.lines[-20:], error_code=self.error_code)

    def running(self):
        return self.proc is not None and self.proc.poll() is None and not self.finished

    # -------------------------------------------------------------------------------------------------- paid quotes
    def quote(self, spec, result):
        """Attach a paid-run quote to one successful estimate ``result``: ``run_token`` and ``run_cap`` (frames), the cap
        being the estimate's upper bound (survey frames included), the same number as the purchase text to copy."""
        n = result.get("numbers") if result.get("ok") else None
        if not n or n.get("hi") is None:
            return
        cap = int(n.get("survey") or 0) + int(n["hi"])
        token = secrets.token_hex(8)
        usd = round(float(n.get("usd_hi") or 0) + float(n.get("usd_survey") or 0), 3)
        self.quotes[token] = dict(spec, cap=cap, usd_hi=usd)
        while len(self.quotes) > MAX_QUOTES:
            self.quotes.pop(next(iter(self.quotes)))
        result["run_token"], result["run_cap"], result["run_usd"] = token, cap, usd

    def quote_selection(self, body, answer):
        """Quotes for the results of ``selection_estimate``: one per street side, one for points; an area gets none (its
        cap covers the survey only, see the estimate text)."""
        kind = body.get("kind") if isinstance(body, dict) else None
        for r in answer.get("results") or []:
            if kind == "street":
                self.quote(dict(kind="street", a=_point(body.get("from")), b=_point(body.get("to")), side=r.get("side")), r)
            elif kind == "points":
                accepted, _ = parse_targets("\n".join(str(p) for p in (body.get("lines") or [])), "lines")
                self.quote(dict(kind="points", targets=accepted), r)

    # ------------------------------------------------------------------------------------------------- free argv
    def run_argv(self, body, run_dir):
        """The ``ofs3.run`` arguments of a free run; raises ``Refusal`` (a ``ValueError``) with the catalogue code and the
        reason shown to the user."""
        kind = body.get("kind")
        if kind == "points":
            if not self.owned:
                raise Refusal("no_frames_index", "no frames index: start the map with serve --owned INDEX to run points on owned frames")
            accepted, _ = parse_targets(str(body.get("targets") or ""), "lines")
            if not accepted:
                raise Refusal("bad_selection", "no valid target")
            return ["--owned", self.owned, "--out", str(run_dir), "--"] + accepted
        if kind == "street":
            if not self.data_dir:
                raise Refusal("no_frames_folder", "no frames folder: start the map with serve --data-dir DIR to run a street on owned frames")
            a, b, sides = _point(body.get("from")), _point(body.get("to")), body.get("sides") or []
            if a is None or b is None:
                raise Refusal("bad_selection", "click both ends of the street")
            if len(sides) != 1 or sides[0] not in ("left", "right"):
                raise Refusal("bad_selection", "choose one side: a run follows one side of the street")
            return ["street", "--from=" + a, "--to=" + b, "--side", sides[0],
                    "--owned-data", self.data_dir, "--out", str(run_dir)]
        raise Refusal("area_terminal", "an area starts with a paid survey of its streets: run it from a terminal")

    # ------------------------------------------------------------------------------------------------- children
    def _spawn(self, cmd, then=None):
        """Start one child detached (``daemon.detached_kwargs``: its own process group or session, no console) so it never dies
        with this server, with its output in ``child_<n>.log`` of the run folder and no pipe; a thread
        follows that file. ``then(code)`` runs when the child exits."""
        from . import daemon
        self._children += 1
        log_path = self._base / ("child_%d.log" % self._children)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        out = open(log_path, "ab")
        env = dict(os.environ)       # a child that computes must not inherit the one-thread limit the map daemon was given (daemon.start)
        for name in env.pop(daemon.THREADS_SET_VAR, "").split(","):
            env.pop(name, None)
        try:
            self.proc = subprocess.Popen(cmd, cwd=str(PACKAGE_ROOT), stdin=subprocess.DEVNULL, stdout=out,
                                         stderr=subprocess.STDOUT, env=env, **daemon.detached_kwargs())
        finally:
            out.close()
        self._reader = threading.Thread(target=self._read, args=(self.proc, log_path, then), daemon=True)
        self._reader.start()

    @staticmethod
    def _log_lines(proc, log_path):
        """The lines the child writes to its log file, as they come; the generator ends once the child has exited and the
        file has been read to its end."""
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            while True:
                line = f.readline()
                if line:
                    yield line
                elif proc.poll() is not None:
                    tail = f.read()                 # what was written between the last read and the exit
                    for rest in tail.splitlines(True):
                        yield rest
                    return
                else:
                    time.sleep(0.05)

    def _read(self, proc, log_path, then=None):
        from ..acquisition import http
        key = http.get_api_key()                    # once per child: the look up may read .env.local from disk
        for line in self._log_lines(proc, log_path):
            line = errors.redact(line.rstrip(), key)    # a traceback can carry a request URL, and with it the key
            self.lines = (self.lines + [line])[-RUN_TAIL_LINES:]
            m = _RUN_URL_RE.search(line)
            if m and self.url is None:
                self.url = m.group(1)
                self._url_seen.set()
                if self.paid:            # `show` prints its address after the replay: the paid run is complete
                    self.finished = True
            if line.startswith("run finished"):
                self.finished = True
        code = proc.wait()
        if then is not None:
            then(code)

    def _fresh(self):
        from . import daemon
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = self.out_dir / "runs" / stamp
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()            # the previous run has finished and only serves its map
        daemon.stop(self._base / "map")      # a followed run hands its map to a daemon of its own: same folder, same port
        self.url, self.finished, self.lines, self.paid, self.error_code = None, False, [], False, None
        self._url_seen = threading.Event()
        self._base, self._children = base, 0
        return base

    def start(self, body):
        """Start a run: free with no ``token``, paid with the ``token`` of an estimate and ``confirm`` true. Returns
        dict(ok, url?, paid?) or dict(ok=False, error)."""
        if not self._lock.acquire(blocking=False):
            return errors.fail("run_busy", "a run is being started; wait for it")
        try:
            if self.running():
                return errors.fail("run_busy", "a run is already going: %s" % self.url)
            if body.get("token") is not None:
                return self._start_paid(body)
            base = self.out_dir / "runs" / time.strftime("%Y%m%d_%H%M%S")
            try:
                argv = self.run_argv(body, base / "run")
            except Refusal as exc:
                return errors.fail(exc.code, str(exc))
            if not self._has_key():
                # `follow` serves its map before the run asks for the key: without this check the page would move to a
                # map that dies a second later.
                return errors.fail("key_missing", "no Street View key in the environment of the map server")
            base = self._fresh()
            base.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-m", "ofs3.live_map", "follow", "--map", str(base / "map"), "--port",
                   str(DEFAULT_PORT), "--no-browser", "--"] + argv
            self._spawn(cmd)
            if not self._wait_url():
                log = "\n".join(self.lines[-20:])
                return errors.fail(errors.classify(log, "run_no_map"), "the run did not start its map", log=log,
                                   code=self.proc.poll())
            return dict(ok=True, url=self.url, map=str(base / "map"), command=_shown(cmd))
        finally:
            self._lock.release()

    @staticmethod
    def _has_key():
        from ..acquisition import http
        try:
            http.require_api_key()
            return True
        except Exception:
            return False

    def _wait_url(self):
        """True once the child printed its address; False when it exits first (a refusal of ``follow`` returns 2 at
        once) or after ``RUN_URL_WAIT_S``. An exited child is given ``RUN_EXIT_GRACE_S`` for its last lines."""
        deadline = time.monotonic() + RUN_URL_WAIT_S
        while not self._url_seen.wait(0.2):
            if self.proc.poll() is not None:
                if self._reader is not None:
                    self._reader.join(RUN_EXIT_GRACE_S)
                return self._url_seen.is_set()
            if time.monotonic() > deadline:
                return False
        return True

    def _start_paid(self, body):
        quote = self.quotes.get(body.get("token"))
        if quote is None:
            return errors.fail("no_quote", "no estimate for this run: estimate the cost first")
        if body.get("confirm") is not True:
            return errors.fail("not_confirmed", "the payment was not confirmed")
        if _ESTIMATE_LOCK.locked():
            return errors.fail("estimate_busy", "an estimate is running; wait for it")
        if not self._has_key():
            return errors.fail("key_missing", "no Street View key in the environment of the map server")
        self.quotes.pop(body.get("token"))   # a quote buys once
        base = self._fresh()
        self.paid = True
        frames = self.frames_dir()
        frames.mkdir(parents=True, exist_ok=True)
        base.mkdir(parents=True, exist_ok=True)
        cmd = paid_argv(quote, base / "run", frames)

        def ended(what):
            def then(code):
                # `show` exits by itself after its idle time (code 0, its address already printed: ``finished``); anything else is a failure
                if code != 0 or not self.finished:
                    self.error_code = errors.classify("\n".join(self.lines), what + "_exit")
                    self.lines = (self.lines + ["%s ended with code %s: no map" % (what, code)])[-RUN_TAIL_LINES:]
                    self.finished = True
            return then

        def replay(code):
            if code == 0:
                from .. import config
                self._spawn([sys.executable, "-m", "ofs3.live_map", "show", "--run", str(base / "run"), "--out",
                             str(base / "map"), "--port", str(DEFAULT_PORT), "--no-browser",
                             "--idle-s", str(config.LIVE_MAP_IDLE_STOP_S)], then=ended("replay"))
            else:
                ended("run")(code)
        self._spawn(cmd, then=replay)
        return dict(ok=True, paid=True, cap=quote["cap"], usd_hi=quote["usd_hi"], frames=str(frames), command=_shown(cmd))


def frame_path(events, case, n):
    """The frame file a ``frame`` event of ``events`` names for ``case`` and ``n``; ``None`` when no event names it or the
    file is not a jpeg or png. The only files ``/frame`` serves: a frame stays where it was bought, never copied."""
    for e in events:
        if e.get("kind") == "frame" and e.get("case") == case and e.get("n") == n and isinstance(e.get("path"), str):
            path = Path(e["path"])
            return path if path.suffix.lower() in (".jpg", ".jpeg", ".png") and path.is_file() else None
    return None


def resolve_under(root, rel):
    """The file ``rel`` under ``root``, or ``None`` when it escapes ``root`` (``..``, absolute path, drive, symlink out)."""
    rel = unquote(rel).replace("\\", "/")
    if not rel or rel.startswith("/") or ":" in rel or any(p == ".." for p in rel.split("/")):
        return None
    root = Path(root).resolve()
    target = (root / rel).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None
    return target if target.is_file() else None


def page_text():
    """``page.html`` with the Leaflet address and the constants of ``report/web_map.py`` filled in."""
    wm = web_map
    const = dict(tiles=wm.TILES, tilesAerial=wm.TILES_AERIAL, gradeColour={k: v for k, v in wm.GRADE_COLOUR.items() if k},
                 gradeName={k: v for k, v in wm.GRADE_NAME.items() if k}, composed=wm.COMPOSED, leftOut=wm.LEFT_OUT,
                 role=ROLE_WORDS, cls=CLASS_WORDS, errors=errors.CATALOGUE, errorPatterns=errors.PATTERNS)
    text = (PAGE_FILE).read_text(encoding="utf-8").replace("__LEAFLET__", wm.LEAFLET)
    return text.replace("__CONST__", json.dumps(const, ensure_ascii=False).replace("</", "<\\/"))


# Decision steps whose value is the pano id a station role took (run/decisions.py notes); the last note of a role wins,
# because a later "move" re-chooses it. Our choice, set from the step names seen in one run of 25 cases.
STATION_STEPS = {"main station": "main", "plus_t": "plus_t", "minus_t": "minus_t"}


# The chain of the principal rule (run/batch.py): the "principal side" note of a station names in ``outer`` the pano of
# the next station of its side, which the run then reads under the next role.
NEXT_ROLE = {"plus_t": "out_plus", "out_plus": "out2_plus", "out2_plus": "out3_plus",
             "minus_t": "out_minus", "out_minus": "out2_minus", "out2_minus": "out3_minus"}


def station_ids(events):
    """``{case: {role: pano_id}}`` from the decision events of a map folder; ids only, no position.

    Outer stations come from the "principal side" notes: the ``outer`` of a station's note is the pano of the next role,
    kept only when a later note of that role shows the run read it (the last ``outer`` of a chain may never be bought)."""
    ids, outer, read = {}, {}, set()
    for event in events:
        if event.get("kind") != "decision" or not event.get("case"):
            continue
        case = event["case"]
        role = STATION_STEPS.get(event.get("step"))
        if role and isinstance(event.get("value"), str):
            ids.setdefault(case, {})[role] = event["value"]
        evidence = event.get("evidence") if event.get("step") == "principal side" else None
        if isinstance(evidence, dict):
            read.add((case, evidence.get("role")))
            nxt = NEXT_ROLE.get(evidence.get("role"))
            if nxt and isinstance(evidence.get("outer"), str):
                outer[(case, nxt)] = evidence["outer"]
    for (case, role), pano in outer.items():
        if (case, role) in read:
            ids.setdefault(case, {})[role] = pano
    return ids


class StationPositions:
    """Positions of the stations a run took, resolved from their pano ids with the free metadata call.

    Kept in memory for the life of the server and not written by it: a map folder stores ids and each serve resolves
    them again (other modules do store pano positions: the frame sidecars of acquisition/streetview.py, network.json
    and owned_index.json of run/street.py). Google Maps Platform, Street View Static API, Image Metadata page: metadata requests are free and use
    no quota (quoted in acquisition/metadata.py). Positions a follow run of the same process already received
    (``observe.KNOWN_POSITIONS``) are used without a call. Without an API key the other ids are not resolved: a
    ``[FALLBACK ALERT]`` is printed once and the answer says why, never an invented position.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._memo = None
        self._session = None
        self._alerted = False

    def resolve(self, events):
        from ..acquisition import http, metadata    # imported on first use: a map without stations needs no network
        from .observe import KNOWN_POSITIONS        # answers already held by a follow run of this process
        ids = station_ids(events)
        searched = searched_ids(events)
        if not ids and not searched:
            return dict(ok=True, reason=None, cases={}, panos={})
        wanted = sorted({p for roles in ids.values() for p in roles.values()} | searched)
        found = {p: dict(status="OK", lat=KNOWN_POSITIONS[p][0], lon=KNOWN_POSITIONS[p][1])
                 for p in wanted if p in KNOWN_POSITIONS}
        missing = [p for p in wanted if p not in found]
        reason = None
        if missing:
            try:
                key = http.require_api_key()
            except ValueError as exc:
                key = None
                with self._lock:
                    if not self._alerted:
                        print("[FALLBACK ALERT] live map: station positions not drawn, %s" % exc, flush=True)
                        self._alerted = True
                reason = "no Street View API key on the server: station positions not resolved"
            if key:
                with self._lock:
                    if self._memo is None:
                        self._memo, self._session = metadata.Memo(), http.make_session()
                found.update(metadata.by_pano_many(missing, self._session, api_key=key, memo=self._memo))
        panos = {p: dict(lat=a["lat"], lon=a["lon"]) for p, a in found.items()
                 if a.get("status") == "OK" and a.get("lat") is not None and a.get("lon") is not None}
        if reason and not panos:
            return dict(ok=False, reason=reason, error_code="key_missing", cases={}, panos={})
        cases = {}
        for case, roles in ids.items():
            for role, pano in roles.items():
                got = found.get(pano) or {}
                if got.get("status") == "OK" and got.get("lat") is not None and got.get("lon") is not None:
                    cases.setdefault(case, {})[role] = dict(lat=got["lat"], lon=got["lon"])
                else:   # withdrawn or failed id: no point, the page keeps "no position recorded"
                    cases.setdefault(case, {})[role] = dict(lat=None, lon=None, status=got.get("status"))
        return dict(ok=not reason, reason=reason, error_code="key_missing" if reason else None, cases=cases, panos=panos)


# Event kinds and decision steps that name a pano the run looked at while searching: the free metadata queries of a
# follow map (``query``, ``pool``) and, for a map replayed from a finished run, the ``walk query`` decisions.
def searched_ids(events):
    """Pano ids of the search of every case: answered queries, pool candidates, walk query decisions."""
    ids = set()
    for e in events:
        kind = e.get("kind")
        if kind == "query" and isinstance(e.get("pano"), str):
            ids.add(e["pano"])
        elif kind == "pool":
            ids.update(c["pano"] for c in e.get("candidates") or [] if isinstance(c.get("pano"), str))
        elif kind == "decision" and e.get("step") == "walk query" and isinstance(e.get("value"), str):
            ids.add(e["value"])
    return ids


def all_events(out_dir):
    """Every event of ``out_dir/events.jsonl``, read chunk by chunk as ``/events`` serves them."""
    events, offset = [], 0
    while True:
        chunk, nxt, _ = read_events(Path(out_dir) / "events.jsonl", offset)
        events += chunk
        if nxt <= offset:
            return events
        offset = nxt


def make_handler(out_dir, page, positions=None, launcher=None, use_inputs=False):
    """The request handler of a map folder. ``use_inputs``: this server reads and writes the per user file of saved inputs
    (``inputs.py``); off by default, so a server made by a test or another program never touches the user's file. ``serve``,
    ``follow`` and the detached map server (``daemon.serve``, started by ``observe.auto_map`` and by ``follow`` once its run
    has ended) turn it on."""
    out_dir = Path(out_dir).resolve()
    positions = positions or StationPositions()
    launcher = launcher or Launcher(out_dir)

    def remember(entry):
        if use_inputs:
            inputs.save(entry, "page")

    class Handler(BaseHTTPRequestHandler):
        server_version = "LiveMap/1"
        timeout = 10    # seconds per socket read: a client that declares a body and sends less frees its thread

        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype):
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            # The answer is written on a blocking socket: with the read timeout still set (``timeout`` above), a Windows
            # 11 host lost the last 64 KiB piece of the 155 KB page in 11 of 400 requests over loopback (the client got
            # 130 677 bytes and waited), and in 0 of 400 once the socket blocks for the writes (measured on one Windows 11 host).
            # The cost: a client that stops reading holds its own thread, not the server.
            self.connection.settimeout(None)
            # Written in 64 KiB pieces: on a Windows 11 host, one 3 MB write over loopback arrived cut (2 937 600 of
            # 3 000 000 bytes, about 19 s) in 48 of 48 trials, and 64 KiB pieces arrived whole in 48 of 48 trials.
            for start in range(0, len(body), _WRITE_PIECE):
                self.wfile.write(body[start:start + _WRITE_PIECE])

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False, default=str), "application/json; charset=utf-8")

        def _foreign(self):
            """Refuse (403) a request that names another host or comes from another page, and say so. Binding to
            127.0.0.1 keeps other machines out, not the pages open in the same browser: without this check a page could
            POST ``targets.csv`` into the run folder, and a DNS rebinding page, whose name resolves to 127.0.0.1, could
            read ``/events`` and ``/files/``. Host must be ``127.0.0.1:<port>``,
            ``localhost:<port>`` or ``ofs3.localhost:<port>`` (``LOCAL_NAME``); an Origin header, when present, must be ``http://`` and one of those. A
            Sec-Fetch-Site header, when present, must be ``same-origin`` or ``none``: a GET embedded by another
            page (an image) carries no Origin, and without this check its load or error event would tell that
            page whether a case folder exists."""
            port = self.server.server_address[1]
            hosts = ("127.0.0.1:%d" % port, "localhost:%d" % port, "%s:%d" % (LOCAL_NAME, port))
            origin = self.headers.get("Origin")
            site = self.headers.get("Sec-Fetch-Site")
            if (self.headers.get("Host") in hosts and (origin is None or origin in ["http://" + h for h in hosts])
                    and site in (None, "same-origin", "none")):
                return False
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0      # a malformed length is refused like any foreign request, 403 and not 500
            if 0 < length <= MAX_BODY:
                self.rfile.read(length)     # draining is what lets the 403 arrive: Windows resets a socket closed
                                            # with unread data; a body over MAX_BODY is not read and is reset
            # HTTP/1.0 already closes after every request; the line states it for a later protocol change
            self.close_connection = True
            self._json(403, errors.explained("foreign_host", "foreign host or origin"))
            return True

        def do_GET(self):
            try:
                if self._foreign():
                    return
                url = urlparse(self.path)
                if url.path in ("/", "/index.html"):
                    self._send(200, page(), "text/html; charset=utf-8")
                elif url.path == "/events":
                    try:
                        start = int(parse_qs(url.query).get("from", ["0"])[0])
                    except ValueError:
                        start = 0
                    events, nxt, reset = read_events(out_dir / "events.jsonl", max(start, 0))
                    self._json(200, dict(events=events, next=nxt, reset=reset))
                elif url.path == "/run":
                    self._json(200, launcher.info())
                elif url.path == "/rules":
                    self._json(200, street_rules())
                elif url.path == "/inputs":
                    self._json(200, dict(ok=True, inputs=inputs.load() if use_inputs else [],
                                         file=str(inputs.path()) if use_inputs else None))
                elif url.path == "/stations":
                    self._json(200, positions.resolve(all_events(out_dir)))
                elif url.path == "/frame":
                    q = parse_qs(url.query)
                    try:
                        path = frame_path(all_events(out_dir), q.get("case", [""])[0], int(q.get("n", ["0"])[0]))
                    except ValueError:
                        path = None
                    if path is None:
                        self._json(404, errors.fail("not_found", "no such frame in this map"))
                    else:
                        self._send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "image/jpeg")
                elif url.path == "/progress":
                    try:
                        self._send(200, (out_dir / "progress.json").read_bytes(), "application/json; charset=utf-8")
                    except OSError:
                        self._json(200, {})
                elif url.path.startswith("/files/"):
                    target = resolve_under(out_dir, url.path[len("/files/"):])
                    if target is None:
                        self._json(404, errors.fail("not_found", "not found"))
                    else:
                        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                        self._send(200, target.read_bytes(), ctype)
                else:
                    self._json(404, errors.fail("not_found", "not found"))
            except (BrokenPipeError, ConnectionError):
                pass
            except Exception as exc:
                try:
                    self._json(500, errors.fail("internal", type(exc).__name__))
                except OSError:
                    pass

        def do_POST(self):
            try:
                if self._foreign():
                    return
                url = urlparse(self.path)
                if url.path not in ("/targets", "/estimate", "/run"):
                    self._json(404, errors.fail("not_found", "not found"))
                    return
                length = int(self.headers.get("Content-Length") or 0)
                if length < 0 or length > MAX_BODY:
                    self._json(413, errors.fail("body_too_large", "body larger than %d bytes" % MAX_BODY))
                    return
                text = self.rfile.read(length).decode("utf-8", errors="replace")
                if url.path == "/run":
                    try:
                        body = json.loads(text)
                    except ValueError:
                        self._json(400, errors.fail("bad_request", "body is not JSON"))
                        return
                    body = body if isinstance(body, dict) else {}
                    # The selection is saved when Run is clicked (free), or when the payment is confirmed (paid): inputs.py.
                    paid_entry = None
                    if body.get("token") is None:
                        remember(selection_entry(body))
                    elif body.get("confirm") is True:
                        paid_entry = quote_entry(launcher.quotes.get(body.get("token")))      # the start takes the quote
                    answer = launcher.start(body)
                    if paid_entry is not None and answer.get("ok"):
                        remember(paid_entry)             # only a run the start accepted is saved
                    self._json(200, answer)
                    return
                if url.path == "/estimate" and (self.headers.get("Content-Type") or "").startswith("application/json"):
                    try:
                        body = json.loads(text)
                    except ValueError:
                        self._json(400, errors.fail("bad_request", "body is not JSON"))
                        return
                    if not _ESTIMATE_LOCK.acquire(blocking=False):
                        self._json(409, errors.fail("estimate_busy", "an estimate is already running; wait for it"))
                        return
                    try:
                        answer = selection_estimate(body, out_dir)
                        launcher.quote_selection(body, answer)
                        remember(selection_entry(body))
                        self._json(200, answer)
                    finally:
                        _ESTIMATE_LOCK.release()
                    return
                mode = parse_qs(url.query).get("mode", ["lines"])[0]
                accepted, rejected = parse_targets(text, "csv" if mode == "csv" else "lines")
                if url.path == "/estimate":
                    if not accepted:
                        self._json(200, errors.fail("bad_selection", "no valid target", rejected=rejected, line=None,
                                                    numbers=None, purchase=None, log=""))
                    else:
                        answer = dict(run_estimate(accepted, out_dir), rejected=rejected)
                        launcher.quote(dict(kind="points", targets=accepted), answer)
                        remember(dict(kind="points", targets=accepted))
                        self._json(200, answer)
                    return
                result = dict(accepted=accepted, rejected=rejected, command=None, file=None)
                if accepted:
                    result["file"] = str(write_targets(out_dir, accepted))
                    remember(dict(kind="points", targets=accepted))
                    result["command"] = dry_run_command(accepted, out_dir)
                self._json(200, result)
            except (BrokenPipeError, ConnectionError):
                pass
            except Exception as exc:
                try:
                    self._json(500, errors.fail("internal", type(exc).__name__))
                except OSError:
                    pass

    return Handler


class ExclusiveServer(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` that refuses a port already bound. ``HTTPServer`` sets ``allow_reuse_address``, and on Windows
    SO_REUSEADDR lets a second socket bind a busy port, so the next-free-port loop of ``make_server`` never moved on
    (two ``serve`` processes were seen holding the same port together). Windows gets SO_EXCLUSIVEADDRUSE instead."""
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(out_dir, port=DEFAULT_PORT, tries=PORT_TRIES, owned=None, data_dir=None, use_inputs=False):
    """A ``ThreadingHTTPServer`` on 127.0.0.1 only: ``port``, or the next free one (``port`` 0: any free one).
    ``use_inputs``: see ``make_handler``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    launcher = Launcher(out_dir, owned, data_dir)
    handler = make_handler(out_dir, page_text, launcher=launcher, use_inputs=use_inputs)
    last = None
    for p in ([0] if port == 0 else range(port, port + tries)):
        try:
            server = ExclusiveServer(("127.0.0.1", p), handler)
            server.daemon_threads = True
            server.launcher = launcher
            return server
        except OSError as exc:
            last = exc
    raise last


# Overlay layers of a case, drawn over its orthophoto in the side panel. Meanings from the thesis
# and orthophoto/grade.py classify: R0 no owner, R1 measured, R2 measured with a caveat, R3 masked.
# Colours are the published palette of the page (thesis figures: ink #2B3238, bordeaux #7B2D3B, grade tones #E6C9CE and
# #B5707C) and the station bronzes of page.html STN; the alpha is ours, chosen so the facade stays readable under a layer.
LAYER_ALPHA = 150
CLASS_LEGEND = ((0, "#2B3238", "R0 no station sees it"), (1, "#E6C9CE", "R1 measured"),
                (2, "#B5707C", "R2 measured with a caveat"), (3, "#7B2D3B", "R3 masked"))
STATION_COLOUR = {"main": "#B07A3F", "minus_t": "#6B3F1D", "out_minus": "#6B3F1D", "plus_t": "#E1BE8A", "out_plus": "#E1BE8A",
                  "out2_minus": "#6B3F1D", "out3_minus": "#6B3F1D", "out2_plus": "#E1BE8A", "out3_plus": "#E1BE8A"}
BOOL_LAYERS = (("building", "#7B2D3B", "building", "cells the owner labels building"),
               ("masked", "#2B3238", "masked", "cells masked: no station saw them clear, or a vehicle or person is kept"),
               ("uncertain", "#B5707C", "uncertain", "cells no station sees clear, drawn from the frontal station"))


def _rgb(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def _paint(codes, legend, path):
    """Write an RGBA png: each ``(value, colour)`` of ``legend`` painted at ``LAYER_ALPHA``, every other cell clear."""
    import numpy as np
    from PIL import Image
    rgba = np.zeros(codes.shape + (4,), np.uint8)
    for value, colour in legend:
        rgba[codes == value] = _rgb(colour) + (LAYER_ALPHA,)
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)


def write_layers(case_dir, dst_dir):
    """Render the masks of ``case_dir/product.npz`` as transparent pngs on the orthophoto crop, into ``dst_dir/layers``,
    and list them in ``dst_dir/layers.json``. Reads only; a case with no product writes nothing and returns ``[]``.
    The window arrays are cut with ``crop_rows`` and ``crop_cols`` (``orthophoto/product.py``); ``class_map_image`` is
    already on the crop and is taken as it is. Each must then equal the size of ``orthophoto.png``; a layer that does
    not is left out with a printed note, never stretched."""
    import numpy as np
    from PIL import Image
    case_dir, dst_dir = Path(case_dir), Path(dst_dir)
    npz, image = case_dir / "product.npz", case_dir / "orthophoto.png"
    if not (npz.is_file() and image.is_file()):
        return []
    with Image.open(image) as im:
        width, height = im.size
    record = json.loads((case_dir / "run_record.json").read_text(encoding="utf-8")) \
        if (case_dir / "run_record.json").is_file() else {}
    out = dst_dir / "layers"
    out.mkdir(parents=True, exist_ok=True)
    layers = []
    with np.load(npz) as z:
        r0, r1 = (int(v) for v in z["crop_rows"])
        c0, c1 = (int(v) for v in z["crop_cols"])

        def cut(key):
            if key not in z.files:
                return None
            a = z[key] if key == "class_map_image" else z[key][r0:r1, c0:c1]
            if a.shape != (height, width):
                print("live map: case %s layer %s is %s, the orthophoto %s; left out" % (case_dir.name, key, a.shape,
                                                                                           (height, width)), flush=True)
                return None
            return a

        classes = cut("class_map_image")
        if classes is not None:
            _paint(classes, [(v, c) for v, c, _ in CLASS_LEGEND], out / "classes.png")
            layers.append(dict(id="classes", label="classes", file="layers/classes.png",
                               legend=[[c, t] for v, c, t in CLASS_LEGEND if (classes == v).any()]))
        owner = cut("owner")
        roles = record.get("stations") or []
        if owner is not None:
            legend = []
            for k in sorted(int(v) for v in np.unique(owner) if v >= 0):
                role = roles[k] if k < len(roles) and isinstance(roles[k], str) else None
                colour = STATION_COLOUR.get(role, "#7C8791")
                legend.append((k, colour, ROLE_WORDS.get(role, "station %d" % k)))
            _paint(owner, [(k, c) for k, c, _ in legend], out / "owner.png")
            layers.append(dict(id="owner", label="station of each cell", file="layers/owner.png",
                               legend=[[c, t] for _, c, t in legend]))
        for key, colour, label, text in BOOL_LAYERS:
            a = cut(key)
            if a is not None:
                _paint(a.astype(bool), [(True, colour)], out / ("%s.png" % key))
                layers.append(dict(id=key, label=label, file="layers/%s.png" % key, legend=[[colour, text]]))
    if (case_dir / "orthophoto_hatched.png").is_file():
        shutil.copyfile(case_dir / "orthophoto_hatched.png", out / "hatched.png")
        layers.append(dict(id="hatched", label="hatched", file="layers/hatched.png", opaque=True,
                           legend=[["#2B3238", "the uncertain cells hatched instead of photographed"]]))
    (dst_dir / "layers.json").write_text(json.dumps(dict(source="product.npz", layers=layers), indent=1),
                                         encoding="utf-8")
    return layers


def add_layers(run_dir, out_dir):
    """Write the layers of every case of ``run_dir`` into an existing map folder ``out_dir``; returns the case count."""
    n = 0
    for case_dir in readers.case_dirs(Path(run_dir)):
        if write_layers(case_dir, Path(out_dir) / "cases" / case_dir.name):
            n += 1
    return n


def record_heading(record, case):
    """The camera heading of a case for the map when ``report.web_map.case_payload`` finds none (a v3 run folder has no
    ``facade.json`` world frame and no ``map_point.json``): the heading the orthophoto was composed at
    (``composition.heading_deg``), else the heading of the inputs (``inputs.heading``). Read only from ``run_record.json``;
    the report and the model are left as they are. Each use prints a ``[FALLBACK ALERT]``; None when neither is there."""
    for key, value in (("composition.heading_deg", (record.get("composition") or {}).get("heading_deg")),
                       ("inputs.heading", (record.get("inputs") or {}).get("heading"))):
        if isinstance(value, (int, float)):
            print("[FALLBACK ALERT] live map: case %s has no world frame, viewing direction taken from run_record %s"
                  % (case, key), flush=True)
            return float(value)
    return None


def case_end_payload(case_dir, out_dir, record=None):
    """The ``case_end`` payload of one finished case folder: ``report.web_map.case_payload``, the heading from the run
    record when the payload has none, and the orthophoto copied with its layers under ``out_dir/cases/<case>/``. Used by
    ``replay`` and by ``observe.Observer`` at the end of each case."""
    case_dir, out_dir = Path(case_dir), Path(out_dir)
    if record is None:
        path = case_dir / "run_record.json"
        record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    payload = web_map.case_payload(out_dir, case_dir)
    if payload.get("heading_deg") is None:
        payload["heading_deg"] = record_heading(record, case_dir.name)
    if payload.get("orthophoto"):
        dst = out_dir / "cases" / case_dir.name / "orthophoto.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(case_dir / "orthophoto.png", dst)
        payload["orthophoto"] = "cases/%s/orthophoto.png" % case_dir.name
        write_layers(case_dir, out_dir / "cases" / case_dir.name)
    return payload


def replay(run_dir, out_dir, speed=2.0):
    """Write ``out_dir/events.jsonl`` from a finished v3 run folder, one decision per tick (``1 / speed`` seconds; ``speed`` 0
    or less: no wait). The orthophoto of each case is copied under ``out_dir/cases/<case>/`` and linked relative to
    ``out_dir``. Returns the number of events. Refuses a folder that already holds events."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "events.jsonl"
    if events_path.exists() and events_path.stat().st_size:
        raise SystemExit(errors.terminal_text("events_exist", "%s already holds events; replay into a new folder"
                                              % events_path))
    cases = readers.case_dirs(run_dir)
    delay = 1.0 / speed if speed and speed > 0 else 0.0
    t0, seq, done_s = time.monotonic(), [0], []
    progress.write(out_dir, progress.estimate(done_s, len(cases)))

    def emit(event):
        seq[0] += 1
        event["seq"], event["t"] = seq[0], round(time.monotonic() - t0, 3)
        append_event(events_path, event)

    for case_dir in cases:
        record = json.loads((case_dir / "run_record.json").read_text(encoding="utf-8"))
        mp = {}
        if (case_dir / "map_point.json").is_file():
            mp = json.loads((case_dir / "map_point.json").read_text(encoding="utf-8"))
        point = mp.get("point_input") or (record.get("inputs") or {}).get("point")
        emit(dict(kind="case_start", case=case_dir.name, point=point))
        path = case_dir / "decisions.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        for line in lines:
            if not line.strip():
                continue
            note = json.loads(line)
            emit(dict(note, kind="decision", case=case_dir.name))
            if delay:
                time.sleep(delay)
        emit(dict(kind="case_end", case=case_dir.name, payload=case_end_payload(case_dir, out_dir, record)))
        done_s.append(float(record.get("seconds") or 0.0))
        progress.write(out_dir, progress.estimate(done_s, len(cases)))
    emit(dict(kind="run_end"))
    return seq[0]


def default_map_dir(run_dir):
    """Where ``show`` writes the map of a run: the sibling folder ``<run>_map``, never inside the run folder."""
    run_dir = Path(run_dir).resolve()
    return run_dir.with_name(run_dir.name + "_map")


def serve(out_dir, port=DEFAULT_PORT, browser=True, owned=None, data_dir=None, idle_s=None):
    """Serve ``out_dir`` until Ctrl+C; print the address and, with ``browser``, open it in the default browser. With ``idle_s``
    it also returns after that many seconds without a request, counted as ``daemon.serve`` counts them (``daemon.track_requests``;
    a run going from the page is activity): the replay a paid run from the page leaves behind must not serve for ever."""
    try:
        server = make_server(out_dir, port, owned=owned, data_dir=data_dir, use_inputs=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) in (10048, 10013) or exc.errno in (errno.EADDRINUSE, errno.EACCES):
            raise SystemExit(errors.terminal_text("port_busy", "Ports %d to %d were tried, the last answered: %s."
                                                  % (port, port + PORT_TRIES - 1, exc)))
        raise
    port = server.server_address[1]
    url = "http://%s:%d/" % (LOCAL_NAME, port)
    print("live map at %s (also http://127.0.0.1:%d/), folder %s; Ctrl+C stops it" % (url, port,
                                                                                         Path(out_dir).resolve()),
          flush=True)
    if browser:
        import webbrowser
        webbrowser.open(url)
    if idle_s is not None:
        from . import daemon
        last = daemon.track_requests(server)
    try:
        if idle_s is None:
            server.serve_forever()
        else:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            while time.monotonic() - last[0] <= idle_s:
                time.sleep(daemon.POLL_S)
                if server.launcher.running():
                    last[0] = time.monotonic()
            print("live map: idle for %g s; stopped" % idle_s, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if idle_s is not None:
            server.shutdown()
        server.server_close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("show", help="map of a finished run in one step: replay it (no wait) next to the run, then serve "
                                    "it and open http://%s:<port>/" % LOCAL_NAME)
    o.add_argument("--run", required=True)
    o.add_argument("--out", help="map folder (default: <run>_map next to the run; an existing map is served as it is)")
    o.add_argument("--port", type=int, default=DEFAULT_PORT)
    o.add_argument("--no-browser", action="store_true", help="print the address, do not open the browser")
    o.add_argument("--stop", action="store_true", help="stop the map server this run left running (started by ofs3.run)")
    o.add_argument("--idle-s", type=float, help="stop after this many seconds without a request (default: serve until Ctrl+C)")
    s = sub.add_parser("serve", help="serve the page and the events of --out on 127.0.0.1")
    s.add_argument("--out", required=True)
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--no-browser", action="store_true", help="print the address, do not open the browser")
    s.add_argument("--owned", help="frames index: the Run button runs points on these owned frames (nothing bought)")
    s.add_argument("--data-dir", help="acquisition data dir: where 'Buy and run from the map' stores the frames it buys (default <out>/frames), and the frames the Run button composes a street side from (nothing bought)")
    d = sub.add_parser("daemon", help="the map server of a run, as a process of its own (started by ofs3.run, see daemon.py)")
    d.add_argument("--out", required=True)
    d.add_argument("--port", type=int, required=True)
    d.add_argument("--run-pid", type=int)
    d.add_argument("--idle-s", type=float, help="stop after this many seconds without a request once the run has ended")
    d.add_argument("--no-browser", action="store_true", help="do not open the browser")
    d.add_argument("--owned")
    d.add_argument("--data-dir")
    r = sub.add_parser("replay", help="write events.jsonl in --out from a finished run folder")
    r.add_argument("--run", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--speed", type=float, default=2.0, help="decisions per second; 0 for no wait")
    y = sub.add_parser("layers", help="add the mask layers of a finished run to an existing map folder")
    y.add_argument("--run", required=True)
    y.add_argument("--out", required=True)
    f = sub.add_parser("follow", help="run ofs3.run on owned frames and follow it on the map while it works "
                                      "(the arguments of ofs3.run after --; never buys)")
    f.add_argument("--map", required=True, help="new map folder")
    f.add_argument("--port", type=int, default=DEFAULT_PORT)
    f.add_argument("--no-browser", action="store_true", help="print the address, do not open the browser")
    f.add_argument("--no-serve", action="store_true", help="write the map only; serve it with the serve subcommand")
    f.add_argument("run_args", nargs=argparse.REMAINDER, help="-- then the arguments of ofs3.run, with --owned INDEX")
    args = ap.parse_args(argv)
    if args.cmd == "follow":
        from .observe import follow_main
        return follow_main(argparse.Namespace(**dict(vars(args), run_args=args.run_args[1:] if args.run_args[:1] == ["--"]
                                                     else args.run_args)))
    if args.cmd == "daemon":
        from . import daemon
        return daemon.serve(args.out, args.port, owned=args.owned, data_dir=args.data_dir, browser=not args.no_browser,
                            idle_s=args.idle_s, run_pid=args.run_pid)
    if args.cmd == "show" and args.stop:
        from . import daemon
        out = Path(args.out) if args.out else default_map_dir(args.run)
        stopped = daemon.stop(out)
        print("map server of %s %s" % (out, "stopped" if stopped else "not stopped (see the line above if there is one)"), flush=True)
        return 0
    if args.cmd == "show":
        out = Path(args.out) if args.out else default_map_dir(args.run)
        events = out / "events.jsonl"
        if events.is_file() and events.stat().st_size:
            print("map already written in %s, served as it is" % out, flush=True)
        else:
            n = replay(args.run, out, 0)
            print("replay done: %d events in %s" % (n, events), flush=True)
        serve(out, args.port, browser=not args.no_browser, idle_s=args.idle_s)
    elif args.cmd == "serve":
        serve(args.out, args.port, browser=not args.no_browser, owned=args.owned, data_dir=args.data_dir)
    elif args.cmd == "layers":
        print("layers written for %d cases in %s" % (add_layers(args.run, args.out), args.out), flush=True)
    else:
        n = replay(args.run, args.out, args.speed)
        print("replay done: %d events in %s" % (n, Path(args.out) / "events.jsonl"))


def map_main(argv=None):
    """The ``ofs3-map`` command: ``show`` without the subcommand word (``ofs3-map --run OUT``)."""
    import sys
    return main(["show"] + (sys.argv[1:] if argv is None else list(argv)))
