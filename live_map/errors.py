"""The errors of the live map, in one place: what the user sees, why it happens, and what to do.

Every error the live map user can meet is shown in plain words, with its cause and what to do.

* ``CATALOGUE``: ``{code: {title, cause, todo}}``. ``server.py`` answers ``error_code`` next to its ``error`` text, and
  the page receives this catalogue through ``server.page_text`` (``__CONST__``), so the page holds no copy of it.
* ``PATTERNS`` and ``classify(text)``: the code of a log text printed by the run CLI or by a child process, in order,
  first match wins. The texts are those the package prints (checked on outputs of the real CLI with faked metadata
  answers, ``tests/test_live_map.py``): ``acquisition/http.py`` ``require_api_key``, the Street View statuses of
  ``acquisition/metadata.py`` carried by ``geometry/street_direction.TransportFailure`` (``run/street.py``,
  ``run/walk.py``, ``run/select.py``, ``run/batch.py``), ``acquisition/streetview.py`` ``CapExceeded`` and
  ``DataDirLocked``, ``run/geocode.py`` ``GeocodeError``, ``live_map/observe.py`` ``follow`` refusals.
* ``fail(code, error, **extra)``: the ``ok=False`` answer of the server, ``error`` being the short text it always sent.
* ``redact(text)``: a text with the Street View key removed (``acquisition/http.py`` ``redact``), applied to every
  log line the server sends to the page.

The patterns are plain alternations of literal words, so the same source works as a Python and a JavaScript regex.
Status meanings: Google Maps Platform, Street View Static API, Image Metadata page, as quoted in
``acquisition/metadata.py`` (OVER_QUERY_LIMIT, REQUEST_DENIED, UNKNOWN_ERROR "often temporary").
"""
import re

CATALOGUE = {
    "key_missing": dict(
        title="No Street View key",
        cause="The map server found no Street View API key. Estimates and runs ask Street View for free metadata, and "
              "even those calls need a key; nothing is bought without one either.",
        todo="Stop the map (Ctrl+C). Set the key in the same terminal (PowerShell: $env:OFS3_GSV_API_KEY = \"your key\"; "
             "bash: export OFS3_GSV_API_KEY=your key) or write OFS3_GSV_API_KEY=your key in a .env.local file next to "
             "the package. Then start the map again."),
    "key_denied": dict(
        title="Street View refused the key",
        cause="Street View answered REQUEST_DENIED: the key is not accepted for the Street View Static API.",
        todo="In the Google Cloud console check that the key is copied whole, that the Street View Static API is enabled "
             "in its project, that the project has billing turned on, and that no restriction of the key blocks this "
             "computer. Then set the key again and restart the map."),
    "quota": dict(
        title="Street View quota reached",
        cause="Street View answered OVER_QUERY_LIMIT: too many requests in a short time, or a quota of the key is used up.",
        todo="Wait a few minutes and try again. If it repeats, look at the quotas of the key in the Google Cloud console."),
    "tls": dict(
        title="Secure connection failed",
        cause="The secure connection to Street View could not be verified (TLS_ERROR). This happens on networks that "
              "inspect secure traffic, such as a company proxy or an antivirus.",
        todo="Try another network. On a company network, ask that its certificate be installed in the system store: "
             "the package trusts the certificates of the system."),
    "network": dict(
        title="No answer from Street View",
        cause="The network failed or Street View answered with a temporary error (NETWORK_ERROR or UNKNOWN_ERROR).",
        todo="Check the internet connection and try again in a minute."),
    "no_panorama": dict(
        title="No Street View panorama here",
        cause="The free metadata found no panorama along the line or near the point: Street View has not driven there, "
              "or the clicks are off the road.",
        todo="Click both ends on the road itself, or choose another place."),
    "geocode_failed": dict(
        title="Name not found",
        cause="The French address service found nothing usable for the typed name. Names are geocoded in France only.",
        todo="Type the name as written on the street sign, with the city (for example: rue de Rivoli, Paris), or "
             "select points or a street instead."),
    "estimate_timeout": dict(
        title="The estimate took too long",
        cause="The free estimate was stopped at the time limit of the map server: a long street or a wide area walks "
              "many metadata points.",
        todo="Estimate a shorter piece of street or a smaller radius, or run the command shown above in a terminal, "
             "which has no time limit."),
    "estimate_failed": dict(
        title="The estimate did not finish",
        cause="The run command ended without printing its cost. Its last lines are under details.",
        todo="Read the last line of the details. If it names a missing package, install the package again "
             "(docs/ENVIRONMENT.md). Otherwise run the command shown above in a terminal to see the whole message."),
    "estimate_busy": dict(
        title="An estimate is already running",
        cause="The map runs one estimate at a time, and no purchase starts while one runs: each estimate walks free "
              "metadata calls, for minutes on a long street.",
        todo="Wait for it to finish, then try again."),
    "run_busy": dict(
        title="A run is already going",
        cause="The map starts one run at a time.",
        todo="Wait for it to end, or open its map at the address shown."),
    "no_quote": dict(
        title="Estimate the cost first",
        cause="A purchase starts only from an estimate made by this map server, and each estimate buys once. This one is "
              "missing, already used, or the server was restarted since.",
        todo="Press Estimate again, then the Buy button of the new estimate."),
    "not_confirmed": dict(
        title="Payment not confirmed",
        cause="A purchase needs an explicit yes.",
        todo="Press Buy and run from the map, then Yes, pay and run."),
    "no_frames_index": dict(
        title="No owned frames for points",
        cause="Run on owned frames needs the index of the frames already bought, and the map was started without one.",
        todo="Start the map with serve --out DIR --owned INDEX, or estimate and use Buy and run from the map."),
    "no_frames_folder": dict(
        title="No owned frames for a street",
        cause="Run on owned frames needs the folder of the frames already bought, and the map was started without one.",
        todo="Start the map with serve --out DIR --data-dir FRAMES, or estimate and use Buy and run from the map."),
    "bad_selection": dict(
        title="The selection is not complete",
        cause="The selection cannot be estimated or run as it is (the reason is under details).",
        todo="Follow the hint under the mode buttons: two ends on the road for a street, one side for a run, at least "
             "one valid point, a typed name for an area."),
    "area_terminal": dict(
        title="An area runs from a terminal",
        cause="An area starts with a paid survey of its streets, and the buildings the survey finds set the rest of the "
              "cost, so the map cannot quote the whole run.",
        todo="Copy the purchase command of the estimate into a terminal."),
    "run_no_map": dict(
        title="The run did not open its map",
        cause="The run process ended, or printed no map address in time. Its last lines are under details.",
        todo="Read the last line of the details. Common causes: no Street View key, a map folder already used, a "
             "missing package."),
    "run_exit": dict(
        title="The run stopped with an error",
        cause="The run process ended with an error code before its map was made. Frames already bought stay in the "
              "frames folder; a later purchase skips the frames already owned.",
        todo="Read the last line of the details, remove its cause, then estimate and run again."),
    "replay_exit": dict(
        title="The map of the run could not be made",
        cause="The run finished, but replaying it into a map failed.",
        todo="The run folder is kept. Open it in a terminal with python -m ofs3.live_map show --run RUN_FOLDER to see "
             "the whole message (the folder is named in the details)."),
    "cap_exceeded": dict(
        title="Frame cap reached, nothing bought",
        cause="The cap counts every paid attempt recorded in the frames folder, earlier purchases included, and this "
              "purchase would cross it. Nothing was bought.",
        todo="Start the map with a new frames folder (serve --data-dir NEW_FOLDER), or buy from a terminal with a larger "
             "--cap-frames."),
    "data_dir_locked": dict(
        title="Frames folder in use",
        cause="Another purchase holds the lock of the same frames folder.",
        todo="Wait for that purchase to end. If none is running, the lock is stale: the acquisition command releases it "
             "with --break-lock (acquisition/cli.py), only when no other purchase runs."),
    "missing_package": dict(
        title="A Python package is missing",
        cause="The run needs a package that is not installed in this Python.",
        todo="Install the package again as docs/ENVIRONMENT.md says, in the same Python that runs the map."),
    "memory": dict(
        title="Not enough memory",
        cause="The computer ran out of memory during the run.",
        todo="Close other programs and run fewer targets at once."),
    "events_exist": dict(
        title="Map folder already used",
        cause="The folder already holds the events of another run, and a map never mixes two runs.",
        todo="Choose a new folder for --map or --out."),
    "follow_refused": dict(
        title="follow composes owned frames only",
        cause="follow never buys: it needs frames already bought (--owned INDEX, or --owned-data DIR for a street).",
        todo="Buy first (Buy and run from the map, or the purchase command in a terminal), then follow on those frames."),
    "server_unreachable": dict(
        title="The map server does not answer",
        cause="The serve process was stopped (Ctrl+C or its terminal closed), or the run whose map this is ended with an "
              "error and took its map down.",
        todo="Look at the terminal where the map was started: its last lines say why. Start the map again with the same "
             "command; the first map keeps its own address."),
    "foreign_host": dict(
        title="Opened from the wrong address",
        cause="The map answers only at ofs3.localhost, localhost or 127.0.0.1 with its own port, and only to its own page, "
              "so that other web pages cannot read it.",
        todo="Open the address the terminal printed, for example http://ofs3.localhost:8765/."),
    "body_too_large": dict(
        title="Too much text",
        cause="The list sent to the map server is larger than it accepts.",
        todo="Split the targets into smaller lists."),
    "bad_request": dict(
        title="Request not understood",
        cause="The map server could not read what the page sent. The page and the server may come from different versions.",
        todo="Reload the page."),
    "not_found": dict(
        title="Not found",
        cause="The map server has no such page or file.",
        todo="Open the address the terminal printed."),
    "port_busy": dict(
        title="No free port",
        cause="Every port tried is taken, often by earlier maps still running.",
        todo="Close the terminals of old maps, or pass --port with another number."),
    "internal": dict(
        title="Unexpected error in the map server",
        cause="The map server met an error it does not know (named under details).",
        todo="Reload the page. If it repeats, copy the details and the last lines of the terminal into an issue."),
}

# (code, pattern) in order, first match wins. The more specific causes come before the generic ones: a run log that
# names REQUEST_DENIED also ends with a Python traceback.
PATTERNS = (
    ("key_missing", r"no API key: set"),
    ("key_denied", r"REQUEST_DENIED"),
    ("quota", r"OVER_QUERY_LIMIT"),
    ("tls", r"TLS_ERROR|SSLError|CERTIFICATE_VERIFY_FAILED"),
    ("network", r"NETWORK_ERROR|UNKNOWN_ERROR|ConnectionError|NameResolutionError|Max retries exceeded"),
    ("cap_exceeded", r"CapExceeded|exceeds the cap of"),
    ("data_dir_locked", r"DataDirLocked|another fetch is running"),
    ("geocode_failed", r"GeocodeError"),
    ("events_exist", r"already holds events"),
    ("port_busy", r"WinError 10048|WinError 10013|Address already in use"),
    ("follow_refused", r"follow never buys|follow needs --owned"),
    ("missing_package", r"ModuleNotFoundError|No module named"),
    ("memory", r"MemoryError"),
    ("estimate_timeout", r"TimeoutExpired"),
    ("no_panorama", r"NO_PANORAMA|no panorama within"),
)
_COMPILED = tuple((code, re.compile(p)) for code, p in PATTERNS)


def classify(text, default=None):
    """The catalogue code of the first pattern found in ``text``, else ``default``."""
    text = text or ""
    for code, rx in _COMPILED:
        if rx.search(text):
            return code
    return default


def fail(code, error=None, /, **extra):
    """The ``ok=False`` answer of the server: ``error_code`` from the catalogue and ``error``, the short text the server
    always sent (the catalogue title when none is given)."""
    assert code in CATALOGUE, code
    return dict(extra, ok=False, error_code=code, error=error or CATALOGUE[code]["title"])


def explained(code, error=None, /, **extra):
    """``fail`` with the title, cause and what to do written out: for an answer the user reads with no page around it
    (the 403 of a foreign host replaces the whole page)."""
    return dict(fail(code, error, **extra), **CATALOGUE[code])


_LOOK_UP = object()


def redact(text, api_key=_LOOK_UP):
    """``text`` with the Street View key and every ``key=`` and ``signature=`` query value replaced by ``REDACTED``. The
    key is looked up as the run CLI looks it up (``acquisition/http.py`` ``get_api_key``), so the text the page gets cannot
    carry it. A caller
    that redacts many lines passes ``api_key`` resolved once: with no key in the environment the look up reads
    ``.env.local`` from disk (434 us a line against 3.2 us, measured on one host)."""
    if not text:
        return text
    from ..acquisition import http
    return http.redact(text, http.get_api_key() if api_key is _LOOK_UP else api_key)


def terminal_text(code, detail=None):
    """One block for a terminal: title, cause, what to do, and the detail line when given."""
    e = CATALOGUE[code]
    return "%s.%s\n  Why: %s\n  What to do: %s" % (e["title"], (" " + detail) if detail else "", e["cause"], e["todo"])
