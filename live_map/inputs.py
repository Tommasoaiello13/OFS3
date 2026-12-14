"""The inputs a user chose, saved for the next run: one file per user, read by the map page and by ``ofs3.run --inputs``.

Where: ``$OFS3_INPUTS`` when set, else ``~/.ofs3/inputs.json``. One file for every map and every run folder, so a selection
made on one map is listed on the next. Shape: ``{"version": 1, "entries": [entry, ...]}``. An entry is one of

* ``dict(kind="points", targets=["lat,lon" or an address, ...])``
* ``dict(kind="street", from="lat,lon", to="lat,lon", sides=["left", "right"])``
* ``dict(kind="area", name="street or neighbourhood", radius_m=250.0)``

plus the bookkeeping the module adds: ``id`` (a short stable hash of the content), ``saved_at``, ``last_used``, ``source``
(``page`` or ``cli``) and ``command`` (the CLI text of the entry). Two saves of the same content are one entry: the second
only updates ``last_used``. What is stored is what the user typed or clicked, never a Street View answer (a clicked point is
the user's own data; the panorama positions stay in memory, ``observe.py`` text).

Nothing here may fail a run or a request: a file that cannot be read or written prints one ``[FALLBACK ALERT]`` and the
caller goes on. What can and cannot be lost:

* A file that cannot be parsed is renamed ``inputs.json.broken_<stamp>``, never deleted, and a new list starts.
* A file that cannot be read at all (a lock of another program, a permission error) is never treated as empty: it is copied to
  ``inputs.json.broken_<stamp>`` as far as it can be, nothing is saved and the file is not touched.
* Every save takes a lock file (``inputs.json.lock``, created exclusively, up to ``LOCK_WAIT_S`` of retries, taken over when
  older than ``LOCK_STALE_S``), writes a temporary file of its own (process id and a random part in its name) and moves it over
  the old one with ``os.replace``; two processes saving together therefore both end up in the file. A save that cannot get the
  lock is not made and says so.
* The file keeps at most ``MAX_ENTRIES`` entries; a save past that moves the least recently used ones to
  ``inputs.json.dropped`` (appended, one JSON line each) and prints an alert.
* What stays possible: a process killed between taking the lock and releasing it leaves a lock file, taken over after
  ``LOCK_STALE_S`` seconds; a disk that fails during ``os.replace`` leaves the old file whole.
"""
import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

ENV_VAR = "OFS3_INPUTS"
VERSION = 1
KINDS = ("points", "street", "area")
STREET_SIDES = ("left", "right")
CONTENT_KEYS = ("kind", "targets", "from", "to", "sides", "name", "radius_m")
LAT_LON = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")
_LOCK = threading.Lock()
MAX_ENTRIES = 500                   # most entries kept in the file (about 200 KB); a save past it drops the oldest used, ours
LOCK_WAIT_S = 5.0                   # longest wait for the lock file of another process, ours
LOCK_STALE_S = 60.0                 # a lock file older than this is a dead process's and is taken over, ours
_monotonic, _wall, _sleep = time.monotonic, time.time, time.sleep      # bound at import: ``time`` is replaced by some tests


class Unreadable(Exception):
    """The inputs file exists and could not be read, or its lock could not be had: it must be neither listed as empty nor
    overwritten."""


def path():
    """The inputs file: ``$OFS3_INPUTS`` or ``~/.ofs3/inputs.json``."""
    env = os.environ.get(ENV_VAR)
    return Path(env) if env else Path.home() / ".ofs3" / "inputs.json"


def _alert(text):
    print("[FALLBACK ALERT] saved inputs: " + text, flush=True)


def _key(text):
    """``text`` as ``lat,lon`` to six decimals when it is a point, else the text with its case and spaces folded: two ways of
    typing one input are one entry. Only the key is normalised, the text is stored as it was typed."""
    m = LAT_LON.match(str(text))
    return "%.6f,%.6f" % (float(m[1]), float(m[2])) if m else " ".join(str(text).lower().split())


def content_of(entry):
    """The part of ``entry`` that decides whether two entries are the same input, as a plain dict, or ``None`` when ``entry``
    is not a well formed input. Kind, targets, ends, sides, name and radius: nothing else counts."""
    if not isinstance(entry, dict):
        return None
    kind = entry.get("kind")
    if kind == "points":
        targets = entry.get("targets")
        if not isinstance(targets, list) or not targets or not all(isinstance(t, str) and t.strip() for t in targets):
            return None
        return dict(kind=kind, targets=[_key(t) for t in targets])
    if kind == "street":
        a, b, sides = entry.get("from"), entry.get("to"), entry.get("sides")
        if not (isinstance(a, str) and isinstance(b, str) and LAT_LON.match(a) and LAT_LON.match(b)):
            return None
        if not isinstance(sides, list) or not sides or any(s not in STREET_SIDES for s in sides):
            return None
        return {"kind": kind, "from": _key(a), "to": _key(b), "sides": sorted(set(sides))}
    if kind == "area":
        name = entry.get("name")
        try:
            radius = float(entry.get("radius_m"))
        except (TypeError, ValueError):
            return None
        if not isinstance(name, str) or not name.strip() or not radius > 0:
            return None
        return dict(kind=kind, name=_key(name), radius_m=round(radius, 1))
    return None


def entry_id(entry):
    """Short stable id of the content of ``entry``: ten hex digits of the SHA-256 of its canonical JSON."""
    content = content_of(entry)
    if content is None:
        return None
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()[:10]


def command_text(entry, out="OUT"):
    """The CLI text that runs ``entry`` (shown on the page, kept in the file); ``out`` is the run folder."""
    kind = entry.get("kind")
    if kind == "points":
        return "python -m ofs3.run --out %s -- " % out + " ".join('"%s"' % t for t in entry["targets"])
    if kind == "street":
        return "\n".join("python -m ofs3.run street --from=%s --to=%s --side %s --out %s" % (entry["from"], entry["to"], s, out)
                         for s in entry["sides"])
    return 'python -m ofs3.run --out %s --radius-m %g -- "%s"' % (out, float(entry["radius_m"]), entry["name"])


def _stamp_name(file):
    """A free ``<file>.broken_<stamp>`` name next to ``file``."""
    moved = Path(file).with_name(Path(file).name + ".broken_" + time.strftime("%Y%m%d_%H%M%S"))
    for n in range(2, 1000):            # two broken files in one second are two files: nothing is overwritten
        if not moved.exists():
            break
        moved = Path(file).with_name("%s.broken_%s_%d" % (Path(file).name, time.strftime("%Y%m%d_%H%M%S"), n))
    return moved


def _read_raw(file):
    """The entries of ``file``: ``[]`` when it does not exist; a file that cannot be parsed is renamed and ``[]`` is
    answered, with an alert. A file that cannot be read at all raises ``Unreadable`` (after a best effort copy to
    ``.broken_<stamp>`` and an alert): the caller must not treat it as empty."""
    try:
        text = Path(file).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError as exc:
        copy = _stamp_name(file)
        try:
            shutil.copy2(file, copy)
            kept = "copied to %s" % copy.name
        except OSError:
            kept = "could not be copied either"
        _alert("%s cannot be read (%s); the file is left as it is and %s; nothing is saved until it can be read"
               % (file, type(exc).__name__, kept))
        raise Unreadable(str(file)) from exc
    try:
        entries = json.loads(text)["entries"]
        if not isinstance(entries, list):
            raise ValueError("entries is not a list")
        return [e for e in entries if isinstance(e, dict)]
    except (ValueError, KeyError, TypeError):
        moved = _stamp_name(file)
        try:
            os.replace(file, moved)
            _alert("%s is not a valid inputs file; kept as %s, a new list starts" % (file, moved.name))
        except OSError as exc:
            _alert("%s is not a valid inputs file and could not be moved (%s)" % (file, type(exc).__name__))
        return []


def load(file=None):
    """Every saved input, the most recently used first. Never raises; a missing file is an empty list."""
    try:
        entries = [e for e in _read_raw(file or path()) if content_of(e) is not None]
    except Unreadable:
        return []                       # listed as empty for the page only: the file is not touched
    # A used entry moves to the end of the file (``save``), so the position settles two uses in the same second.
    ranked = sorted(enumerate(entries), key=lambda ie: (str(ie[1].get("last_used") or ie[1].get("saved_at") or ""), ie[0]),
                    reverse=True)
    return [e for _, e in ranked]


class _FileLock:
    """A lock file next to the inputs file, created with ``O_CREAT | O_EXCL`` (the same on Windows and POSIX), retried for
    ``LOCK_WAIT_S`` and taken over when it is older than ``LOCK_STALE_S``. ``Unreadable`` is raised when it cannot be had."""

    def __init__(self, file):
        self.lock = Path(file).with_name(Path(file).name + ".lock")

    def __enter__(self):
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        deadline = _monotonic() + LOCK_WAIT_S
        while True:
            try:
                os.close(os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return self
            except FileExistsError:
                try:
                    if _wall() - self.lock.stat().st_mtime > LOCK_STALE_S:
                        self.lock.unlink()          # a dead process's lock: taken over
                        continue
                except OSError:
                    continue
                if _monotonic() > deadline:
                    _alert("%s is held by another process for more than %g s; nothing is saved" % (self.lock.name, LOCK_WAIT_S))
                    raise Unreadable("%s is locked" % self.lock)
                _sleep(0.05)

    def __exit__(self, *exc):
        try:
            self.lock.unlink()
        except OSError:
            pass
        return False


def _cap(entries, file):
    """``entries`` without the least recently used ones past ``MAX_ENTRIES``; those are appended to ``<file>.dropped``."""
    if len(entries) <= MAX_ENTRIES:
        return entries
    dropped, kept = entries[:len(entries) - MAX_ENTRIES], entries[len(entries) - MAX_ENTRIES:]
    side = Path(file).with_name(Path(file).name + ".dropped")
    with open(side, "a", encoding="utf-8") as out:
        for e in dropped:
            out.write(json.dumps(e, ensure_ascii=False) + "\n")
    _alert("%s holds more than %d entries; the %d least recently used were moved to %s" % (file, MAX_ENTRIES, len(dropped), side.name))
    return kept


def save(entry, source="page", command=None, file=None):
    """Save ``entry`` (kind and content as in the module text). New content is appended with ``saved_at``, ``last_used``,
    ``source``, ``command`` and ``id``; a known content only gets a new ``last_used``. The file is written whole to a
    temporary name and moved over the old one (``os.replace``), so a reader never sees half a file. Returns the stored
    entry, or ``None`` when ``entry`` is not an input or the file cannot be written (an alert says so): a run or a request
    never fails on this."""
    try:
        content = content_of(entry)
        if content is None:
            return None
        file = Path(file or path())
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with _LOCK, _FileLock(file):
            entries = _read_raw(file)
            known = next((e for e in entries if content_of(e) == content), None)
            if known is not None:
                known["last_used"] = now
                entries.remove(known)
                entries.append(known)
                stored = known
            else:
                clean = {k: v for k, v in entry.items() if k in CONTENT_KEYS}
                stored = dict(id=entry_id(entry), saved_at=now, last_used=now, source=source,
                              command=command or command_text(clean), **clean)
                entries.append(stored)
            entries = _cap(entries, file)
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_name("%s.%d.%s.tmp" % (file.name, os.getpid(), uuid.uuid4().hex[:8]))
            try:
                tmp.write_text(json.dumps(dict(version=VERSION, entries=entries), indent=1, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, file)
            finally:
                if tmp.exists():
                    tmp.unlink()            # only our own temporary file, left behind when the write or the move failed
        return stored
    except Unreadable:
        return None                     # the alert is already printed: nothing is written over a file that cannot be read
    except Exception as exc:
        _alert("not saved (%s)" % type(exc).__name__)
        return None


def pick(which="last", file=None):
    """One saved entry: ``which`` is an ``id`` or ``last`` (the most recently used). ``None`` when there is none."""
    entries = load(file)
    if which in (None, "", "last"):
        return entries[0] if entries else None
    return next((e for e in entries if e.get("id") == which), None)


def take_flags(argv):
    """``(rest, inputs_file, pick)`` from the arguments of ``ofs3.run``: ``--inputs [FILE]`` and ``--pick ID|last`` are
    removed from ``argv`` (only before ``--``, the end of options). ``inputs_file`` is ``None`` when the flag is absent and
    ``""`` when it is given with no file (the default file). A value that starts with ``-`` is not a file. ``pick`` is
    ``None`` when ``--pick`` is absent (it then means ``last`` with ``--inputs``)."""
    end = argv.index("--") if "--" in argv else len(argv)
    head, tail = list(argv[:end]), list(argv[end:])
    rest, file, which, i = [], None, None, 0
    while i < len(head):
        a = head[i]
        if a == "--inputs" or a.startswith("--inputs="):
            if "=" in a:
                file = a.split("=", 1)[1]
            elif i + 1 < len(head) and not head[i + 1].startswith("-"):
                file, i = head[i + 1], i + 1
            else:
                file = ""
        elif a == "--pick" and i + 1 < len(head):
            which, i = head[i + 1], i + 1
        elif a.startswith("--pick="):
            which = a.split("=", 1)[1]
        else:
            rest.append(a)
        i += 1
    return rest + tail, file, which
