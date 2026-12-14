"""The console of a run: every printed line also goes to ``run.log``, every alert line is recorded in ``alerts.csv``.

``Tee(run_dir)`` replaces ``sys.stdout`` while it is open. A line reaches the console unchanged and ``run.log`` as
``HH:MM:SS  <line>``. A line ``[FALLBACK ALERT] <case>: <message>`` is recorded with the word FALLBACK and a line
``[transport] <message>`` with the word TRANSPORT, each under the stage last opened with ``Tee.stage``. ``Tee.close``
prints the summary (cases by status, the number of alerts and every alert again, the run folder by name; the alerts are
repeated on the console only, since ``run.log`` already holds each alert line once) and writes
``alerts.csv`` through ``write_alerts``, the one writer of that file. The words of existing lines are never changed.
The run composes cases in a pool of threads, so ``Tee`` holds one lock around each write and around the bookkeeping of
``case_done``, and keeps the partial line of each thread apart: ``run.log`` gets whole lines in the order they ended.
"""
import csv
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from . import progress

FIELDS = ["time", "case", "stage", "word", "message"]
FALLBACK_RE = re.compile(r"^\[FALLBACK ALERT\]\s*([^:\s]+):\s*(.*)$")
FALLBACK_BARE_RE = re.compile(r"^\[FALLBACK ALERT\]\s*(.*)$")
TRANSPORT_RE = re.compile(r"^\[transport\]\s*(.*)$")


def _now():
    return time.strftime("%H:%M:%S")


def parse_alert(line, stage="", when=None):
    """The alert row of a printed line, or ``None`` when the line is not an alert."""
    line = line.rstrip("\r\n")
    when = when or _now()
    m = FALLBACK_RE.match(line)
    if m:
        return dict(time=when, case=m.group(1), stage=stage, word="FALLBACK", message=m.group(2))
    m = FALLBACK_BARE_RE.match(line)
    if m:
        return dict(time=when, case="", stage=stage, word="FALLBACK", message=m.group(1))
    m = TRANSPORT_RE.match(line)
    if m:
        return dict(time=when, case="", stage=stage, word="TRANSPORT", message=m.group(1))
    return None


def write_alerts(run_dir, rows):
    """Add rows to ``alerts.csv``: the rows already there are kept, a repeat of the same (case, word, message) is dropped."""
    path = Path(run_dir) / "alerts.csv"
    old = list(csv.DictReader(open(path, encoding="utf-8", newline=""))) if path.is_file() else []
    seen, out = set(), []
    for r in old + list(rows):
        key = (r.get("case", ""), r.get("word", ""), r.get("message", ""))
        if key in seen:
            continue
        seen.add(key)
        out.append({k: r.get(k, "") for k in FIELDS})
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    return out


class Tee:
    """Console and ``run.log`` together, with the alerts captured (see the module docstring)."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.alerts, self._seconds, self._status = [], [], Counter()
        self._stage, self._bufs, self._capture = "", {}, True
        self._out, self._log, self._closed = None, None, False
        self._lock = threading.Lock()

    def __enter__(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._out = sys.stdout
        self._log = open(self.run_dir / "run.log", "a", encoding="utf-8")
        sys.stdout = self
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __getattr__(self, name):
        return getattr(self._out, name)

    def write(self, s):
        # print() writes the text and the newline in two calls, so a lock alone would still let two threads splice
        # their halves into one line: each thread keeps its own partial line, and the lock covers the whole body.
        with self._lock:
            self._out.write(s)
            key = threading.get_ident()
            buf = self._bufs.get(key, "") + s
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                self._line(line)
            if buf:
                self._bufs[key] = buf
            else:
                self._bufs.pop(key, None)
        return len(s)

    def flush(self):
        self._out.flush()
        if self._log:
            self._log.flush()

    def _line(self, line):
        when = _now()
        self._log.write("%s  %s\n" % (when, line.rstrip("\r")))
        if self._capture:
            row = parse_alert(line, self._stage, when)
            if row:
                self.alerts.append(row)

    def stage(self, name):
        self._stage = name
        print("== %s ==" % name)

    def case_done(self, case, status, grade, seconds, total):
        with self._lock:
            self._seconds.append(float(seconds))
            self._status[status] += 1
            est = progress.estimate(list(self._seconds), total)
            progress.write(self.run_dir, est)
        left = "unknown" if est["left_s"] is None else "%.0f s" % est["left_s"]
        print("case %s: %s, grade %s, %.1f s; %d of %d done, time left %s (%s)"
              % (case, status, grade, float(seconds), est["done"], total, left, est["basis"]))

    def close(self):
        if self._closed:
            return
        with self._lock:
            for key in list(self._bufs):
                self._line(self._bufs.pop(key))
            self._capture = False
        counts = ", ".join("%s %d" % kv for kv in sorted(self._status.items())) or "none"
        print("== summary ==")
        print("cases by status: %s" % counts)
        print("alerts: %d, listed again below and in alerts.csv" % len(self.alerts))
        for a in self.alerts:                     # console only: run.log already holds each alert line once
            self._out.write("  %s %s %s: %s\n" % (a["word"], a["case"] or "-", a["stage"] or "-", a["message"]))
        print("run folder: %s" % self.run_dir.name)
        write_alerts(self.run_dir, self.alerts)
        sys.stdout = self._out
        self._log.close()
        self._closed = True
