"""Build the views of a run folder: ``python -m ofs3.report RUN_DIR``.

Writes ``facade.json`` and ``sheet.png`` in every case folder, the tables under ``tables/``, the three run figures under
``figures/``, the interactive map ``map.html``, the alerts of every run record (stage ``record``) into ``alerts.csv`` beside the rows the run already
printed there, then ``index.html`` and ``README.md``. A case that cannot be read is printed with
its name and recorded as an ERROR alert; the other cases are still written. Exit code 0 when every case and every run
figure was written, 2 when a case, a run figure or the map failed, the folder holds no case, or the arguments are wrong.
No message carries an absolute path.
"""
import json
import sys
import time
from pathlib import Path

from . import console, facade, figures, index, readers, tables, web_map


def _clean(err, run_dir):
    text = "%s: %s" % (type(err).__name__, err.args[0] if getattr(err, "args", None) else err)
    for p in {str(run_dir.resolve()), str(run_dir), str(run_dir.resolve()).replace("\\", "/"), str(run_dir).replace("\\", "/")}:
        text = text.replace(p, run_dir.name)
    return text.replace("\\", "/")


def _record_alerts(case_dir):
    path = case_dir / "run_record.json"
    try:
        alerts = json.loads(path.read_text(encoding="utf-8")).get("alerts") or []
    except (OSError, ValueError):
        return []
    rows = []
    for a in alerts:
        row = console.parse_alert(str(a), "record")
        if row is None:
            row = dict(time=time.strftime("%H:%M:%S"), case=case_dir.name, stage="record", word="FALLBACK", message=str(a))
        elif not row["case"]:
            row["case"] = case_dir.name
        rows.append(row)
    return rows


def main(argv=None):
    """Build every view of one run folder and return the exit code."""
    args = sys.argv[1:] if argv is None else list(argv)
    if args in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    if len(args) != 1:
        print("usage: python -m ofs3.report RUN_DIR")
        return 2
    run_dir = Path(args[0])
    cases = readers.case_dirs(run_dir)
    if not cases:
        print("[ERROR] %s: no case folder holding run_record.json" % run_dir.name)
        return 2
    rows, failed = [], []
    for d in cases:
        rows += _record_alerts(d)
        try:
            f = facade.write_facade(d)
            print("%s: %s, facade.json written" % (d.name, f["status"]))
        except Exception as err:
            msg = _clean(err, run_dir)
            failed.append(d.name)
            print("[ERROR] %s: %s" % (d.name, msg))
            rows.append(dict(time=time.strftime("%H:%M:%S"), case=d.name, stage="report", word="ERROR", message=msg))
    n = tables.write_all(run_dir)
    for d in cases:
        if d.name in failed:
            continue
        try:
            figures.case_sheet(d)
        except Exception as err:
            msg = "sheet not drawn: " + _clean(err, run_dir)
            failed.append(d.name)
            print("[ERROR] %s: %s" % (d.name, msg))
            rows.append(dict(time=time.strftime("%H:%M:%S"), case=d.name, stage="figures", word="ERROR", message=msg))
    for draw in (figures.run_overview, figures.run_map, figures.grade_chart, web_map.write_map):
        try:
            draw(run_dir)
        except Exception as err:
            msg = "%s not drawn: %s" % (draw.__name__, _clean(err, run_dir))
            failed.append(draw.__name__)
            print("[ERROR] run: %s" % msg)
            rows.append(dict(time=time.strftime("%H:%M:%S"), case="", stage="figures", word="ERROR", message=msg))
    console.write_alerts(run_dir, rows)
    index.write_index(run_dir)
    print("%d case(s) in the tables; %d failed%s" % (n, len(failed), (": " + ", ".join(failed)) if failed else ""))
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
