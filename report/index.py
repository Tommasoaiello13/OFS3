"""The front page of a run folder: ``index.html`` and the run ``README.md``.

Both name files only, by paths relative to the run folder: no URL, no drive letter, no absolute path, so the folder can be
moved or published as it is. A link is written only to a file that exists.
"""
import html
from pathlib import Path

from . import facade, readers

TABLES = ("cases.csv", "stations.csv", "facades.csv", "registration.csv", "facades.geojson")
FIGURES = ("overview.png", "map.png", "grades.png")
CSS = ("body{font-family:'Times New Roman',serif;color:#222222;background:#ffffff;max-width:900px;margin:24px auto;"
       "padding:0 16px}h1,h2{font-weight:normal}a{color:#7a1f2b}table{border-collapse:collapse}"
       "td,th{border-bottom:0.6pt solid #8a8a8a;padding:4px 8px;text-align:left}img{max-width:100%}")


def _rel(run_dir, path):
    return Path(path).relative_to(run_dir).as_posix()


def _cases(run_dir):
    out = []
    for d in readers.case_dirs(run_dir):
        try:
            f = facade.facade_record(readers.load_case(d))
        except Exception as err:
            out.append((d, None, type(err).__name__))
            continue
        out.append((d, f, None))
    return out


def write_index(run_dir):
    """Write ``index.html`` and ``README.md`` in the run folder and return the two paths."""
    run_dir = Path(run_dir)
    cases = _cases(run_dir)
    esc = html.escape
    parts = ["<!doctype html>", '<html lang="en"><head><meta charset="utf-8">',
             "<title>Run %s</title><style>%s</style></head><body>" % (esc(run_dir.name), CSS),
             "<h1>Run %s</h1>" % esc(run_dir.name)]
    figs = [run_dir / "figures" / n for n in FIGURES if (run_dir / "figures" / n).is_file()]
    if figs:
        parts.append("<h2>Figures</h2>")
        parts += ['<p><img src="%s" alt="%s"></p>' % (_rel(run_dir, p), esc(p.stem)) for p in figs]
    if (run_dir / "map.html").is_file():
        parts.append('<h2>Map</h2><p><a href="map.html">Interactive map of the cases</a> (map tiles and the map library load from the network)</p>')
    parts.append("<h2>Cases</h2><table><tr><th>case</th><th>label</th><th>status</th><th>grade</th><th>files</th></tr>")
    for d, f, err in cases:
        links = []
        for name in ("sheet.png", "facade.json", "orthophoto.png", "run_record.json"):
            if (d / name).is_file():
                links.append('<a href="%s">%s</a>' % (_rel(run_dir, d / name), name))
        if f is None:
            parts.append("<tr><td>%s</td><td></td><td>not readable (%s)</td><td></td><td>%s</td></tr>"
                         % (esc(d.name), esc(err), " ".join(links)))
        else:
            parts.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                         % (esc(d.name), esc(f["label"] or ""), esc(f["status"]), esc(f["grade"]["grade"] or ""),
                            " ".join(links)))
    parts.append("</table>")
    other = [run_dir / "tables" / n for n in TABLES] + [run_dir / n for n in ("alerts.csv", "run.log", "progress.json", "run.json")]
    other = [p for p in other if p.is_file()]
    if other:
        parts.append("<h2>Tables and logs</h2><ul>")
        parts += ['<li><a href="%s">%s</a></li>' % (_rel(run_dir, p), _rel(run_dir, p)) for p in other]
        parts.append("</ul>")
    parts.append("</body></html>")
    page = run_dir / "index.html"
    page.write_text("\n".join(parts) + "\n", encoding="utf-8")

    lines = ["# Run %s" % run_dir.name, "",
             "Open `index.html` for the figures and the cases. Every path below is relative to this folder.", "",
             "## Per case", "",
             "- `<case>/facade.json`: the contract file of the case (schema `%s`): scale, image frame, rows, size in"
             " metres, wall ends in latitude and longitude, stations, grade, limits, alerts." % facade.SCHEMA,
             "- `<case>/orthophoto.png` and `<case>/product.npz`: the image and its arrays, written by the pipeline.",
             "- `<case>/run_record.json`: the record of the pipeline. `<case>/sheet.png`: the sheet of the case.", "",
             "## Run", ""]
    lines += ["- `%s`" % _rel(run_dir, p) for p in figs + other]
    lines += ["", "## Cases", ""]
    lines += ["- `%s`: %s" % (d.name, "not readable" if f is None else "%s, grade %s" % (f["status"], f["grade"]["grade"]))
              for d, f, _ in cases]
    readme = run_dir / "README.md"
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return page, readme
