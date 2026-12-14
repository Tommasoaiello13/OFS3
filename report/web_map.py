"""The interactive map of a run folder: ``map.html`` beside ``index.html``.

Reads only what the run wrote in each case folder (``readers.load_case``, ``facade.facade_record``, ``product.npz``):
the stations with their positions and whether they were composed, the point on the map (``map_point.json``), the two
ends of the wall in latitude and longitude (key ``world`` of ``facade.facade_record``, as in ``facade.json``), the
grade, and the columns of the product
each composed station owns (``product.npz`` key ``owner``). The page shows them on a background of public map tiles and
opens, beside the map, the orthophoto of the selected case with its grade and its stations.

Two kinds of address leave the run folder, both on the page itself and nowhere else: the map library (Leaflet 1.9.4 from
cdnjs) and the background tiles (OpenStreetMap data with tiles of OpenStreetMap France; an optional aerial layer of Esri
World Imagery, terms in THIRD_PARTY_NOTICES.md section 5), plus the attribution links to openstreetmap.org and esri.com. Every file of the run is
linked by a path relative to the page folder (the run folder by default), as
``index.py`` requires. The page embeds no image pixel.

Conventions: heading in degrees clockwise from north; a wall point at image X lies at ``main + (-X / ppm) t + d_img n``
with ``n = (sin h, cos h)`` and ``t = (-cos h, sin h)`` (``facade.py:9-10``). ``exclude`` names cases that are never drawn
or listed (held out walls of an evaluation).

Reads v3 run folders only, with one grade scheme (the pixel grade of ``orthophoto/grade.py``), the wall segment from the record
instead of a display length, stations coloured by composed or left out.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

from . import facade, readers
from .geo import LocalPlane

LEAFLET = "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4"  # integrity hashes in both pages are for 1.9.4: change them with the version
TILES = "https://{s}.tile.openstreetmap.fr/osmfr/{z}/{x}/{y}.png"
TILES_AERIAL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
GRADE_COLOUR = {"PA": "#2a9d4b", "PB": "#e0a800", "PC": "#d9541e", "PD": "#b3261e", None: "#8c8c8c"}
GRADE_NAME = {"PA": "almost all seen", "PB": "mostly seen", "PC": "partly seen", "PD": "largely hidden", None: "no orthophoto"}
COMPOSED, LEFT_OUT = "#334155", "#9aa3ad"
CODE = {"main": "M", "plus_t": "+t", "minus_t": "-t", "out_plus": "O+", "out_minus": "O-", "out2_plus": "O2+", "out2_minus": "O2-",
        "out3_plus": "O3+", "out3_minus": "O3-"}


NETWORK_HOSTS = ("cdnjs.cloudflare.com", "{s}.tile.openstreetmap.fr", "server.arcgisonline.com", "www.openstreetmap.org", "www.esri.com")


def strip_network_urls(text):
    """``text`` without the network addresses the page is allowed to carry (map library, tiles, attribution)."""
    for host in NETWORK_HOSTS:
        text = text.replace("https://" + host, "NETWORK")
    return text


def _wall_point(plane, h_deg, x_px, ppm, d_img):
    h = math.radians(h_deg)
    a = -x_px / ppm
    return list(plane.to_latlon(a * -math.cos(h) + d_img * math.sin(h), a * math.sin(h) + d_img * math.cos(h)))


def owned_spans(case_dir, record, f):
    """Per composed station, the wall segment ``[left, right]`` (lat, lon) of the product columns it owns most of, and under
    the key ``"seen:<role>"`` the segment of the columns where it holds any valid pixel (``product.npz`` key ``valid``): the
    owned segments partition the wall, the seen segments overlap.

    ``owner`` of ``product.npz`` holds per canvas cell the index of its station in the order of ``record["stations"]``;
    a column belongs to the station holding most of its cells. Empty when the case has no world frame."""
    world = f.get("world")
    if not world or not (Path(case_dir) / "product.npz").is_file():
        return {}
    with np.load(Path(case_dir) / "product.npz", allow_pickle=False) as z:
        owner, window, ppm = z["owner"], z["window"].tolist(), float(z["ppm"])
        seen_cols = z["valid"].any(axis=1) if "valid" in z.files else None
    names = list(record["stations"] or [])
    if not names:
        return {}
    counts = np.stack([(owner == k).sum(axis=0) for k in range(len(names))])
    mode, any_owner = counts.argmax(axis=0), counts.max(axis=0) > 0
    # canvas column c of owner sits at image X = window[0] + c (facade.py:6-7, crop_cols index the same canvas)
    plane = LocalPlane(*world["station_main"])
    d_img = f["scale"]["d_registered_m"]
    spans = {}
    for k, role in enumerate(names):
        cols = np.flatnonzero((mode == k) & any_owner)
        if cols.size:
            spans[role] = [_wall_point(plane, world["heading_deg"], window[0] + c, ppm, d_img) for c in (cols[0], cols[-1] + 1)]
        if seen_cols is not None and k < len(seen_cols):
            seen = np.flatnonzero(seen_cols[k])
            if seen.size:
                spans["seen:" + role] = [_wall_point(plane, world["heading_deg"], window[0] + c, ppm, d_img) for c in (seen[0], seen[-1] + 1)]
    return spans


def _relative_link(path, page_dir):
    """``path`` as a link relative to ``page_dir``, the only kind of link the page carries. On Windows two folders on
    different drives have no relative path (``os.path.relpath`` raises ``ValueError``): the page cannot link the run's
    files then, so this raises a ``ValueError`` that says which folders to move, instead of the bare one."""
    try:
        return Path(os.path.relpath(path, page_dir)).as_posix()
    except ValueError:
        raise ValueError("the map folder %s and the run folder of %s are on different drives: the map links the run's files "
                         "by relative paths, so write the map on the same drive as the run (for example beside it)"
                         % (page_dir, path)) from None


def case_payload(page_dir, case_dir):
    """What the map and the panel show for one case folder."""
    case = readers.load_case(case_dir)
    f = facade.facade_record(case)
    rec, mp = case["record"], case["map_point"] or {}
    g = f["grade"]["grade"]
    shares = f["grade"]["shares"] or {}
    stations = [dict(role=s["role"], code=CODE.get(s["role"], s["role"]), lat=s["lat"], lon=s["lon"], composed=bool(s["composed"]),
                     reason=s["left_out_reason"], wall_distance_m=s["wall_distance_m"]) for s in f["stations"]]
    world = f.get("world")
    image = Path(case_dir) / facade.IMAGE_FILE
    return dict(case=f["case"], label=f["label"], status=f["status"], grade=g, grade_name=GRADE_NAME.get(g, g),
                colour=GRADE_COLOUR.get(g, GRADE_COLOUR[None]), untrusted=f["grade"]["untrusted"],
                r1=shares.get("1", shares.get(1)), heading_deg=(world or {}).get("heading_deg", mp.get("heading_deg")),
                # A v3 run folder has no map_point.json: the target point of the record (inputs.point) stands in for it.
                point=mp.get("point_registered") or mp.get("point_input") or (rec.get("inputs") or {}).get("point"),
                point_shown=mp.get("shown"),
                d_registered_m=(f["scale"] or {}).get("d_registered_m"),
                wall=[world["left"], world["right"]] if world else None, width_m=(f["size_m"] or {}).get("width_m"),
                height_m=(f["size_m"] or {}).get("height_m"),
                orthophoto=_relative_link(image, page_dir) if f["image"] and image.is_file() else None,
                stations=stations, spans=owned_spans(case_dir, rec, f) if f["image"] else {}, limits=f["limits"])


def payload(run_dir, exclude=(), page_dir=None):
    run_dir = Path(run_dir)
    skip = set(exclude)
    return dict(run=run_dir.name, cases=[case_payload(Path(page_dir or run_dir), d) for d in readers.case_dirs(run_dir) if d.name not in skip],
                legend=[dict(grade=k, name=v, colour=GRADE_COLOUR[k]) for k, v in GRADE_NAME.items() if k])


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Run map</title>
<link rel="stylesheet" href="__LEAFLET__/leaflet.min.css" integrity="sha384-c6Rcwz4e4CITMbu/NBmnNS8yN2sC3cUElMEMfP3vqqKFp7GOYaaBBCqmaWBjmkjb" crossorigin="anonymous">
<style>
:root { --ink: #14171a; --mute: #4b5563; --line: #e5e7eb; --card: #ffffff; --soft: #f4f5f7; --shadow: 0 10px 30px rgba(15, 23, 42, .16); }
html, body { height: 100%; margin: 0; font: 16px/1.45 "Segoe UI", system-ui, Arial, sans-serif; color: var(--ink); background: var(--soft); }
#map { position: absolute; inset: 0; }
.card { position: absolute; z-index: 1000; background: var(--card); border-radius: 16px; box-shadow: var(--shadow); }
#legend { left: 16px; bottom: 28px; padding: 10px 14px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; font-size: 14px; max-width: calc(100vw - 600px); }
#legend span { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.dot { width: 11px; height: 11px; border-radius: 50%; box-shadow: 0 0 0 2px #ffffff, 0 0 0 3px rgba(0, 0, 0, .25); flex: none; display: inline-block; }
.ln { width: 22px; height: 0; border-top: 4px solid var(--ink); display: inline-block; }
#side { top: 16px; right: 16px; bottom: 16px; width: 480px; max-width: calc(100vw - 32px); display: flex; flex-direction: column; overflow: hidden; }
#chips { padding: 14px 16px 10px; display: flex; flex-wrap: wrap; gap: 6px; border-bottom: 1px solid var(--line); }
#chips button { font: inherit; font-size: 14px; font-weight: 600; padding: 4px 10px 4px 8px; border-radius: 999px; border: 1px solid var(--line); background: #ffffff; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
#chips button i { width: 8px; height: 8px; border-radius: 50%; }
#chips button.on { background: var(--ink); color: #ffffff; border-color: var(--ink); }
#detail { padding: 16px; overflow-y: auto; flex: 1; }
.empty { color: var(--mute); text-align: center; margin-top: 40%; }
.head { display: flex; align-items: center; gap: 10px; margin-bottom: 12px; }
.head h1 { font-size: 24px; margin: 0; }
.badge { color: #ffffff; font-weight: 700; font-size: 15px; padding: 3px 10px; border-radius: 999px; }
.sub { color: var(--mute); font-size: 14px; margin-left: auto; text-align: right; }
.ortho { display: block; border-radius: 12px; overflow: hidden; background: var(--soft); border: 1px solid var(--line); }
.ortho img { display: block; width: 100%; }
.none { border-radius: 12px; padding: 18px 16px; background: var(--soft); border: 1px dashed #c4c9d1; }
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 12px 0 16px; }
.stat { background: var(--soft); border-radius: 12px; padding: 9px 10px; }
.stat b { display: block; font-size: 19px; } .stat span { color: var(--mute); font-size: 13px; }
h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: var(--mute); margin: 0 0 6px; }
.st { display: grid; grid-template-columns: 38px 1fr auto; gap: 10px; align-items: center; padding: 8px 0; border-top: 1px solid var(--line); font-size: 15px; }
.st .code { font-weight: 700; display: flex; align-items: center; gap: 6px; } .st small { color: var(--mute); }
.coords { color: var(--mute); font-size: 14px; margin-top: 12px; }
.lbl { font-weight: 700; font-size: 14px; background: #ffffff; padding: 1px 7px; border-radius: 999px; box-shadow: 0 1px 4px rgba(0, 0, 0, .25); white-space: nowrap; transform: translate(-50%, 12px); display: inline-block; }
.muted { filter: saturate(.45) contrast(.94) brightness(1.05); }
.seg { display: inline-flex; border-radius: 999px; padding: 3px; gap: 2px; }
.seg button { font: inherit; font-size: 14px; font-weight: 600; border: 0; background: transparent; padding: 5px 12px; border-radius: 999px; cursor: pointer; color: var(--mute); }
.seg button.on { background: var(--ink); color: #ffffff; }
#base { left: 62px; top: 16px; padding: 4px; border-radius: 999px; }
@media (max-width: 760px) { #side { top: auto; left: 8px; right: 8px; bottom: 8px; width: auto; max-height: 55vh; } #legend { display: none; } }
</style></head><body>
<div id="map"></div>
<div id="base" class="card"><div class="seg"><button data-l="street">Map</button><button data-l="aerial">Aerial</button></div></div>
<div id="legend" class="card"></div>
<div id="side" class="card"><div id="chips"></div><div id="detail"><p class="empty">Select a case</p></div></div>
<script src="__LEAFLET__/leaflet.min.js" integrity="sha384-NElt3Op+9NBMCYaef5HxeJmU4Xeard/Lku8ek6hoPTvYkQPh3zLIrJP7KiRocsxO" crossorigin="anonymous"></script>
<script>
const DATA = __DATA__;
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const num = (v, unit, nd) => v == null ? '&ndash;' : (nd == null ? v : Number(v).toFixed(nd)) + (unit || '');
const pct = v => v == null ? '&ndash;' : (100 * v).toFixed(1) + ' %';
const map = L.map('map', {zoomControl: false, zoomSnap: 0.25});
L.control.zoom({position: 'topleft'}).addTo(map);
const bases = {
  street: L.tileLayer('__TILES__', {className: 'muted', subdomains: 'abc', maxNativeZoom: 20, maxZoom: 22, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors, tiles OpenStreetMap France'}),
  aerial: L.tileLayer('__TILES_AERIAL__', {maxNativeZoom: 19, maxZoom: 22, attribution: 'Powered by <a href="https://www.esri.com" target="_blank" rel="noopener">Esri</a> | Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community'})};
function base(name) {
  Object.entries(bases).forEach(([k, l]) => k === name ? l.addTo(map) : map.removeLayer(l));
  document.querySelectorAll('#base button').forEach(b => b.classList.toggle('on', b.dataset.l === name));
}
document.querySelectorAll('#base button').forEach(b => b.onclick = () => base(b.dataset.l));
base(new URLSearchParams(location.search).get('layer') === 'aerial' ? 'aerial' : 'street');
document.getElementById('legend').innerHTML = DATA.legend.map(l => '<span><i class="dot" style="background:' + l.colour + '"></i>' + esc(l.grade) + ' ' + esc(l.name) + '</span>').join('') +
  '<span><i class="dot" style="background:__COMPOSED__"></i>station composed</span><span><i class="dot" style="background:__LEFT__"></i>station left out</span><span><i class="ln"></i>wall of the orthophoto</span><span>filled cone: part of the wall the station gives to the image; dashed: all it sees</span>';
const chips = {}, groups = {}, bounds = [];
function show(c, fly) {
  Object.values(chips).forEach(b => b.classList.toggle('on', b.dataset.c === c.case));
  Object.entries(groups).forEach(([k, g]) => g.eachLayer(l => l.options.cone && l.setStyle({fillOpacity: k === c.case ? 0.22 : 0.07})));
  if (fly && c.wall) map.flyToBounds([c.wall[0], c.wall[1], ...c.stations.filter(s => s.lat != null).map(s => [s.lat, s.lon])], {paddingTopLeft: [40, 40], paddingBottomRight: [520, 60], duration: 0.6});
  history.replaceState(null, '', '#' + c.case);
  const media = c.orthophoto ? '<a class="ortho" href="' + esc(c.orthophoto) + '" target="_blank" rel="noopener"><img src="' + esc(c.orthophoto) + '" alt="Orthophoto of ' + esc(c.case) + '"></a>'
    : '<div class="none"><b>No orthophoto</b> ' + esc(c.status) + '</div>';
  const stats = [[num(c.grade), 'grade'], [c.stations.filter(s => s.composed).length + '/' + c.stations.length, 'stations composed'], [pct(c.untrusted), 'untrusted'], [num(c.width_m, ' m', 1), 'wall width']];
  const st = c.stations.map(s => '<div class="st"><div class="code"><i class="dot" style="background:' + (s.composed ? '__COMPOSED__' : '__LEFT__') + '"></i>' + esc(s.code) + '</div><div>' +
    (s.composed ? 'composed' : 'left out: ' + esc(s.reason || 'no reason recorded')) + '</div><small>' + (s.lat == null ? '' : s.lat.toFixed(6) + ' N, ' + s.lon.toFixed(6) + ' E') + '</small></div>').join('');
  const main = c.stations.find(s => s.role === 'main') || {};
  document.getElementById('detail').innerHTML = '<div class="head"><h1>' + esc(c.case) + '</h1><span class="badge" style="background:' + c.colour + '">' + esc(c.grade || 'none') + '</span><span class="sub">' + esc(c.grade_name) + '</span></div>' +
    media + '<div class="stats">' + stats.map(s => '<div class="stat"><b>' + s[0] + '</b><span>' + s[1] + '</span></div>').join('') + '</div><h2>Stations</h2>' + st +
    '<p class="coords">Target ' + esc(c.label || '&ndash;') + '. Point on the wall ' + (c.point ? c.point[0].toFixed(6) + ' N, ' + c.point[1].toFixed(6) + ' E' : '&ndash;') + '; main station ' + (main.lat == null ? '&ndash;' : main.lat.toFixed(6) + ' N, ' + main.lon.toFixed(6) + ' E') +
    ', heading ' + num(c.heading_deg, '&deg;', 1) + '; wall at ' + num(c.d_registered_m, ' m', 2) + (c.height_m == null ? '' : '; wall height ' + num(c.height_m, ' m', 1)) + '.</p>';
}
DATA.cases.forEach(c => {
  const g = L.featureGroup().addTo(map); groups[c.case] = g;
  c.stations.forEach(s => {
    const sv = c.spans['seen:' + s.role];
    if (s.lat != null && sv) L.polygon([[s.lat, s.lon], sv[0], sv[1]], {cone: false, color: '__COMPOSED__', weight: 1.5, dashArray: '5 5', fill: false, opacity: 0.75}).addTo(g);
    const sp = c.spans[s.role];
    if (s.lat != null && sp) L.polygon([[s.lat, s.lon], sp[0], sp[1]], {cone: true, color: '__COMPOSED__', weight: 1, fillColor: c.colour, fillOpacity: 0.07}).addTo(g);
  });
  if (c.wall) { L.polyline(c.wall, {color: '#ffffff', weight: 9}).addTo(g); L.polyline(c.wall, {color: c.colour, weight: 5}).addTo(g); bounds.push(...c.wall); }
  c.stations.forEach(s => {
    if (s.lat == null) return;
    L.circleMarker([s.lat, s.lon], {radius: s.role === 'main' ? 8 : 5.5, color: '#ffffff', weight: 2, fillColor: s.composed ? '__COMPOSED__' : '__LEFT__', fillOpacity: 1})
      .bindTooltip(esc(c.case) + ' ' + esc(s.code) + (s.composed ? ' composed' : ' left out'), {direction: 'top'}).addTo(g);
    bounds.push([s.lat, s.lon]);
  });
  const m = c.stations.find(s => s.role === 'main');
  if (m && m.lat != null) L.marker([m.lat, m.lon], {interactive: false, icon: L.divIcon({className: '', html: '<span class="lbl">' + esc(c.case) + '</span>', iconSize: [0, 0]})}).addTo(g);
  g.on('click', () => show(c, false));
  const b = document.createElement('button');
  b.innerHTML = '<i style="background:' + c.colour + '"></i>' + esc(c.case); b.dataset.c = c.case;
  b.onclick = () => show(c, true);
  document.getElementById('chips').appendChild(b); chips[c.case] = b;
});
if (bounds.length) map.fitBounds(bounds, {paddingTopLeft: [40, 40], paddingBottomRight: [520, 60], maxZoom: 20});
const first = DATA.cases.find(c => '#' + c.case === location.hash) || (DATA.cases.length === 1 ? DATA.cases[0] : null);
if (first) show(first, false);
</script></body></html>
"""


def write_map(run_dir, exclude=(), out_dir=None):
    """Write ``map.html`` and ``map_payload.json`` in ``out_dir`` (default the run folder) and return the page path.

    ``exclude`` names cases never drawn or listed. Links to the orthophotos are relative to ``out_dir``."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir or run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pay = payload(run_dir, exclude, out_dir)
    (out_dir / "map_payload.json").write_text(json.dumps(pay, indent=1, ensure_ascii=False), encoding="utf-8")
    data = json.dumps(pay, ensure_ascii=False).replace("</", "<\\/")
    page = (PAGE.replace("__LEAFLET__", LEAFLET).replace("__TILES_AERIAL__", TILES_AERIAL).replace("__TILES__", TILES)
            .replace("__COMPOSED__", COMPOSED).replace("__LEFT__", LEFT_OUT).replace("__DATA__", data))
    out = out_dir / "map.html"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(page)
    return out



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Write map.html for a v3 run folder.")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="folder of the page (default: the run folder)")
    ap.add_argument("--exclude", nargs="*", default=(), help="case folder names never drawn or listed")
    a = ap.parse_args()
    print(write_map(a.run_dir, a.exclude, a.out))
