"""The contract file of one case, ``facade.json`` (schema ``ofs3.facade/1``), and its writer.

``facade_record(case)`` reads only the dict of ``readers.load_case``. Every key of the schema is written; a value that is
not known is ``null``, never a default. Frames (see the thesis):

* image pixel (row i, column j) of ``orthophoto.png`` sits at ``X = window[0] + crop_cols[0] + j`` and
  ``Y = window[2] + crop_rows[0] + i`` in pixels of the main station's frame, X right of its optical axis, Y down from its
  horizon; ``ppm`` pixels per metre on the wall plane;
* a wall point at image X lies at ``main + (-X / ppm) t + d_img_m n`` in the east north plane of the main station, with
  ``n = (sin h, cos h)`` from the street to the facade and ``t = (-cos h, sin h)`` to the viewer's left, ``h`` the heading.

A case is composed when ``bool(record["image"])`` is true (a real record holds ``true``); its image is always
``orthophoto.png``. A composed case whose ``product.npz`` or image is missing, or whose image distance is null, raises
``CaseError``; a case not composed gets image, arrays, scale, image frame, rows, size and world set to null.

Stations come from ``stations.json`` when the run wrote it. Without it they come from the record: the roles of
``record["stations"]`` (composed), their offset ``s_m = -grade.feet_m[role]`` (feet_m runs along the image X axis,
positive right; ``s_m`` along t, positive to the viewer's left), then the roles of
``composition.registration.chained_skipped`` and ``composition.roles_not_registered`` (not composed, with their reason);
latitude, longitude and foot distance are then unknown, so ``world`` is null with ``world_note`` and the scale is not
cross checked.

Constants, ours and unsourced: ``SCALE_TOL = 0.25``, the largest relative difference between the registered wall distance
and the median foot distance of the stations for which the scale is called cross checked.
"""
import json
import math
import statistics
from pathlib import Path

from PIL import Image

from . import SCHEMA
from .geo import LocalPlane
from .readers import load_case

SCALE_TOL = 0.25
IMAGE_FILE = "orthophoto.png"
SCALE_SOURCE = "focal length over registered wall distance"
TOP_NOTE = "top not found: the crop reaches the canvas top"
WIDTH_NOTE = "facade columns not found: the wall ends are the image edges and no width is given"
FOOT_NOTE = "foot read at other stations of the same street, not at the main one"
WORLD_NOTE = "station positions not recorded for this run"
STATION_KEYS = ("role", "lat", "lon", "s_m", "composed", "left_out_reason", "wall_distance_m")
# Copied from ofs3/orthophoto/grade.py CLASS_NAMES (the values of class_map, written by orthophoto/product.py), since
# report imports nothing of the pipeline; tests/test_report_legend.py checks that the two stay equal.
LEGEND = {"0": "R0 no pixel", "1": "R1 measured", "2": "R2 measured with caveat", "3": "R3 masked"}


class CaseError(Exception):
    """A case whose files contradict its record; the command records it as an ERROR alert."""


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _s_from_feet(feet_m):
    """Offset along t (positive to the viewer's left) from ``grade.feet_m``, which runs along the image X axis (positive
    to the right: the station feet of orthophoto/warp.py poses_and_feet over ``ppm``, orthophoto/pipeline.py): the sign
    flips; zero is written 0.0, never -0.0."""
    if feet_m is None:
        return None
    s = -float(feet_m)
    return 0.0 if s == 0 else _r(s)


def is_composed(record):
    """A case is composed when ``bool(record["image"])`` is true."""
    return bool(record["image"])


def stations_of(case):
    """The stations of a case as dicts of ``STATION_KEYS`` plus ``date``, from ``stations.json`` or else from the record."""
    side = case["stations"]
    if side is not None:
        return [dict({k: st.get(k) for k in STATION_KEYS}, date=st.get("date")) for st in side["stations"]]
    rec = case["record"]
    feet = (rec["grade"] or {}).get("feet_m") or {}
    blank = dict(lat=None, lon=None, wall_distance_m=None, date=None)
    out = [dict(blank, role=role, s_m=_s_from_feet(feet.get(role)), composed=True, left_out_reason=None)
           for role in rec["stations"] or []]
    comp = rec["composition"] or {}
    left = dict((comp.get("registration") or {}).get("chained_skipped") or {})
    not_reg = comp.get("roles_not_registered") or {}
    left.update(not_reg if isinstance(not_reg, dict) else {role: None for role in not_reg})
    named = {s["role"] for s in out}
    out += [dict(blank, role=role, s_m=_s_from_feet(feet.get(role)), composed=False, left_out_reason=reason)
            for role, reason in left.items() if role not in named]
    return out


def _scale(ppm, d_registered, stations):
    found = [float(s["wall_distance_m"]) for s in stations if s["wall_distance_m"] is not None]
    mains = [s for s in stations if s["role"] == "main"]
    main = mains[0]["wall_distance_m"] if mains else None
    d_foot = statistics.median(found) if found else None
    ratio = d_registered / d_foot if d_foot else None
    if d_foot is None:
        status = "not cross checked"
    else:
        status = "cross checked" if abs(ratio - 1.0) <= SCALE_TOL else "disagrees"
    note = FOOT_NOTE if (main is None and found) else None
    return dict(px_per_m=_r(ppm), m_per_px=_r(1.0 / ppm, 8), source=SCALE_SOURCE, d_registered_m=_r(d_registered),
                d_foot_m=_r(d_foot), d_foot_readings=len(found), d_foot_main_m=_r(main),
                ratio_registered_over_foot=_r(ratio, 4), status=status, note=note)


def _world(side, ppm, d_img, x0, cols):
    if side is None:
        return None
    mains = [st for st in side["stations"] if st["role"] == "main"]
    if not mains:
        raise CaseError("stations.json has no station of role main")
    h_deg = float(side["heading_deg"])
    h = math.radians(h_deg)
    n_vec, t_vec = (math.sin(h), math.cos(h)), (-math.cos(h), math.sin(h))
    plane = LocalPlane(mains[0]["lat"], mains[0]["lon"])

    def point(col):
        a = -(x0 + col) / ppm
        lat, lon = plane.to_latlon(a * t_vec[0] + d_img * n_vec[0], a * t_vec[1] + d_img * n_vec[1])
        return [round(lat, 8), round(lon, 8)]

    return dict(crs="EPSG:4326", station_main=[mains[0]["lat"], mains[0]["lon"]], heading_deg=h_deg,
                normal_bearing_deg=(h_deg + 180.0) % 360.0, left=point(cols[0]), right=point(cols[1]),
                camera_height_m=side.get("camera_height_m"))


def facade_record(case):
    """The ``facade.json`` dict of one case loaded by ``readers.load_case``."""
    rec, side, name = case["record"], case["stations"], case["name"]
    grade = rec["grade"] or {}
    comp = rec["composition"] or {}
    stations = stations_of(case)
    out = dict(schema=SCHEMA, case=name, label=rec["inputs"].get("target"), status=rec["status"],
               image=None, arrays=None, scale=None, image_frame=None, rows=None, facade_cols=rec["facade_cols"],
               size_m=None, world=None, world_note=None,
               stations=[{k: s[k] for k in STATION_KEYS} for s in stations],
               grade=dict(grade=grade.get("grade"), untrusted=grade.get("untrusted"), shares=grade.get("shares")),
               limits=list(rec["limits"] or []), alerts=list(rec["alerts"]), code_sha256=comp.get("code_sha256"))
    if not is_composed(rec):
        return out
    if case["product"] is None:
        raise CaseError("product.npz missing for a composed case")
    if not (Path(case["dir"]) / IMAGE_FILE).is_file():
        raise CaseError("%s missing for a composed case" % IMAGE_FILE)
    d_img = comp["d_img_m"]
    if d_img is None:
        raise CaseError("composition.d_img_m is null with an image present")
    prod = case["product"]
    ppm = float(rec["ppm"])
    window, crop_rows, crop_cols = prod["window"], prod["crop_rows"], prod["crop_cols"]
    with Image.open(Path(case["dir"]) / IMAGE_FILE) as im:
        width_px, height_px = im.size
    x0 = window[0] + crop_cols[0]
    y0 = window[2] + crop_rows[0]
    yb, ye = float(comp["yb"]), float(comp["ye"])
    top_found = "cornice_at_canvas_top" not in rec["limits"]
    cols = rec["facade_cols"]
    out["image"] = dict(file=IMAGE_FILE, width_px=width_px, height_px=height_px)
    out["arrays"] = dict(file="product.npz", class_map="class_map_image", valid="valid", legend=dict(LEGEND))
    out["scale"] = _scale(ppm, float(d_img), stations)
    out["image_frame"] = dict(x_px_of_col0=x0, y_px_of_row0=y0, x_axis="right in the image",
                              y_axis="down, zero on the horizon of the main station")
    out["rows"] = dict(horizon_row=round(-y0), foot_row=round(yb - y0), top_row=round(ye - y0),
                       foot_source=rec.get("foot_source"), top_found=top_found)
    out["size_m"] = dict(width_m=_r((cols[1] - cols[0] + 1) / ppm) if cols else None,
                         width_note=None if cols else WIDTH_NOTE,
                         height_m=_r((yb - ye) / ppm) if top_found else None,
                         height_note=None if top_found else TOP_NOTE)
    out["world"] = _world(side, ppm, float(d_img), x0, cols if cols else [0, width_px - 1])
    out["world_note"] = WORLD_NOTE if out["world"] is None else None
    return out


def write_facade(case_dir):
    """Load one case, write its ``facade.json`` and return the dict."""
    rec = facade_record(load_case(case_dir))
    (Path(case_dir) / "facade.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec
