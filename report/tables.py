"""Tables of a run folder: ``tables/cases.csv``, ``stations.csv``, ``facades.csv``, ``registration.csv`` and
``facades.geojson``.

Comma separated, utf-8, one fixed header line; an unknown value is an empty cell. A case that cannot be loaded is left out
of the tables (the command records it as an ERROR alert). Constant: ``INLIERS_MIN = 12``, the value of
``MIN_INLIERS`` in orthophoto/register.py (ours there, unsourced), copied since report imports nothing of the pipeline;
below it in both fits a side station's failing test is named "fewer than 12 inliers".
"""
import csv
import json
from pathlib import Path

from . import facade, readers

INLIERS_MIN = 12
CASES = ["case", "label", "status", "grade", "untrusted", "stations_composed", "px_per_m", "scale_status", "scale_ratio",
         "width_m", "height_m", "seconds", "alerts", "limits"]
STATIONS = ["case", "role", "lat", "lon", "s_m", "date", "composed", "left_out_reason"]
FACADES = ["case", "left_lat", "left_lon", "right_lat", "right_lon", "normal_bearing_deg", "d_registered_m", "width_m",
           "height_m"]
REGISTRATION = ["case", "role", "ds_m", "used", "unguided_matches", "unguided_inliers", "guided_matches",
                "guided_inliers", "d_main_m", "failing_test"]


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return v


def _write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([_cell(r.get(k)) for k in header])


def _loaded(run_dir):
    out = []
    for d in readers.case_dirs(run_dir):
        try:
            case = readers.load_case(d)
            out.append((case, facade.facade_record(case)))
        except Exception:
            continue
    return out


def _case_row(case, f):
    rec, scale, size = case["record"], f["scale"] or {}, f["size_m"] or {}
    st = f["stations"]
    return dict(case=f["case"], label=f["label"], status=f["status"], grade=f["grade"]["grade"],
                untrusted=f["grade"]["untrusted"],
                stations_composed=None if st is None else sum(1 for s in st if s.get("composed")),
                px_per_m=scale.get("px_per_m"), scale_status=scale.get("status"),
                scale_ratio=scale.get("ratio_registered_over_foot"), width_m=size.get("width_m"),
                height_m=size.get("height_m"), seconds=rec.get("seconds"), alerts=len(rec["alerts"]),
                limits=";".join(rec["limits"] or []))


def _station_rows(case):
    keep = ("role", "lat", "lon", "s_m", "date", "composed", "left_out_reason")
    return [dict(case=case["name"], **{k: st.get(k) for k in keep}) for st in facade.stations_of(case)]


def _registration_rows(case):
    comp = case["record"]["composition"] or {}
    reg = comp.get("registration") or {}
    rows = []
    for role, s in (reg.get("sides") or {}).items():
        ung, gui, used = s.get("unguided") or {}, s.get("guided") or {}, s.get("used")
        fit = gui if used == "guided" else ung
        if used:
            failing = ""
        elif (ung.get("inliers") or 0) < INLIERS_MIN and (gui.get("inliers") or 0) < INLIERS_MIN:
            failing = "fewer than %d inliers" % INLIERS_MIN
        else:
            failing = "plane test"
        rows.append(dict(case=case["name"], role=role, ds_m=s.get("ds_m"), used=used,
                         unguided_matches=ung.get("matches"), unguided_inliers=ung.get("inliers"),
                         guided_matches=gui.get("matches"), guided_inliers=gui.get("inliers"),
                         d_main_m=fit.get("d_main_m"), failing_test=failing))
    for role, reason in (reg.get("chained_skipped") or {}).items():
        rows.append(dict(case=case["name"], role=role, used=None, failing_test=reason))
    return rows


def _facade_row(f):
    w, size, scale = f["world"], f["size_m"] or {}, f["scale"] or {}
    if w is None:
        return None
    return dict(case=f["case"], left_lat=w["left"][0], left_lon=w["left"][1], right_lat=w["right"][0],
                right_lon=w["right"][1], normal_bearing_deg=w["normal_bearing_deg"],
                d_registered_m=scale.get("d_registered_m"), width_m=size.get("width_m"), height_m=size.get("height_m"))


def _geojson(loaded):
    feats = []
    for case, f in loaded:
        w, size = f["world"], f["size_m"] or {}
        if w is not None:
            feats.append(dict(type="Feature",
                              geometry=dict(type="LineString", coordinates=[[w["left"][1], w["left"][0]],
                                                                            [w["right"][1], w["right"][0]]]),
                              properties=dict(case=f["case"], normal_bearing_deg=w["normal_bearing_deg"],
                                              width_m=size.get("width_m"), height_m=size.get("height_m"),
                                              grade=f["grade"]["grade"])))
        for st in (f["stations"] or []):
            if st.get("lat") is None or st.get("lon") is None:
                continue
            feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[st["lon"], st["lat"]]),
                              properties=dict(case=f["case"], role=st["role"], composed=st.get("composed"))))
    return dict(type="FeatureCollection", features=feats)


def write_all(run_dir):
    """Write the five tables of a run folder under ``tables/`` and return the number of cases in them."""
    run_dir = Path(run_dir)
    loaded = _loaded(run_dir)
    out = run_dir / "tables"
    _write(out / "cases.csv", CASES, [_case_row(c, f) for c, f in loaded])
    _write(out / "stations.csv", STATIONS, [r for c, _ in loaded for r in _station_rows(c)])
    _write(out / "facades.csv", FACADES, [r for r in (_facade_row(f) for _, f in loaded) if r is not None])
    _write(out / "registration.csv", REGISTRATION, [r for c, _ in loaded for r in _registration_rows(c)])
    (out / "facades.geojson").write_text(json.dumps(_geojson(loaded), indent=1), encoding="utf-8")
    return len(loaded)
