"""A drawn run folder with known numbers and no imagery: ``make_run(run_dir, n_cases=2)``.

Every value below is drawn for the tests of ``report`` (ours, unsourced, chosen so that every number of the views can be
checked by hand). Case ``S1``: ``ppm`` 40 px/m, image distance 8 m, window ``[-400, 400, -900, 150]``, image crop rows
``[0, 1000]`` and columns ``[0, 800]``, foot row ``yb`` 100, top row ``ye`` -700, facade columns ``[100, 699]``, heading 0,
main station at (48.8600, 2.3500), foot distance 8.2 m read at the main station only, side stations ``plus_t`` and
``minus_t`` 10 m along the wall, registered guided and unguided, and one alert line. Case ``S2``: another wall, its main
station 40 m east of S1's and heading 90 (the facade to the east, ``plus_t`` to the north), its wall reaching the top
row of the canvas (``ye`` -900, so picture and class map agree with the limit), with the limits
``foot_from_formula`` and ``cornice_at_canvas_top``, no foot distance at any station, and an outer role ``out_plus`` left
out by the chained registration. Cases ``S3`` and on, when asked for, repeat ``S1``.

The class map is R0 above the top row, R2 on one block and R3 on another inside the band, R1 elsewhere; the record's
``grade.shares`` and ``untrusted`` are computed from it by ``band_shares`` (the rule of the documentation), so the
sheet prints the number the class map shows.

The records have the shape of a real one: ``"image": true``, ``"stations"`` the sorted list of composed roles,
``grade.feet_m`` the position of each station along the image X axis (positive right, so ``plus_t``, on the viewer's
left at ``s_m`` +10, has ``feet_m`` -10), ``composition.code_sha256`` sixty four zeros.

The picture is a grey wall with dark windows on a light ground, 800 by 1000 pixels; no Street View pixel is used.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .geo import LocalPlane

MAIN = (48.8600, 2.3500)
PPM, D_IMG = 40.0, 8.0
WINDOW = [-400, 400, -900, 150]
CROP_ROWS, CROP_COLS = [0, 1000], [0, 800]
YB, YE = 100.0, -700.0
FACADE_COLS = [100, 699]
HEADING = 0.0
SECOND_EAST_M, SECOND_HEADING = 40.0, 90.0
CAMERA_HEIGHT = 2.5
# Grade letters from the thresholds U_A and U_B of orthophoto/grade.py (0.05 and 0.15, ours there); used here only to
# check that the drawn class map gives the letter the record states.
U_A, U_B = 0.05, 0.15


def _station(plane, origin, heading, role, s_m, composed, reason, wall_distance):
    h = math.radians(heading)
    e, n = origin[0] - math.cos(h) * s_m, origin[1] + math.sin(h) * s_m          # along t, the viewer's left
    lat, lon = plane.to_latlon(e, n)
    return dict(role=role, lat=round(lat, 8), lon=round(lon, 8), s_m=s_m, date="2024-05", composed=composed,
                left_out_reason=reason, wall_distance_m=wall_distance)


def _fit(passes, inliers, matches, d_main_m):
    return dict(passes=passes, inliers=inliers, matches=matches, d_main_m=d_main_m, fit="plane")


def _image(ye):
    h, w = CROP_ROWS[1] - CROP_ROWS[0], CROP_COLS[1] - CROP_COLS[0]
    im = np.full((h, w, 3), 236, np.uint8)
    top, foot = int(ye - (WINDOW[2] + CROP_ROWS[0])), int(YB - (WINDOW[2] + CROP_ROWS[0]))
    c0, c1 = FACADE_COLS
    im[top:foot, c0:c1 + 1] = 150
    for r in range(top + 60, foot - 120, 160):
        for c in range(c0 + 50, c1 - 60, 130):
            im[r:r + 90, c:c + 60] = 60
    return im


def _product(case_dir, ye):
    hw, ww = WINDOW[3] - WINDOW[2], WINDOW[1] - WINDOW[0]
    class_map = np.ones((hw, ww), np.int8)
    class_map[: int(ye - WINDOW[2])] = 0
    class_map[250:450, 150:390] = 2
    class_map[600:760, 300:540] = 3
    class_map_image = class_map[CROP_ROWS[0]:CROP_ROWS[1], CROP_COLS[0]:CROP_COLS[1]].copy()
    arrays = dict(owner=np.zeros((hw, ww), np.int8), tier=np.ones((hw, ww), np.int8), class_map=class_map,
                  valid=np.ones((3, hw, ww), bool), building=class_map > 0, masked=class_map == 3,
                  ppm=np.float64(PPM), window=np.array(WINDOW), crop_rows=np.array(CROP_ROWS), crop_cols=np.array(CROP_COLS),
                  class_map_image=class_map_image)
    np.savez_compressed(case_dir / "product.npz", **arrays)
    sha = {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in arrays.items()}
    return sha, band_shares(class_map_image, ye)


def band_shares(class_map_image, ye=YE):
    """Shares of R0 to R3 over the band cells (top row ``ye`` to foot row, foot excluded) and the facade columns, and
    ``u = R0 + R3``: the rule of the orthophoto/grade.py module docstring and its ``shares_of``, without a base run,
    which the drawn wall does not have."""
    y0 = WINDOW[2] + CROP_ROWS[0]
    top, foot = int(ye - y0), int(YB - y0)
    band = class_map_image[top:foot, FACADE_COLS[0]:FACADE_COLS[1] + 1]
    shares = {"R%d" % c: round(float((band == c).mean()), 4) for c in (0, 1, 2, 3)}
    return shares, round(shares["R0"] + shares["R3"], 4)


def _case(case_dir, name, second):
    case_dir.mkdir(parents=True, exist_ok=True)
    plane = LocalPlane(*MAIN)
    origin, heading = ((SECOND_EAST_M, 0.0), SECOND_HEADING) if second else ((0.0, 0.0), HEADING)
    main_lat, main_lon = plane.to_latlon(*origin)
    stations = [_station(plane, origin, heading, "main", 0.0, True, None, None if second else 8.2),
                _station(plane, origin, heading, "plus_t", 10.0, True, None, None),
                _station(plane, origin, heading, "minus_t", -10.0, True, None, None)]
    skipped = {}
    if second:
        reason = "pair plus_t to out_plus has no passing fit"
        stations.append(_station(plane, origin, heading, "out_plus", 20.0, False, reason, None))
        skipped["out_plus"] = reason
    limits = ["foot_from_formula", "cornice_at_canvas_top"] if second else []
    ye = float(WINDOW[2] + CROP_ROWS[0]) if second else YE        # S2: the wall reaches the top row of the canvas
    Image.fromarray(_image(ye)).save(case_dir / "orthophoto.png")
    sha, (shares, untrusted) = _product(case_dir, ye)
    grade = "PB" if U_A < untrusted <= U_B else None
    if grade != "PB":
        raise RuntimeError("the drawn class map gives u = %s, outside grade PB" % untrusted)
    record = dict(
        status="OK",
        inputs=dict(target="drawn wall %s" % name, point=[round(main_lat, 8), round(main_lon, 8)], heading=heading),
        seconds=12.0 if not second else 14.0, peak_mb=120.0,
        alerts=[] if second else ["[FALLBACK ALERT] %s: drawn alert" % name],
        seeds=dict(numpy=0), sha256=sha, image=True,
        stations=sorted(s["role"] for s in stations if s["composed"]),
        ppm=PPM, foot_source="F h / d_img" if second else "foot line", cornice_row=ye,
        facade_cols=list(FACADE_COLS),
        grade=dict(grade=grade, untrusted=untrusted, shares=shares,
                   feet_m=dict(main=0.0, plus_t=-10.0, minus_t=10.0)),
        cornice_at_canvas_top=bool(second), limits=limits,
        composition=dict(
            d_img_m=D_IMG, window=list(WINDOW), ye=ye, yb=YB, feet_px=dict(main=YB), heading_deg=heading,
            code_sha256="0" * 64,
            registration=dict(
                sides=dict(plus_t=dict(ds_m=10.0, fwd_m=0.1, used="guided",
                                       unguided=_fit(1, 9, 41, 8.3), guided=_fit(2, 34, 70, 8.05)),
                           minus_t=dict(ds_m=-10.0, fwd_m=-0.1, used="unguided",
                                        unguided=_fit(1, 28, 55, 7.95), guided=_fit(0, 0, 0, None))),
                chained={}, chained_skipped=skipped)))
    (case_dir / "run_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    side = dict(heading_deg=heading, camera_height_m=CAMERA_HEIGHT, stations=stations)
    (case_dir / "stations.json").write_text(json.dumps(side, indent=1), encoding="utf-8")


def make_run(run_dir, n_cases=2):
    """Write a drawn run folder of ``n_cases`` cases (``S1``, ``S2``, then copies of ``S1``) and return its path."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    names = ["S%d" % (k + 1) for k in range(n_cases)]
    for k, name in enumerate(names):
        _case(run_dir / name, name, second=(k == 1))
    (run_dir / "run.json").write_text(json.dumps(dict(cases=names, drawn=True), indent=1), encoding="utf-8")
    return run_dir
