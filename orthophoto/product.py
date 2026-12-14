"""The product of one composed case and its record: what a reader of the orthophoto may trust, cell by cell.

``pipeline.compose_case`` returns arrays and keeps none of them. This module writes them: the orthophoto, the owner, tier and
class maps, the validity, the scale and a run record holding the inputs, the stations, the seeds and the sha256 of every
array. It computes no new quantity of the composition: the class map is ``grade.classify`` on the whole window, the map
``grade.record`` computes on the graded rows and columns and does not return.

Three frames, kept apart on purpose:

* the window, ``result["window"]``: every map of ``product.npz`` but the one below;
* the image, rows ``crop["rows"]`` and columns ``crop["cols"]`` of the window: ``orthophoto.png`` and ``class_map_image``;
* the graded band, ``grade["band_rows_local"]`` and ``grade["facade_cols"]``: not saved, it is a cut of the window.

The tier of a cell is the tier of the ``keep`` composition (``owner.compose_drawn``), re-assigned on every cell that rule 7,
the island merge or the minimum error seam moved: tier 1, or tier 2 inside the dilated occluder mask of the new owner.
Rule 4 is not part of the product.
"""
import datetime
import hashlib
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

from ofs3 import config
from ofs3.orthophoto import grade, owner as owner_module, register

BUILDING = owner_module.BUILD
ARRAY_DTYPES = dict(owner=np.int8, tier=np.int8, class_map=np.int8, class_map_image=np.int8)    # the maps hold small integers
COMPOSITION_SWITCHES = ("PRINCIPAL_POINT_INDEX_CENTRE", "SIDE_FROM_FOV30", "OWNER_ISLANDS_MERGE",
                 "REGISTRATION_BANDED_RANSAC")      # config switches, written into ``composition["switches"]``


def class_map(result):
    """Class map R0 to R3 of the whole window (``grade.classify``), from the station quality of the graded record."""
    quality = result["grade"]["station_quality"]
    missing = [n for n in result["names"] if n not in quality]
    if missing:
        raise ValueError("no station quality for %s" % missing)
    return grade.classify(result["owner"], result["tier"], {k: quality[n] for k, n in enumerate(result["names"])})


def to_image_frame(window_map, crop, image_shape):
    """A window map cut to the frame of the image, or ``ValueError`` when the crop does not give the image's shape."""
    top, bottom = crop["rows"]
    c0, c1 = crop["cols"]
    cut = window_map[top:bottom, c0:c1]
    if cut.shape[:2] != tuple(image_shape[:2]):
        raise ValueError("crop gives %s, the image is %s" % (cut.shape[:2], tuple(image_shape[:2])))
    return cut


def building_map(result):
    """Cells whose owner labels them building on a valid pixel (trainId of ``owner.BUILD``)."""
    own, labels, valid = result["owner"], result["labels"], result["valid"]
    out = np.zeros(own.shape, bool)
    for k in range(labels.shape[0]):
        out |= (own == k) & (labels[k] == BUILDING) & valid[k]
    return out


def limits(rec):
    """Names of what the pixels of the case do not show. ``foot_from_formula``: the bottom edge of the image is a row computed
    from the distance, not one seen. ``cornice_at_canvas_top``: the cornice row is row 0 of the window, so building reaches
    the top edge and a height or a count read there is a lower bound. Both speak of an edge, so neither is marked on the image or in the class map.
    The names of ``capture_limits`` on ``rec["capture"]`` follow."""
    out = [] if rec["foot_source"] == "footline" else ["foot_from_formula"]
    out += ["cornice_at_canvas_top"] if rec["cornice_at_canvas_top"] else []
    return out + capture_limits(rec.get("capture"))


DATE_FORM = re.compile(r"^\d{4}(-(0[1-9]|1[0-2]))?$")   # YYYY or YYYY-MM, the forms of the Street View metadata date


def capture_dates(role_paths):
    """``{role: {"pano_id", "pano_date", "source"}}`` read from the first frame of each role, in order, that has a sidecar
    ``<image>.json`` or an import ledger record.

    ``role_paths`` ``{role: [image path, ...]}`` of the stations actually composed. The date is the one the free Street View
    metadata returned at purchase (``acquisition/streetview.py``, field ``pano_date``, YYYY-MM or YYYY); no request is made
    here. A frame imported from an older purchase has no sidecar: its date is read from the import ledger record
    (``acquisition/streetview.import_record``). ``source`` says which of the two gave the date (``"sidecar"``,
    ``"import record"``), ``"sidecar unreadable"``, or None when neither was found. A role whose frames have
    neither, or whose record is malformed or has no date, gets ``pano_date`` None: it is never guessed, and a malformed
    sidecar never stops a finished composition."""
    from ofs3.acquisition import streetview
    out = {}
    for role, paths in role_paths.items():
        side, source = None, None
        for p in paths:
            j = os.path.splitext(str(p))[0] + ".json"
            if os.path.exists(j):
                try:
                    with open(j, encoding="utf-8") as f:
                        side, source = json.load(f), "sidecar"
                except (OSError, ValueError):
                    side, source = None, "sidecar unreadable"
                break
            record = streetview.import_record(p)
            if record:
                side, source = record, "import record"
                break
        side = side if isinstance(side, dict) else {}
        date = side.get("pano_date")
        pano_id = side.get("pano_id")
        out[role] = dict(pano_id=pano_id if isinstance(pano_id, str) else None,
                         pano_date=date if isinstance(date, str) and DATE_FORM.match(date) else None, source=source)
    return out


def capture_age_years(pano_date, run_date):
    """Age in years of a capture date at ``run_date`` (``datetime.date``), and its precision, or (None, None) when unknown.

    YYYY-MM counts whole months: (run year x 12 + run month - capture year x 12 - capture month) / 12. A year only date is
    taken as December of that year, so its age is a LOWER bound (the capture cannot be later): a stale verdict on it holds
    for any month of that year, and no month is invented."""
    if not pano_date:
        return None, None
    parts = str(pano_date).split("-")
    try:
        year = int(parts[0])
        month, precision = (int(parts[1]), "month") if len(parts) > 1 else (12, "year")
    except ValueError:
        return None, None
    return round((run_date.year * 12 + run_date.month - year * 12 - month) / 12.0, 2), precision


def capture_record(role_paths, run_date):
    """The ``capture`` block of a run record: per role id and date, the run date, the oldest date and its age."""
    roles = capture_dates(role_paths)
    aged = [(capture_age_years(v["pano_date"], run_date), v["pano_date"]) for v in roles.values() if v["pano_date"]]
    aged = [(a, d) for a, d in aged if a[0] is not None]
    (age, precision), oldest = max(aged, key=lambda x: x[0][0]) if aged else ((None, None), None)
    return dict(roles=roles, run_date=run_date.isoformat(), oldest=oldest, oldest_age_years=age, oldest_precision=precision,
                stale_years=config.CAPTURE_STALE_YEARS)


def capture_from_tiles(names, tiles, run_date=None):
    """``capture_record`` of the composed roles ``names`` (all of ``tiles`` when empty), ``tiles`` ``{role: [(path, pitch)]}``
    as ``run/batch.py`` holds them at save; ``run_date`` defaults to today."""
    roles = list(names or tiles)
    return capture_record({r: [p for p, _ in tiles.get(r, [])] for r in roles}, run_date or datetime.date.today())


def capture_limits(capture):
    """Limit names from a ``capture`` block; none when the record has no block (records of older code).

    ``capture_date_missing``: a composed station has no capture date. ``capture_dates_mixed``: the composed stations carry
    more than one date (the station rule asks for one date, ``run/select.py`` pick_neighbours, so this flags imagery
    republished between survey and purchase). ``capture_older_than_<N>y``: the oldest date is more than N years before the
    run, N = ``config.CAPTURE_STALE_YEARS``; the names do not change with the calendar, the age is in the block."""
    if not capture:
        return []
    dates = [v["pano_date"] for v in capture["roles"].values()]
    out = ["capture_date_missing"] if any(d is None for d in dates) else []
    out += ["capture_dates_mixed"] if len({d for d in dates if d}) > 1 else []
    age = capture.get("oldest_age_years")
    if age is not None and age > capture["stale_years"]:
        out.append("capture_older_than_%dy" % capture["stale_years"])
    return out


def _sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return "array %s %s" % (o.shape, o.dtype)
    return o


def save(result, out_dir, inputs, seconds, peak_mb, alerts=(), capture=None):
    """Writes one case into ``out_dir``: ``run_record.json`` always, ``product.npz`` when composed, ``orthophoto.png`` when
    composed with an image.

    ``inputs`` what the run was given, as a json value; ``seconds``, ``peak_mb`` the wall clock and the memory peak measured by
    the caller; ``alerts`` the ``[FALLBACK ALERT]`` lines of the run. Returns the record as written.

    Two versions (one with a dashed outline, one fully hatched): when the result
    carries ``uncertain`` (window cells shown although no station sees them clear) it goes into ``product.npz``, and
    ``image_hatched``, the same crop with those cells fully hatched, is written as ``orthophoto_hatched.png`` with its
    sha256. ``orthophoto.png`` then shows them as photographed inside a dashed outline. A result without the keys
    (older callers, stored results) saves as before.

    ``capture`` the block of ``capture_record``: written as ``capture`` and read by ``limits``. None
    (older callers) writes nothing and leaves the limits as before."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(status=result["status"], inputs=inputs, seconds=seconds, peak_mb=peak_mb, alerts=list(alerts),
               seeds=dict(register=register.SEED), sha256={})
    if capture is not None:
        rec["capture"] = capture
    if result["status"] == "OK":
        R = class_map(result)
        arrays = dict(owner=result["owner"], tier=result["tier"], class_map=R, valid=result["valid"], building=building_map(result),
                      masked=result["masked"], ppm=np.float64(result["ppm"]), window=np.array(result["window"], np.int64),
                      crop_rows=np.array(result["crop"]["rows"], np.int64), crop_cols=np.array(result["crop"]["cols"], np.int64))
        if result.get("uncertain") is not None:
            arrays["uncertain"] = np.asarray(result["uncertain"], bool)
        image = result["image"]
        if image is not None:
            arrays["class_map_image"] = to_image_frame(R, result["crop"], image.shape)
        arrays = {k: np.asarray(v, ARRAY_DTYPES.get(k)) for k, v in arrays.items()}
        np.savez_compressed(out / "product.npz", **arrays)
        rec["sha256"].update({k: _sha(v) for k, v in arrays.items()})
        if image is not None:
            cv2.imwrite(str(out / "orthophoto.png"), image)
            rec["sha256"]["orthophoto.png"] = hashlib.sha256((out / "orthophoto.png").read_bytes()).hexdigest()
            if result.get("image_hatched") is not None:
                cv2.imwrite(str(out / "orthophoto_hatched.png"), result["image_hatched"])
                rec["sha256"]["orthophoto_hatched.png"] = hashlib.sha256((out / "orthophoto_hatched.png").read_bytes()).hexdigest()
        rec.update(image=image is not None, stations=list(result["names"]), ppm=float(result["ppm"]),
                   foot_source=result["foot_source"], cornice_row=int(result["crop"]["cornice"]),
                   facade_cols=result["crop"].get("facade_cols"), grade=_jsonable({k: v for k, v in result["grade"].items()}))
        # A crop whose top was moved down to the roof line read under the sky (run/batch.py trim_top, called
        # "skyline top") starts above the building: its top edge is sky, so the building does not reach it.
        rec["skyline_top"] = result["crop"].get("skyline_top")
        rec["cornice_at_canvas_top"] = rec["cornice_row"] == 0 and rec["skyline_top"] is None
        rec["limits"] = limits(rec)
        # The seam rule and the minimum error seam record of the composition; absent on results of older code.
        if result.get("seam") is not None:
            rec["seam"] = _jsonable(result["seam"])
    rec["composition"] = _jsonable(result["record"])
    # Provenance: the state of the orthophoto switches that made this product, so that a record
    # says which convention it was produced under. A copy of ``config`` values only; no array and no hash reads it.
    if isinstance(rec["composition"], dict):
        rec["composition"]["switches"] = {k: getattr(config, k) for k in COMPOSITION_SWITCHES}
    path =os.path.join(str(out), "run_record.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(rec), f, indent=1)
    return _jsonable(rec)
