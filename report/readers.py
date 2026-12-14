"""Read a run folder without writing to it.

``case_dirs(run_dir)`` lists the case folders (those holding ``run_record.json``), sorted by name. ``load_case(case_dir)``
returns ``dict(dir, name, record, product, stations, map_point)``:

* ``record``: the parsed ``run_record.json``; a key that ``facade.facade_record`` reads and that is missing raises
  ``KeyError`` naming it (no default value is ever put in its place); the keys inside ``composition`` are required only
  when the case is composed (``bool(record["image"])``);
* ``product``: ``ppm, window, crop_rows, crop_cols`` of ``product.npz`` as plain numbers and lists (the large arrays are
  not loaded), or ``None`` when the file is absent;
* ``stations``: the parsed ``stations.json`` or ``None``; ``map_point``: the parsed ``map_point.json`` or ``None``.
"""
import json
from pathlib import Path

import numpy as np

RECORD_KEYS = ("status", "inputs", "alerts", "composition")     # every record, composed or not
CASE_KEYS = ("image", "stations", "ppm", "facade_cols", "grade", "limits")     # written only when the case reached the
# composition; a case that stopped earlier (NO NEIGHBOUR, TRANSPORT, ...) has none of them and reads them as null, as
# the thesis says of a case not composed. A record holding some of them must hold all of them.
COMPOSED_KEYS = ("d_img_m", "window", "ye", "yb", "registration")     # inside ``composition``, required when composed
PRODUCT_KEYS = ("ppm", "window", "crop_rows", "crop_cols")


def case_dirs(run_dir):
    """Case folders of a run folder, sorted by name; an empty list when the folder does not exist."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return []
    return sorted(p for p in run_dir.iterdir() if p.is_dir() and (p / "run_record.json").is_file())


def _json_or_none(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_case(case_dir):
    """The record, the scale fields of the product and the side files of one case (see the module docstring)."""
    case_dir = Path(case_dir)
    record = json.loads((case_dir / "run_record.json").read_text(encoding="utf-8"))
    for key in RECORD_KEYS:
        if key not in record:
            raise KeyError("run_record.json of %s has no key %r" % (case_dir.name, key))
    present = [key for key in CASE_KEYS if key in record]
    if present and len(present) < len(CASE_KEYS):
        raise KeyError("run_record.json of %s has no key %r" % (case_dir.name, sorted(set(CASE_KEYS) - set(present))[0]))
    if not present:
        record = dict(record, **{key: None for key in CASE_KEYS})
    if bool(record["image"]):
        for key in COMPOSED_KEYS:
            if key not in (record["composition"] or {}):
                raise KeyError("run_record.json of %s has no key 'composition.%s'" % (case_dir.name, key))
    product = None
    if (case_dir / "product.npz").is_file():
        with np.load(case_dir / "product.npz", allow_pickle=False) as z:
            for key in PRODUCT_KEYS:
                if key not in z.files:
                    raise KeyError("product.npz of %s has no key %r" % (case_dir.name, key))
            product = {key: z[key].tolist() for key in PRODUCT_KEYS}
    return dict(dir=case_dir, name=case_dir.name, record=record, product=product,
                stations=_json_or_none(case_dir / "stations.json"), map_point=_json_or_none(case_dir / "map_point.json"))
