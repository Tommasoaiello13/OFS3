"""Case record: one JSON file per run per building, written field by field, each field owned by one module.

Standard library only. ``camera.py`` and ``tilt.py`` never import this package, and this package imports neither.

Layout on disk: ``<data_dir>/records/<building_id>/<run_id>.json``. A rerun is a NEW run file and never an
overwrite (design decision). Inside the file:

``building``    fields keyed by name (``building.street_bearing_deg``)
``panoramas``   ``{panorama_key: {field: value}}``, fields written as ``panorama.<name>`` with ``key=panorama_key``
``crops``       ``{frame_key: {field: value}}``, fields written as ``crop.<name>`` with ``key=frame_key``

Rules enforced here: an unknown field is refused; only the owner module may write a field; a field is written once
per run (and once per key for keyed levels); a value that is not strict JSON (NaN, infinity) is refused; names are
checked as whole strings and may not be Windows device names; ``load`` refuses a file whose ids do not match its
location; ``save`` is atomic (temporary file in the same directory, flush, fsync,
``os.replace``) and refuses to replace a file that belongs to another run object.

Field sources: module 1a frame fields are sidecar fields written by ``acquisition/streetview.py`` (``_sidecar_base``,
and ``bytes_sha256`` for ``crop.file_sha256``, added by ``_fetch_one``);
module 1b fields come from ``geometry/street_direction.py`` ``DirectionResult``; module 0 tilt fields from the
tilt estimate (the systematic floor is ``config.TILT_SYSTEMATIC_FLOOR_DEG``). See SCHEMA.md.
"""
import json
import os
import re
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .. import config

# field path -> (owner module, unit, description)
FIELDS = {
    "building.street_bearing_deg": ("1b", "deg", "Undirected street line, [0, 180), clockwise from true north"),
    "building.street_verdict": ("1b", "-", "Street direction verdict (DirectionResult.verdict)"),
    "building.facade_normal_deg": ("1b", "deg", "Facade outward normal, clockwise from true north"),
    "panorama.tilt.pitch_offset_deg": ("0", "deg", "Panorama pitch offset (tilt), heading aligned level frame"),
    "panorama.tilt.roll_deg": ("0", "deg", "Panorama roll (tilt), heading aligned level frame"),
    "panorama.tilt.sigma_pitch_offset_deg": ("0", "deg", "Standard error of the pitch offset"),
    "panorama.tilt.sigma_roll_deg": ("0", "deg", "Standard error of the roll"),
    "panorama.tilt.verdict": ("0", "-", "MEASURED or NOT_MEASURABLE"),
    "panorama.tilt.heading_deg": ("0", "deg", "Heading the tilt is defined for, clockwise from true north (the tilt is valid for this heading only)"),
    "panorama.tilt.n_inliers": ("0", "-", "Number of vertical segments kept by the robust fit"),
    "panorama.tilt.rule_pv2b_holds": ("0", "-", "Rule P-V2b (crops agree, chi-square p >= config.TILT_CHI2_P_MIN); null with fewer than two usable crops"),
    "panorama.tilt.systematic_floor_deg": ("0", "deg", "Tilt is not known better than this (measured during the thesis work)"),
    "crop.pano_date": ("1a", "-", "Panorama capture date (sidecar pano_date)"),
    "crop.heading_deg": ("1a", "deg", "Requested heading, clockwise from the reference (sidecar heading_deg)"),
    "crop.pitch_deg": ("1a", "deg", "Requested pitch, positive up (sidecar pitch_deg)"),
    "crop.fov_deg": ("1a", "deg", "Horizontal field of view (sidecar fov_deg)"),
    "crop.size": ("1a", "px", "Image size WxH (sidecar size)"),
    "crop.heading_reference": ("1a", "-", "Heading reference (sidecar heading_reference)"),
    "crop.file_sha256": ("1a", "-", "SHA-256 of the image file"),
}

_LEVELS = {"building": None, "panorama": "panoramas", "crop": "crops"}
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class Run:
    """One run of the pipeline on one building. Created by :func:`new_run` or :func:`load`."""

    def __init__(self, data_dir, building_id, run_id, data, owns_path):
        self.data_dir = Path(data_dir)
        self.building_id = building_id
        self.run_id = run_id
        self.data = data
        self._owns_path = owns_path
        self._written = set()

    @property
    def path(self):
        return self.data_dir / "records" / self.building_id / f"{self.run_id}.json"


def _check_name(label, value):
    if (not isinstance(value, str) or not _SAFE.fullmatch(value) or ".." in value or value.endswith(".")
            or value.split(".")[0].upper() in config.RECORD_WINDOWS_RESERVED_NAMES):
        raise ValueError(f"{label} {value!r} is not a safe file or key name")


def new_run(data_dir, building_id, run_id=None):
    """Start a run. The run id is a UTC timestamp plus 6 hex characters from ``secrets`` unless given."""
    _check_name("building_id", building_id)
    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + secrets.token_hex(3)
    _check_name("run_id", run_id)
    data = {"schema_version": getattr(config, "RECORD_SCHEMA_VERSION"), "building_id": building_id, "run_id": run_id,
            "building": {}, "panoramas": {}, "crops": {}}
    return Run(data_dir, building_id, run_id, data, owns_path=False)


def _plain(value):
    return value.item() if hasattr(value, "item") and callable(value.item) else value


def _prepare(run, field, value, module, key):
    """Every check of ``write_field``, no write. Returns (level, name, plain value)."""
    if field not in FIELDS:
        raise ValueError(f"unknown field {field!r}")
    owner = FIELDS[field][0]
    if module != owner:
        raise ValueError(f"module {module!r} does not own {field!r} (owner {owner!r})")
    level, name = field.split(".", 1)
    if (level == "building") != (key is None):
        raise ValueError(f"field {field!r} {'takes no key' if level == 'building' else 'needs a key'}")
    if key is not None:
        _check_name("key", key)
    if (field, key) in run._written:
        raise ValueError(f"field {field!r} (key {key!r}) already written in run {run.run_id}")
    value = _plain(value)
    json.dumps(value, allow_nan=False)  # NaN and infinity are not RFC 8259 JSON: refused, nothing stored
    return level, name, value


def _store(run, field, key, prepared):
    level, name, value = prepared
    if level == "building":
        run.data["building"][name] = value
    else:
        run.data[_LEVELS[level]].setdefault(key, {})[name] = value
    run._written.add((field, key))


def write_field(run, field, value, module, key=None):
    """Write one field. ``key`` is required for ``panorama.*`` and ``crop.*`` fields and refused for ``building.*``."""
    _store(run, field, key, _prepare(run, field, value, module, key))


def save(run):
    """Atomic write of the run file. Refuses to replace a file this run object did not create."""
    path = run.path
    if path.exists() and not run._owns_path:
        raise ValueError(f"{path} already exists and belongs to another run; a rerun is a new run file")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(run.data, fh, ensure_ascii=False, indent=1, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)  # only our own half written temporary file
        raise
    run._owns_path = True
    return path


def load(path):
    """Read a record file. The returned run is read only in effect: ``save`` refuses to replace its file."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    _check_name("building_id", data["building_id"])
    _check_name("run_id", data["run_id"])
    run = Run(path.parents[2], data["building_id"], data["run_id"], data, owns_path=False)
    if run.path.resolve() != path.resolve():
        raise ValueError(f"record ids {data['building_id']!r}/{data['run_id']!r} do not match the file location {path}")
    for name in data["building"]:
        run._written.add((f"building.{name}", None))
    for lvl, top in (("panorama", "panoramas"), ("crop", "crops")):
        for k, fields in data[top].items():
            for name in fields:
                run._written.add((f"{lvl}.{name}", k))
    return run


def from_street_direction(run, result, facade_normal_deg=None):
    """Write the 1b fields from a ``DirectionResult`` (duck typed: ``bearing_deg``, ``verdict``)."""
    write_field(run, "building.street_bearing_deg", result.bearing_deg, "1b")
    write_field(run, "building.street_verdict", result.verdict, "1b")
    if facade_normal_deg is not None:
        write_field(run, "building.facade_normal_deg", facade_normal_deg, "1b")


def from_tilt(run, panorama_key, estimate):
    """Write the module 0 tilt fields from a tilt estimate (duck typed, see FIELDS ``panorama.tilt.*``).

    All or nothing: every attribute is read and every field is checked before the first write, so a bad estimate
    leaves the run untouched.
    """
    prepared = []
    for name in ("pitch_offset_deg", "roll_deg", "sigma_pitch_offset_deg", "sigma_roll_deg", "verdict",
                 "systematic_floor_deg", "heading_deg", "n_inliers", "rule_pv2b_holds"):
        field = f"panorama.tilt.{name}"
        prepared.append((field, _prepare(run, field, getattr(estimate, name), "0", panorama_key)))
    for field, item in prepared:
        _store(run, field, panorama_key, item)
