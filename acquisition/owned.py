"""Import frames bought before module 1a into the acquisition ledger as OWNED.

Why
  Frames bought by earlier scripts sit under other file names (for example an integer heading in the name
  while the manifest holds the float). Without an import, "already owned" starts empty and the first purchase job
  re-buys what is on disk (three frames were bought twice in an early run for that reason).

How
  Each manifest entry is read BY ITS FIELDS (pano id, heading, pitch, fov, size), never by file name. The
  ledger content key is computed from those fields, and one ``owned_import`` line is appended to the ledger
  pointing at the file where it already lives. Nothing is copied, moved, re-encoded or deleted: the file
  is only read to hash its bytes. Owned imports do not count as paid attempts (``ledger_count``).

Each line carries the manifest's own filter verdict (``manifest_filter_verdict``), the size and the sha256 of
the file's bytes. ``streetview.plan`` rechecks that sha256 when the frame is reused: a file whose bytes changed
since the import goes to ``replan`` with the reason. The verdict is carried, not applied:
reuse still depends on pano id, pano date and the sha256 only.

Missing data is never invented: an entry lacking a field is skipped and counted with its reason, unless the
caller passes an explicit assumption (``default_fov``, ``default_size``), which prints a fallback alert and
is recorded in the line (``assumed``). The caller also states the heading reference of the old manifest
(``heading_reference``, default ``unknown``: most old manifests hold grid bearings).

A manifest file name that resolves outside the image folder (``..`` or an absolute path) is skipped as ``file_outside_image_dir``.

Manifest paths and image folders are arguments; no machine path is stored in this repository.
"""
import hashlib
import json
from pathlib import Path

from . import streetview

DEFAULT_FIELD_MAP = {
    "pano_id": ("pano_id",),
    "heading_deg": ("heading_deg", "new_heading_deg", "heading_sent"),
    "pitch_deg": ("pitch_deg",),
    "fov_deg": ("fov_deg",),
    "size": ("size",),
    "file": ("saved", "old_saved"),
    "date": ("date", "pano_date"),
    "verdict": ("filter_verdict", "verdict"),
}


def _first(entry, names):
    for name in names:
        if entry.get(name) is not None:
            return entry[name]
    return None


def import_manifest(manifest_path, image_dir, data_dir, *, entries_key="images", field_map=None,
                    default_fov=None, default_size=None, heading_reference="unknown"):
    """Append ``owned_import`` lines for every usable entry; return a report dict of counts and skip reasons."""
    fields = dict(DEFAULT_FIELD_MAP, **(field_map or {}))
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    entries = manifest[entries_key] if isinstance(manifest, dict) else manifest
    data_dir, image_dir = Path(data_dir), Path(image_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    index = streetview.owned_index(data_dir)
    report = {"entries": len(entries), "imported": 0, "duplicate": 0, "skipped": {}}

    def skip(reason):
        report["skipped"][reason] = report["skipped"].get(reason, 0) + 1

    for entry in entries:
        values = {name: _first(entry, fields[name]) for name in fields}
        assumed = []
        if values["fov_deg"] is None and default_fov is not None:
            values["fov_deg"], assumed = default_fov, assumed + ["fov_deg"]
        if values["size"] is None and default_size is not None:
            values["size"], assumed = default_size, assumed + ["size"]
        missing = [n for n in ("pano_id", "heading_deg", "pitch_deg", "fov_deg", "size", "file") if values[n] is None]
        if missing:
            skip("missing_" + "_".join(missing))
            continue
        path = image_dir / values["file"]
        if not path.resolve().is_relative_to(image_dir.resolve()):
            skip("file_outside_image_dir")
            continue
        if not path.is_file():
            skip("file_not_found")
            continue
        view = streetview.View(values["pano_id"], values["heading_deg"], values["pitch_deg"], values["fov_deg"],
                               values["size"], heading_reference)
        key = streetview.content_key(view)
        if key in index or (data_dir / key).exists():
            report["duplicate"] += 1
            continue
        if assumed:
            print(f"[FALLBACK ALERT] import: {', '.join(assumed)} not in the manifest entry, assumed from the caller's arguments")
        record = {"kind": "owned_import", "key": key, "path": str(path.resolve()), "pano_id": values["pano_id"],
                  "heading_deg": float(values["heading_deg"]), "pitch_deg": float(values["pitch_deg"]),
                  "fov_deg": values["fov_deg"], "size": values["size"], "pano_date": values["date"],
                  "heading_reference": heading_reference, "assumed": assumed,
                  "manifest_filter_verdict": values["verdict"],
                  "bytes_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "source_manifest": Path(manifest_path).name, "imported_utc": streetview._utc()}
        streetview.ledger_append(data_dir, record)
        index[key] = record
        report["imported"] += 1
    return report
