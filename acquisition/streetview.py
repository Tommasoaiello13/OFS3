"""Street View Static API image purchase (module 1a): plan, price, cap, fetch, ledger.

What it does
  Given camera requests ``(pano_id, heading, pitch, fov, size)`` it removes duplicates and frames already
  owned, asks the free metadata first, prices the batch, refuses beyond the cap, buys each distinct frame
  once, keeps every paid byte exactly as received, and writes one sidecar JSON per frame.

Sources (full form under References)
  Google Maps Platform, Street View Static API: Request and Response page (parameters
  size, heading "from 0 to 360 ... 90 indicating East", pitch, fov, pano, source, return_error_code), Image
  Metadata page (free metadata), Usage and Billing page (one billed request per image; 640 x 640 maximum) and
  the Core Services Pricing List (7,00 USD per 1.000 above 10.000 free a month).

Rules built in
  * Every image request carries ``return_error_code=true`` after free metadata: HTTP 404 is the typed outcome
    ``NO_IMAGERY``, never retried, ledgered as one paid attempt (conservative: the SKU says "charged for each
    request"). The grey statistics filter stays as a second net. The NO_IMAGERY sidecar
    makes the view KNOWN across jobs: ``plan`` lists it under ``no_imagery`` and does not buy it again, unless
    the free metadata returns a different ``pano_date`` (imagery republished), which re-plans it.
  * The cap counts ledger lines (paid attempts), never files. A line is written BEFORE each paid request and an
    outcome line after it; an attempt without outcome (crash) counts as spent. Retries (connection errors and
    5xx, never 4xx, never a read timeout) reserve cap like any attempt; if the next attempt would cross the cap
    the rest of the batch is marked ``CAP_DEFERRED`` and nothing beyond the cap is requested. A read timeout is
    one paid attempt (the request left, Google may have billed it), sidecar status ``TIMEOUT``, not retried
    inside the job; the next job may try again.
  * One ``fetch`` per data directory at a time: ``fetch`` takes an exclusive lock file
    (``config.LOCK_FILE``, atomic create, holding pid and UTC time) before it reads the ledger; a second fetch on
    the same directory raises ``DataDirLocked`` before any request. A stale lock is set aside only by the explicit
    ``break_lock=True`` (CLI ``--break-lock``), which prints ``[FALLBACK ALERT]`` and renames the old file to
    ``<lock>.broken_<N>`` (kept, never deleted). Across machines sharing a
    network drive the lock is not guaranteed (declared limit).
  * Bytes are hashed and written as received (no re-encoding), decoded once for the verdict. The bytes reach the
    final file BEFORE the outcome line. A frame on disk is never overwritten: if the file appeared in the
    meantime the outcome is ``already_on_disk`` (status ``ALREADY_ON_DISK``, received bytes hashed, not written).
    A later purchase of an owned frame (``rebuy=True``) goes to a new file name. Declared limit: a crash between
    the paid response and the file write leaves an attempt without outcome and no file, so a resume buys that
    frame once more (the attempt stays counted). The opposite case, an image file on disk without its sidecar, is
    recovered without paying: when the free metadata answers OK, the next ``fetch`` hashes the file and writes the
    sidecar (``recovered=True``, ``attempts=0``).
  * The request strings for heading, pitch and fov are the same strings that name the file.
  * Metadata failures never read as "withdrawn": only ZERO_RESULTS does. TLS or network trouble gives
    ``TRANSIENT`` (nothing bought, nothing marked owned, the next run retries).
  * The key never reaches a sidecar, ledger, log or error message (``http.redact``).

What it never does: choose headings, stations or neighbours, buy a substitute for a withdrawn panorama, know
buildings, or use a national grid.

References
  Google Maps Platform, Street View Static API, Request and Response page, accessed 2026-10-24.
  Google Maps Platform, Street View Static API, Image Metadata page, accessed 2026-10-24.
  Google Maps Platform, Street View Static API, Usage and Billing page, accessed 2026-10-24.
  Google Maps Platform, Core Services Pricing List, accessed 2026-10-24.
"""
import hashlib
import io
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from .. import config
from . import attribution, filters, http, metadata

log = logging.getLogger(__name__)

STATUS_FETCHED = "FETCHED"
STATUS_WITHDRAWN = "WITHDRAWN"
STATUS_NO_IMAGERY = "NO_IMAGERY"
STATUS_TRANSIENT = "TRANSIENT"
STATUS_CAP_DEFERRED = "CAP_DEFERRED"
STATUS_TIMEOUT = "TIMEOUT"
STATUS_ALREADY_ON_DISK = "ALREADY_ON_DISK"


class CapExceeded(Exception):
    """The batch would cross the cap on paid attempts."""


class DataDirLocked(Exception):
    """Another ``fetch`` holds the lock file of this data directory."""


class ConfirmationRequired(Exception):
    """``fetch`` was called without ``confirm=True``."""


# --- Views, keys, request parameters ------------------------------------------------------------
@dataclass(frozen=True)
class View:
    """One camera request. ``heading_reference`` is REQUIRED: a grid bearing sent as true north is silent.

    ``requested_lat``/``requested_lon``/``requested_radius_m`` are optional; when given they let a withdrawn
    panorama be re-resolved by location. ``caller_fields`` (case, role, station)
    pass through to the sidecar untouched and are not part of the identity.
    """
    pano_id: str
    heading_deg: float
    pitch_deg: float
    fov_deg: float
    size: str
    heading_reference: str
    requested_lat: float = None
    requested_lon: float = None
    requested_radius_m: float = None
    caller_fields: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        if self.heading_reference not in config.HEADING_REFERENCES:
            raise ValueError(f"heading_reference must be one of {config.HEADING_REFERENCES}, got {self.heading_reference!r}")


def _fmt_heading(value):
    return f"{float(value):.2f}"


def _fmt_pitch(value):
    return f"{float(value):.2f}"


def _fmt_fov(value):
    return f"{float(value):g}"


def content_key(view):
    """File name of a frame: ``{pano}_h{heading:.2f}_p{pitch:.2f}_f{fov:g}_{size}.jpg``."""
    return (f"{view.pano_id}_h{_fmt_heading(view.heading_deg)}_p{_fmt_pitch(view.pitch_deg)}"
            f"_f{_fmt_fov(view.fov_deg)}_{view.size}.jpg")


def request_params(view, key):
    """Query parameters of one image request. Strings equal the ones inside ``content_key``."""
    params = {"size": view.size, "heading": _fmt_heading(view.heading_deg), "pitch": _fmt_pitch(view.pitch_deg),
              "fov": _fmt_fov(view.fov_deg), "key": key, "source": config.SOURCE, "pano": view.pano_id}
    if config.RETURN_ERROR_CODE:
        params["return_error_code"] = "true"
    return params


def expand(profile, inputs):
    """Profile x inputs -> list of ``View``. A pure function; it computes no geometry.

    ``inputs``: dicts with ``pano_id``, ``base_heading_deg``, ``heading_reference`` and, when the profile
    leaves them to the caller, ``heading_offsets_deg`` / ``pitches_deg``; optional ``lat``, ``lon``,
    ``caller`` (pass-through fields).
    """
    spec = config.PROFILES[profile]
    views = []
    for item in inputs:
        offsets = spec["heading_offsets_deg"]
        pitches = spec["pitch_deg"]
        if offsets is None:
            offsets = item["heading_offsets_deg"]
        elif "heading_offsets_deg" in item:
            raise ValueError(f"profile {profile!r} fixes the heading offsets; remove them from the input")
        if pitches is None:
            pitches = item["pitches_deg"]
        elif "pitches_deg" in item:
            raise ValueError(f"profile {profile!r} fixes the pitches; remove them from the input")
        for offset in offsets:
            for pitch in pitches:
                views.append(View(item["pano_id"], (float(item["base_heading_deg"]) + offset) % 360.0, pitch,
                                  spec["fov_deg"], spec["size"], item["heading_reference"],
                                  item.get("lat"), item.get("lon"), spec["radius_m"], dict(item.get("caller", {}))))
    return views


# --- Ledger (append-only JSONL beside the images) ------------------------------------------------
_LEDGER_LOCK = threading.Lock()


def ledger_path(data_dir):
    return Path(data_dir) / config.LEDGER_FILE


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ledger_append(data_dir, record, *, durable=True):
    """Append one JSON line; with ``durable`` force it to disk before returning.

    An ``attempt`` line is durable (a crash must not lose a paid attempt). An ``outcome`` line is
    not: a lost outcome leaves an attempt without outcome, which already counts as spent on resume, so the
    cap stays safe while one fsync per frame is saved. The write is serialised by the lock; the
    fsync runs outside it so concurrent workers do not queue behind each other's disk flush.
    """
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with open(ledger_path(data_dir), "a", encoding="utf-8", newline="\n") as handle:
        with _LEDGER_LOCK:
            handle.write(line)
            handle.flush()
        if durable:
            os.fsync(handle.fileno())


def read_ledger(data_dir):
    path = ledger_path(data_dir)
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            print(f"[FALLBACK ALERT] ledger line {number} is not valid JSON and was skipped")
    return records


def ledger_count(data_dir):
    """Paid attempts recorded so far: lines of kind ``attempt`` (owned imports and outcomes do not count)."""
    return sum(1 for r in read_ledger(data_dir) if r.get("kind") == "attempt")


def lock_path(data_dir):
    return Path(data_dir) / config.LOCK_FILE


def acquire_lock(data_dir, *, break_lock=False):
    """Create the exclusive lock file of ``data_dir`` (atomic ``O_EXCL``); return its token.

    The file holds ``{pid, utc, token}``. If it exists, ``DataDirLocked`` is raised before any request, naming
    the holder. With ``break_lock=True`` the old file is renamed to ``<lock>.broken_<N>`` (kept, never deleted)
    after a ``[FALLBACK ALERT]`` and a new lock is created: the caller states that the holder is dead.
    """
    path = lock_path(data_dir)
    token = f"{os.getpid()}-{time.time_ns()}"
    record = json.dumps({"pid": os.getpid(), "utc": _utc(), "token": token})
    for round_ in (1, 2):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = path.read_text(encoding="utf-8").strip() or "(empty lock file)"
            except OSError:
                holder = "(unreadable lock file)"
            if not break_lock or round_ == 2:
                raise DataDirLocked(f"{path} is held by {holder}; another fetch is running on this data directory. "
                                    f"If that process is dead, run again with break_lock / --break-lock") from None
            n = 1
            while path.with_name(f"{path.name}.broken_{n}").exists():
                n += 1
            print(f"[FALLBACK ALERT] breaking the fetch lock {path} held by {holder} (kept as {path.name}.broken_{n}); "
                  f"the caller states that no other fetch is running")
            os.replace(path, path.with_name(f"{path.name}.broken_{n}"))
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(record)
        return token
    raise DataDirLocked(f"{path} could not be taken")


def release_lock(data_dir, token):
    """Remove the lock file only if it is still the one this process created (a broken lock is not ours)."""
    path = lock_path(data_dir)
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("token") == token:
            os.remove(path)
    except (OSError, ValueError):
        pass


class CapCounter:
    """Lock-protected count of paid attempts; ``reserve`` is atomic under threads."""

    def __init__(self, cap, used):
        self.cap = cap
        self.used = used
        self._lock = threading.Lock()

    def reserve(self):
        with self._lock:
            if self.used + 1 > self.cap:
                return False
            self.used += 1
            return True


# --- Ownership -----------------------------------------------------------------------------------
def sidecar_path(data_dir, key):
    return Path(data_dir) / (key[:-4] + ".json")


def owned_index(data_dir):
    """``{content_key: ledger record}`` of frames imported from older manifests that still exist on disk."""
    index = {}
    for record in read_ledger(data_dir):
        if record.get("kind") == "owned_import" and Path(record.get("path", "")).is_file():
            index.setdefault(record["key"], record)
    for record in index.values():
        IMPORTS_BY_PATH.setdefault(str(Path(record["path"])), record)
    return index


# Import records seen by ``owned_index`` in this process, by the path of the old file. An imported frame has no sidecar
# next to it (``owned.py`` writes the ledger record only), so ``orthophoto/product.capture_dates`` reads its capture date
# here.
IMPORTS_BY_PATH = {}


def import_record(path):
    """The import ledger record of an owned frame at ``path`` seen in this process, else None."""
    return IMPORTS_BY_PATH.get(str(Path(path)))


def _own_meta(data_dir, key, index):
    """``{pano_id, pano_date, path, sha256}`` of an owned frame, from its sidecar or its import record, else None."""
    side = sidecar_path(data_dir, key)
    if (Path(data_dir) / key).exists() and side.exists():
        data = json.loads(side.read_text(encoding="utf-8"))
        return {"pano_id": data.get("pano_id"), "pano_date": data.get("pano_date"), "path": str(Path(data_dir) / key),
                "sha256": data.get("bytes_sha256")}
    record = index.get(key)
    if record:
        return {"pano_id": record.get("pano_id"), "pano_date": record.get("pano_date"), "path": record["path"],
                "sha256": record.get("bytes_sha256")}
    return None


def _sha_mismatch(old):
    """Reason string when the owned file's bytes no longer hash to the sha256 recorded at purchase or import."""
    expected = (old or {}).get("sha256")
    if not expected:
        return None
    try:
        actual = hashlib.sha256(Path(old["path"]).read_bytes()).hexdigest()
    except OSError as exc:
        return f"owned file unreadable ({type(exc).__name__})"
    if actual != expected:
        return f"sha256 mismatch: recorded {expected[:12]}, file {actual[:12]}"
    return None


def _known_no_imagery(data_dir, key):
    """Sidecar of a frame already answered 404 (NO_IMAGERY) and not on disk, else None."""
    side = sidecar_path(data_dir, key)
    if (Path(data_dir) / key).exists() or not side.exists():
        return None
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return data if data.get("status") == STATUS_NO_IMAGERY else None


def plan(views, data_dir, *, session=None, api_key=None, memo=None, max_workers=None):
    """Distinct frames to buy and frames already owned, with the price.

    Returns ``{to_buy, owned, n, usd, usd_upper_bound, duplicates, withdrawn, replan, replan_reasons, unverified,
    no_imagery}``. ``usd`` is the list price ``n x price``; ``usd_upper_bound`` is ``n x MAX_ATTEMPTS x price``,
    what ``fetch`` can spend if every frame uses all its paid attempts. ``no_imagery`` lists frames already answered
    404 (sidecar status NO_IMAGERY): not bought again unless the fresh metadata gives another ``pano_date``. An
    owned frame whose bytes no longer match the recorded sha256 goes to ``replan`` with a reason. With a ``session`` the free
    metadata runs once per panorama and owned frames are revalidated: an owned frame stays
    in ``owned`` only when fresh metadata gives the same pano_id and pano_date; otherwise it moves to
    ``replan`` (changed or ZERO_RESULTS) or ``unverified`` (any other status: TLS, network, quota or other API
    errors); a frame to buy, or a known no-imagery frame, whose panorama returns ZERO_RESULTS moves to
    ``withdrawn`` with the free candidate by location. With a session the result also carries ``_memo`` (the
    metadata memory, reused by ``fetch``). Without a session the plan is offline and prints a fallback alert when
    owned or known no-imagery frames exist, because they were not revalidated.
    """
    data_dir = Path(data_dir)
    index = owned_index(data_dir)
    seen, to_buy, owned, duplicates = set(), [], [], 0
    replan, replan_reasons, no_imagery = [], {}, []
    for view in views:
        key = content_key(view)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        is_owned = ((data_dir / key).exists() and sidecar_path(data_dir, key).exists()) or key in index
        if is_owned:
            reason = _sha_mismatch(_own_meta(data_dir, key, index))
            if reason:
                replan.append(view)
                replan_reasons[key] = reason
                continue
            owned.append(view)
        elif _known_no_imagery(data_dir, key) is not None:
            no_imagery.append(view)
        else:
            to_buy.append(view)
    out = {"to_buy": to_buy, "owned": owned, "duplicates": duplicates, "withdrawn": [], "replan": replan,
           "unverified": [], "no_imagery": no_imagery, "replan_reasons": replan_reasons}
    if session is None:
        if owned:
            print("[FALLBACK ALERT] plan: owned frames not revalidated (no session given); a reuse is unchecked")
        if no_imagery:
            print("[FALLBACK ALERT] plan: frames known as NO_IMAGERY not rechecked (no session given); "
                  "a republished panorama would not be noticed")
    else:
        memo = memo or metadata.Memo()
        out["_memo"] = memo
        results = metadata.by_pano_many([v.pano_id for v in to_buy + owned + no_imagery], session, api_key=api_key,
                                        memo=memo, max_workers=max_workers)
        kept = []
        for view in owned:
            old = _own_meta(data_dir, content_key(view), index) or {}
            status = _revalidate_status(results[view.pano_id], old)
            if status == "REUSE":
                kept.append(view)
            else:
                out["replan" if status == "REPLAN" else "unverified"].append(view)
        out["owned"] = kept
        still = []
        for view in to_buy:
            if results[view.pano_id]["status"] == "ZERO_RESULTS":
                out["withdrawn"].append({"view": view, "candidate": _candidate(view, session, api_key)})
            else:
                still.append(view)
        kept_none = []
        for view in no_imagery:
            meta = results[view.pano_id]
            if meta["status"] == "OK":
                known = _known_no_imagery(data_dir, content_key(view)) or {}
                if meta["date"] != known.get("pano_date"):
                    still.append(view)
                    continue
            elif meta["status"] == "ZERO_RESULTS":
                out["withdrawn"].append({"view": view, "candidate": _candidate(view, session, api_key)})
                continue
            kept_none.append(view)
        out["to_buy"] = still
        out["no_imagery"] = kept_none
    out["n"] = len(out["to_buy"])
    out["usd"] = round(out["n"] * config.USD_PER_IMAGE, 6)
    out["usd_upper_bound"] = round(out["n"] * config.MAX_ATTEMPTS * config.USD_PER_IMAGE, 6)
    return out


def _candidate(view, session, api_key):
    if view.requested_lat is None or view.requested_lon is None:
        return None
    radius = view.requested_radius_m if view.requested_radius_m is not None else config.ACQUISITION["metadata_radius_m"]
    return metadata.lookup(view.requested_lat, view.requested_lon, radius, session, api_key=api_key)


def _revalidate_status(meta, old):
    status = meta["status"]
    if status == "OK":
        same = meta["pano_id"] == old.get("pano_id") and meta["date"] == old.get("pano_date")
        return "REUSE" if same else "REPLAN"
    if status == "ZERO_RESULTS":
        return "REPLAN"
    return "UNKNOWN"


def revalidate(pl, *, session, data_dir, api_key, memo=None, max_workers=None):
    """Fresh free metadata for each owned frame: REUSE (same pano_id and pano_date), REPLAN, or UNKNOWN.

    UNKNOWN means any status other than OK and ZERO_RESULTS (TLS, network, quota or other API errors): the frame
    is neither reused as verified nor re-bought.
    No paid request is ever made here.
    """
    data_dir = Path(data_dir)
    index = owned_index(data_dir)
    memo = memo or pl.get("_memo") or metadata.Memo()
    results = metadata.by_pano_many([v.pano_id for v in pl["owned"]], session, api_key=api_key, memo=memo,
                                    max_workers=max_workers)
    out = []
    for view in pl["owned"]:
        key = content_key(view)
        old = _own_meta(data_dir, key, index) or {}
        out.append({"key": key, "status": _revalidate_status(results[view.pano_id], old)})
    return out


# --- Fetch ---------------------------------------------------------------------------------------
def _sidecar_base(view, meta, api_key):
    return {
        "key": content_key(view), "pano_id": view.pano_id, "pano_lat": meta.get("lat"), "pano_lon": meta.get("lon"),
        "pano_date": meta.get("date"), "copyright": meta.get("copyright"), "requested_by": "pano",
        "requested_lat": view.requested_lat, "requested_lon": view.requested_lon,
        "requested_radius_m": view.requested_radius_m,
        "heading_deg": float(view.heading_deg), "pitch_deg": float(view.pitch_deg), "fov_deg": view.fov_deg,
        "size": view.size, "heading_reference": view.heading_reference, "source": config.SOURCE,
        "metadata_status": meta.get("status"), "module_version": config.MODULE_VERSION,
        "caller": dict(view.caller_fields),
    }


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _write_bytes_new(path, body):
    """Write ``body`` to ``path`` through a temporary name; refuses to replace an existing file."""
    if path.exists():
        raise FileExistsError(path.name)
    tmp = path.with_name(f"{path.name}.{os.getpid()}_{threading.get_ident()}.part")
    tmp.write_bytes(body)
    os.replace(tmp, path)


def _free_name(data_dir, key):
    """First unused ``<stem>__rebuy<N>.jpg`` next to ``key`` (a re-bought frame never replaces the owned one)."""
    n = 1
    while (Path(data_dir) / f"{key[:-4]}__rebuy{n}.jpg").exists():
        n += 1
    return f"{key[:-4]}__rebuy{n}.jpg"


def _verdict_of(body):
    """Decode once; apply the attribution mask before the filter. Returns (verdict, values)."""
    try:
        rgb = np.asarray(Image.open(io.BytesIO(body)).convert("RGB"))
    except Exception as exc:  # undecodable bytes are kept and labelled, never dropped
        return "undecodable", {"error": type(exc).__name__}
    mask = None
    try:
        mask = attribution.attribution_mask(rgb.shape[1], rgb.shape[0])
    except ValueError as exc:
        print(f"[FALLBACK ALERT] filter without attribution mask: {exc}")
    return filters.verdict(rgb, mask)


def _fetch_one(view, *, session, data_dir, api_key, counter, memo, max_attempts, backoff_s, rebuy):
    key = content_key(view)
    jpg = data_dir / key
    meta_mode_recover = jpg.exists() and not rebuy
    if jpg.exists() and not rebuy and sidecar_path(data_dir, key).exists():
        existing = json.loads(sidecar_path(data_dir, key).read_text(encoding="utf-8"))
        existing["status"] = "OWNED"
        return existing
    meta = memo.by_pano(view.pano_id, session, api_key=api_key)
    side = _sidecar_base(view, meta, api_key)
    status = meta["status"]
    known = None if (rebuy or jpg.exists()) else _known_no_imagery(data_dir, key)
    if known is not None and status == "OK" and meta.get("date") == known.get("pano_date"):
        return known
    if status == "ZERO_RESULTS":
        side.update(status=STATUS_WITHDRAWN, candidate=_candidate(view, session, api_key),
                    fetched_utc=_utc(), http_status=None)
        _write_json(sidecar_path(data_dir, key), side)
        return side
    if status in metadata.TRANSIENT_STATUSES:
        side.update(status=STATUS_TRANSIENT, detail=meta.get("detail"), fetched_utc=_utc())
        return side
    if status != "OK":
        side.update(status="METADATA_ERROR", detail=meta.get("detail"), fetched_utc=_utc())
        return side
    if meta_mode_recover:
        body = jpg.read_bytes()
        verdict, values = _verdict_of(body)
        side.update(status=STATUS_FETCHED, recovered=True, filter_verdict=verdict, filter_values=values,
                    bytes_sha256=hashlib.sha256(body).hexdigest(), fetched_utc=_utc(), attempts=0)
        _write_json(sidecar_path(data_dir, key), side)
        return side
    target = _free_name(data_dir, key) if (rebuy and jpg.exists()) else key
    if target != key:
        side["supersedes"] = key
    last_error, http_status, attempts = None, None, 0
    for attempt in range(1, max_attempts + 1):
        if not counter.reserve():
            side.update(status=STATUS_CAP_DEFERRED, attempts=attempts, fetched_utc=_utc())
            return side
        attempts += 1
        ledger_append(data_dir, {"kind": "attempt", "key": target, "attempt": attempt, "utc": _utc()})
        try:
            response = session.get(config.IMAGE_URL, params=request_params(view, api_key),
                                   timeout=config.IMAGE_TIMEOUT_S)
        except requests.exceptions.ReadTimeout as exc:
            ledger_append(data_dir, {"kind": "outcome", "key": target, "attempt": attempt, "outcome": "timeout", "http": None}, durable=False)
            side.update(status=STATUS_TIMEOUT, detail=http.describe_error(exc, api_key), http_status=None, attempts=attempts,
                        usd_list_price=round(attempts * config.USD_PER_IMAGE, 6), fetched_utc=_utc())
            _write_json(sidecar_path(data_dir, target), side)
            return side
        except requests.exceptions.RequestException as exc:
            outcome = "tls_error" if isinstance(exc, requests.exceptions.SSLError) else "connection_error"
            last_error = http.describe_error(exc, api_key)
            ledger_append(data_dir, {"kind": "outcome", "key": target, "attempt": attempt, "outcome": outcome, "http": None}, durable=False)
            _sleep_before_retry(backoff_s, attempt, max_attempts)
            continue
        http_status = response.status_code
        if http_status == 404:
            ledger_append(data_dir, {"kind": "outcome", "key": target, "attempt": attempt, "outcome": "no_imagery", "http": 404}, durable=False)
            side.update(status=STATUS_NO_IMAGERY, filter_verdict="NO_IMAGERY", http_status=404, attempts=attempts,
                        usd_list_price=round(attempts * config.USD_PER_IMAGE, 6), fetched_utc=_utc())
            _write_json(sidecar_path(data_dir, target), side)
            return side
        if http_status >= config.PAID_RETRY_STATUS_MIN:
            ledger_append(data_dir, {"kind": "outcome", "key": target, "attempt": attempt, "outcome": "server_error", "http": http_status}, durable=False)
            last_error = f"HTTP {http_status}"
            _sleep_before_retry(backoff_s, attempt, max_attempts)
            continue
        body = response.content
        if http_status != 200 or not body:
            ledger_append(data_dir, {"kind": "outcome", "key": target, "attempt": attempt, "outcome": "client_error", "http": http_status}, durable=False)
            side.update(status="HTTP_ERROR", detail=f"HTTP {http_status}", http_status=http_status, attempts=attempts,
                        usd_list_price=round(attempts * config.USD_PER_IMAGE, 6), fetched_utc=_utc())
            _write_json(sidecar_path(data_dir, target), side)
            return side
        sha = hashlib.sha256(body).hexdigest()
        try:
            _write_bytes_new(data_dir / target, body)
        except FileExistsError:
            ledger_append(data_dir, {"kind": "outcome", "key": target, "attempt": attempt, "outcome": "already_on_disk",
                                     "http": 200, "received_bytes_sha256": sha}, durable=False)
            side.update(status=STATUS_ALREADY_ON_DISK, http_status=200, attempts=attempts, bytes_written=False,
                        received_bytes_sha256=sha, usd_list_price=round(attempts * config.USD_PER_IMAGE, 6),
                        fetched_utc=_utc())
            return side
        ledger_append(data_dir, {"kind": "outcome", "key": target, "attempt": attempt, "outcome": "ok", "http": 200}, durable=False)
        verdict, values = _verdict_of(body)
        side.update(status=STATUS_FETCHED, filter_verdict=verdict, filter_values=values, http_status=200,
                    bytes_sha256=sha, attempts=attempts,
                    usd_list_price=round(attempts * config.USD_PER_IMAGE, 6), fetched_utc=_utc())
        _write_json(sidecar_path(data_dir, target), side)
        return side
    side.update(status="FAILED", detail=last_error, http_status=http_status, attempts=attempts,
                usd_list_price=round(attempts * config.USD_PER_IMAGE, 6), fetched_utc=_utc())
    _write_json(sidecar_path(data_dir, target), side)
    return side


def _sleep_before_retry(backoff_s, attempt, max_attempts):
    if attempt < max_attempts:
        delay = http.backoff_seconds(backoff_s, attempt)
        if delay > 0:
            time.sleep(delay)


def fetch(pl, *, session, data_dir, cap, api_key, confirm, max_attempts=None, retry_backoff_s=None,
          max_workers=None, rebuy=False, break_lock=False):
    """Buy every frame in ``pl["to_buy"]`` once; return one sidecar dict per frame, in plan order.

    Takes the exclusive lock file of ``data_dir`` first: ``DataDirLocked`` (before any request) when another
    fetch holds it; ``break_lock=True`` replaces a stale lock after a ``[FALLBACK ALERT]``. Raises
    ``CapExceeded`` before any request (free or paid) when used + len(to_buy) > cap, and
    ``ConfirmationRequired`` unless ``confirm is True``. Statuses: FETCHED, WITHDRAWN, NO_IMAGERY, TRANSIENT,
    METADATA_ERROR, HTTP_ERROR, FAILED, TIMEOUT, CAP_DEFERRED, ALREADY_ON_DISK (file appeared during the paid
    call, received bytes hashed, not written), OWNED (already on disk, nothing bought).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    token = acquire_lock(data_dir, break_lock=break_lock)
    try:
        return _fetch_locked(pl, session=session, data_dir=data_dir, cap=cap, api_key=api_key, confirm=confirm,
                             max_attempts=max_attempts, retry_backoff_s=retry_backoff_s, max_workers=max_workers,
                             rebuy=rebuy)
    finally:
        release_lock(data_dir, token)


def _fetch_locked(pl, *, session, data_dir, cap, api_key, confirm, max_attempts, retry_backoff_s, max_workers, rebuy):
    views = list(pl["to_buy"])
    used = ledger_count(data_dir)
    if views and used + len(views) > cap:
        raise CapExceeded(f"{used} paid attempts recorded + {len(views)} planned exceeds the cap of {cap}")
    if confirm is not True:
        raise ConfirmationRequired("fetch needs confirm=True")
    api_key = http.require_api_key(api_key)
    max_attempts = config.MAX_ATTEMPTS if max_attempts is None else max_attempts
    backoff_s = config.ACQUISITION["retry_backoff_factor"] if retry_backoff_s is None else retry_backoff_s
    workers = config.FETCH_WORKERS if max_workers is None else max_workers
    memo = pl.get("_memo") or metadata.Memo()
    counter = CapCounter(cap, used)

    def one(view):
        return _fetch_one(view, session=session, data_dir=data_dir, api_key=api_key, counter=counter, memo=memo,
                          max_attempts=max_attempts, backoff_s=backoff_s, rebuy=rebuy)

    if workers <= 1 or len(views) <= 1:
        return [one(v) for v in views]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, views))
