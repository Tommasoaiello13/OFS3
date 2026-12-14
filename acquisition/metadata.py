"""Street View metadata, free and standalone (module 1a).

What it does
  Asks the Street View Static API metadata endpoint whether a panorama exists, by pano id or by location,
  and returns a typed result: ``{status, pano_id, lat, lon, date, copyright}``. This module imports nothing
  from the paid image path, so it can be used alone.

Sources (full form under References)
  Google Maps Platform, Street View Static API, Image Metadata page: status codes OK,
  ZERO_RESULTS, NOT_FOUND, OVER_QUERY_LIMIT, REQUEST_DENIED, INVALID_REQUEST, UNKNOWN_ERROR ("often temporary,
  the request may succeed if you try again"); "Street View Static API metadata requests are available at no
  charge. No quota is consumed when you request metadata." Request and Response page: "Panoramas may change ID
  over time, so don't persist this ID" (a stored id is refreshed by its requested location, ``refresh``).

Typed errors: a transport failure is NEVER read as "no panorama". An earlier implementation
returned ``None`` for ZERO_RESULTS and for a TLS failure alike. Here only
``ZERO_RESULTS`` means "no panorama here"; ``TLS_ERROR`` and ``NETWORK_ERROR`` are ours, and ``UNKNOWN_ERROR`` is
also given to an unrecognised status and to a non-JSON body (``NETWORK_ERROR`` instead when its HTTP status is in
``retry_status_forcelist``).

Contract with module 1b: ``lookup(lat, lon, radius_m, session) -> {status, pano_id, lat, lon, date}``.

What it never does: buy an image, choose a substitute panorama, or write the API key anywhere.

References
  Google Maps Platform, Street View Static API, Image Metadata page, accessed 2026-10-24.
  Google Maps Platform, Street View Static API, Request and Response page, accessed 2026-10-24.
"""
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from .. import config
from . import http

log = logging.getLogger(__name__)

GOOGLE_STATUSES = ("OK", "ZERO_RESULTS", "NOT_FOUND", "OVER_QUERY_LIMIT", "REQUEST_DENIED",
                   "INVALID_REQUEST", "UNKNOWN_ERROR")
# Statuses that say nothing about the panorama itself: the same request may succeed later.
TRANSIENT_STATUSES = ("TLS_ERROR", "NETWORK_ERROR", "OVER_QUERY_LIMIT", "UNKNOWN_ERROR")
# Not retried inside the call: TLS failures (they do not heal in seconds) and OVER_QUERY_LIMIT (transient, left to
# the next run).
_RETRY_STATUSES = ("NETWORK_ERROR", "UNKNOWN_ERROR")
_GOOGLE_WORD = re.compile(r"\bGoogle\b")


def is_google_copyright(text):
    """True when the copyright string contains the word "Google".

    Never an equality test: the string changed from "(c) Google" to "(c) 2026 Google" within a month.
    Word boundaries, so "Googleplex" does not count.
    """
    return bool(_GOOGLE_WORD.search(text or ""))


def _result(status, data=None, detail=None):
    data = data or {}
    location = data.get("location") or {}
    out = {"status": status, "pano_id": data.get("pano_id"), "lat": location.get("lat"),
           "lon": location.get("lng"), "date": data.get("date"), "copyright": data.get("copyright")}
    if detail:
        out["detail"] = detail
    return out


def _call_once(session, params, api_key):
    try:
        response = session.get(config.METADATA_URL, params=params, timeout=config.ACQUISITION["request_timeout_s"])
    except requests.exceptions.SSLError as exc:  # subclass of ConnectionError: test it first
        return _result("TLS_ERROR", detail=http.describe_error(exc, api_key))
    except requests.exceptions.RequestException as exc:
        return _result("NETWORK_ERROR", detail=http.describe_error(exc, api_key))
    try:
        data = response.json()
    except ValueError:
        retriable = response.status_code in config.ACQUISITION["retry_status_forcelist"]
        return _result("NETWORK_ERROR" if retriable else "UNKNOWN_ERROR", detail=f"non-JSON body, HTTP {response.status_code}")
    status = data.get("status")
    if status not in GOOGLE_STATUSES:
        return _result("UNKNOWN_ERROR", detail=f"unrecognised status {str(status)[:40]!r}")
    return _result(status, data)


def _call(session, params, api_key, retries=None, backoff_factor=None):
    retries = config.ACQUISITION["retry_total"] if retries is None else retries
    factor = config.ACQUISITION["retry_backoff_factor"] if backoff_factor is None else backoff_factor
    result = _call_once(session, params, api_key)
    for n in range(1, retries + 1):
        if result["status"] not in _RETRY_STATUSES:
            break
        time.sleep(http.backoff_seconds(factor, n))
        result = _call_once(session, params, api_key)
    return result


def lookup(lat, lon, radius_m, session, *, api_key=None):
    """Nearest outdoor panorama to a location. Free."""
    key = http.require_api_key(api_key)
    params = {"location": f"{lat},{lon}", "radius": radius_m, "key": key, "source": config.SOURCE}
    return _call(session, params, key)


def by_pano(pano_id, session, *, api_key=None):
    """Metadata of one panorama id. Free. ``ZERO_RESULTS`` means the id no longer resolves."""
    key = http.require_api_key(api_key)
    return _call(session, {"pano": pano_id, "key": key}, key)


def refresh(pano_id, lat, lon, radius_m, session, *, api_key=None):
    """Re-resolve a stored pano id.

    Returns ``{status, pano_id, candidate, metadata}``, ``metadata`` being the ``by_pano`` result. For any
    status other than ZERO_RESULTS (OK while the id still resolves, or a transient or API error) that status is
    passed through and ``candidate`` is None. On ZERO_RESULTS, ``status`` is ``WITHDRAWN`` and ``candidate`` holds
    the free metadata found by the requested location (None when ``lat`` or ``lon`` is None). The module never
    buys a substitute: the CALLER re-plans heading and pitch for the candidate (replacement panoramas stood 5.5 to 16 m from the withdrawn ones).
    """
    current = by_pano(pano_id, session, api_key=api_key)
    if current["status"] != "ZERO_RESULTS":
        return {"status": current["status"], "pano_id": pano_id, "candidate": None, "metadata": current}
    candidate = None
    if lat is not None and lon is not None:
        candidate = lookup(lat, lon, radius_m, session, api_key=api_key)
    return {"status": "WITHDRAWN", "pano_id": pano_id, "candidate": candidate, "metadata": current}


class Memo:
    """Per-job metadata memory: one free call per panorama per job.

    In memory only, never written to disk: the Service Specific Terms allow caching the pano id only, and the Documentation
    says not to persist it. Pano positions are still stored by the frame sidecars and run/street.py files. Transient results are not
    remembered, so a later call retries them. Safe under threads: concurrent callers for one id wait for the
    first call instead of repeating it.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._slots = {}
        self.calls = 0

    def by_pano(self, pano_id, session, *, api_key=None):
        with self._lock:
            slot = self._slots.setdefault(pano_id, [threading.Lock(), None])
        with slot[0]:
            if slot[1] is None:
                result = by_pano(pano_id, session, api_key=api_key)
                with self._lock:
                    self.calls += 1
                if result["status"] in TRANSIENT_STATUSES:
                    return result
                slot[1] = result
            return slot[1]


def by_pano_many(pano_ids, session, *, api_key=None, memo=None, max_workers=None):
    """Metadata for each distinct pano id, one call each. Returns ``{pano_id: result}`` in first-seen order."""
    memo = memo or Memo()
    ids = list(dict.fromkeys(pano_ids))
    workers = config.METADATA_WORKERS if max_workers is None else max_workers
    if workers <= 1 or len(ids) <= 1:
        return {i: memo.by_pano(i, session, api_key=api_key) for i in ids}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda i: memo.by_pano(i, session, api_key=api_key), ids))
    return dict(zip(ids, results))


def survey(points, session, *, radius_m, api_key=None):
    """One entry per case, never two.

    ``points``: iterable of dicts ``{case, lat, lon, admitted_pano_id (optional)}``. Each case is looked up
    once by location. When the panorama found is not the admitted one, the entry records it in
    ``main_changed`` and stays a single entry (an earlier survey script appended a case twice on that branch, 54 frames
    planned for 27). A repeated case id is collapsed to its first occurrence and counted in ``duplicates``.
    """
    entries, seen, duplicates = [], set(), 0
    for point in points:
        case = point["case"]
        if case in seen:
            duplicates += 1
            continue
        seen.add(case)
        found = lookup(point["lat"], point["lon"], radius_m, session, api_key=api_key)
        admitted = point.get("admitted_pano_id")
        changed = found["pano_id"] if (admitted and found["status"] == "OK" and found["pano_id"] != admitted) else None
        entries.append(dict(found, case=case, admitted_pano_id=admitted, main_changed=changed))
    for entry in entries:
        entry["duplicates"] = duplicates
    return entries
