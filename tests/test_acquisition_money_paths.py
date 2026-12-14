"""Paid-request paths, sidecar content and the later additions of module 1a.

Mutation checks: nine single mutations of the reference
implementation passed all 25 original tests. Each group below pins one case that those checks exposed, or a rule of the
module. Offline, scripted fake session, synthetic frames, no network, no key.

Rules that these tests pin: the cap counts ledger lines (paid attempts), a line
is written BEFORE each paid request and an outcome line after it; a TLS or network error on the free
metadata check inside ``fetch`` gives ``TRANSIENT`` (nothing bought, nothing owned) and ``revalidate`` gives
``UNKNOWN``; a retry mid batch that would cross the cap stops the rest as ``CAP_DEFERRED``.
"""
import json
import threading

import numpy as np
import pytest
import requests
from PIL import Image
from conftest import (API_KEY, REAL_SLEEP, FakeSession, facade_array, jpeg_bytes, ok_metadata)

from ofs3 import config
from ofs3.acquisition import cli, http, owned

SIZE = "640x640"


def _view(acq, pano="PANO_A", heading=266.3654, pitch=0, fov=90, ref="true_north", **kw):
    return acq.streetview.View(pano, heading, pitch, fov, SIZE, ref, **kw)


def _fetch(acq, tmp_path, session, views, cap=50, **kw):
    sv = acq.streetview
    pl = sv.plan(views, tmp_path)
    return pl, sv.fetch(pl, session=session, data_dir=tmp_path, cap=cap, api_key=API_KEY, confirm=True, **kw)


def _meta(*panos, date="2026-09"):
    return {p: ok_metadata(p, date=date) for p in panos}


def _all_text(tmp_path):
    return "".join(p.read_text(encoding="utf-8", errors="ignore") for p in tmp_path.rglob("*")
                   if p.is_file() and p.suffix in (".json", ".jsonl"))


# ---- later additions ------------------------------------------------------------------------------
def test_404_is_no_imagery_never_retried_one_ledger_attempt(acq, tmp_path, make_session):
    sv = acq.streetview
    session = make_session(metadata=_meta("PANO_A"), images={"PANO_A": [404, jpeg_bytes(facade_array())]})
    view = _view(acq)
    _, out = _fetch(acq, tmp_path, session, [view])
    assert out[0]["status"] == "NO_IMAGERY" and out[0]["filter_verdict"] == "NO_IMAGERY"
    assert len(session.paid_calls) == 1
    assert sv.ledger_count(tmp_path) == 1
    assert not list(tmp_path.glob("*.jpg")), "a 404 must not leave a jpg, least of all an empty one"
    again = sv.plan([view], tmp_path)
    assert again["n"] == 0 and again["no_imagery"] == [view], "a 404 frame is known, not bought again"


def test_every_image_request_asks_for_an_error_code(acq, tmp_path, make_session):
    sv = acq.streetview
    assert sv.request_params(_view(acq), API_KEY)["return_error_code"] == "true"
    session = make_session(metadata=_meta("PANO_A"), images={"PANO_A": [jpeg_bytes(facade_array())]})
    _fetch(acq, tmp_path, session, [_view(acq)])
    assert session.paid_calls[0][1]["return_error_code"] == "true"


class _Interrupt(RuntimeError):
    pass


def test_resume_after_an_interruption_buys_only_the_rest(acq, tmp_path, make_session):
    sv = acq.streetview
    data = {p: jpeg_bytes(facade_array(seed=i)) for i, p in enumerate(("PANO_A", "PANO_B", "PANO_C"))}
    session = make_session(metadata=_meta("PANO_A", "PANO_B", "PANO_C"),
                           images={"PANO_A": [data["PANO_A"]], "PANO_B": [_Interrupt("power cut"), data["PANO_B"]],
                                   "PANO_C": [data["PANO_C"]]})
    views = [_view(acq, pano=p) for p in ("PANO_A", "PANO_B", "PANO_C")]
    with pytest.raises(_Interrupt):
        _fetch(acq, tmp_path, session, views, max_workers=1)
    assert sv.ledger_count(tmp_path) == 2, "the attempt in flight counts as spent"
    assert (tmp_path / sv.content_key(views[0])).exists()
    pl = sv.plan(views, tmp_path)
    assert [v.pano_id for v in pl["owned"]] == ["PANO_A"] and [v.pano_id for v in pl["to_buy"]] == ["PANO_B", "PANO_C"]
    sv.fetch(pl, session=session, data_dir=tmp_path, cap=50, api_key=API_KEY, confirm=True, max_workers=1)
    assert [c[1]["pano"] for c in session.paid_calls] == ["PANO_A", "PANO_B", "PANO_B", "PANO_C"]
    assert (tmp_path / sv.content_key(views[0])).read_bytes() == data["PANO_A"]


def test_ledger_line_is_written_before_the_paid_request(acq, tmp_path, make_session):
    sv = acq.streetview
    seen = []

    class Watching(FakeSession):
        def get(self, url, params=None, timeout=None, **kw):
            if not url.endswith("/metadata"):
                seen.append(sv.ledger_count(tmp_path))
            return super().get(url, params, timeout, **kw)

    session = Watching(metadata=_meta("PANO_A", "PANO_B"),
                       images={"PANO_A": [jpeg_bytes(facade_array())], "PANO_B": [jpeg_bytes(facade_array(seed=4))]})
    _fetch(acq, tmp_path, session, [_view(acq, pano="PANO_A"), _view(acq, pano="PANO_B")], max_workers=1)
    assert seen == [1, 2], "the attempt line must exist before the request goes out (kills the ledger-at-end mutant)"


def test_three_views_of_one_pano_make_one_metadata_call(acq, tmp_path, make_session):
    session = make_session(metadata=_meta("PANO_A"), images={"PANO_A": [jpeg_bytes(facade_array())]})
    views = [_view(acq, heading=h) for h in (10.0, 20.0, 30.0)]
    pl, out = _fetch(acq, tmp_path, session, views)
    assert len([c for c in session.meta_calls if c[1].get("pano") == "PANO_A"]) == 1
    assert len(session.paid_calls) == 3 and {o["status"] for o in out} == {"FETCHED"}


def test_plan_with_a_session_asks_metadata_once_per_pano(acq, tmp_path, make_session):
    session = make_session(metadata=_meta("PANO_A"), images={"PANO_A": [jpeg_bytes(facade_array())]})
    views = [_view(acq, heading=h) for h in (10.0, 20.0, 30.0)]
    pl = acq.streetview.plan(views, tmp_path, session=session, api_key=API_KEY)
    acq.streetview.fetch(pl, session=session, data_dir=tmp_path, cap=10, api_key=API_KEY, confirm=True)
    assert len(session.meta_calls) == 1, "plan and fetch of one job share one metadata call per panorama"


def _od_manifest(tmp_path):
    old = tmp_path / "old_images"
    old.mkdir()
    (old / "case_1_main_PANO_A_h266_p0.jpg").write_bytes(jpeg_bytes(facade_array(seed=21)))
    (old / "case_1_main_PANO_B_h10_p0.jpg").write_bytes(jpeg_bytes(facade_array(seed=22)))
    manifest = {"images": [
        {"case": "case_1", "pano_id": "PANO_A", "heading_deg": 266.37, "pitch_deg": 0, "fov_deg": 90, "date": "2026-09",
         "saved": "case_1_main_PANO_A_h266_p0.jpg"},
        {"case": "case_1", "pano_id": "PANO_B", "heading_deg": 10.0, "pitch_deg": 0, "fov_deg": 90, "date": "2026-09",
         "saved": "case_1_main_PANO_B_h10_p0.jpg"},
        {"case": "case_1", "pano_id": "PANO_C", "heading_deg": 20.0, "pitch_deg": 0, "fov_deg": 90, "saved": "missing.jpg"},
        {"case": "case_1", "pano_id": "PANO_A", "heading_deg": 266.37, "pitch_deg": 0, "fov_deg": 90,
         "saved": "case_1_main_PANO_A_h266_p0.jpg"},
    ]}
    path = tmp_path / "manifest_old.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, old


def test_ownership_import_by_manifest_fields_not_file_names(acq, tmp_path, make_session):
    sv = acq.streetview
    manifest, old = _od_manifest(tmp_path)
    data = tmp_path / "data"
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    report = owned.import_manifest(manifest, old, data, default_size=SIZE, heading_reference="grid")
    assert report["imported"] == 2 and report["duplicate"] == 1 and report["skipped"] == {"file_not_found": 1}
    views = [_view(acq, pano="PANO_A", heading=266.37, ref="grid"), _view(acq, pano="PANO_B", heading=10.0, ref="grid")]
    pl = sv.plan(views, data)
    assert len(pl["owned"]) == 2 and pl["to_buy"] == []
    assert not list(data.glob("*.jpg")), "nothing is copied"
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before, "nothing is re-encoded"
    assert sv.ledger_count(data) == 0, "imports are not paid attempts"
    session = make_session(metadata=_meta("PANO_A", "PANO_B"))
    pl2 = sv.plan(views, data, session=session, api_key=API_KEY)
    assert len(pl2["owned"]) == 2 and session.paid_calls == []
    stale = make_session(metadata={"PANO_A": ok_metadata("PANO_A", date="2026-10"), "PANO_B": ok_metadata("PANO_B")})
    pl3 = sv.plan(views, data, session=stale, api_key=API_KEY)
    assert [v.pano_id for v in pl3["replan"]] == ["PANO_A"], "imported frames carry their manifest date"


def test_ownership_import_does_not_invent_a_missing_field(acq, tmp_path):
    manifest, old = _od_manifest(tmp_path)
    report = owned.import_manifest(manifest, old, tmp_path / "data")
    assert report["imported"] == 0
    assert report["skipped"] == {"missing_size": 4}


# ---- cap and ledger ------------------------------------------------------------------------------
def test_a_retried_connection_error_is_ledgered(acq, tmp_path, make_session):
    sv = acq.streetview
    data = jpeg_bytes(facade_array())
    session = make_session(metadata=_meta("PANO_A"),
                           images={"PANO_A": [requests.exceptions.ConnectionError("reset"), data]})
    _, out = _fetch(acq, tmp_path, session, [_view(acq)], max_attempts=3, retry_backoff_s=0.0)
    assert len(session.paid_calls) == 2 and sv.ledger_count(tmp_path) == 2 and out[0]["status"] == "FETCHED"


def test_cap_counts_paid_attempts_never_files(acq, tmp_path, make_session):
    sv = acq.streetview
    session = make_session(metadata=_meta("PANO_A"), images={"PANO_A": [503, 503, jpeg_bytes(facade_array())]})
    _fetch(acq, tmp_path, session, [_view(acq)], cap=3)
    assert len(list(tmp_path.glob("*.jpg"))) == 1 and sv.ledger_count(tmp_path) == 3
    with pytest.raises(sv.CapExceeded):
        sv.fetch(sv.plan([_view(acq, heading=99.0)], tmp_path), session=session, data_dir=tmp_path, cap=3,
                 api_key=API_KEY, confirm=True)


def test_a_retry_never_crosses_the_cap(acq, tmp_path, make_session):
    sv = acq.streetview
    session = make_session(metadata=_meta("PANO_A"), images={"PANO_A": [503, jpeg_bytes(facade_array())]})
    _, out = _fetch(acq, tmp_path, session, [_view(acq)], cap=1, max_attempts=3)
    assert len(session.paid_calls) == 1 and sv.ledger_count(tmp_path) == 1
    assert out[0]["status"] == "CAP_DEFERRED"


def test_cap_deferred_marks_the_rest_of_the_batch(acq, tmp_path, make_session):
    sv = acq.streetview
    frame = jpeg_bytes(facade_array())
    session = make_session(metadata=_meta("PANO_A", "PANO_B", "PANO_C"),
                           images={"PANO_A": [503, frame], "PANO_B": [frame], "PANO_C": [frame]})
    views = [_view(acq, pano=p) for p in ("PANO_A", "PANO_B", "PANO_C")]
    _, out = _fetch(acq, tmp_path, session, views, cap=3, max_attempts=3, max_workers=1)
    assert [o["status"] for o in out] == ["FETCHED", "FETCHED", "CAP_DEFERRED"]
    assert sv.ledger_count(tmp_path) == 3 and len(session.paid_calls) == 3


def test_cap_counter_is_safe_under_threads(acq):
    counter = acq.streetview.CapCounter(cap=50, used=0)
    results = []

    def worker():
        results.append(counter.reserve())

    threads = [threading.Thread(target=worker) for _ in range(200)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(results) == 50 and counter.used == 50


def test_parallel_fetch_respects_the_cap_and_the_ledger(acq, tmp_path, make_session):
    sv = acq.streetview
    frame = jpeg_bytes(facade_array())
    panos = [f"PANO_{i}" for i in range(6)]
    session = make_session(metadata=_meta(*panos), images={p: [503, 503, frame] for p in panos})
    views = [_view(acq, pano=p) for p in panos]
    _, out = _fetch(acq, tmp_path, session, views, cap=6, max_attempts=3, max_workers=3)
    assert sv.ledger_count(tmp_path) == 6 and len(session.paid_calls) == 6
    assert {o["status"] for o in out} <= {"FAILED", "CAP_DEFERRED", "FETCHED"}


def test_parallel_fetch_gives_the_same_files_as_serial(acq, tmp_path, make_session):
    panos = [f"PANO_{i}" for i in range(8)]
    frames = {p: jpeg_bytes(facade_array(seed=i)) for i, p in enumerate(panos)}
    session = make_session(metadata=_meta(*panos), images={p: [frames[p]] for p in panos})
    views = [_view(acq, pano=p) for p in panos]
    _, out = _fetch(acq, tmp_path, session, views, max_workers=4)
    assert [o["pano_id"] for o in out] == panos
    for p, v in zip(panos, views):
        assert (tmp_path / acq.streetview.content_key(v)).read_bytes() == frames[p]
    assert acq.streetview.ledger_count(tmp_path) == 8


# ---- keys never leak ------------------------------------------------------------------------------
@pytest.mark.parametrize("outcomes", [[403], [500, 500, 500],
                                      [requests.exceptions.HTTPError(f"403 Client Error: Forbidden for url: https://x/streetview?pano=PANO_A&key={API_KEY}")]])
def test_http_errors_never_leak_the_key(acq, tmp_path, make_session, caplog, capsys, outcomes):
    session = make_session(metadata=_meta("PANO_A"), images={"PANO_A": outcomes})
    caplog.set_level("DEBUG")
    try:
        _, out = _fetch(acq, tmp_path, session, [_view(acq)], max_attempts=3)
    except Exception as exc:  # the key must not be inside the exception either
        assert API_KEY not in repr(exc) and API_KEY not in str(exc)
        out = []
    streams = capsys.readouterr()
    assert API_KEY not in caplog.text + streams.out + streams.err + _all_text(tmp_path) + repr(out)


def test_fake_http_error_carries_the_key_like_requests_does():
    from conftest import FakeResponse
    response = FakeResponse(403, url=f"https://x/streetview?key={API_KEY}")
    with pytest.raises(requests.exceptions.HTTPError) as info:
        response.raise_for_status()
    assert API_KEY in str(info.value), "the fixture must be able to expose a leak, as the real library does"


# ---- TLS inside fetch and revalidate --------------------------------------------------------------
@pytest.mark.parametrize("error", [requests.exceptions.SSLError("certificate verify failed"),
                                   requests.exceptions.ConnectionError("reset by peer")])
def test_metadata_transport_error_in_fetch_is_transient_not_withdrawn(acq, tmp_path, make_session, error):
    sv = acq.streetview
    session = make_session(metadata={"PANO_A": error}, images={"PANO_A": [jpeg_bytes(facade_array())]})
    view = _view(acq)
    _, out = _fetch(acq, tmp_path, session, [view])
    assert out[0]["status"] == "TRANSIENT" and out[0]["status"] != "WITHDRAWN"
    assert session.paid_calls == [] and sv.ledger_count(tmp_path) == 0
    assert sv.plan([view], tmp_path)["n"] == 1, "not owned: the next run retries it"


@pytest.mark.parametrize("error", [requests.exceptions.SSLError("certificate verify failed"),
                                   requests.exceptions.ConnectionError("reset by peer")])
def test_revalidate_maps_transport_errors_to_unknown(acq, tmp_path, make_session, error):
    sv = acq.streetview
    view = _view(acq)
    _fetch(acq, tmp_path, make_session(metadata=_meta("PANO_A"), images={"PANO_A": [jpeg_bytes(facade_array())]}), [view])
    pl = sv.plan([view], tmp_path)
    broken = make_session(metadata={"PANO_A": error})
    assert sv.revalidate(pl, session=broken, data_dir=tmp_path, api_key=API_KEY)[0]["status"] == "UNKNOWN"
    assert broken.paid_calls == []


def test_plan_with_a_session_keeps_unverified_owned_frames_out_of_both_lists(acq, tmp_path, make_session):
    sv = acq.streetview
    view = _view(acq)
    _fetch(acq, tmp_path, make_session(metadata=_meta("PANO_A"), images={"PANO_A": [jpeg_bytes(facade_array())]}), [view])
    broken = make_session(metadata={"PANO_A": requests.exceptions.SSLError("x")})
    pl = sv.plan([view], tmp_path, session=broken, api_key=API_KEY)
    assert pl["owned"] == [] and pl["to_buy"] == [] and pl["unverified"] == [view] and pl["replan"] == []


def test_plan_without_session_prints_a_fallback_alert_for_owned_frames(acq, tmp_path, make_session, capsys):
    sv = acq.streetview
    view = _view(acq)
    _fetch(acq, tmp_path, make_session(metadata=_meta("PANO_A"), images={"PANO_A": [jpeg_bytes(facade_array())]}), [view])
    capsys.readouterr()
    sv.plan([view], tmp_path)
    assert "[FALLBACK ALERT] plan: owned frames not revalidated" in capsys.readouterr().out


# ---- sidecar content ------------------------------------------------------------------------------
def test_sidecar_carries_the_provenance_fields(acq, tmp_path, make_session):
    sv = acq.streetview
    data = jpeg_bytes(facade_array())
    session = make_session(metadata=_meta("PANO_A", date="2026-09"), images={"PANO_A": [data]})
    view = _view(acq, ref="grid", requested_lat=48.85, requested_lon=2.35, requested_radius_m=30,
                 caller_fields={"case": "case_1", "role": "main"})
    _, out = _fetch(acq, tmp_path, session, [view])
    on_disk = json.loads(sv.sidecar_path(tmp_path, sv.content_key(view)).read_text(encoding="utf-8"))
    for side in (out[0], on_disk):
        assert side["heading_reference"] == "grid"
        assert side["copyright"] == "© 2026 Google" and side["pano_date"] == "2026-09"
        assert side["metadata_status"] == "OK" and side["http_status"] == 200
        assert side["requested_lat"] == 48.85 and side["requested_lon"] == 2.35 and side["requested_radius_m"] == 30
        assert side["fetched_utc"].endswith("+00:00") and side["bytes_sha256"]
        assert side["caller"] == {"case": "case_1", "role": "main"}
        assert side["usd_list_price"] == pytest.approx(config.USD_PER_IMAGE)
        assert side["module_version"] == config.MODULE_VERSION and side["attempts"] == 1


def test_view_rejects_an_unknown_heading_reference(acq):
    with pytest.raises(ValueError):
        _view(acq, ref="banana")


def test_mask_leaves_the_middle_of_the_bottom_strip_free(acq):
    """Kills the mutant that masks the whole bottom strip (mutation check).

    The bounds are literals from the 2026-10-25 measurement (config.py, ATTRIBUTION_ZONES comment): the logo
    ends at column 63 and the copyright box starts at column 559 on 640 x 640 frames, so the facade pixels
    between them on the bottom rows are real content that the mask must not hide.
    """
    mask = acq.attribution.attribution_mask(640, 640)
    assert not mask[560:640, 70:550].any()
    assert not mask[:610].any()
    assert mask[630:640, 0:60].all() and mask[630:640, 565:640].all()


def test_fetch_applies_the_attribution_mask_before_the_filter(acq, tmp_path, make_session):
    frame = np.full((640, 640, 3), 226, dtype=np.uint8)
    for r0, r1, c0, c1 in ((620, 637, 7, 60), (628, 638, 565, 637)):
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        frame[rr, cc] = np.where(((rr + cc) % 2 == 0)[..., None], 0, 255)
    frame[300:312, 250:390] = np.where((np.arange(140) % 2 == 0)[None, :, None], 180, 255)  # line of text in the middle
    session = make_session(metadata=_meta("PANO_A"), images={"PANO_A": [jpeg_bytes(frame, quality=95)]})
    _, out = _fetch(acq, tmp_path, session, [_view(acq)])
    assert out[0]["filter_verdict"] == "placeholder"
    plain = acq.filters.verdict(np.asarray(Image.open(tmp_path / acq.streetview.content_key(_view(acq))).convert("RGB")))
    assert plain[1]["std"] > out[0]["filter_values"]["std"], "the mask lowered the std the verdict was taken on"


def test_a_real_looking_placeholder_with_centre_text_is_flagged(acq):
    frame = np.full((640, 640, 3), 227, dtype=np.uint8)
    frame[312:320, 245:395] = np.where((np.arange(150) % 3 == 0)[None, :, None], 20, 227)
    verdict, values = acq.filters.verdict(frame, acq.attribution.attribution_mask(640, 640))
    assert verdict == "placeholder" and values["uniform_share"] > config.FILTERS["placeholder_share_min"]


def test_textured_frame_near_placeholder_brightness_stays_ok(acq):
    rng = np.random.default_rng(8)
    frame = np.clip(rng.normal(226, 25, (640, 640, 3)), 0, 255).astype(np.uint8)
    assert acq.filters.verdict(frame, acq.attribution.attribution_mask(640, 640))[0] == "ok"


# ---- request strings equal key strings ------------------------------------------------------------
@pytest.mark.parametrize("pitch,fov", [(5.004, 90), (5.001, 22.5), (-12.5, 30), (85, 30.0)])
def test_every_request_string_equals_its_key_string(acq, pitch, fov):
    import re
    sv = acq.streetview
    view = _view(acq, pitch=pitch, fov=fov)
    key = sv.content_key(view)
    params = sv.request_params(view, API_KEY)
    parts = re.match(r"PANO_A_h(.+)_p(.+)_f(.+)_640x640\.jpg", key).groups()
    assert (params["heading"], params["pitch"], params["fov"]) == parts


def test_two_pitches_that_round_to_one_key_are_one_frame(acq, tmp_path):
    sv = acq.streetview
    pl = sv.plan([_view(acq, pitch=5.001), _view(acq, pitch=5.004)], tmp_path)
    assert pl["n"] == 1 and pl["duplicates"] == 1


# ---- survey, withdrawn panoramas, re-bought and recovered frames -----------------------------------
class _SequenceSession(FakeSession):
    """Location metadata answered from a list, one entry per lookup call."""

    def __init__(self, sequence):
        super().__init__()
        self.sequence = list(sequence)

    def get(self, url, params=None, timeout=None, **kw):
        if url.endswith("/metadata") and "location" in (params or {}):
            self.calls.append((url, dict(params)))
            outcome = self.sequence.pop(0)
            from conftest import FakeResponse
            return FakeResponse(200, payload=outcome)
        return super().get(url, params, timeout, **kw)


def test_survey_gives_one_entry_per_case_even_when_the_main_panorama_changed(acq):
    session = _SequenceSession([ok_metadata("PANO_NEW"), {"status": "ZERO_RESULTS"}, ok_metadata("PANO_C")])
    points = [{"case": "case_1", "lat": 48.85, "lon": 2.35, "admitted_pano_id": "PANO_OLD"},
              {"case": "case_2", "lat": 48.86, "lon": 2.36, "admitted_pano_id": "PANO_B"},
              {"case": "case_3", "lat": 48.87, "lon": 2.37, "admitted_pano_id": "PANO_C"},
              {"case": "case_1", "lat": 48.85, "lon": 2.35, "admitted_pano_id": "PANO_OLD"}]
    entries = acq.metadata.survey(points, session, radius_m=30, api_key=API_KEY)
    assert [e["case"] for e in entries] == ["case_1", "case_2", "case_3"]
    assert entries[0]["main_changed"] == "PANO_NEW" and entries[0]["duplicates"] == 1
    assert entries[1]["status"] == "ZERO_RESULTS" and entries[1]["main_changed"] is None
    assert entries[2]["main_changed"] is None
    assert len(session.calls) == 3, "a repeated case is not asked twice"


def test_withdrawn_pano_returns_the_free_candidate_and_buys_nothing(acq, tmp_path, make_session):
    session = make_session(metadata={"PANO_A": {"status": "ZERO_RESULTS"}}, location_metadata=ok_metadata("PANO_NEW", lat=48.8501),
                           images={"PANO_A": [jpeg_bytes(facade_array())], "PANO_NEW": [jpeg_bytes(facade_array())]})
    view = _view(acq, requested_lat=48.85, requested_lon=2.35, requested_radius_m=30)
    _, out = _fetch(acq, tmp_path, session, [view])
    assert out[0]["status"] == "WITHDRAWN" and out[0]["pano_id"] == "PANO_A"
    assert out[0]["candidate"]["pano_id"] == "PANO_NEW" and out[0]["candidate"]["status"] == "OK"
    assert session.paid_calls == []
    loc_calls = [c for c in session.meta_calls if "location" in c[1]]
    assert loc_calls and loc_calls[0][1]["radius"] == 30


def test_plan_with_a_session_moves_a_withdrawn_pano_out_of_the_price(acq, tmp_path, make_session):
    session = make_session(metadata={"PANO_A": {"status": "ZERO_RESULTS"}, "PANO_B": ok_metadata("PANO_B")},
                           location_metadata=ok_metadata("PANO_NEW"))
    views = [_view(acq, pano="PANO_A", requested_lat=48.85, requested_lon=2.35), _view(acq, pano="PANO_B")]
    pl = acq.streetview.plan(views, tmp_path, session=session, api_key=API_KEY)
    assert pl["n"] == 1 and pl["usd"] == pytest.approx(config.USD_PER_IMAGE)
    assert pl["withdrawn"][0]["candidate"]["pano_id"] == "PANO_NEW"


def test_a_rebought_frame_never_replaces_the_owned_one(acq, tmp_path, make_session):
    sv = acq.streetview
    first = jpeg_bytes(facade_array(seed=1))
    second = jpeg_bytes(facade_array(seed=2))
    view = _view(acq)
    _fetch(acq, tmp_path, make_session(metadata=_meta("PANO_A"), images={"PANO_A": [first]}), [view])
    session = make_session(metadata=_meta("PANO_A", date="2026-10"), images={"PANO_A": [second]})
    forced = {"to_buy": [view], "owned": [], "n": 1, "usd": 0.0}
    out = sv.fetch(forced, session=session, data_dir=tmp_path, cap=50, api_key=API_KEY, confirm=True, rebuy=True)
    assert (tmp_path / sv.content_key(view)).read_bytes() == first
    new_name = out[0]["supersedes"] and sorted(p.name for p in tmp_path.glob("*__rebuy1.jpg"))
    assert new_name and (tmp_path / new_name[0]).read_bytes() == second
    assert out[0]["pano_date"] == "2026-10" and out[0]["bytes_sha256"]


def test_a_jpg_without_sidecar_is_recovered_not_rebought(acq, tmp_path, make_session):
    sv = acq.streetview
    view = _view(acq)
    frame = jpeg_bytes(facade_array())
    (tmp_path / sv.content_key(view)).write_bytes(frame)
    session = make_session(metadata=_meta("PANO_A"))
    _, out = _fetch(acq, tmp_path, session, [view])
    assert out[0]["recovered"] is True and session.paid_calls == [] and sv.ledger_count(tmp_path) == 0
    assert sv.sidecar_path(tmp_path, sv.content_key(view)).exists()


# ---- profiles -------------------------------------------------------------------------
def test_profile_expansion_is_pure_and_takes_geometry_from_the_caller(acq):
    sv = acq.streetview
    inputs = [{"pano_id": "PANO_A", "base_heading_deg": 350.0, "heading_reference": "true_north", "pitches_deg": [0, 20, 45],
               "lat": 48.85, "lon": 2.35, "caller": {"case": "case_1"}}]
    views = sv.expand("facade_fov90", inputs)
    assert [v.pitch_deg for v in views] == [0, 20, 45] and {v.heading_deg for v in views} == {350.0}
    assert all(v.fov_deg == 90 and v.size == SIZE and v.requested_radius_m == 30 for v in views)
    tiles = sv.expand("facade_fov30_tiles", [{"pano_id": "PANO_A", "base_heading_deg": 350.0, "heading_reference": "true_north",
                                              "pitches_deg": [10], "heading_offsets_deg": [-22.5, 22.5]}])
    assert [v.heading_deg for v in tiles] == [327.5, 12.5] and all(v.fov_deg == 30 for v in tiles)
    with pytest.raises(ValueError):
        sv.expand("facade_fov90", [dict(inputs[0], heading_offsets_deg=[5.0])])
    with pytest.raises(KeyError):
        sv.expand("facade_fov30_tiles", [{"pano_id": "PANO_A", "base_heading_deg": 0.0, "heading_reference": "grid", "pitches_deg": [0]}])


# ---- config pins -------------------------------------------------------------------------
def test_acquisition_values_equal_the_pinned_values():
    a = config.ACQUISITION
    assert (a["pitch"], a["fov"], a["size_str"]) == (0, 90, "640x640")
    assert (a["metadata_radius_m"], a["request_timeout_s"]) == (50, 20)
    assert (a["retry_total"], a["retry_backoff_factor"]) == (5, 1)
    assert tuple(a["retry_status_forcelist"]) == (429, 500, 502, 503, 504)
    assert a["max_workers"] == 10
    f = config.FILTERS
    assert (f["placeholder_mean_min"], f["placeholder_mean_max"], f["placeholder_std_max"]) == (220, 230, 5)
    assert f["night_mean_max"] == 50 and f["uniform_min_std"] == 10
    assert (f["uniform_share_min"], f["uniform_std_max"]) == (0.90, 5)


def test_differences_from_the_earlier_package_are_the_decided_ones():
    assert config.IMAGE_TIMEOUT_S == 30 and config.RETURN_ERROR_CODE is True
    assert config.USD_PER_IMAGE == 0.007 and config.MAX_ATTEMPTS == 3
    assert config.ENV_API_KEY == "OFS3_GSV_API_KEY"


# ---- http helpers ---------------------------------------------------------------------------------
def test_redact_removes_the_key_from_urls_and_messages():
    text = f"HTTPSConnectionPool: /maps/api/streetview?pano=P&key={API_KEY}&fov=90 failed ({API_KEY})"
    out = http.redact(text, API_KEY)
    assert API_KEY not in out and "key=REDACTED" in out and "fov=90" in out


def test_key_comes_from_the_environment_then_from_env_local(tmp_path, monkeypatch):
    monkeypatch.delenv(config.ENV_API_KEY, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(http, "_env_file_candidates", lambda: [tmp_path / ".env.local"])
    assert http.get_api_key() is None
    (tmp_path / ".env.local").write_text("# comment\nOFS3_GSV_API_KEY='from_file'\n", encoding="utf-8")
    assert http.get_api_key() == "from_file"
    monkeypatch.setenv(config.ENV_API_KEY, "from_env")
    assert http.get_api_key() == "from_env"


def test_a_missing_key_or_data_dir_is_an_error_without_a_value(tmp_path, monkeypatch):
    monkeypatch.delenv(config.ENV_API_KEY, raising=False)
    monkeypatch.delenv(config.ENV_DATA_DIR, raising=False)
    monkeypatch.setattr(http, "_env_file_candidates", lambda: [tmp_path / "absent"])
    with pytest.raises(ValueError, match=config.ENV_API_KEY):
        http.require_api_key()
    with pytest.raises(ValueError, match=config.ENV_DATA_DIR):
        http.get_data_dir()
    assert http.get_data_dir(str(tmp_path / "d")).is_dir()


def test_make_session_drops_sslkeylogfile_and_keeps_verification(monkeypatch):
    monkeypatch.setenv("SSLKEYLOGFILE", "pipe-or-file")
    session = http.make_session(4)
    import os
    assert "SSLKEYLOGFILE" not in os.environ
    assert session.verify is True


def test_backoff_follows_the_urllib3_formula():
    assert [http.backoff_seconds(1, n) for n in (1, 2, 3)] == [1.0, 2.0, 4.0] and http.backoff_seconds(0, 3) == 0.0


# ---- CLI (thin, library mocked) --------------------------------------------------------------------
def _request_file(tmp_path):
    path = tmp_path / "req.json"
    path.write_text(json.dumps({"views": [{"pano_id": "PANO_A", "heading_deg": 10.0, "pitch_deg": 0, "fov_deg": 90,
                                           "size": SIZE, "heading_reference": "true_north", "caller": {"case": "case_1"}}]}),
                    encoding="utf-8")
    return path


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    calls = {}
    monkeypatch.setenv(config.ENV_API_KEY, API_KEY)
    monkeypatch.setenv(config.ENV_DATA_DIR, str(tmp_path / "data"))
    monkeypatch.setattr(cli.http, "make_session", lambda size=None: "SESSION")

    def fake_plan(views, data_dir, **kw):
        calls["plan"] = (views, kw)
        return {"to_buy": views, "owned": [], "n": len(views), "usd": 0.007, "duplicates": 0, "withdrawn": [],
                "replan": [], "unverified": []}

    def fake_fetch(pl, **kw):
        calls["fetch"] = kw
        if kw["confirm"] is not True:
            raise cli.streetview.ConfirmationRequired("confirm")
        return [{"status": "FETCHED"}]

    monkeypatch.setattr(cli.streetview, "plan", fake_plan)
    monkeypatch.setattr(cli.streetview, "fetch", fake_fetch)
    return calls


def test_cli_fetch_refuses_without_yes(tmp_path, cli_env, capsys):
    assert cli.main(["fetch", str(_request_file(tmp_path))]) == 2
    assert cli_env["fetch"]["confirm"] is False
    assert "nothing bought" in capsys.readouterr().out


def test_cli_fetch_with_yes_passes_the_cap_and_confirmation(tmp_path, cli_env, capsys):
    assert cli.main(["fetch", str(_request_file(tmp_path)), "--yes", "--cap", "7"]) == 0
    assert cli_env["fetch"]["confirm"] is True and cli_env["fetch"]["cap"] == 7
    out = capsys.readouterr()
    assert "FETCHED" in out.out and API_KEY not in out.out + out.err
    views, _ = cli_env["plan"]
    assert views[0].caller_fields == {"case": "case_1"}


def test_cli_plan_never_calls_fetch(tmp_path, cli_env, capsys):
    assert cli.main(["plan", str(_request_file(tmp_path))]) == 0
    assert "fetch" not in cli_env and "to buy 1" in capsys.readouterr().out


def test_cli_survey_prints_status_counts_only(tmp_path, cli_env, monkeypatch, capsys):
    monkeypatch.setattr(cli.metadata, "by_pano_many", lambda ids, session, **kw: {i: {"status": "OK"} for i in ids})
    assert cli.main(["survey", str(_request_file(tmp_path))]) == 0
    assert "'OK': 1" in capsys.readouterr().out


def test_cli_cap_exceeded_is_reported_not_raised(tmp_path, cli_env, monkeypatch, capsys):
    def boom(pl, **kw):
        raise cli.streetview.CapExceeded("0 recorded + 1 planned exceeds the cap of 0")

    monkeypatch.setattr(cli.streetview, "fetch", boom)
    assert cli.main(["fetch", str(_request_file(tmp_path)), "--yes", "--cap", "0"]) == 3
    assert "STOP" in capsys.readouterr().out


def test_cli_import_owned_reports_counts(tmp_path, cli_env, capsys):
    manifest, old = _od_manifest(tmp_path)
    assert cli.main(["import-owned", str(manifest), str(old), "--assume-size", SIZE]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["imported"] == 2


# ---- latency model used by the optimisation measurements ------------------------------------------
def test_real_sleep_reference_is_kept_for_latency_benchmarks():
    assert callable(REAL_SLEEP)


def test_only_the_attempt_line_is_forced_to_disk(acq, tmp_path, make_session, monkeypatch):
    """The attempt line is fsynced before the paid request; the outcome line is not.

    A lost outcome line leaves an attempt without outcome, which already counts as spent on resume, so the
    cap stays safe. One frame therefore costs one fsync, not two.
    """
    sv = acq.streetview
    synced = []
    real_fsync = sv.os.fsync
    monkeypatch.setattr(sv.os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd))[1])
    session = make_session(metadata=_meta("PANO_A"), images={"PANO_A": [jpeg_bytes(facade_array())]})
    _fetch(acq, tmp_path, session, [_view(acq)])
    kinds = [r["kind"] for r in sv.read_ledger(tmp_path)]
    assert kinds == ["attempt", "outcome"]
    assert len(synced) == 1
