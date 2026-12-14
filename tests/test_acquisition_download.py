"""Offline check for module 1a (image download).

Module 1a (image download). The paid-request paths, the sidecar content and the later additions are pinned by
test_acquisition_money_paths.py.

Interface under test (names are the contract; the module must implement them)
  acquisition.metadata
    lookup(lat, lon, radius_m, session, *, api_key=None) -> dict
    by_pano(pano_id, session, *, api_key=None) -> dict
        dict keys: status, pano_id, lat, lon, date, copyright. status is one of
        OK, ZERO_RESULTS, NOT_FOUND, OVER_QUERY_LIMIT, REQUEST_DENIED,
        INVALID_REQUEST, UNKNOWN_ERROR, NETWORK_ERROR, TLS_ERROR. Only
        ZERO_RESULTS means "no panorama". api_key falls back to the environment
        variable OFS3_GSV_API_KEY.
    is_google_copyright(text) -> bool            (the word "Google", not equality)
  acquisition.streetview
    View(pano_id, heading_deg, pitch_deg, fov_deg, size, heading_reference)
        dataclass; heading_reference is REQUIRED, no default; values
        "true_north", "grid", "unknown".
    content_key(view) -> "{pano}_h{heading:.2f}_p{pitch:.2f}_f{fov}_{size}.jpg"
    request_params(view, key) -> dict   (key = API key; heading string identical
                                         to the one inside content_key)
    plan(views, data_dir) -> dict(to_buy=[View], owned=[View], n, usd)
        deduplicates equal keys; a frame is "owned" when its jpg AND its
        sidecar json exist in data_dir; n = len(to_buy); usd = n * 0.007.
    fetch(plan, *, session, data_dir, cap, api_key, confirm,
          max_attempts=3, retry_backoff_s=0.0) -> list[dict]
        returns one sidecar dict per view in plan["to_buy"]; raises CapExceeded
        before any request (free or paid) when used + len(to_buy) > cap; raises
        ConfirmationRequired unless confirm is True; checks free metadata by_pano
        before each paid request (ZERO_RESULTS -> sidecar status "WITHDRAWN", no
        paid request); writes the response bytes as received; sidecar json
        "<key without .jpg>.json" beside the jpg; sidecar["status"] is "FETCHED"
        or "WITHDRAWN"; never overwrites an existing jpg; retries connection
        errors and 5xx up to max_attempts; EVERY paid attempt, filter-rejected
        or retried, is appended to the spend ledger.
    ledger_count(data_dir) -> int   number of paid attempts recorded so far
    revalidate(plan, *, session, data_dir, api_key) -> list[dict(key, status)]
        for each owned frame, fresh free by_pano: same pano_id and same
        pano_date as the sidecar -> "REUSE", otherwise "REPLAN". No paid request.
    CapExceeded, ConfirmationRequired   exception classes
  acquisition.filters
    verdict(rgb_array, mask=None) -> (verdict, values)
        verdict in ok, placeholder, night, indoor_or_uniform; values holds at
        least mean and std; pixels where mask is True are ignored.
  acquisition.attribution
    attribution_mask(width, height) -> bool ndarray (height, width), True where
        the Google marks are; ValueError for a size that was not measured.

Pillow builds the synthetic JPEGs here and decodes them in the package: it is a runtime dependency
(pyproject.toml). No real frame, no network, no key, no machine path appears here.
"""
import json
import logging
import re

import numpy as np
import pytest
import requests
from ofs3 import config
from conftest import (API_KEY, facade_array, jpeg_bytes, night_array,
                      ok_metadata)

SIZE = "640x640"
COPYRIGHT_OK = "© 2026 Google"


def _view(acq, pano="PANO_A", heading=266.3654, pitch=0, fov=90, ref="true_north"):
    return acq.streetview.View(pano, heading, pitch, fov, SIZE, ref)


def _fetch(acq, tmp_path, session, views, cap=50, confirm=True, **kw):
    sv = acq.streetview
    plan = sv.plan(views, tmp_path)
    return plan, sv.fetch(plan, session=session, data_dir=tmp_path, cap=cap,
                          api_key=API_KEY, confirm=confirm, **kw)


def _session(make_session, pano="PANO_A", frames=None, date="2026-09"):
    frames = frames if frames is not None else [jpeg_bytes(facade_array())]
    return make_session(metadata={pano: ok_metadata(pano, date=date)},
                        images={pano: frames})


def test_night_frame_is_saved_with_verdict_night(acq, tmp_path, make_session):
    data = jpeg_bytes(night_array())
    session = _session(make_session, frames=[data])
    view = _view(acq)
    _, out = _fetch(acq, tmp_path, session, [view])
    assert out[0]["filter_verdict"] == "night"
    assert (tmp_path / acq.streetview.content_key(view)).exists()


def test_same_key_twice_issues_one_request(acq, tmp_path, make_session):
    session = _session(make_session)
    view = _view(acq)
    _fetch(acq, tmp_path, session, [view])
    _fetch(acq, tmp_path, session, [view])
    assert len(session.paid_calls) == 1


def test_plan_dedups_a_case_listed_twice(acq, tmp_path):
    plan = acq.streetview.plan([_view(acq), _view(acq)], tmp_path)
    assert len(plan["to_buy"]) == 1 and plan["n"] == 1
    assert plan["usd"] == pytest.approx(config.USD_PER_IMAGE)
    assert plan["owned"] == []


def test_cap_crossing_refuses_before_any_request(acq, tmp_path, make_session):
    sv = acq.streetview
    views = [_view(acq, heading=h) for h in (10.0, 20.0, 30.0)]
    session = make_session(metadata={"PANO_A": ok_metadata("PANO_A")},
                           images={"PANO_A": [jpeg_bytes(facade_array())]})
    with pytest.raises(sv.CapExceeded):
        sv.fetch(sv.plan(views, tmp_path), session=session, data_dir=tmp_path,
                 cap=2, api_key=API_KEY, confirm=True)
    assert session.calls == []
    _fetch(acq, tmp_path, session, views[:2], cap=3)
    assert sv.ledger_count(tmp_path) == 2
    before = len(session.calls)
    later = [_view(acq, heading=h) for h in (40.0, 50.0)]
    with pytest.raises(sv.CapExceeded):
        sv.fetch(sv.plan(later, tmp_path), session=session, data_dir=tmp_path,
                 cap=3, api_key=API_KEY, confirm=True)
    assert len(session.calls) == before


def test_fetch_refuses_without_confirm(acq, tmp_path, make_session):
    sv = acq.streetview
    session = _session(make_session)
    with pytest.raises(sv.ConfirmationRequired):
        sv.fetch(sv.plan([_view(acq)], tmp_path), session=session,
                 data_dir=tmp_path, cap=10, api_key=API_KEY, confirm=False)
    assert session.calls == []


def test_tls_error_and_zero_results_are_told_apart(acq, make_session):
    md = acq.metadata
    ok = make_session(location_metadata=ok_metadata("PANO_A"))
    res = md.lookup(48.85, 2.35, 50, ok, api_key=API_KEY)
    assert (res["status"], res["pano_id"], res["date"]) == ("OK", "PANO_A", "2026-09")
    assert res["lat"] == pytest.approx(48.85) and res["copyright"] == COPYRIGHT_OK
    cases = {
        "ZERO_RESULTS": {"status": "ZERO_RESULTS"},
        "OVER_QUERY_LIMIT": {"status": "OVER_QUERY_LIMIT"},
        "TLS_ERROR": requests.exceptions.SSLError("certificate verify failed"),
        "NETWORK_ERROR": requests.exceptions.ConnectionError("reset by peer"),
    }
    seen = {}
    for expected, scripted in cases.items():
        s = make_session(location_metadata=scripted, metadata={"PANO_A": scripted})
        seen[expected] = (md.lookup(48.85, 2.35, 50, s, api_key=API_KEY)["status"],
                          md.by_pano("PANO_A", s, api_key=API_KEY)["status"])
    assert seen == {k: (k, k) for k in cases}


def test_written_bytes_equal_response_bytes(acq, tmp_path, make_session):
    import hashlib
    data = jpeg_bytes(facade_array(seed=5), quality=77)
    session = _session(make_session, frames=[data])
    view = _view(acq)
    _, out = _fetch(acq, tmp_path, session, [view])
    assert (tmp_path / acq.streetview.content_key(view)).read_bytes() == data
    assert out[0]["bytes_sha256"] == hashlib.sha256(data).hexdigest()


def test_filter_rejected_paid_frame_counts_against_cap(acq, tmp_path, make_session):
    sv = acq.streetview
    rng = np.random.default_rng(3)
    grey = np.clip(226 + rng.normal(0, 1.5, (640, 640, 3)), 0, 255).astype(np.uint8)
    session = _session(make_session, frames=[jpeg_bytes(grey)])
    view = _view(acq)
    _, out = _fetch(acq, tmp_path, session, [view], cap=1)
    assert out[0]["filter_verdict"] == "placeholder"
    assert (tmp_path / sv.content_key(view)).exists()
    assert sv.ledger_count(tmp_path) == 1
    with pytest.raises(sv.CapExceeded):
        sv.fetch(sv.plan([_view(acq, heading=99.0)], tmp_path), session=session,
                 data_dir=tmp_path, cap=1, api_key=API_KEY, confirm=True)


def test_retried_paid_call_counts_each_attempt(acq, tmp_path, make_session):
    data = jpeg_bytes(facade_array())
    session = _session(make_session, frames=[503, 503, data])
    view = _view(acq)
    _, out = _fetch(acq, tmp_path, session, [view], max_attempts=3, retry_backoff_s=0.0)
    assert len(session.paid_calls) == 3
    assert acq.streetview.ledger_count(tmp_path) == 3
    assert (tmp_path / acq.streetview.content_key(view)).read_bytes() == data
    assert out[0]["status"] == "FETCHED"


def test_owned_frame_reused_only_if_fresh_metadata_matches(acq, tmp_path, make_session):
    sv = acq.streetview
    view = _view(acq)
    _fetch(acq, tmp_path, _session(make_session, date="2026-09"), [view])
    replan = sv.plan([view], tmp_path)
    assert len(replan["owned"]) == 1 and replan["to_buy"] == []

    def check(meta):
        s = make_session(metadata={"PANO_A": meta})
        res = sv.revalidate(replan, session=s, data_dir=tmp_path, api_key=API_KEY)
        assert s.paid_calls == []
        return res[0]["status"]

    assert check(ok_metadata("PANO_A", date="2026-09")) == "REUSE"
    assert check(ok_metadata("PANO_A", date="2026-10")) == "REPLAN"
    assert check(ok_metadata("PANO_B", date="2026-09")) == "REPLAN"
    assert check({"status": "ZERO_RESULTS"}) == "REPLAN"


def test_no_artefact_or_error_contains_the_api_key(acq, tmp_path, make_session, caplog, capsys):
    sv = acq.streetview
    leaky = requests.exceptions.SSLError(
        "HTTPSConnectionPool(host='maps.googleapis.com'): url: "
        f"/maps/api/streetview?pano=PANO_A&key={API_KEY} (certificate verify failed)")
    session = make_session(metadata={"PANO_A": ok_metadata("PANO_A"),
                                     "PANO_B": ok_metadata("PANO_B")},
                           images={"PANO_A": [leaky], "PANO_B": [jpeg_bytes(facade_array())]})
    caplog.set_level(logging.DEBUG)
    views = [_view(acq, pano="PANO_A"), _view(acq, pano="PANO_B")]
    try:
        sv.fetch(sv.plan(views, tmp_path), session=session, data_dir=tmp_path,
                 cap=10, api_key=API_KEY, confirm=True, max_attempts=2)
    except Exception as exc:
        assert API_KEY not in str(exc) and API_KEY not in repr(exc)
    meta = acq.metadata.lookup(48.85, 2.35, 50, make_session(location_metadata=leaky), api_key=API_KEY)
    assert API_KEY not in repr(meta)
    streams = capsys.readouterr()
    assert API_KEY not in caplog.text + streams.out + streams.err
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files, "nothing was written, the check would be empty"
    assert not [p.name for p in files if API_KEY.encode() in p.read_bytes()]
    for p in files:
        if p.suffix == ".json":
            json.loads(p.read_text(encoding="utf-8"))


def test_withdrawn_pano_costs_nothing_and_is_flagged(acq, tmp_path, make_session):
    sv = acq.streetview
    session = make_session(metadata={"PANO_A": {"status": "ZERO_RESULTS"}},
                           images={"PANO_A": [jpeg_bytes(facade_array())]})
    view = _view(acq)
    _, out = _fetch(acq, tmp_path, session, [view])
    assert out[0]["status"] == "WITHDRAWN"
    assert session.paid_calls == []
    assert [c for c in session.meta_calls if c[1].get("pano") == "PANO_A"]
    assert sv.ledger_count(tmp_path) == 0
    assert not (tmp_path / sv.content_key(view)).exists()


def test_owned_jpg_is_never_overwritten(acq, tmp_path, make_session):
    sv = acq.streetview
    session = _session(make_session, frames=[jpeg_bytes(facade_array(seed=9))])
    view = _view(acq)
    _fetch(acq, tmp_path, session, [view])
    path = tmp_path / sv.content_key(view)
    original = path.read_bytes()
    forced = {"to_buy": [view], "owned": [], "n": 1, "usd": 0.007}
    sv.fetch(forced, session=session, data_dir=tmp_path, cap=50,
             api_key=API_KEY, confirm=True)
    assert path.read_bytes() == original
    assert len(session.paid_calls) == 1


def test_heading_reference_is_required(acq):
    with pytest.raises(TypeError):
        acq.streetview.View("PANO_A", 10.0, 0, 90, SIZE)


@pytest.mark.parametrize("heading", [266.3654, 91.2349, 0.0])
def test_request_heading_string_equals_key_heading_string(acq, heading):
    sv = acq.streetview
    view = _view(acq, heading=heading)
    key = sv.content_key(view)
    in_key = re.search(r"_h(-?\d+\.\d{2})_p", key).group(1)
    params = sv.request_params(view, API_KEY)
    assert params["heading"] == in_key == f"{heading:.2f}"
    assert params["pano"] == "PANO_A" and params["key"] == API_KEY


def test_content_key_format(acq):
    assert acq.streetview.content_key(_view(acq)) == "PANO_A_h266.37_p0.00_f90_640x640.jpg"


def test_copyright_is_a_word_test_not_equality(acq):
    f = acq.metadata.is_google_copyright
    assert f("© 2026 Google") is True
    assert f("© Google") is True
    assert f("© Jane Doe") is False
    assert f("") is False
    assert f("© Googleplex Photos") is False
    assert f("© 2026 Google.") is True


def test_attribution_mask_covers_measured_boxes(acq):
    # Measured 2026-10-25: logo rows 620-636
    # cols 7-59, copyright text rows 628-637 cols 565-636, on 640 x 640 frames.
    mask = acq.attribution.attribution_mask(640, 640)
    assert mask.shape == (640, 640) and mask.dtype == bool
    assert mask[620:637, 7:60].all()
    assert mask[628:638, 565:637].all()
    # Invariant computed from the measured zones: exactly the union of the configured
    # boxes, so a mask that also hides the whole bottom strip of facade fails.
    zones_dict = config.ATTRIBUTION_ZONES[(640, 640)]
    zones = zones_dict.values()
    expected = np.zeros((640, 640), dtype=bool)
    for r0, r1, c0, c1 in zones:
        expected[r0:r1, c0:c1] = True
    assert (mask == expected).all()
    logo, box = zones_dict["logo"], zones_dict["copyright"]
    assert not mask[:min(logo[0], box[0])].any() and not mask[:, logo[3]:box[2]].any()
    with pytest.raises(ValueError):
        acq.attribution.attribution_mask(512, 512)


def _marks_on_uniform_grey():
    frame = np.full((640, 640, 3), 226, dtype=np.uint8)
    for r0, r1, c0, c1 in ((620, 637, 7, 60), (628, 638, 565, 637)):
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        frame[rr, cc] = np.where(((rr + cc) % 2 == 0)[..., None], 0, 255)
    return frame


def test_filter_with_mask_flags_placeholder_whose_marks_fooled_the_plain_filter(acq):
    frame = _marks_on_uniform_grey()
    mask = acq.attribution.attribution_mask(640, 640)
    # Fixture sanity computed with numpy, not through the filter under test: the marks lift the
    # unmasked std above the limit of 5, which is why the mask must be applied first.
    assert frame.mean(axis=2).std() > config.FILTERS["placeholder_std_max"]
    masked, values = acq.filters.verdict(frame, mask)
    assert masked == "placeholder"
    assert values["std"] < 1.0 and abs(values["mean"] - 226) < 1.0


def test_filter_with_mask_keeps_a_textured_facade_ok(acq):
    mask = acq.attribution.attribution_mask(640, 640)
    verdict, values = acq.filters.verdict(facade_array(seed=11), mask)
    assert verdict == "ok"
    assert values["std"] > 10
