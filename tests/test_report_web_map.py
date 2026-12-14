"""Tests of ``report.web_map``: payload of a synthetic run folder, excluded cases absent, one grade badge, relative links."""
import json
import math
import re
from html.parser import HTMLParser

import numpy as np

from ofs3.report import facade, readers, web_map
from ofs3.report.geo import LocalPlane

MAIN = (48.85, 2.35)
HEADING = 30.0
PPM, D_IMG = 20.0, 10.0
WINDOW = [-50, 50, -40, 40]


def _record(name, grade):
    world = dict(station_main=list(MAIN), heading_deg=HEADING, left=[48.85009, 2.34995], right=[48.85008, 2.35005])
    stations = [dict(role="main", lat=MAIN[0], lon=MAIN[1], s_m=0.0, composed=True, left_out_reason=None, wall_distance_m=10.0),
                dict(role="plus_t", lat=48.84996, lon=2.35004, s_m=-4.0, composed=True, left_out_reason=None, wall_distance_m=10.2),
                dict(role="minus_t", lat=48.85004, lon=2.34996, s_m=4.0, composed=False, left_out_reason="no matches", wall_distance_m=None)]
    return dict(case=name, label="Target " + name, status="OK", image=dict(file=facade.IMAGE_FILE), world=world,
                scale=dict(px_per_m=PPM, d_registered_m=D_IMG), size_m=dict(width_m=5.0, height_m=8.0), stations=stations,
                grade=dict(grade=grade, untrusted=0.1, shares={"1": 0.8}), limits=["a limit"])


def _run(tmp_path, names):
    run = tmp_path / "run"
    for i, name in enumerate(names):
        d = run / name
        d.mkdir(parents=True)
        (d / "run_record.json").write_text("{}", encoding="utf-8")
        (d / facade.IMAGE_FILE).write_bytes(b"\x89PNG")
        owner = np.full((80, 100), -1, np.int8)
        owner[:, :40], owner[:, 40:] = 1, 0
        np.savez(d / "product.npz", owner=owner, window=np.array(WINDOW), ppm=np.float64(PPM))
    return run


def _patch(monkeypatch, grades):
    monkeypatch.setattr(readers, "load_case", lambda d: dict(dir=d, name=d.name, record=dict(stations=["main", "plus_t"]),
                                                            map_point=dict(point_registered=[48.8501, 2.35], shown="registered")))
    monkeypatch.setattr(facade, "facade_record", lambda case: _record(case["name"], grades[case["name"]]))


def test_payload_spans_follow_the_owner_columns(tmp_path, monkeypatch):
    run = _run(tmp_path, ["c1"])
    _patch(monkeypatch, {"c1": "PA"})
    monkeypatch.setattr(readers, "case_dirs", lambda r: sorted(p for p in r.iterdir() if p.is_dir()))
    case = web_map.payload(run)["cases"][0]
    assert set(case["spans"]) == {"main", "plus_t"}
    plane, h = LocalPlane(*MAIN), math.radians(HEADING)
    for role, (c0, c1) in (("plus_t", (0, 40)), ("main", (40, 100))):
        for col, got in zip((c0, c1), case["spans"][role]):
            a = -(WINDOW[0] + col) / PPM
            want = plane.to_latlon(-a * math.cos(h) + D_IMG * math.sin(h), a * math.sin(h) + D_IMG * math.cos(h))
            assert np.allclose(got, want, atol=1e-9)
    assert case["spans"]["plus_t"][1] == case["spans"]["main"][0]


def test_excluded_cases_absent_one_badge_relative_links(tmp_path, monkeypatch):
    run = _run(tmp_path, ["W12", "HELD"])
    _patch(monkeypatch, {"W12": "PB", "HELD": "PA"})
    monkeypatch.setattr(readers, "case_dirs", lambda r: sorted(p for p in r.iterdir() if p.is_dir()))
    page = web_map.write_map(run, exclude=["HELD"], out_dir=tmp_path / "out")
    text = page.read_text(encoding="utf-8")
    HTMLParser().feed(text)
    data = json.loads((tmp_path / "out" / "map_payload.json").read_text(encoding="utf-8"))
    assert [c["case"] for c in data["cases"]] == ["W12"]
    assert "HELD" not in text
    assert text.count('class="badge"') == 1
    assert data["cases"][0]["orthophoto"] == "../run/W12/orthophoto.png"
    assert (page.parent / data["cases"][0]["orthophoto"]).is_file()
    assert not re.search(r"file:|[A-Za-z]:[\\/]|https?:", web_map.strip_network_urls(text))
