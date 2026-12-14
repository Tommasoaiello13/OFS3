# tests/test_report_core.py
import ast, csv, json, math, re
from pathlib import Path
import numpy as np
import pytest
from ofs3.report import SCHEMA, console, facade, geo, progress, readers, synthetic, tables, web_map
from ofs3.report import __main__ as cli


@pytest.fixture()
def run(tmp_path):
    synthetic.make_run(tmp_path / "run", n_cases=2)
    return tmp_path / "run"


def fac(run, case):
    return facade.facade_record(readers.load_case(run / case))


def test_scale_and_frame(run):
    f = fac(run, "S1")
    assert f["schema"] == SCHEMA
    assert f["scale"]["px_per_m"] == pytest.approx(40.0) and f["scale"]["m_per_px"] == pytest.approx(0.025)
    assert f["image_frame"] == dict(x_px_of_col0=-400, y_px_of_row0=-900, x_axis="right in the image",
                                    y_axis="down, zero on the horizon of the main station")
    assert f["rows"]["horizon_row"] == 900 and f["rows"]["foot_row"] == 1000 and f["rows"]["top_row"] == 200


def test_scale_cross_check(run):
    assert fac(run, "S1")["scale"]["status"] == "cross checked"          # 8.0 against 8.2
    assert fac(run, "S2")["scale"]["status"] == "not cross checked"
    case = readers.load_case(run / "S1")
    case["stations"]["stations"][0]["wall_distance_m"] = 4.0
    assert facade.facade_record(case)["scale"]["status"] == "disagrees"


def test_size_and_limits(run):
    s1, s2 = fac(run, "S1")["size_m"], fac(run, "S2")["size_m"]
    assert s1["width_m"] == pytest.approx(600 / 40.0) and s1["height_m"] == pytest.approx(800 / 40.0)
    assert s2["height_m"] is None and "top not found" in s2["height_note"]
    assert fac(run, "S2")["rows"]["top_found"] is False


def test_wall_in_the_world(run):
    w = fac(run, "S1")["world"]
    plane = geo.LocalPlane(48.86, 2.35)
    (le, ln), (re_, rn) = plane.to_en(*w["left"]), plane.to_en(*w["right"])
    assert ln == pytest.approx(8.0, abs=0.01) and rn == pytest.approx(8.0, abs=0.01)      # heading 0: the wall is 8 m north
    assert le == pytest.approx((-400 + 100) / 40.0, abs=0.01) and re_ == pytest.approx((-400 + 699) / 40.0, abs=0.01)
    assert w["normal_bearing_deg"] == pytest.approx(180.0)
    assert math.hypot(re_ - le, rn - ln) == pytest.approx(599 / 40.0, abs=0.01)


def test_plane_round_trip():
    plane = geo.LocalPlane(48.86, 2.35)
    lat, lon = plane.to_latlon(123.4, -56.7)
    e, n = plane.to_en(lat, lon)
    assert e == pytest.approx(123.4, abs=0.001) and n == pytest.approx(-56.7, abs=0.001)


def test_tables(run):
    tables.write_all(run)
    rows = lambda name: list(csv.DictReader(open(run / "tables" / name, encoding="utf-8")))
    cases = rows("cases.csv")
    assert [r["case"] for r in cases] == ["S1", "S2"] and cases[1]["height_m"] == "" and cases[0]["scale_status"] == "cross checked"
    st = rows("stations.csv")
    assert len(st) == 3 + 4 and {r["role"] for r in st if r["case"] == "S2"} == {"main", "plus_t", "minus_t", "out_plus"}
    reg = {(r["case"], r["role"]): r for r in rows("registration.csv")}
    assert reg[("S1", "plus_t")]["used"] == "guided" and reg[("S1", "plus_t")]["failing_test"] == ""
    assert reg[("S2", "out_plus")]["used"] == "" and reg[("S2", "out_plus")]["failing_test"] == "pair plus_t to out_plus has no passing fit"


def test_geojson(run):
    tables.write_all(run)
    g = json.loads((run / "tables" / "facades.geojson").read_text(encoding="utf-8"))
    lines = [f for f in g["features"] if f["geometry"]["type"] == "LineString"]
    points = [f for f in g["features"] if f["geometry"]["type"] == "Point"]
    assert g["type"] == "FeatureCollection" and len(lines) == 2 and len(points) == 7
    lon, lat = lines[0]["geometry"]["coordinates"][0]
    assert 2.0 < lon < 3.0 and 48.0 < lat < 49.0                                         # [lon, lat] order


def test_alert_printed_is_alert_recorded(run, capsys):
    with console.Tee(run) as tee:
        tee.stage("compose")
        print("[FALLBACK ALERT] S1: no wall distance at the main station")
        print("an ordinary line")
        tee.case_done("S1", "OK", "PB", 12.0, total=2)
    out = capsys.readouterr().out
    alerts = list(csv.DictReader(open(run / "alerts.csv", encoding="utf-8")))
    assert len(alerts) == 1 and alerts[0]["case"] == "S1" and alerts[0]["word"] == "FALLBACK" and alerts[0]["stage"] == "compose"
    assert out.count("no wall distance at the main station") == 2                        # printed, and repeated in the summary
    log = (run / "run.log").read_text(encoding="utf-8")
    assert "an ordinary line" in log and re.search(r"^\d\d:\d\d:\d\d  == compose ==", log, re.M)


def test_progress():
    assert progress.estimate([], 5) == dict(done=0, total=5, mean_s=None, left_s=None, basis="fewer than three cases")
    e = progress.estimate([100.0, 120.0], 5)
    assert e["left_s"] == pytest.approx(330.0) and e["basis"] == "fewer than three cases"
    assert progress.estimate([100.0, 120.0, 110.0], 5)["basis"] == "mean of the cases done"


def test_no_absolute_path_anywhere(run, tmp_path):
    assert cli.main([str(run)]) == 0
    bad = re.compile(r"[A-Za-z]:[\\/]|\\\\")
    for p in run.rglob("*"):
        if p.suffix in (".json", ".csv", ".geojson", ".html", ".md", ".log"):
            text = p.read_text(encoding="utf-8")
            assert str(tmp_path) not in text and str(tmp_path).replace("\\", "/") not in text, p
            if p.name == "map.html":
                text = web_map.strip_network_urls(text)
            assert not bad.search(text), p
            assert not re.search(r'(href|src)="/', text), p


def test_product_files_untouched(run):
    import hashlib
    keep = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob("*") if p.name in ("orthophoto.png", "product.npz", "run_record.json")}
    assert cli.main([str(run)]) == 0
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in keep.items())


def test_broken_case_is_loud(run, capsys):
    (run / "S1" / "product.npz").unlink()
    assert cli.main([str(run)]) == 2
    assert "S1" in capsys.readouterr().out
    alerts = list(csv.DictReader(open(run / "alerts.csv", encoding="utf-8")))
    assert any(a["case"] == "S1" and a["word"] == "ERROR" for a in alerts)
    assert (run / "S2" / "facade.json").is_file()                                        # the other case is still written


def test_reader_example_needs_no_package():
    src = (Path(facade.__file__).parent / "reader_example.py").read_text(encoding="utf-8")
    names = {a.name.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
    assert names <= {"json", "pathlib", "numpy", "sys"} and len(src.splitlines()) <= 25


def test_report_imports_nothing_of_the_pipeline():
    for p in Path(facade.__file__).parent.glob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level >= 2:
                raise AssertionError(f"{p.name} reaches outside report")
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
                assert not any(m.startswith(("cv2", "torch", "ofs3.orthophoto", "ofs3.run")) for m in mods), p.name


def test_crop_offset_moves_the_frame(run):
    case = readers.load_case(run / "S1")
    case["product"]["crop_cols"], case["product"]["crop_rows"] = [10, 810], [20, 1020]
    f = facade.facade_record(case)
    assert f["image_frame"]["x_px_of_col0"] == -390 and f["image_frame"]["y_px_of_row0"] == -880
    assert f["rows"]["foot_row"] == 980 and f["rows"]["horizon_row"] == 880


def test_case_not_composed_is_not_an_error(run):
    rec = json.loads((run / "S2" / "run_record.json").read_text(encoding="utf-8"))
    rec["image"], rec["status"] = None, "NOT COMPOSED"
    (run / "S2" / "run_record.json").write_text(json.dumps(rec), encoding="utf-8")
    (run / "S2" / "product.npz").unlink(); (run / "S2" / "orthophoto.png").unlink()
    assert cli.main([str(run)]) == 0
    f = json.loads((run / "S2" / "facade.json").read_text(encoding="utf-8"))
    assert f["status"] == "NOT COMPOSED" and f["scale"] is None and f["world"] is None and f["image"] is None


def test_post_hoc_build_keeps_the_alerts_of_the_run(run):
    with console.Tee(run):
        print("[FALLBACK ALERT] S2: printed during the run")
    assert cli.main([str(run)]) == 0
    msgs = [a["message"] for a in csv.DictReader(open(run / "alerts.csv", encoding="utf-8"))]
    assert "printed during the run" in msgs and "drawn alert" in msgs and len(msgs) == len(set(msgs))


def test_cross_check_uses_every_station(run):
    case = readers.load_case(run / "S2")
    for st, d in zip(case["stations"]["stations"], (None, 7.9, 8.3, None)):
        st["wall_distance_m"] = d
    s = facade.facade_record(case)["scale"]
    assert s["d_foot_m"] == pytest.approx(8.1) and s["d_foot_readings"] == 2 and s["d_foot_main_m"] is None
    assert s["status"] == "cross checked" and "other stations" in s["note"]


def test_real_record_shape_is_composed(run):
    rec = json.loads((run / "S1" / "run_record.json").read_text(encoding="utf-8"))
    assert rec["image"] is True and rec["stations"] == ["main", "minus_t", "plus_t"]
    f = fac(run, "S1")
    assert f["image"]["file"] == "orthophoto.png" and f["scale"]["px_per_m"] == pytest.approx(40.0)
    assert f["code_sha256"] == "0" * 64


def test_without_stations_file_the_record_still_names_the_stations(run):
    (run / "S1" / "stations.json").unlink()
    f = fac(run, "S1")
    assert [s["role"] for s in f["stations"]] == ["main", "minus_t", "plus_t"] and all(s["composed"] for s in f["stations"])
    assert f["stations"][1]["s_m"] == pytest.approx(-10.0) and f["stations"][0]["lat"] is None
    assert f["world"] is None and "not recorded" in f["world_note"] and f["scale"]["status"] == "not cross checked"
    assert f["size_m"]["width_m"] == pytest.approx(15.0)


def test_tee_keeps_whole_lines_from_two_threads(run):
    import threading
    def work(tag):
        for i in range(300):
            print("[FALLBACK ALERT] %s: line %d of the thread" % (tag, i))
    with console.Tee(run):
        threads = [threading.Thread(target=work, args=(t,)) for t in ("S1", "S2")]
        [t.start() for t in threads]; [t.join() for t in threads]
    log = [l[10:] for l in (run / "run.log").read_text(encoding="utf-8").splitlines() if "of the thread" in l]
    assert len(log) == 600 and all(re.fullmatch(r"\[FALLBACK ALERT\] S[12]: line \d+ of the thread", l) for l in log)
    rows = [a for a in csv.DictReader(open(run / "alerts.csv", encoding="utf-8")) if "of the thread" in a["message"]]
    assert len(rows) == 600


def test_station_offset_has_the_sign_of_the_street_axis_in_both_sources(run):
    with_file = {s["role"]: s["s_m"] for s in fac(run, "S1")["stations"] if s["composed"]}
    (run / "S1" / "stations.json").unlink()
    without = {s["role"]: s["s_m"] for s in fac(run, "S1")["stations"]}
    assert with_file["plus_t"] > 0 > with_file["minus_t"]
    assert without == pytest.approx({r: with_file[r] for r in without})
    assert str(without["main"]) == "0.0"


def test_printed_untrusted_share_is_the_share_of_the_drawn_class_map(run):
    from ofs3.report import figures
    for case in ("S1", "S2"):
        f = fac(run, case)
        with np.load(run / case / "product.npz") as z:
            cm = z["class_map_image"]
        band = cm[f["rows"]["top_row"]:f["rows"]["foot_row"], f["facade_cols"][0]:f["facade_cols"][1] + 1]
        u = float(((band == 0) | (band == 3)).mean())
        line = next(s for s in figures.sheet_text(run / case) if "untrusted share" in s)
        assert float(line.rsplit(" ", 1)[1]) == pytest.approx(u, abs=1e-3), case


def test_rotated_heading_puts_the_wall_east_and_plus_t_north(run):
    tables.write_all(run)
    gj = json.loads((run / "tables" / "facades.geojson").read_text(encoding="utf-8"))
    wall = next(ft for ft in gj["features"] if ft["geometry"]["type"] == "LineString" and ft["properties"]["case"] == "S2")
    (lon_a, lat_a), (lon_b, lat_b) = wall["geometry"]["coordinates"]
    pts = {ft["properties"]["role"]: ft["geometry"]["coordinates"] for ft in gj["features"]
           if ft["geometry"]["type"] == "Point" and ft["properties"]["case"] == "S2"}
    assert abs(lon_a - lon_b) < 1e-7                                                       # runs north south
    assert min(lon_a, lon_b) > pts["main"][0]                                              # east of its main station
    assert pts["plus_t"][1] > pts["main"][1]                                               # t at h = 90 points north


def test_wall_reaches_the_canvas_top_only_where_the_limit_says_so(run):
    def touches_row0(case):
        with np.load(run / case / "product.npz") as z:
            building, crop_rows = z["building"], z["crop_rows"]
        return bool(building[crop_rows[0]].any())
    assert touches_row0("S2") and "cornice_at_canvas_top" in fac(run, "S2")["limits"]
    assert not touches_row0("S1") and "cornice_at_canvas_top" not in fac(run, "S1")["limits"]
