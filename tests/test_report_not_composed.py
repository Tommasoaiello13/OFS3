# tests/test_report_not_composed.py
"""A case the run stopped before the composition (NO NEIGHBOUR, as on a measured case) must report, not crash or mislead.

The record of such a case holds only status, inputs, alerts, composition and the run's bookkeeping; the reader must
read the composed fields as null (the thesis). The sheet must still place the stations of stations.json
and must not say the limits are none when they were never reached. A neighbour that failed its registration must
carry the registration's reason in stations.json, not the generic "no frame composed".
"""
import json
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from ofs3.report import facade, figures, readers, synthetic
from ofs3.report import __main__ as cli
from ofs3.run import batch

ALWAYS = ("status", "inputs", "alerts", "composition", "seconds", "peak_mb", "seeds", "sha256")


def _fail_case(case_dir):
    """Turn the drawn case into the shape of a NO NEIGHBOUR record: only the keys every record holds, no product files."""
    rec = json.loads((case_dir / "run_record.json").read_text(encoding="utf-8"))
    rec = {k: rec[k] for k in ALWAYS}
    rec["status"] = "NO NEIGHBOUR"
    for side in rec["composition"]["registration"]["sides"].values():
        side["used"] = None
    rec["composition"]["registration"].update(kept=[], rejected=[], d_main_m=None)
    (case_dir / "run_record.json").write_text(json.dumps(rec), encoding="utf-8")
    (case_dir / "product.npz").unlink()
    (case_dir / "orthophoto.png").unlink()
    return rec


@pytest.fixture()
def run(tmp_path):
    synthetic.make_run(tmp_path / "run", n_cases=2)
    _fail_case(tmp_path / "run" / "S2")
    return tmp_path / "run"


def test_record_without_composed_keys_reads_them_as_null(run):
    assert cli.main([str(run)]) == 0
    f = json.loads((run / "S2" / "facade.json").read_text(encoding="utf-8"))
    assert f["status"] == "NO NEIGHBOUR" and f["image"] is None and f["facade_cols"] is None and f["limits"] == []
    assert all(s["lat"] is not None for s in f["stations"])


def test_record_with_only_some_composed_keys_is_loud(run):
    rec = json.loads((run / "S2" / "run_record.json").read_text(encoding="utf-8"))
    rec["image"] = None
    (run / "S2" / "run_record.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(KeyError):
        readers.load_case(run / "S2")


def test_sheet_of_a_case_not_composed_places_the_stations_and_says_limits_not_reached(run):
    f = facade.facade_record(readers.load_case(run / "S2"))
    fig, ax = plt.subplots()
    figures._plan_panel(ax, f, (2.0, 2.0))
    texts = [t.get_text() for t in ax.texts]
    plt.close(fig)
    assert not any("not recorded" in t for t in texts)
    assert sorted(t for t in texts if t in {"main", "plus_t", "minus_t", "out_plus"}) == ["main", "minus_t", "out_plus", "plus_t"]
    lines = figures.sheet_text(run / "S2")
    assert "limits: none" not in lines and any(l.startswith("limits: not reached") for l in lines)


def test_composed_case_keeps_limits_none(run):
    assert "limits: none" in figures.sheet_text(run / "S1")


@pytest.mark.skipif(not hasattr(batch, "write_stations"), reason="batch.write_stations is not part of this release; the report reads the stations from the record without stations.json")
def test_failed_registration_is_the_reason_written_in_stations_json(tmp_path):
    synthetic.make_run(tmp_path / "src", n_cases=2)
    rec = _fail_case(tmp_path / "src" / "S2")
    dest = tmp_path / "W"
    dest.mkdir()
    (dest / "run_record.json").write_text(json.dumps(rec), encoding="utf-8")
    st = {r: dict(lat=48.85 + k * 1e-4, lon=2.37, s_m=s, date=None)
          for k, (r, s) in enumerate((("main", 0.0), ("plus_t", 10.0), ("minus_t", -10.0)))}
    t = SimpleNamespace(heading=54.0, choice=SimpleNamespace(stations=st), answers={})
    batch.write_stations(t, dest)
    rows = {r["role"]: r for r in json.loads((dest / "stations.json").read_text(encoding="utf-8"))["stations"]}
    assert rows["plus_t"]["left_out_reason"].startswith("registration failed")
    assert rows["minus_t"]["left_out_reason"].startswith("registration failed")
    assert rows["main"]["left_out_reason"].startswith("no neighbour registered")
    assert not any(r["composed"] for r in rows.values())
