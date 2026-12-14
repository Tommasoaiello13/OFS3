"""The rung selector fed back into the composition: ``register.rung_band``, ``force_fit``, ``force_station``,
the forced chained pairs of ``register_chained``, ``plane_check.forced_planes_of`` and the switch, the ``forced`` keyword
that ``pipeline.compose_case`` hands to ``warp.stage``, and ``run.batch.forced_for``.

No image is read: the guided refit (``register.register_guided``) is replaced by a function that returns the fit the
band's centre implies, so what is tested is the arithmetic and the wiring of the forced pose, not SIFT.
"""
import copy
import json
import math
import os
import sys

import numpy as np
import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.orthophoto import pipeline as cp, register as rg  # noqa: E402
from ofs3.run import batch  # noqa: E402
from ofs3.storeys import plane_check as P  # noqa: E402

F = rg.F
FWD = 0.5
DS = 10.0
P_PX = 50.0
Z_RUN = 15.0                                  # neighbour depth of the run's own (alias) plane, m


def _fit(ds, z_n, fwd=FWD, inliers=20):
    """A fit of a wall at neighbour depth ``z_n`` in register's model: ``b = F ds / z_n``, ``a = (z_n + fwd) / z_n``."""
    pts = np.random.default_rng(0).uniform(-100.0, 100.0, (inliers, 2))
    return dict(a=(z_n + fwd) / z_n, b=F * ds / z_n, c=1.5, inliers=inliers, matches=inliers + 4, median_residual_px=0.5, P=pts, Q=pts)


def _reg(kept=("minus_t", "plus_t")):
    """A ``register_station`` result with both sides on the run's alias plane (``minus_t`` shift positive, ``plus_t`` negative)."""
    sides = {}
    for role, ds in (("minus_t", DS), ("plus_t", -DS)):
        u = rg._side(_fit(ds, Z_RUN), "unguided", ds, FWD)
        sides[role] = dict(ds_m=ds, fwd_m=FWD, unguided=u, guided=None, used="unguided")
    ds_kept = [sides[r]["unguided"]["d_main_m"] for r in kept]
    return dict(sides=sides, kept=list(kept), rejected=[], d_main_m=float(np.mean(ds_kept)))


def _selection(rung=2, roles=("minus_t", "plus_t"), reg=None):
    reg = reg or _reg()
    return dict(p_px=P_PX, sides={r: dict(rung=rung, ds_m=reg["sides"][r]["ds_m"], b_ref=reg["sides"][r]["unguided"]["b"])
                                  for r in roles})


def _centre_fit(calls):
    """A stand-in for ``register.register_guided``: the fit of the wall at the centre of the band it is given."""
    def guided(fm, fn, band, seed=0):
        calls.append(band)
        b = 0.5 * (band[2] + band[3])
        ds = DS if b > 0 else -DS
        return _fit(ds, F * ds / b), dict(main_with_candidates=1, candidates_mean=1.0)
    return guided


# ---------------------------------------------------------------------------------------------------------------------
# rung_band
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ds, b0", [(DS, 300.0), (-DS, -300.0)])
def test_rung_band_is_ordered_and_centred_on_the_shift(ds, b0):
    a_lo, a_hi, b_lo, b_hi = rg.rung_band(ds, FWD, b0, P_PX)
    assert b_lo < b_hi and a_lo < a_hi
    assert 0.5 * (b_lo + b_hi) == pytest.approx(b0)
    assert b_hi - b_lo == pytest.approx(2 * rg.FORCE_SNAP * P_PX)
    a0 = 1.0 + FWD * b0 / (F * ds)                      # register's model at the centre
    assert a_lo < a0 < a_hi
    assert a_hi / a_lo >= rg.GUIDED_A_TOL ** 2


def test_rung_band_mirrors_between_the_two_sides():
    pos, neg = rg.rung_band(DS, FWD, 300.0, P_PX), rg.rung_band(-DS, FWD, -300.0, P_PX)
    assert (pos[0], pos[1]) == pytest.approx((neg[0], neg[1])) and (pos[2], pos[3]) == pytest.approx((-neg[3], -neg[2]))


def test_rung_band_of_a_band_through_zero_is_none():
    assert rg.rung_band(DS, FWD, 0.2 * P_PX, P_PX) is None


def test_force_snap_is_the_selectors_snap():
    assert rg.FORCE_SNAP == P.SEL_SNAP


# ---------------------------------------------------------------------------------------------------------------------
# force_fit and force_station
# ---------------------------------------------------------------------------------------------------------------------

def test_force_station_refit_path_moves_both_sides_and_recomputes_the_depth(monkeypatch):
    calls = []
    monkeypatch.setattr(rg, "register_guided", _centre_fit(calls))
    reg = _reg()
    out = rg.force_station(reg, dict(main=None, minus_t=None, plus_t=None), _selection(2, reg=reg))
    assert out is reg and len(calls) == 2
    for role, sign in (("minus_t", 1.0), ("plus_t", -1.0)):
        s = reg["sides"][role]
        b0 = sign * (abs(s["unguided"]["b"]) + 2 * P_PX)
        assert s["used"] == "forced" and s["forced_from"] == "unguided"
        assert s["forced"]["forced_by"] == "refit" and s["forced"]["passes"]
        assert s["forced"]["b"] == pytest.approx(b0) and s["forced"]["b_analytic"] == pytest.approx(b0)
        assert len(s["forced"]["rung_band"]) == 4 and "guided_stats" in s["forced"]
        assert s["forced"]["d_main_m"] == pytest.approx(F * DS / abs(b0) + FWD)
    assert reg["kept"] == ["minus_t", "plus_t"]
    assert reg["d_main_m"] == pytest.approx(np.mean([reg["sides"][r]["forced"]["d_main_m"] for r in reg["kept"]]))
    assert reg["d_main_m"] < Z_RUN
    assert reg["forced"] == dict(p_px=P_PX, roles=["minus_t", "plus_t"], skipped={})


def test_force_station_chooses_again_after_forcing(monkeypatch):
    """Only one side is forced; the two planes now differ by more than PAIR_FACTOR, so ``choose`` keeps the nearer one."""
    monkeypatch.setattr(rg, "register_guided", _centre_fit([]))
    reg = _reg()
    rg.force_station(reg, dict(main=None, minus_t=None, plus_t=None), _selection(3, roles=("minus_t",), reg=reg))
    near = reg["sides"]["minus_t"]["forced"]["d_main_m"]
    far = reg["sides"]["plus_t"]["unguided"]["d_main_m"]
    assert far / near > rg.PAIR_FACTOR
    assert reg["kept"] == ["minus_t"] and reg["rejected"] == ["plus_t"] and reg["d_main_m"] == pytest.approx(near)


def test_force_station_analytic_path_when_the_refit_fails(monkeypatch, capsys):
    monkeypatch.setattr(rg, "register_guided", lambda fm, fn, band, seed=0: (dict(inliers=0, matches=3), dict(main_with_candidates=0, candidates_mean=0.0)))
    reg = _reg()
    rg.force_station(reg, dict(main=None, minus_t=None, plus_t=None), _selection(2, roles=("minus_t",), reg=reg))
    side = reg["sides"]["minus_t"]
    f = side["forced"]
    b0 = abs(side["unguided"]["b"]) + 2 * P_PX
    z_n = F * DS / b0
    assert "[FALLBACK ALERT] register.force_fit: minus_t no passing fit in the band of the selected rung" in capsys.readouterr().out
    assert side["used"] == "forced" and f["forced_by"] == "analytic" and f["passes"] and f["fit"] is None
    assert f["inliers"] == 0 and f["matches"] == 0 and f["kind"] == "forced"
    assert f["b"] == pytest.approx(b0) and f["c"] == side["unguided"]["c"]
    assert f["a"] == pytest.approx((z_n + FWD) / z_n) and f["d_main_m"] == pytest.approx(z_n + FWD)
    assert f["refit"]["passes"] is False and f["refit"]["rung_band"]
    ok, d_main = rg.plane_of(dict(a=f["a"], b=f["b"], inliers=rg.MIN_INLIERS), DS, FWD)
    assert ok and d_main == pytest.approx(z_n + FWD)


def test_force_fit_records_the_refit_when_it_passes(monkeypatch):
    monkeypatch.setattr(rg, "register_guided", _centre_fit([]))
    f = rg.force_fit(None, None, DS, FWD, 300.0, P_PX, 0.0, tag="x")
    assert f["forced_by"] == "refit" and f["kind"] == "forced" and f["b_analytic"] == 300.0


@pytest.mark.parametrize("why, kept, rung, ds_shift, b_shift", [
    ("not kept", ("plus_t",), 2, 0.0, 0.0),
    ("rung 0", ("minus_t", "plus_t"), 0, 0.0, 0.0),
    ("station step", ("minus_t", "plus_t"), 2, 1e-3, 0.0),
    ("another registration", ("minus_t", "plus_t"), 2, 0.0, 0.01),
    ("finite depth", ("minus_t", "plus_t"), -6, 0.0, 0.0),
])
def test_force_station_skips_a_side_it_cannot_apply(monkeypatch, capsys, why, kept, rung, ds_shift, b_shift):
    monkeypatch.setattr(rg, "register_guided", lambda *a, **k: pytest.fail("no refit expected"))
    reg = _reg(kept=kept)
    before = copy.deepcopy(reg)
    sel = _selection(rung, roles=("minus_t",), reg=reg)
    sel["sides"]["minus_t"]["ds_m"] += ds_shift
    sel["sides"]["minus_t"]["b_ref"] += b_shift
    rg.force_station(reg, dict(main=None, minus_t=None, plus_t=None), sel)
    assert why in reg["forced"]["skipped"]["minus_t"]
    assert reg["forced"]["roles"] == []
    assert "[FALLBACK ALERT] register.force_station: minus_t not forced" in capsys.readouterr().out
    reg.pop("forced")
    assert reg["sides"].keys() == before["sides"].keys()
    for r in reg["sides"]:
        assert reg["sides"][r]["used"] == "unguided" and "forced" not in reg["sides"][r]
    assert reg["kept"] == before["kept"] and reg["d_main_m"] == before["d_main_m"]


@pytest.mark.parametrize("forced", [None, {}, dict(p_px=P_PX, sides={})])
def test_force_station_with_nothing_forced_returns_reg_unchanged(forced):
    reg = _reg()
    before = copy.deepcopy(reg)
    assert rg.force_station(reg, dict(main=None), forced) is reg
    assert set(reg) == set(before)
    assert reg["kept"] == before["kept"] and reg["d_main_m"] == before["d_main_m"] and reg["sides"].keys() == before["sides"].keys()
    for r in reg["sides"]:
        assert reg["sides"][r]["used"] == before["sides"][r]["used"] and reg["sides"][r]["unguided"]["b"] == before["sides"][r]["unguided"]["b"]


# ---------------------------------------------------------------------------------------------------------------------
# register_chained on a forced parent
# ---------------------------------------------------------------------------------------------------------------------

STATIONS = {"main": dict(lat=48.8500, lon=2.3500), "minus_t": dict(lat=48.85003, lon=2.35002),
            "far": dict(lat=48.85007, lon=2.35003), "far2": dict(lat=48.85011, lon=2.35005)}
HEADING = 90.0


def _forced_reg(monkeypatch=None):
    """``reg`` with ``minus_t`` forced (used ``forced``) and recorded in ``reg["forced"]``."""
    reg = _reg()
    reg["sides"]["minus_t"]["forced"] = dict(a=1.04, b=420.0, c=0.0, d_main_m=7.2, inliers=18, passes=True, kind="forced")
    reg["sides"]["minus_t"]["forced_from"] = "unguided"
    reg["sides"]["minus_t"]["used"] = "forced"
    reg["forced"] = dict(p_px=P_PX, roles=["minus_t"], skipped={})
    return reg


def test_register_chained_fits_a_pair_of_a_forced_parent_with_force_fit(monkeypatch):
    calls = []

    def fake_force_fit(fm, fn, ds, fwd, b0, p, c_held, seed=0, tag=""):
        calls.append(dict(fm=fm, fn=fn, ds=ds, fwd=fwd, b0=b0, p=p, c=c_held, tag=tag))
        z = F * ds / b0
        return dict(kind="forced", passes=True, a=(z + fwd) / z, b=b0, c=c_held, d_main_m=z + fwd, inliers=0, matches=0, fit=None,
                    forced_by="analytic")

    monkeypatch.setattr(rg, "force_fit", fake_force_fit)
    monkeypatch.setattr(rg, "register_side", lambda *a, **k: pytest.fail("a forced pair must not be fitted freely"))
    reg = _forced_reg()
    feats = dict(main="m", minus_t="n", far="f", far2="g")
    parent = reg["sides"]["minus_t"]
    out = rg.register_chained(reg, feats, STATIONS, HEADING, dict(far="minus_t", far2="far"))
    assert out is reg and reg["chained"] == ["far", "far2"] and reg["chained_skipped"] == {}
    ds2, fwd2 = rg.motion(STATIONS["minus_t"], STATIONS["far"], HEADING)
    zp = F * parent["ds_m"] / parent["forced"]["b"]
    b0 = F * ds2 / (zp - fwd2)
    c1 = calls[0]
    assert (c1["fm"], c1["fn"], c1["p"], c1["c"]) == ("n", "f", P_PX, 0.0)
    assert c1["ds"] == pytest.approx(ds2) and c1["b0"] == pytest.approx(b0)
    far = reg["sides"]["far"]
    pair = far["pair"]
    assert pair["used"] == "forced" and pair["forced_wall_m"] == pytest.approx(zp)
    assert far["used"] == "chained" and far["parent"] == "minus_t"
    a2, b2 = pair["forced"]["a"], pair["forced"]["b"]
    assert far["chained"]["a"] == pytest.approx(a2 * parent["forced"]["a"])
    assert far["chained"]["b"] == pytest.approx(a2 * parent["forced"]["b"] + b2)
    ds3, fwd3 = rg.motion(STATIONS["far"], STATIONS["far2"], HEADING)
    zp2 = F * ds2 / b2
    assert calls[1]["tag"].endswith("far2") and calls[1]["b0"] == pytest.approx(F * ds3 / (zp2 - fwd3))
    assert reg["sides"]["far2"]["pair"]["forced_wall_m"] == pytest.approx(zp2)
    assert reg["sides"]["far2"]["chained"]["a"] == pytest.approx(
        reg["sides"]["far2"]["pair"]["forced"]["a"] * far["chained"]["a"])


def test_register_chained_without_forced_still_fits_freely(monkeypatch):
    seen = []

    def fake_side(fm, fn, ds, fwd, seed=0, **k):
        seen.append((fm, fn))
        u = rg._side(_fit(ds, 6.0, fwd), "unguided", ds, fwd)
        return dict(ds_m=ds, fwd_m=fwd, unguided=u, guided=None, used="unguided")

    monkeypatch.setattr(rg, "register_side", fake_side)
    monkeypatch.setattr(rg, "force_fit", lambda *a, **k: pytest.fail("no forced pair without reg['forced']"))
    reg = _reg()
    rg.register_chained(reg, dict(main="m", minus_t="n", far="f"), STATIONS, HEADING, dict(far="minus_t"))
    assert seen == [("n", "f")] and reg["chained"] == ["far"] and reg["sides"]["far"]["pair"]["used"] == "unguided"


def test_register_chained_with_a_forced_record_but_an_unforced_parent_fits_freely(monkeypatch):
    seen = []

    def fake_side(fm, fn, ds, fwd, seed=0, **k):
        seen.append((fm, fn))
        return dict(ds_m=ds, fwd_m=fwd, unguided=rg._side(_fit(ds, 6.0, fwd), "unguided", ds, fwd), guided=None, used="unguided")

    monkeypatch.setattr(rg, "register_side", fake_side)
    monkeypatch.setattr(rg, "force_fit", lambda *a, **k: pytest.fail("the parent plus_t is not forced"))
    reg = _forced_reg()
    st = dict(STATIONS, plus_t=dict(lat=48.84997, lon=2.35002), far=dict(lat=48.84993, lon=2.35004))
    rg.register_chained(reg, dict(main="m", plus_t="p", far="f"), st, HEADING, dict(far="plus_t"))
    assert seen == [("p", "f")]


# ---------------------------------------------------------------------------------------------------------------------
# plane_check: suspect only, forced_planes_of
# ---------------------------------------------------------------------------------------------------------------------

def _stub_reader(monkeypatch, period_at):
    monkeypatch.setattr(P, "_frame", lambda case_dir: (20.0, (None,) * 8))

    def read(m, ms, b, ppm, *a, axis_half_m):
        f = 20.0 / ppm
        return dict(pitch_m=3.0 if any(abs(f - g) < 0.06 for g in period_at) else None)

    monkeypatch.setattr(P.reader, "read", read)
    monkeypatch.setattr(P, "alias_ladder_of", lambda case_dir, ppm: "ladder")


@pytest.mark.parametrize("period_at, state", [((0.95,), "confirmed"), ((0.7,), "not_confirmed"), ((), "not_confirmed"), ((0.3,), "suspect")])
def test_check_adds_rung_selection_only_for_a_suspect_product(monkeypatch, period_at, state):
    _stub_reader(monkeypatch, period_at)
    asked = []
    monkeypatch.setattr(P, "select_rung", lambda case_dir, turned, hits, ppm=None: (asked.append(1), {"class": "x"})[1])
    monkeypatch.setattr(P, "RUNG_SELECTOR", True)
    res = P.check("case", turned=[])
    assert res["state"] == state
    assert ("rung_selection" in res) == (state == "suspect") and bool(asked) == (state == "suspect")
    monkeypatch.setattr(P, "RUNG_SELECTOR", False)
    assert "rung_selection" not in P.check("case", turned=[])


def _suspect(sides):
    return dict(state="suspect", rung_selection=dict(sides=sides))


def _sel_side(selected, ds=10.0, b=213.3, p=73.0):
    return dict(selected=selected, ds_m=ds, b_ref=b, p_px=p)


def test_forced_planes_of_returns_the_selected_rungs(monkeypatch):
    monkeypatch.setattr(P, "RUNG_SELECTOR", True)
    got = P.forced_planes_of(_suspect(dict(minus_t=_sel_side(5), plus_t=_sel_side(None, ds=-10.0, b=-213.0), far=_sel_side(0))))
    assert got == dict(p_px=73.0, sides=dict(minus_t=dict(rung=5, ds_m=10.0, b_ref=213.3)))
    both = P.forced_planes_of(_suspect(dict(minus_t=_sel_side(5), plus_t=_sel_side(5, ds=-10.0, b=-213.3))))
    assert set(both["sides"]) == {"minus_t", "plus_t"} and both["p_px"] == 73.0


@pytest.mark.parametrize("result", [
    dict(state="confirmed", rung_selection=dict(sides=dict(minus_t=dict(selected=5, ds_m=10.0, b_ref=1.0, p_px=1.0)))),
    dict(state="suspect"),
    dict(state="suspect", rung_selection=dict(verdict="ABSTAIN (no bay period, no ladder)", sides={})),
    dict(state="suspect", rung_selection=dict(sides=dict(minus_t=dict(selected=None, ds_m=10.0, b_ref=1.0, p_px=1.0)))),
    dict(state="suspect", rung_selection=dict(sides=dict(minus_t=dict(selected=0, ds_m=10.0, b_ref=1.0, p_px=1.0)))),
])
def test_forced_planes_of_is_none_without_a_selected_rung_on_a_suspect_product(monkeypatch, result):
    monkeypatch.setattr(P, "RUNG_SELECTOR", True)
    assert P.forced_planes_of(result) is None


def test_forced_planes_of_is_none_with_the_switch_off(monkeypatch):
    monkeypatch.setattr(P, "RUNG_SELECTOR", False)
    assert P.forced_planes_of(_suspect(dict(minus_t=_sel_side(5)))) is None


# ---------------------------------------------------------------------------------------------------------------------
# pipeline.compose_case, warp.stage, run.batch
# ---------------------------------------------------------------------------------------------------------------------

def _case(**extra):
    return dict(name="X", tiles={}, heading=0.0, stations={}, tiles30=[], heading_ref30=0.0, row_band=(0, 1), **extra)


def test_compose_case_hands_the_forced_planes_to_the_stage(monkeypatch):
    seen = {}

    def fake_stage(*a, **k):
        seen.update(k)
        return dict(status="NO NEIGHBOUR"), None

    monkeypatch.setattr(cp.warp, "stage", fake_stage)
    forced = dict(p_px=73.0, sides=dict(minus_t=dict(rung=5, ds_m=10.0, b_ref=213.3)))
    cp.compose_case(_case(forced_planes=forced))
    assert seen["forced"] == forced
    seen.clear()
    cp.compose_case(_case())
    assert "forced" not in seen
    cp.compose_case(_case(forced_planes={}))
    assert "forced" not in seen


def test_stage_forces_the_registration_right_after_the_direct_fit(monkeypatch, tmp_path):
    from ofs3.orthophoto import warp
    order = []
    monkeypatch.setattr(warp, "station_canvas", lambda tiles, heading: None)
    monkeypatch.setattr(warp.register, "features", lambda cv, rows: (np.zeros((1, 2)), None))
    monkeypatch.setattr(warp.register, "register_station", lambda feats, stations, heading, **k: (order.append("station"), dict(sides={}, kept=[], rejected=[], d_main_m=None))[1])
    monkeypatch.setattr(warp.register, "force_station", lambda reg, feats, forced, **k: (order.append(("force", forced)), reg)[1])
    monkeypatch.setattr(warp.register, "register_chained", lambda reg, *a, **k: (order.append("chained"), reg)[1])
    f = tmp_path / "t.png"
    f.write_bytes(b"x")
    forced = dict(p_px=73.0, sides=dict(minus_t=dict(rung=5, ds_m=10.0, b_ref=213.3)))
    tiles = dict(main=[(str(f), 0.0)])
    rec, arrays = warp.stage(tiles, 0.0, {}, (0, 1), forced=forced)
    assert order == ["station", ("force", forced)] and rec["forced"] == forced and rec["status"] == "NO NEIGHBOUR"
    order.clear()
    rec, _ = warp.stage(tiles, 0.0, {}, (0, 1))
    assert order == ["station"] and "forced" not in rec


def test_forced_for_reads_the_case_file_of_the_selection_folder(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(P, "RUNG_SELECTOR", True)
    (tmp_path / "c484").mkdir()
    (tmp_path / "c484" / "plane_check.json").write_text(json.dumps(_suspect(dict(minus_t=_sel_side(5)))), encoding="utf-8")
    (tmp_path / "c001").mkdir()
    (tmp_path / "c001" / "plane_check.json").write_text(json.dumps(dict(state="confirmed")), encoding="utf-8")
    monkeypatch.setattr(batch, "RUNG_SELECTION_DIR", None)
    assert batch.forced_for("c484") is None and capsys.readouterr().out == ""
    monkeypatch.setattr(batch, "RUNG_SELECTION_DIR", tmp_path)
    assert batch.forced_for("c484") == dict(p_px=73.0, sides=dict(minus_t=dict(rung=5, ds_m=10.0, b_ref=213.3)))
    assert batch.forced_for("c001") is None and capsys.readouterr().out == ""
    assert batch.forced_for("c999") is None
    assert "[FALLBACK ALERT] c999: --rung-selection given, no plane_check.json for this case" in capsys.readouterr().out


def test_the_run_flag_sets_the_selection_folder(monkeypatch, tmp_path):
    from ofs3.run import __main__ as run_main
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(batch, "RUNG_SELECTION_DIR", None)
    monkeypatch.setattr(run_main.http, "make_session", lambda: (_ for _ in ()).throw(RuntimeError("stop after the flags")))
    with pytest.raises(RuntimeError, match="stop after the flags"):
        run_main.main(["somewhere", "--out", str(tmp_path / "o"), "--rung-selection", str(tmp_path)])
    assert batch.RUNG_SELECTION_DIR == tmp_path
    with pytest.raises(RuntimeError, match="stop after the flags"):
        run_main.main(["somewhere", "--out", str(tmp_path / "o")])
    assert batch.RUNG_SELECTION_DIR is None


def test_note_rung_selection_writes_one_decision_line(monkeypatch):
    """The real decision call of compose_group."""
    from ofs3.run import batch
    monkeypatch.setattr(batch, "RUNG_SELECTION_DIR", "sel")
    log = []
    batch.note_rung_selection(log, dict(p_px=73.0, sides=dict(minus_t=dict(rung=5, ds_m=-10.0, b_ref=-125.4))))
    assert log == [dict(step="rung selection", value=dict(minus_t=5), source="plane_check.json", score=None,
                        evidence=dict(p_px=73.0, selection_dir="sel"))]
