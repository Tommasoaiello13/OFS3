"""``storeys.plane_check``: the state follows the plane factors at which the reader finds a period; a case that was not
composed is ``no_product``. The reader is stubbed: its own tests are in ``test_storeys.py``.
"""
import json
import os
import sys

import pytest

_DEPLOY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _DEPLOY not in sys.path:
    sys.path.insert(0, _DEPLOY)

from ofs3.storeys import plane_check as P  # noqa: E402

PPM = 20.0


@pytest.mark.parametrize("period_at, state", [
    ((0.95,), "confirmed"),
    ((0.45, 1.0), "confirmed"),
    ((0.3, 0.4), "suspect"),
    ((0.7,), "not_confirmed"),
    ((1.373,), "not_confirmed"),
    ((), "not_confirmed"),
])
def test_state_follows_the_factors_with_a_period(monkeypatch, period_at, state):
    monkeypatch.setattr(P, "_frame", lambda case_dir: (PPM, (None,) * 8))

    def read(m, ms, b, ppm, *a, axis_half_m):
        f = PPM / ppm
        return dict(pitch_m=3.0 if any(abs(f - g) < 0.06 for g in period_at) else None)

    monkeypatch.setattr(P.reader, "read", read)
    monkeypatch.setattr(P, "alias_ladder_of", lambda case_dir, ppm: "ladder")
    res = P.check("case")
    assert res["state"] == state
    assert all(any(abs(f - g) < 0.06 for g in period_at) for f in res["factors"])
    assert ("alias_ladder" in res) == (state == "suspect")


def test_ladder_puts_the_known_distances_on_a_rung():
    """Two measured cases: (run 24.99 m, step 10.41 m, bay 8.904 m, control 9.3 m) and (24.64, 10.24, 5.621, control 6.4)."""
    ladder_far_control = P.alias_ladder(24.99, 10.41, 8.904)
    ladder_near_control = P.alias_ladder(24.64, 10.24, 5.621)
    assert ladder_far_control[0] == 24.99 and abs(ladder_far_control[2] - 9.3) / 9.3 < 0.03
    assert abs(ladder_near_control[5] - 6.4) / 6.4 < 0.03
    assert all(a > b for a, b in zip(ladder_near_control, ladder_near_control[1:]))


def test_bay_period_reads_a_synthetic_facade():
    import numpy as np
    ppm, bay_m = 12.0, 3.0
    x = np.arange(600)
    row = np.where((x % int(bay_m * ppm)) < 12, 40.0, 200.0)
    period, r = P.bay_period_m(np.tile(row, (80, 1)), ppm)
    assert abs(period - bay_m) < 1.0 / ppm and r > 0.5
    assert P.bay_period_m(np.full((80, 600), 128.0), ppm) is None


def test_a_case_not_composed_is_no_product(tmp_path):
    (tmp_path / "run_record.json").write_text(json.dumps(dict(status="NO_STATION", image=None)), encoding="utf-8")
    assert P.check(tmp_path)["state"] == "no_product"


def test_main_writes_one_file_per_case(tmp_path, capsys):
    case = tmp_path / "c1"
    case.mkdir()
    (case / "run_record.json").write_text(json.dumps(dict(status="NO_STATION")), encoding="utf-8")
    assert P.main([str(tmp_path)]) == 0
    assert json.loads((case / "plane_check.json").read_text(encoding="utf-8"))["state"] == "no_product"
    assert "c1 no_product" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------------
# Rung selector
# ---------------------------------------------------------------------------------------------------------------------

def _stub_reader(monkeypatch, period_at):
    monkeypatch.setattr(P, "_frame", lambda case_dir: (PPM, (None,) * 8))

    def read(m, ms, b, ppm, *a, axis_half_m):
        f = PPM / ppm
        return dict(pitch_m=3.0 if any(abs(f - g) < 0.06 for g in period_at) else None)

    monkeypatch.setattr(P.reader, "read", read)
    monkeypatch.setattr(P, "alias_ladder_of", lambda case_dir, ppm: "ladder")


def test_the_selector_switch_is_on_by_default():
    assert P.RUNG_SELECTOR is True


def test_switch_off_leaves_the_output_exactly_as_before(monkeypatch):
    """The expected dict is a literal, written from an earlier version of the function: a
    ``turned`` manifest with the switch off adds nothing, and with the switch on but no manifest adds nothing."""
    _stub_reader(monkeypatch, (0.95,))
    monkeypatch.setattr(P, "RUNG_SELECTOR", False)
    expected = dict(state="confirmed", factors=[0.977], pitch_m={"0.977": 3.0}, axis_half_m=P.reader.AXIS_HALF_M)
    assert P.check("case") == expected
    assert P.check("case", turned=[dict(role="plus_t", pano="x", file="y", heading=0.0, turned=45.0)]) == expected
    monkeypatch.setattr(P, "RUNG_SELECTOR", True)
    assert P.check("case") == expected
    assert json.dumps(P.check("case"), indent=1) == json.dumps(expected, indent=1)


def test_switch_on_with_a_manifest_adds_rung_selection_for_a_suspect_product(monkeypatch):
    _stub_reader(monkeypatch, (0.45,))
    seen = {}

    def fake(case_dir, turned, hits, ppm=None):
        seen.update(hits=dict(hits), ppm=ppm)
        return {"class": "all (M 1)"}

    monkeypatch.setattr(P, "select_rung", fake)
    monkeypatch.setattr(P, "RUNG_SELECTOR", True)
    res = P.check("case", turned=[])
    assert res["state"] == "suspect"
    assert res["rung_selection"] == {"class": "all (M 1)"} and seen["ppm"] == PPM
    assert seen["hits"] and all(f < P.SUSPECT_F_MAX for f in seen["hits"])


def test_cli_flag_turns_the_switch_on_for_one_call_only(tmp_path, monkeypatch):
    case = tmp_path / "c1"
    case.mkdir()
    (case / "run_record.json").write_text(json.dumps(dict(status="NO_STATION")), encoding="utf-8")
    manifest = tmp_path / "turned.json"
    manifest.write_text("[]", encoding="utf-8")
    during = []
    real_check = P.check
    monkeypatch.setattr(P, "check", lambda d, **kw: (during.append((P.RUNG_SELECTOR, kw.get("turned"))),
                                                     real_check(d, **kw))[1])
    assert P.main([str(tmp_path), "--select-rung", str(manifest)]) == 0
    assert during == [(True, [])] and P.RUNG_SELECTOR is True
    assert P.main([str(tmp_path)]) == 0 and during[-1] == (True, None)
    assert P.main([str(tmp_path), "--select-rung"]) == 2


# Synthetic cases of the rung ladder (the "SYNTH BRACKET PASS" check): the true storey is 3.0 m at
# Z_true, the ladder is j = -2..12 from b_ref, the true plane sits on rung j_true (b_ref + j_true p = F ds / Z_true).
@pytest.mark.parametrize("name, Z_true, j_true, p, M, r, want", [
    ("mid-range geometry, true rung 5 inside, M4 r1", 6.5, 5, 73.0, 4, 1, 5),
    ("mid-range geometry, M1, rung spacing too fine", 6.5, 5, 30.0, 4, 1, None),
    ("far geometry, true rung 2 inside, M2 r0", 9.2, 2, 110.0, 2, 0, 2),
    ("near geometry, true rung 18 beyond 12, M12 r0", 4.1, 18, 35.0, 12, 0, None),
    ("near geometry, true rung 18, M6 r0 class (0, 6, 12) keeps 12 only, unbracketed", 4.1, 18, 35.0, 6, 0, None),
    ("true rung 12 at the ladder end, M1", 6.0, 12, 35.0, 1, 0, None),
    ("true rung 0 kept, M2 r0, lower neighbour b<0", 25.0, 0, 110.0, 2, 0, 0),
])
def test_bracketing_on_the_synthetic_set(name, Z_true, j_true, p, M, r, want):
    F, ds = P.SEL_F_PX, 10.0
    b_ref = F * ds / Z_true - j_true * p
    ladder = {j: F * ds / (b_ref + j * p) for j in range(P.SEL_J[0], P.SEL_J[1] + 1) if b_ref + j * p > 0}
    surv = [j for j in ladder if j % M == r
            and P.STOREY_PRIOR_M[0] <= 3.0 * ladder[j] / Z_true <= P.STOREY_PRIOR_M[1]]
    sel = surv[0] if len(surv) == 1 and P.bracketed(surv[0], M, ladder, b_ref, p) else None
    assert sel == want


def test_scratch_ladder_is_the_alias_ladder_form():
    """Z_j = F |ds| / (|b_ref| + j p) with |b_ref| = F |ds| / d and p = P F / d is d / (1 + j P / ds)."""
    import numpy as np
    rng = np.random.default_rng(20261204)
    for _ in range(50):
        d, ds, bay = rng.uniform(5, 40), rng.uniform(5, 15), rng.uniform(1.5, 12)
        b_ref, p = P.SEL_F_PX * ds / d, bay * P.SEL_F_PX / d
        for j in range(0, 8):
            assert abs(P.SEL_F_PX * ds / (b_ref + j * p) - d / (1 + j * bay / ds)) < 1e-9
        assert all(abs(x - P.SEL_F_PX * ds / (b_ref + j * p)) <= 0.0051 for j, x in enumerate(P.alias_ladder(d, ds, bay)))


def _texture(X, Y, period):
    """Aperiodic facade texture on the wall plane (m): a bay stripe of ``period`` m plus incommensurate terms."""
    import numpy as np
    bar = 90 * np.exp(-(((X / period) % 1.0 - 0.3) / 0.08) ** 2)
    return (100 + bar + 30 * np.sin(2 * np.pi * X / (period * 3.7) + 1.0)
            + 20 * np.sin(2 * np.pi * Y / 0.9 + 1.3 * X) + 15 * np.sin(2 * np.pi * X / (period * 0.37) + 0.5 * Y))


def _render(theta_deg, cam_x, Z, period, texture=None):
    """A 640 px tile of the wall plane at depth ``Z`` seen from ``cam_x`` (m) with the camera turned by ``theta_deg``
    about the vertical axis (the convention of ``sel_canvas``); NaN rays that miss the plane are not produced."""
    import numpy as np
    W, F = P.SEL_W_PX, P.SEL_F_PX
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(W, dtype=float))
    xt, yt = (u - W / 2) / F, (v - W / 2) / F
    t = np.radians(theta_deg)
    xb, zb = xt * np.cos(t) + np.sin(t), -xt * np.sin(t) + np.cos(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(zb > 0.05, Z / zb, np.nan)
        img = (texture or _texture)(cam_x + lam * xb, lam * yt, period)
    return np.clip(np.nan_to_num(img, nan=128.0), 0, 255)


def test_canvas_rotation_matches_a_synthetic_scene():
    """The canvas remaps the turned tile by a pure rotation: the part of the canvas outside the base footprint must
    equal the scene as the base camera would see it there (ZNCC > 0.99)."""
    import numpy as np
    W, F = P.SEL_W_PX, P.SEL_F_PX
    for theta in (45.0, -45.0, 30.0):
        base, turned = _render(0.0, 0.0, 10.0, 2.0), _render(theta, 0.0, 10.0, 2.0)
        cv = P.sel_canvas(base, turned, theta)
        u, v = np.meshgrid(np.arange(-W, 2 * W, dtype=float), np.arange(W, dtype=float))
        want = _texture(10.0 * (u - W / 2) / F, 10.0 * (v - W / 2) / F, 2.0)
        outside = np.ones(cv.shape, bool)
        outside[:, W:2 * W] = False
        both = outside & np.isfinite(cv)
        assert both.sum() > 20000
        assert P.sel_mzncc(np.where(both, cv, np.nan), np.where(both, want, np.nan))[0] > 0.99
        assert np.array_equal(cv[:, W:2 * W], base)


def _synthetic_case(tmp_path, turned_bytes=None):
    """A composed case on disk: a wall at 12 m seen by the main camera and by a neighbour 3 m to the side, whose plane
    was locked one bay off (run depth 48 m, shift 20 px, bay 60 px). The true rung is j = 1 (shift 80 px)."""
    import cv2
    import numpy as np
    Z_true, ds, p_px, b_ref, d_run = 12.0, 3.0, 60.0, 20.0, 48.0
    period = p_px * Z_true / P.SEL_F_PX
    main = _render(0.0, 0.0, Z_true, period)
    side = _render(0.0, -ds, Z_true, period)
    turned = _render(45.0, -ds, Z_true, period)
    run = tmp_path / "run"
    case = run / "case"
    (run / "cache").mkdir(parents=True)
    case.mkdir()
    cv2.imwrite(str(tmp_path / "main_PANO.png"), main.astype(np.uint8))
    cv2.imwrite(str(tmp_path / "side_PANO_h0_p0.png"), side.astype(np.uint8))
    tfile = tmp_path / "turned_PANO.png"
    if turned_bytes is None:
        cv2.imwrite(str(tfile), turned.astype(np.uint8))
    else:
        tfile.write_bytes(turned_bytes)
    cv2.imwrite(str(case / "orthophoto.png"), main.astype(np.uint8))
    np.savez(case / "product.npz", ppm=P.SEL_F_PX / d_run)
    central = np.zeros((640, 640), bool)
    central[:400] = True
    np.savez(run / "cache" / "main_PANO.npz", central=central, labels=np.zeros((640, 640), np.int16))
    rec = dict(status="OK", image="orthophoto.png", cornice_row=40, facade_cols=[0, 640], foot_source="test",
               grade=dict(d_img_m=d_run, band_rows_local=[40, 400]),
               composition=dict(tiles90=dict(main=dict(folder=str(tmp_path), files=["main_PANO.png"]),
                                             plus_t=dict(folder=str(tmp_path), files=["side_PANO_h0_p0.png"])),
                                registration=dict(sides=dict(plus_t=dict(
                                    ds_m=ds, used="guided", guided=dict(b=b_ref, c=0.0))))))
    (case / "run_record.json").write_text(json.dumps(rec), encoding="utf-8")
    manifest = [dict(case="synthetic", role="plus_t", pano="PANO", heading=0.0, turned=45.0, file=str(tfile))]
    return case, manifest, Z_true / d_run


def test_selector_picks_the_true_rung_of_a_synthetic_alias(tmp_path):
    case, manifest, f_true = _synthetic_case(tmp_path)
    res = P.select_rung(case, manifest, {f_true: 3.0})
    side = res["sides"]["plus_t"]
    assert abs(res["bay_m"] * P.SEL_F_PX / 48.0 - 60.0) <= 2.0
    assert side["survivors"] == [1] and side["bracketed"] is True and side["selected"] == 1
    assert abs(side["ladder"][1] - 12.0) < 0.2 and side["verdict"].startswith("rung 1")
    assert json.loads(json.dumps(res))["sides"]["plus_t"]["selected"] == 1
    # the storey answers decide: a period that does not fit any rung leaves no survivor, the selector abstains
    none = P.select_rung(case, manifest, {f_true: 0.5})
    assert none["sides"]["plus_t"]["selected"] is None and none["sides"]["plus_t"]["verdict"] == "ABSTAIN"


def test_a_placeholder_turned_tile_skips_the_side(tmp_path):
    case, manifest, f_true = _synthetic_case(tmp_path, turned_bytes=b"\x89PNG" + b"0" * 8833)
    assert (tmp_path / "turned_PANO.png").stat().st_size < P.SEL_MIN_TILE_BYTES
    res = P.select_rung(case, manifest, {f_true: 3.0})
    assert res["sides"] == {} and res["class"] == "all (M 1)"


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1 on two sides, malformed records, tile matching, restoration of the switch
# ---------------------------------------------------------------------------------------------------------------------

def _bay_texture(X, Y, period):
    """Facade texture whose only aliases are the bay copies: a bay stripe of ``period`` m under a wide bump, so the
    score falls with the alias order and the two best shifts of a strip are the true one and a neighbouring copy."""
    import numpy as np
    bar = 90 * np.exp(-(((X / period) % 1.0 - 0.3) / 0.08) ** 2)
    return 100 + bar + 40 * np.exp(-(X / 6.0) ** 2) + 0 * Y


# Wall at 12 m, main camera and two neighbours at 3 m (minus_t) and 4.5 m (plus_t); the texture repeats every 3 rungs
# (48 px at the rung spacing of 16 px). Rung of the true plane: jA = 1 on minus_t, jB = 3 on plus_t, so the two ladders
# are offset (o = 2 is what ``select_rung`` fits) and the class M3 r1 of minus_t is M3 r0 on plus_t.
_Z, _P_PX, _D_RUN, _DS_A, _DS_B, _J_A, _J_B = 12.0, 16.0, 48.0, 3.0, 4.5, 1, 3


def _two_side_case(tmp_path, j_b=_J_B):
    import cv2
    import numpy as np
    period = 3 * _P_PX * _Z / P.SEL_F_PX
    run = tmp_path / "run"
    case = run / "case"
    (run / "cache").mkdir(parents=True)
    case.mkdir()
    main = _render(0.0, 0.0, _Z, period, _bay_texture)
    cv2.imwrite(str(tmp_path / "main_PANO.png"), main.astype(np.uint8))
    x = np.arange(640)
    stripe = np.where((x % int(_P_PX)) < _P_PX / 2, 200, 50).astype(np.uint8)
    cv2.imwrite(str(case / "orthophoto.png"), np.tile(stripe, (640, 1)))
    np.savez(case / "product.npz", ppm=P.SEL_F_PX / _D_RUN)
    central = np.zeros((640, 640), bool)
    central[:400] = True
    np.savez(run / "cache" / "main_PANO.npz", central=central, labels=np.zeros((640, 640), np.int16))
    sides, tiles, manifest = {}, dict(main=dict(folder=str(tmp_path), files=["main_PANO.png"])), []
    for role, sgn, ds, j in (("minus_t", -1, _DS_A, _J_A), ("plus_t", 1, _DS_B, j_b)):
        name = role + "_PANO_h0_p0.png"
        cv2.imwrite(str(tmp_path / name), _render(0.0, -sgn * ds, _Z, period, _bay_texture).astype(np.uint8))
        tfile = tmp_path / (role + "_turned_PANO.png")
        cv2.imwrite(str(tfile), _render(sgn * 45.0, -sgn * ds, _Z, period, _bay_texture).astype(np.uint8))
        tiles[role] = dict(folder=str(tmp_path), files=[name])
        b_ref = P.SEL_F_PX * ds / _Z - j * _P_PX
        sides[role] = dict(ds_m=sgn * ds, used="guided", guided=dict(b=sgn * b_ref, c=0.0))
        manifest.append(dict(case="synthetic", role=role, pano="PANO", heading=0.0, turned=sgn * 45.0, file=str(tfile)))
    rec = dict(status="OK", image="orthophoto.png", cornice_row=40, facade_cols=[0, 640], foot_source="test",
               grade=dict(d_img_m=_D_RUN, band_rows_local=[40, 400]),
               composition=dict(tiles90=tiles, registration=dict(sides=sides)))
    (case / "run_record.json").write_text(json.dumps(rec), encoding="utf-8")
    return case, manifest, _Z / _D_RUN


def test_stage_1_class_of_two_offset_sides_decides_the_rungs(tmp_path):
    """Stage 1 end to end: the votes of each side, the fitted offset o != 0, the class M3 r1 and its image on the second
    side, and a verdict that the class changes: without it three rungs of minus_t survive the storey prior."""
    case, manifest, f_true = _two_side_case(tmp_path)
    res = P.select_rung(case, manifest, {f_true: 3.0})
    a, b = res["sides"]["minus_t"], res["sides"]["plus_t"]
    assert res["side_offset"] == 2
    assert res["class"] == "M3 r1" and "class_note" not in res
    assert set(a["votes"]) == {"M3 r1"} and set(b["votes"]) == {"M3 r0"}
    assert a["votes"]["M3 r1"] >= P.SEL_MIN_VOTES and b["votes"]["M3 r0"] >= P.SEL_MIN_VOTES
    assert a["class_rungs"] == [-2, 1, 4, 7, 10] and b["class_rungs"] == [0, 3, 6, 9, 12]
    assert (a["selected"], b["selected"]) == (_J_A, _J_B)
    assert abs(a["ladder"][_J_A] - _Z) < 0.01 and abs(b["ladder"][_J_B] - _Z) < 0.01
    in_prior = [j for j, z in a["ladder"].items() if P.STOREY_PRIOR_M[0] <= 3.0 * z / _Z <= P.STOREY_PRIOR_M[1]]
    assert len(in_prior) > 1 and set(a["survivors"]) < set(in_prior)


def test_a_class_that_the_two_sides_do_not_share_is_not_used(tmp_path):
    """plus_t locked at rung 2 gives the votes M3 r2 there, while the fitted offset maps M3 r1 of minus_t to M3 r1: no
    class reaches the votes on both sides, so every rung is kept and the selector abstains (the class changed the
    verdict from the rung of the case above to an abstention)."""
    case, manifest, f_true = _two_side_case(tmp_path, j_b=2)
    res = P.select_rung(case, manifest, {f_true: 3.0})
    assert res["class"] == "all (M 1)" and res["side_offset"] == 2
    assert res["sides"]["plus_t"]["votes"].keys() == {"M3 r2"}
    assert res["sides"]["minus_t"]["selected"] is None and res["sides"]["plus_t"]["selected"] is None


def _votes_of_plus_side(tmp_path, b_shift):
    import cv2
    import numpy as np
    case, manifest, _ = _two_side_case(tmp_path)
    rd = lambda n: cv2.imread(str(tmp_path / n), cv2.IMREAD_GRAYSCALE).astype(float)
    cv = P.sel_canvas(rd("plus_t_PANO_h0_p0.png"), rd("plus_t_turned_PANO.png"), 45.0)
    b_ref = P.SEL_F_PX * _DS_B / _Z - _J_B * _P_PX
    return P.row_votes(rd("main_PANO.png"), cv, b_ref + b_shift, _P_PX, 0, 399)


def test_row_votes_count_only_shifts_that_snap_to_a_rung(tmp_path):
    votes, rows = _votes_of_plus_side(tmp_path, 0.0)
    assert set(votes) == {(3, 0)} and votes[(3, 0)] >= 5 * P.SEL_MIN_VOTES and len(rows) >= votes[(3, 0)]
    (tmp_path / "off").mkdir()
    off, _ = _votes_of_plus_side(tmp_path / "off", 0.4 * _P_PX)
    assert off == {}


def test_a_strip_without_overlap_does_not_vote(tmp_path):
    import numpy as np
    cv = np.full((640, 3 * 640), 100.0)
    votes, rows = P.row_votes(np.full((640, 640), np.nan), cv, 72.0, _P_PX, 0, 399)
    assert votes == {} and rows == []


@pytest.mark.parametrize("what", ["no_composition", "no_tiles90", "no_sides", "d_img_none", "d_img_zero",
                                  "main_tile_missing", "labels_shape"])
def test_select_rung_abstains_on_a_malformed_record(tmp_path, capsys, what):
    import numpy as np
    case, manifest, f_true = _two_side_case(tmp_path)
    path = case / "run_record.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    if what == "no_composition":
        rec.pop("composition")
    elif what == "no_tiles90":
        rec["composition"] = dict(source="x", code_sha256="y")
    elif what == "no_sides":
        rec["composition"]["registration"]["sides"] = {}
    elif what == "d_img_none":
        rec["grade"]["d_img_m"] = None
    elif what == "d_img_zero":
        rec["grade"]["d_img_m"] = 0
    elif what == "main_tile_missing":
        (tmp_path / "main_PANO.png").unlink()
    elif what == "labels_shape":
        np.savez(case.parent / "cache" / "main_PANO.npz", central=np.ones((640, 640), bool),
                 labels=np.zeros((600, 640), np.int16))
    path.write_text(json.dumps(rec), encoding="utf-8")
    res = P.select_rung(case, manifest, {f_true: 3.0})
    assert res["verdict"].startswith("ABSTAIN (") and res["sides"] == {}
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


def test_an_unreadable_neighbour_tile_skips_that_side(tmp_path, capsys):
    case, manifest, f_true = _two_side_case(tmp_path)
    (tmp_path / "plus_t_PANO_h0_p0.png").unlink()
    res = P.select_rung(case, manifest, {f_true: 3.0})
    assert list(res["sides"]) == ["minus_t"] and "[FALLBACK ALERT]" in capsys.readouterr().out


def test_old_format_record_with_the_switch_on_does_not_crash(tmp_path, capsys, monkeypatch):
    """An older composed record (``composition`` without ``tiles90``, as older pipeline products): ``check`` with
    the selector on returns the plane state and an abstention instead of a KeyError."""
    case = tmp_path / "old"
    case.mkdir()
    rec = dict(status="OK", image="x.png", grade=dict(d_img_m=9.0), composition=dict(source="s", code_sha256="h"))
    (case / "run_record.json").write_text(json.dumps(rec), encoding="utf-8")
    _stub_reader(monkeypatch, (0.45,))
    monkeypatch.setattr(P, "RUNG_SELECTOR", True)
    res = P.check(case, turned=[])
    assert res["state"] == "suspect" and res["rung_selection"]["verdict"].startswith("ABSTAIN")
    assert "[FALLBACK ALERT]" in capsys.readouterr().out


@pytest.mark.parametrize("entry_heading, pano, matches", [
    (0.0, "PANO", True),
    (0.005, "PANO", True),
    (90.0, "PANO", False),
    (0.0, "", False),
    (0.0, "OTHER", False),
])
def test_a_turned_tile_is_matched_on_role_panorama_and_heading(tmp_path, entry_heading, pano, matches):
    case, manifest, f_true = _synthetic_case(tmp_path)
    manifest[0].update(heading=entry_heading, pano=pano)
    res = P.select_rung(case, manifest, {f_true: 3.0})
    assert ("plus_t" in res["sides"]) is matches


def test_a_case_that_fails_with_the_selector_on_is_skipped_and_the_switch_restored(tmp_path, monkeypatch, capsys):
    for name in ("c1", "c2"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run_record.json").write_text(json.dumps(dict(status="NO_STATION")), encoding="utf-8")
    manifest = tmp_path / "turned.json"
    manifest.write_text("[]", encoding="utf-8")
    real_check = P.check

    def check(d, **kw):
        if d.name == "c1":
            raise KeyError("tiles90")
        return real_check(d, **kw)

    monkeypatch.setattr(P, "check", check)
    assert P.main([str(tmp_path), "--select-rung", str(manifest)]) == 0
    out = capsys.readouterr().out
    assert "c1 failed with the selector on" in out and "c2 no_product" in out
    assert not (tmp_path / "c1" / "plane_check.json").exists() and (tmp_path / "c2" / "plane_check.json").exists()
    assert P.RUNG_SELECTOR is True
    with pytest.raises(KeyError):
        P.main([str(tmp_path)])
    assert P.RUNG_SELECTOR is True


def test_the_switch_is_restored_when_an_exception_leaves_the_loop(tmp_path, monkeypatch):
    (tmp_path / "c1").mkdir()
    (tmp_path / "c1" / "run_record.json").write_text(json.dumps(dict(status="NO_STATION")), encoding="utf-8")
    manifest = tmp_path / "turned.json"
    manifest.write_text("[]", encoding="utf-8")
    seen = []

    def check(d, **kw):
        seen.append(P.RUNG_SELECTOR)
        raise KeyboardInterrupt

    monkeypatch.setattr(P, "check", check)
    with pytest.raises(KeyboardInterrupt):
        P.main([str(tmp_path), "--select-rung", str(manifest)])
    assert seen == [True] and P.RUNG_SELECTOR is True
