"""Plane check of a composed case: does a storey period exist at the wall plane the run used.

It reads the product and never changes it, and it writes nothing but ``plane_check.json`` beside ``run_record.json``. The run never
calls ``check``; it calls only ``forced_planes_of``, which turns the rung selection of that file into the input of a second
composition (``run --rung-selection``).

Why. The registration between stations can lock on a plane that is a bay alias of the wall, ``Z_k = F ds / (b + k p)``
(``ds`` the station spacing, ``b`` the shift of the true plane, ``p`` the bay period in pixels): the stations are then
composed at the wrong scale. A composed product has ``ppm = F / Z_run``; read as if the wall stood at ``f Z_run``, its
density is ``ppm / f``. The storey reader accepts a period only inside ``reader.PERIOD_RANGE_M`` (2.28 to 3.72 m, set
on one facade, ours) on at least 3 column bands, so scanning f asks at which planes a storey of a plausible height
exists. For comparison, height over level count in the IGN BD TOPO building layer on 787 Paris points spans 2.38 to 4.15 m from 5 to 95 %.

States:

* ``confirmed``: a period at f from 0.8 to 1.25. A storey fits the run's plane; a plane about twice too far is not
  excluded, since half storeys can read as storeys (11 of 15 confirmed products also answer under f 0.6);
* ``suspect``: none there, one at f under 0.6. The wall may be nearer than the run says, by a factor in
  ``factors``; that set is not a corrected depth (5 of the 7 suspect products with a known distance had their plane
  right). Do not measure a suspect product in metres;
* ``not_confirmed``: everything else, including no period at any f;
* ``no_product``: the case was not composed.

Measured on 37 Paris products (25 thesis cases and 12 bought ones, the same products that set the rule, no held out
set), with the reader's default band width: the two products composed at an alias plane with a known distance were
both ``suspect``, and so were 5 products whose plane was right and one with no known distance.

References
  IGN, BD TOPO v3.5, Descriptif de contenu, building layer (height and number of levels of buildings).
"""
import json
import re
import sys
from pathlib import Path

from . import reader

FACTORS = tuple(round(0.2 * 1.12 ** i, 3) for i in range(24))   # 0.2 to about 2.7, steps of 12 %
CONFIRM_F = (0.8, 1.25)
SUSPECT_F_MAX = 0.6
LADDER_K_MAX = 7               # rungs listed for a suspect product, k = 0 (the run's plane) to 7
BAY_LAG_M = (1.5, 12.0)        # bay periods searched, m at the composed scale
BAY_DETREND_PX = 31            # moving mean removed from the column profile
BAY_MIN_R = 0.1                # weakest autocorrelation peak taken as a period

# Rung selector. The selector is ON by default: with a manifest of turned tiles,
# ``check`` adds ``rung_selection`` for a ``suspect`` product and for no other state, and ``forced_planes_of`` offers
# its selected rungs to a recomposition. With RUNG_SELECTOR False nothing is added and nothing is offered, and ``check``
# returns exactly what it returned before the selector. ``--select-rung`` supplies the manifest on the CLI.
RUNG_SELECTOR = True
SEL_F_PX = 320.0               # focal length (px) of a Static API tile, fov 90 on 640 px: (640 / 2) / tan(45 deg)
SEL_W_PX = 640                 # Static API tile side (px)
SEL_ROW_START = 40             # first strip centre (row); the rows above hold sky and cornice
SEL_ROW_STEP = 6               # distance (rows) between strip centres
SEL_STRIP = 9                  # strip height (rows): centre - 4 .. centre + 4
SEL_MIN_STRIP_ROWS = 5         # a strip clipped to the canvas below this height is skipped
SEL_SHIFT_PX = (4, 1100, 2)    # horizontal shifts tested (first, stop, step), px of a 640 px tile
SEL_SEP_PX = 20                # the second best shift must lie farther than this from the best
SEL_MIN_OVERLAP_PX = 400       # fewer finite pixels in common and the ZNCC is not computed
SEL_SNAP = 0.25                # a shift is a rung when (b - |b_ref|) / p lies within this of an integer
SEL_MIN_M = 2                  # a row votes only when its two rungs differ by at least this many rungs
SEL_MIN_VOTES = 5              # votes needed on EACH side for a class (M, r)
SEL_J = (-2, 12)               # rungs listed, first and last (the stage 2 ladder)
SEL_OFFSET_MAX = 3             # largest rung offset tried between the two sides' ladders
SEL_OFFSET_MIN_PAIRS = 4       # ladders overlapping on fewer rungs than this are not compared
SEL_OFFSET_NO_MATCH = 9.0      # misfit assigned to an offset with too few overlapping rungs
SEL_MOVING = (11, 12, 13, 14, 15, 16, 17, 18)   # class labels masked from the main tile (moving objects)
SEL_FOOT_COVER = 0.10          # foot row = last row where ``central`` covers at least this share of the columns
SEL_FOOT_FALLBACK_ROW = 600    # foot row when no row reaches SEL_FOOT_COVER (printed as a fallback)
SEL_HEADING_TOL_DEG = 0.01     # a manifest entry matches a run tile only if its heading equals the tile name's ``_h<heading>``
SEL_MIN_TILE_BYTES = 12000     # a turned tile smaller than this is the Static API "no imagery" placeholder (8837 bytes)
# Storey height plausible at a rung, m: 5 to 95 % of height over level count in the IGN BD TOPO building layer on
# 787 Paris points (a finding of the thesis), the range quoted in the module docstring.
STOREY_PRIOR_M = (2.38, 4.15)


def state_of(hits):
    """``hits`` the factors with a period; returns the state of the module docstring."""
    if any(CONFIRM_F[0] <= f <= CONFIRM_F[1] for f in hits):
        return "confirmed"
    if any(f < SUSPECT_F_MAX for f in hits):
        return "suspect"
    return "not_confirmed"


def check(case_dir, axis_half_m=reader.AXIS_HALF_M, turned=None):
    """The plane check of one case folder written by ``orthophoto.product.save``.

    A ``suspect`` result also carries ``alias_ladder`` (``alias_ladder_of``). ``turned`` (a manifest of turned
    neighbour tiles) adds ``rung_selection`` to the result, and only when ``RUNG_SELECTOR`` is True and the state is ``suspect``; with the switch off, without ``turned`` or for any other
    state the result is unchanged."""
    frame = _frame(case_dir)
    if frame is None:
        return dict(state="no_product", factors=[], pitch_m={}, axis_half_m=axis_half_m)
    ppm, args = frame
    hits = {}
    for f in FACTORS:
        r = reader.read(*args[:3], ppm / f, *args[3:], axis_half_m=axis_half_m)
        if r.get("pitch_m") is not None:
            hits[f] = r["pitch_m"]
    out = dict(state=state_of(hits), factors=sorted(hits), pitch_m={str(f): p for f, p in hits.items()},
               axis_half_m=axis_half_m)
    if out["state"] == "suspect":
        out["alias_ladder"] = alias_ladder_of(case_dir, ppm)
    if RUNG_SELECTOR and turned is not None and out["state"] == "suspect":
        out["rung_selection"] = select_rung(case_dir, turned, hits, ppm)
    return out


def forced_planes_of(result):
    """What ``run --rung-selection`` feeds to the composition: the rungs the selector chose for a ``suspect`` product.

    ``result`` is a ``plane_check.json`` (``check``'s dict). Returns ``None`` unless ``RUNG_SELECTOR`` is on, the state is
    ``suspect`` and ``rung_selection`` has at least one side with a ``selected`` rung other than 0 (0 is the run's own
    plane; an abstaining side has ``selected`` ``None``). Otherwise ``dict(p_px, sides={role: dict(rung, ds_m, b_ref)})``,
    ``ds_m`` and ``b_ref`` those of the registration the selection was made on, which ``register.force_station`` checks
    against the run it is applied to; ``p_px`` (the bay period in pixels) is the same on every side, the first
    selected side's is taken."""
    if not RUNG_SELECTOR or result.get("state") != "suspect":
        return None
    sides = {r: s for r, s in ((result.get("rung_selection") or {}).get("sides") or {}).items()
             if s.get("selected") not in (None, 0)}
    if not sides:
        return None
    first = next(iter(sides.values()))
    return dict(p_px=first["p_px"], sides={r: dict(rung=s["selected"], ds_m=s["ds_m"], b_ref=s["b_ref"]) for r, s in sides.items()})


def alias_ladder(d_m, ds_m, bay_m, k_max=LADDER_K_MAX):
    """Candidate wall depths of a plane locked ``k`` bays off: ``Z(k) = d / (1 + k P / ds)``.

    Derivation: the run's shift ``b = F ds / d`` is the true shift less ``k`` bays, ``b = F ds / Z - k p``, and the bay
    measured at the composed scale is ``P = p d / F`` (m); solving for ``Z`` gives the line above. ``k = 0`` is the
    run's own plane, kept because a suspect product can have its plane right;
    a wall farther than ``d`` is not on the ladder. Checked on the two products with a
    known distance composed at an alias: one with a control at 9.3 m on rung k 2 at 9.2 m, one with a control at
    6.4 m on rung k 5 at 6.55 m. Nothing here says which rung is the wall: neighbouring rungs are 15 to 46 % apart, and the storey
    prior (2.38 to 4.15 m) admits several of them."""
    return [round(d_m / (1.0 + k * bay_m / ds_m), 2) for k in range(k_max + 1)]


def bay_period_m(gray, ppm):
    """Strongest horizontal period (m at the composed scale) of a facade band and its autocorrelation, or None.

    The column profile of horizontal gradient energy, detrended over ``BAY_DETREND_PX``, is autocorrelated; lags from
    ``BAY_LAG_M`` are searched and the highest local peak above ``BAY_MIN_R`` wins. It can be a
    multiple or half of the bay; with half, every rung of the true period is still listed, among twice as many."""
    import numpy as np
    prof = np.abs(np.diff(gray.astype(float), axis=1)).mean(axis=0)
    prof = prof - np.convolve(prof, np.ones(BAY_DETREND_PX) / BAY_DETREND_PX, mode="same")
    n = len(prof)
    ac = np.correlate(prof, prof, mode="full")[n - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = int(BAY_LAG_M[0] * ppm), min(n // 2, int(BAY_LAG_M[1] * ppm))
    peaks = [l for l in range(lo + 1, hi - 1) if ac[l] > ac[l - 1] and ac[l] >= ac[l + 1] and ac[l] > BAY_MIN_R]
    if not peaks:
        return None
    best = max(peaks, key=lambda l: ac[l])
    return round(best / ppm, 3), round(float(ac[best]), 3)


def alias_ladder_of(case_dir, ppm):
    """The alias ladder of a composed case: bay period, station step, and the candidate depths; ``None`` fields when a
    quantity cannot be read (no period, no side station)."""
    import cv2
    out = Path(case_dir)
    rec = json.loads((out / "run_record.json").read_text(encoding="utf-8"))
    d_m = rec.get("grade", {}).get("d_img_m")
    steps = []
    dec = out / "decisions.jsonl"
    if dec.exists():
        for line in dec.read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            if o.get("step") in ("plus_t", "minus_t") and o.get("score") is not None:
                steps.append(abs(float(o["score"])))
    ds_m = round(sum(steps) / len(steps), 2) if steps else None
    gray = cv2.imread(str(out / "orthophoto.png"), cv2.IMREAD_GRAYSCALE)
    top, foot = int(rec["cornice_row"]), int(rec["grade"]["band_rows_local"][1])
    c0, c1 = (int(v) for v in rec["facade_cols"])
    bay = bay_period_m(gray[top:foot, c0:c1], ppm) if gray is not None else None
    res = dict(d_run_m=d_m, ds_m=ds_m, bay_m=bay[0] if bay else None, bay_r=bay[1] if bay else None, depths_m=None)
    if d_m and ds_m and bay:
        res["depths_m"] = alias_ladder(float(d_m), ds_m, bay[0])
    return res


def sel_canvas(base, turned, theta_deg):
    """Neighbour view at the base heading, columns ``-W .. 2W``; NaN where neither tile sees.

    ``turned`` is the neighbour's tile looked at ``theta_deg`` away from the base heading; it is remapped by a pure
    rotation about the vertical axis (a ray ``(x, y, 1)`` of the canvas is ``x_t = x cos t - sin t``,
    ``z_t = x sin t + cos t`` in the turned camera: no depth is needed). The base tile always fills the middle columns."""
    import cv2
    import numpy as np
    F, W = SEL_F_PX, SEL_W_PX
    us, vs = np.meshgrid(np.arange(-W, 2 * W, dtype=float), np.arange(W, dtype=float))
    x, y = (us - W / 2) / F, (vs - W / 2) / F
    t = np.radians(theta_deg)
    xt, zt = x * np.cos(t) - np.sin(t), x * np.sin(t) + np.cos(t)
    ut = W / 2 + F * xt / np.where(zt > 0, zt, np.nan)
    vt = W / 2 + F * y / np.where(zt > 0, zt, np.nan)
    ok = (zt > 0) & (ut >= 0) & (ut <= W - 1) & (vt >= 0) & (vt <= W - 1)
    out = cv2.remap(turned, np.nan_to_num(ut).astype(np.float32), np.nan_to_num(vt).astype(np.float32),
                    cv2.INTER_LINEAR)
    out = np.where(ok, out, np.nan)
    out[:, W:2 * W] = base
    return out


def sel_mzncc(a, b):
    """Masked zero-mean normalised cross-correlation of two equal arrays (NaN pixels ignored): ``(score, n)``, the
    score rounded to 3 decimals, NaN when fewer than ``SEL_MIN_OVERLAP_PX`` pixels are finite in both."""
    import numpy as np
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < SEL_MIN_OVERLAP_PX:
        return float("nan"), int(m.sum())
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return round(float((a * b).sum() / den), 3), int(m.sum())


def row_votes(main_img, cv, b_ref, p, c, foot):
    """Stage 1 of the selector: per row strip, the two best shifts of the main tile against the neighbour canvas.

    Strips of ``SEL_STRIP`` rows every ``SEL_ROW_STEP`` rows from ``SEL_ROW_START`` to the foot row; each shift of
    ``SEL_SHIFT_PX`` is scored by masked ZNCC; the best and the second best (more than ``SEL_SEP_PX`` apart) are snapped
    to rungs ``j = (b - |b_ref|) / p`` when within ``SEL_SNAP`` of an integer. A strip whose two rungs differ by
    ``M >= SEL_MIN_M`` votes for the class ``(M, j mod M)``. Returns ``(votes, rows)``, ``votes`` a Counter of
    ``(M, r)`` and ``rows`` the ``(centre row, rungs)`` of every strip.

    The strip is clipped to the canvas at both ends: a vertical offset ``c`` can push the strip
    past the canvas foot, where the slice is empty, or above row 0, where a negative start would wrap silently in
    numpy; strips left with fewer than ``SEL_MIN_STRIP_ROWS`` rows are skipped."""
    import numpy as np
    from collections import Counter
    W = SEL_W_PX
    half = SEL_STRIP // 2
    sg = int(np.sign(b_ref))
    votes, rows = Counter(), []
    for v in range(SEL_ROW_START, foot - half, SEL_ROW_STEP):
        r0, r1 = max(v - half, -c, 0), min(v + half + 1, cv.shape[0] - c, main_img.shape[0])
        if r1 - r0 < SEL_MIN_STRIP_ROWS:
            continue
        a = main_img[r0:r1]
        best = []
        for b in range(*SEL_SHIFT_PX):
            if W + sg * b < 0 or 2 * W + sg * b > 3 * W:
                continue
            s, n = sel_mzncc(a, cv[r0 + c:r1 + c, W + sg * b:2 * W + sg * b])
            best.append((s if s == s else -2, b))
        best.sort(reverse=True)
        if best[0][0] == -2:
            continue
        b1 = best[0]
        b2 = next((x for x in best if abs(x[1] - b1[1]) > SEL_SEP_PX), None)
        js = []
        for x in (b1, b2):
            if x is None:
                continue
            j = (x[1] - abs(b_ref)) / p
            if abs(j - round(j)) <= SEL_SNAP:
                js.append(int(round(j)))
        rows.append((v, js))
        if len(js) == 2 and abs(js[0] - js[1]) >= SEL_MIN_M:
            M = abs(js[0] - js[1])
            votes[(M, js[0] % M)] += 1
    return votes, rows


def bracketed(j, M, rungs, b_abs=None, p=None):
    """Correction of the single survivor rule: a single stage 2 survivor ``j`` is selectable only if its class neighbours ``j - M`` and
    ``j + M`` are both rungs of the tested ladder, i.e. both were tested and rejected. A survivor at the end of a
    truncated ladder is unique only because the rungs beyond it were never tested. A neighbour ``k`` whose shift
    ``|b_ref| + k p`` (``b_abs + k p``) is not positive is excluded by physics (no finite depth), so it counts as tested."""
    def tested(k):
        return k in rungs or (b_abs is not None and b_abs + k * p <= 0)
    return tested(j - M) and tested(j + M)


def _sel_bay_m(case_dir, ppm):
    """Bay period (m at the composed scale) of a composed case as ``alias_ladder_of`` measures it, or None when the
    record holds no facade band, ``orthophoto.png`` cannot be read, or no period reaches ``BAY_MIN_R``. A missing band
    prints a fallback alert."""
    import cv2
    out = Path(case_dir)
    rec = json.loads((out / "run_record.json").read_text(encoding="utf-8"))
    if rec.get("cornice_row") is None or rec.get("facade_cols") is None:
        print("[FALLBACK ALERT] plane_check.select_rung: %s has no facade band in run_record.json, no bay period"
              % out)
        return None
    gray = cv2.imread(str(out / "orthophoto.png"), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    top, foot = int(rec["cornice_row"]), int(rec["grade"]["band_rows_local"][1])
    c0, c1 = (int(v) for v in rec["facade_cols"])
    bay = bay_period_m(gray[top:foot, c0:c1], ppm)
    return bay[0] if bay else None


def select_rung(case_dir, turned, hits, ppm=None):
    """Two stage rung selector for an alias suspect: which rung of the alias ladder is the wall.

    ``hits`` is the plane check's own ``factor -> pitch_m`` (the storey answers ``(f, H)``); ``turned`` is the manifest
    of turned neighbour tiles, a list of ``{pano, role, file, heading, turned}``, matched to the run's tiles by role
    and panorama id (the id is in the tile file name). Per side (``minus_t``, ``plus_t``):

    * stage 1, the class: ``row_votes`` of the main tile (moving labels masked) against the canvas of the neighbour's
      base tile and its turned tile; the class ``(M, r)`` needs ``SEL_MIN_VOTES`` votes on both sides after aligning
      the two ladders by the rung offset ``o`` (``Z_A(j) ~ Z_B(j + o)``); otherwise every rung (M = 1);
    * stage 2, the rung: the rungs of the class, ``Z_j = F |ds| / (|b_ref| + j p)``, survive when some storey answer
      ``(f, H)`` gives ``H Z_j / (f d_run)`` inside ``STOREY_PRIOR_M``; exactly one survivor that is also
      ``bracketed`` is selected, anything else abstains.

    A side whose turned tile is under ``SEL_MIN_TILE_BYTES`` (the Static API placeholder) or missing is skipped.
    Returns a JSON-ready dict: ``class``, ``side_offset``, ``bay_m``, ``d_run_m`` and per side ``ladder``,
    ``votes``, ``class_rungs``, ``survivors``, ``bracketed``, ``selected``, ``verdict``."""
    import cv2
    import numpy as np
    F, W = SEL_F_PX, SEL_W_PX
    case_dir = Path(case_dir)
    rec = json.loads((case_dir / "run_record.json").read_text(encoding="utf-8"))
    comp = rec.get("composition") or {}
    d_raw = (rec.get("grade") or {}).get("d_img_m")
    out = {"d_run_m": d_raw, "bay_m": None, "sides": {}}
    t = comp.get("tiles90")
    reason = None
    if not comp:
        reason = "no composition in run_record.json"
    elif not t or "main" not in t:
        reason = "no composition.tiles90 (older record format)"
    elif not (comp.get("registration") or {}).get("sides"):
        reason = "no composition.registration.sides"
    elif not d_raw:
        reason = "d_img_m is %r" % (d_raw,)
    if reason:
        print("[FALLBACK ALERT] plane_check.select_rung: %s: %s, selector abstains" % (case_dir, reason))
        out["verdict"] = "ABSTAIN (%s)" % reason
        return out
    d_run = float(d_raw)
    if ppm is None:
        ppm = float(np.load(case_dir / "product.npz", allow_pickle=False)["ppm"])
    bay = _sel_bay_m(case_dir, ppm)
    out["bay_m"] = bay
    if bay is None:
        out["verdict"] = "ABSTAIN (no bay period, no ladder)"
        return out
    p = bay * F / d_run
    def rd(path):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return None if img is None else img.astype(float)

    def abstain(why):
        print("[FALLBACK ALERT] plane_check.select_rung: %s: %s, selector abstains" % (case_dir, why))
        out["verdict"] = "ABSTAIN (%s)" % why
        return out

    main_img = rd(Path(t["main"]["folder"]) / t["main"]["files"][0])
    if main_img is None:
        return abstain("main tile image not readable")
    stem = Path(t["main"]["files"][0]).stem + ".npz"
    cache = [d / "cache" / stem for d in (case_dir.parent, case_dir.parent.parent) if (d / "cache" / stem).exists()]
    if not cache:
        print("[FALLBACK ALERT] plane_check.select_rung: no cache/%s beside or above %s, selector abstains"
              % (stem, case_dir))
        out["verdict"] = "ABSTAIN (no cache of the main tile)"
        return out
    z = np.load(cache[0], allow_pickle=False)
    cover = z["central"].mean(axis=1)
    if (cover >= SEL_FOOT_COVER).any():
        foot = int(np.max(np.nonzero(cover >= SEL_FOOT_COVER)[0]))
    else:
        foot = SEL_FOOT_FALLBACK_ROW
        print("[FALLBACK ALERT] plane_check.select_rung: no row of `central` covers %.0f %% of the columns, foot row %d"
              % (100 * SEL_FOOT_COVER, foot))
    if z["labels"].shape != main_img.shape:
        return abstain("labels shape %s differs from tile shape %s" % (z["labels"].shape, main_img.shape))
    main_img = np.where(np.isin(z["labels"], SEL_MOVING), np.nan, main_img)
    answers = sorted(hits.items())
    side_votes = {}
    for role in ("minus_t", "plus_t"):
        side = comp["registration"]["sides"].get(role)
        if not side or not side.get("used") or role not in t:
            continue
        tile_name = t[role]["files"][0]
        hd = re.search(r"_h(-?\d+(?:\.\d+)?)_p", tile_name)
        m = [e for e in turned if e["role"] == role and e["pano"] and e["pano"] in tile_name
             and hd is not None and abs(float(e["heading"]) - float(hd.group(1))) <= SEL_HEADING_TOL_DEG]
        if len(m) > 1:
            print("[FALLBACK ALERT] plane_check.select_rung: %d turned tiles match %s of %s, side skipped"
                  % (len(m), role, case_dir))
        if len(m) != 1 or not Path(m[0]["file"]).exists() or Path(m[0]["file"]).stat().st_size < SEL_MIN_TILE_BYTES:
            continue
        fit = side[side["used"]]
        ds, b_ref, c = side["ds_m"], fit["b"], int(round(fit["c"]))
        theta = ((m[0]["turned"] - m[0]["heading"] + 180) % 360) - 180
        base_img, turned_img = rd(Path(t[role]["folder"]) / tile_name), rd(m[0]["file"])
        if base_img is None or turned_img is None:
            print("[FALLBACK ALERT] plane_check.select_rung: %s of %s has an unreadable tile image, side skipped"
                  % (role, case_dir))
            continue
        cv = sel_canvas(base_img, turned_img, theta)
        votes, rows = row_votes(main_img, cv, b_ref, p, c, foot)
        side_votes[role] = votes
        ladder = {j: F * abs(ds) / (abs(b_ref) + j * p)
                  for j in range(SEL_J[0], SEL_J[1] + 1) if abs(b_ref) + j * p > 0}
        out["sides"][role] = {"ds_m": ds, "b_ref": b_ref, "p_px": round(p, 1), "foot_row": foot,
                              "votes": {"M%d r%d" % k: n for k, n in votes.most_common(6)},
                              "ladder": {j: round(zz, 2) for j, zz in ladder.items()}}
    sides = list(out["sides"])
    cls = None
    cls_by_side = None
    if len(sides) == 2:
        A, B = out["sides"][sides[0]]["ladder"], out["sides"][sides[1]]["ladder"]

        def mis(o):
            pairs = [(A[j], B[j + o]) for j in A if j + o in B]
            return (np.mean([abs(np.log(x / y)) for x, y in pairs]) if len(pairs) >= SEL_OFFSET_MIN_PAIRS
                    else SEL_OFFSET_NO_MATCH)
        o = min(range(-SEL_OFFSET_MAX, SEL_OFFSET_MAX + 1), key=mis)
        out["side_offset"] = o
        common = [k for k in side_votes[sides[0]] if side_votes[sides[0]][k] >= SEL_MIN_VOTES
                  and side_votes[sides[1]].get((k[0], (k[1] + o) % k[0]), 0) >= SEL_MIN_VOTES]
        if common:
            k = max(common, key=lambda k: min(side_votes[sides[0]][k], side_votes[sides[1]][(k[0], (k[1] + o) % k[0])]))
            if len(common) > 1:
                out["class_note"] = "several classes reached %d votes on both sides: %s" % (SEL_MIN_VOTES, common)
            cls = k
            cls_by_side = {sides[0]: k, sides[1]: (k[0], (k[1] + o) % k[0])}
    out["class"] = "M%d r%d" % cls if cls else "all (M 1)"
    for role in sides:
        s = out["sides"][role]
        kc = cls_by_side[role] if cls_by_side else None
        js = [j for j in s["ladder"] if (kc is None or j % kc[0] == kc[1])]
        surv = []
        for j in js:
            fj = s["ladder"][j] / d_run
            if any(STOREY_PRIOR_M[0] <= H * fj / f <= STOREY_PRIOR_M[1] for f, H in answers):
                surv.append(j)
        s["class_rungs"] = js
        s["survivors"] = surv
        M = kc[0] if kc else 1
        ok = len(surv) == 1 and bracketed(surv[0], M, s["ladder"], abs(s["b_ref"]), p)
        s["bracketed"] = None if len(surv) != 1 else ok
        s["selected"] = surv[0] if ok else None
        s["verdict"] = ("rung %d (%.2f m)" % (surv[0], s["ladder"][surv[0]])) if ok else (
            "ABSTAIN (single survivor %d not bracketed)" % surv[0] if len(surv) == 1 else "ABSTAIN")
    return out


def _frame(case_dir):
    """``(ppm, arguments of reader.read without ppm)`` built as ``reader.read_product`` builds them; None when the
    case was not composed."""
    import cv2
    import numpy as np
    out = Path(case_dir)
    rec = json.loads((out / "run_record.json").read_text(encoding="utf-8"))
    if rec.get("status") != "OK" or not rec.get("image"):
        return None
    z = np.load(out / "product.npz", allow_pickle=False)
    image = cv2.imread(str(out / "orthophoto.png"), cv2.IMREAD_COLOR)
    top, bottom = (int(v) for v in z["crop_rows"])
    c0, c1 = (int(v) for v in z["crop_cols"])
    x0, _, y0, _ = (int(v) for v in z["window"])
    foot = int(rec["grade"]["band_rows_local"][1])
    return float(z["ppm"]), (image, reader.measured_cells(z["class_map_image"]), z["building"][top:bottom, c0:c1],
                             x0 + c0, y0 + top, int(rec["cornice_row"]) - top, foot - top, rec["foot_source"])


def main(argv):
    """``python -m ofs3.storeys.plane_check <run dir> [--select-rung <turned manifest.json>]``: one line per case,
    ``plane_check.json`` in each case folder. ``RUNG_SELECTOR`` is on by default; ``--select-rung`` supplies the manifest of
    turned tiles, and ``rung_selection`` is then added to the file of every ``suspect`` case and of no other; the flag turns
    the switch on for the call even when ``RUNG_SELECTOR`` is False. Without the flag the output carries no
    ``rung_selection``. With the flag, a case whose check raises is reported with a fallback alert and skipped; without
    it the exception propagates. The switch is saved and restored around the call."""
    global RUNG_SELECTOR
    turned = None
    if len(argv) == 3 and argv[1] == "--select-rung":
        turned = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        argv = argv[:1]
    if len(argv) != 1:
        print("usage: python -m ofs3.storeys.plane_check <run dir> [--select-rung <turned manifest.json>]")
        return 2
    switch = RUNG_SELECTOR
    RUNG_SELECTOR = RUNG_SELECTOR or turned is not None
    try:
        for rec in sorted(Path(argv[0]).rglob("run_record.json")):
            try:
                res = check(rec.parent, turned=turned)
            except Exception as exc:
                if turned is None:
                    raise
                print("[FALLBACK ALERT] plane_check: %s failed with the selector on (%s: %s), case skipped"
                      % (rec.parent, type(exc).__name__, exc))
                continue
            (rec.parent / "plane_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            print("%s %s %s" % (rec.parent.name, res["state"], " ".join("%g" % f for f in res["factors"])))
    finally:
        RUNG_SELECTOR = switch
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
