"""Reliability grade of the composed facade: per band cell, per column and per facade, from the composition arrays only.

What it does
  Every band cell of the composed facade gets a class from the owner and tier maps of the composition (``owner``):

    R1 measured              tier 1 (the owner station is clear in the dilated occluder mask) and the owner registered
                             directly on the wall (main, or a WALL fit not chained with at least ``INLIERS_MIN`` inliers);
    R2 measured with caveat  tier 2 (a halo cell: clear in raw labels, inside every dilated mask or moved inside main's), or the owner is a
                             station registered through a chain or with fewer than ``INLIERS_MIN`` inliers;
    R3 masked                tier 3 (every station that sees the cell shows an occluder), tier 4 (a vehicle or person
                             kept, hatched), or the owner's registration failed (class NONE);
    R0 no pixel              no station covers the cell.

  Per facade the shares of the classes over the band cells, the bottom "base run" excluded (below), give the untrusted
  share ``u = R0 + R3`` and the pixel reliability grade: PA if ``u <= U_A`` and ``R2 <= R2_A``, PB if ``u <= U_B``, PC
  if ``u <= U_C``, PD otherwise. The null is the main station alone on the same cells (R0 where main does not cover,
  R3 on main's own occluders, R1 the rest); the mosaic's grade must be at least main's (``null_holds``). Per column, a
  column whose untrusted share exceeds ``COL_UNTRUSTED`` is a column a reader must not trust; together with the facade
  columns of ``extent`` this is the statement "no building is framed here" or "it is framed but not measured".

  Base run: from the bottom band row upward, a cell is base when at least one station is valid there and every valid
  station labels it road, sidewalk, wall, fence or terrain; the run stops at the first non base cell and at
  ``BASE_MAX_M`` above the wall base. A fence in front of the base hides the wall for every station and is not a defect
  of the mosaic, so those cells leave the denominator; their share is reported, never hidden.

  The coverage report per column (``station_count``) counts the stations valid on at least ``COVER_COL`` of the band
  rows, and reports (does not reclass) the R1 cells that exactly one non main station sees.

Inputs
  The composition arrays (``owner``, ``tier``, ``labels``, ``valid``, ``names``), the registration record of each
  station (its class and inliers), the pixel density ``ppm``, the band rows and the facade columns of ``extent``, and the
  occluder class ids of the owner module (passed in: the occluder set is the owner module's choice, not this one's).
  ``record`` reads the band rows from the composition record it is given; in the earlier composition they came from the
  cadastre (``band_rows_px``); the tests paint their own records.

Sources
  Cityscapes classes and train ids: Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding",
  CVPR 2016 (imported from ``ofs3.segmentation.labels``). The three state per pixel statement "measured,
  interpolated, never seen" that this rule extends to several stations is our own definition (set out in the accompanying
  thesis), not an external standard.

Choices that are ours, not sourced
  ``INLIERS_MIN = 20``; ``U_A = 0.05``, ``R2_A = 0.15``, ``U_B = 0.15``, ``U_C = 0.35``; ``COL_UNTRUSTED = 0.5``;
  ``BASE_CLASSES``, ``BASE_MAX_M = 3.0``, ``COVER_COL = 0.5``. The grade thresholds are module constants and can be changed.
  The letters carry a P: they grade pixels, not the value grades A to D of the accompanying thesis.

What it refuses to claim
  R1 means "seen clear by a registered station", not "geometrically correct": the grade has no term for the loss of
  resolution per row above 45 degrees that ``canvas`` computes. The grade reads the owner it is given; it is
  the caller's statement which vehicle rule built that owner.

References
----------
Cordts, M., et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.
"""
from __future__ import annotations

import numpy as np

from ofs3.segmentation.labels import CITYSCAPES_LABELS

IDS = {n: i for i, n in enumerate(CITYSCAPES_LABELS)}

# Tier codes of the owner module's tier map: the contract this module reads (owner module).
TIER_CLEAR = 1                  # nearest valid station clear in the dilated occluder mask
TIER_HALO = 2                   # clear in the raw labels, inside every dilated mask; on a cell moved to the main, inside the main's
TIER_UNSEEN = 3                 # every station that sees the cell shows an occluder
TIER_VP_KEPT = 4                # vehicle or person kept under the keep rule, hatched

INLIERS_MIN = 20                # a direct registration needs at least this many inliers (ours)
U_A, R2_A = 0.05, 0.15          # grade PA: untrusted share and R2 share at most these (ours)
U_B = 0.15                      # grade PB: untrusted share at most this (ours)
U_C = 0.35                      # grade PC: untrusted share at most this (ours)
COL_UNTRUSTED = 0.5             # a column a reader must not trust: untrusted share above this (ours)
BASE_CLASSES = ("road", "sidewalk", "wall", "fence", "terrain")    # classes a base run may carry (ours)
BASE_IDS = np.array([IDS[n] for n in BASE_CLASSES])
BASE_MAX_M = 3.0                # a base run never reaches higher than this above the wall base, m (ours)
COVER_COL = 0.5                 # a station covers a column when valid on this share of the band rows (ours)
CLASS_NAMES = {0: "R0 no pixel", 1: "R1 measured", 2: "R2 measured with caveat", 3: "R3 masked"}
ORDER = {"PA": 0, "PB": 1, "PC": 2, "PD": 3}


def station_quality(names, registration):
    """Per station name: ``"direct"`` (main, or a WALL class not chained with at least ``INLIERS_MIN`` inliers),
    ``"weak"`` (WALL chained, or fewer inliers) or ``"none"`` (any other class, or no registration record)."""
    q = {}
    for n in names:
        if n == "main":
            q[n] = "direct"
            continue
        r = registration.get(n, {})
        cls = str(r.get("cls", "NONE"))
        inl = r.get("inliers") or 0
        if not cls.startswith("WALL"):
            q[n] = "none"
        elif "chained" in cls or inl < INLIERS_MIN:
            q[n] = "weak"
        else:
            q[n] = "direct"
    return q


def classify(owner, tier, quality_by_k):
    """Class map R (int8) from the owner and tier maps; ``quality_by_k[k]`` in {'direct', 'weak', 'none'}.

    Precedence, last assignment wins: R1 everywhere, R0 where no owner, R2 on halo cells or weak owners, R3 on tiers 3
    and 4 and on unregistered owners."""
    R = np.ones(owner.shape, np.int8)
    R[owner < 0] = 0
    weak = np.zeros(owner.shape, bool)
    none = np.zeros(owner.shape, bool)
    for k, q in quality_by_k.items():
        if q == "weak":
            weak |= owner == k
        elif q == "none":
            none |= owner == k
    R[(owner >= 0) & ((tier == TIER_HALO) | weak)] = 2
    R[(owner >= 0) & ((tier == TIER_UNSEEN) | (tier == TIER_VP_KEPT) | none)] = 3
    return R


def shares_of(R):
    """Shares of the classes over every cell of ``R``."""
    n = R.size
    return {"R%d" % c: round(float((R == c).sum() / n), 4) for c in (0, 1, 2, 3)}


def grade_of(sh):
    """``(grade, u)`` from the shares: PA, PB, PC or PD by the thresholds of the module docstring."""
    u = sh["R0"] + sh["R3"]
    if u <= U_A and sh["R2"] <= R2_A:
        return "PA", round(u, 4)
    if u <= U_B:
        return "PB", round(u, 4)
    if u <= U_C:
        return "PC", round(u, 4)
    return "PD", round(u, 4)


def main_alone(valid_main, occ_main):
    """The null: the main station alone (R0 not covered, R3 its own occluder, R1 the rest)."""
    R = np.ones(valid_main.shape, np.int8)
    R[~valid_main] = 0
    R[valid_main & occ_main] = 3
    return R


def base_mask(labels, valid, ppm):
    """The base run per column: bool ``(rows, cols)`` of the cells that leave the denominator, and the run height per
    column in rows. ``labels`` and ``valid`` are ``(n_stations, rows, cols)`` cut to the band rows and the facade
    columns, the bottom row last; the run is capped at ``round(BASE_MAX_M * ppm)`` rows."""
    is_base = np.isin(labels, BASE_IDS) & valid
    all_base = valid.any(0) & (is_base | ~valid).all(0)
    M = np.flip(np.cumprod(np.flip(all_base, 0), 0), 0).astype(bool)
    cap = int(round(BASE_MAX_M * ppm))
    if cap < M.shape[0]:
        M[: M.shape[0] - cap] = False
    return M, M.sum(0)


def station_count(valid, R, k_main, prof):
    """Coverage report: per column the number of stations valid on at least ``COVER_COL`` of the band rows; its
    histogram, the share of one station columns, the share of band cells classed R1 that exactly one non main station
    sees (reported, not reclassed), the untrusted column share on the columns main covers, main's covered share.
    ``prof`` is the column profile of ``evaluate``. Returns ``(report, stations per column)``."""
    nst_col = (valid.mean(1) >= COVER_COL).sum(0)
    n_valid = valid.sum(0)
    one_nonmain = (n_valid == 1) & ~valid[k_main] & (R == 1)
    main_cov = valid[k_main].mean(0) >= COVER_COL
    unt_col = prof[0] + prof[3]
    vals, counts = np.unique(nst_col, return_counts=True)
    return dict(n_stations_hist={int(v): int(c) for v, c in zip(vals, counts)},
                one_station_cols_share=round(float((nst_col == 1).mean()), 4),
                one_station_nonmain_share=round(float(one_nonmain.sum() / R.size), 4),
                columns_untrusted_share_main_covered=(round(float((unt_col[main_cov] > COL_UNTRUSTED).mean()), 4)
                                                      if main_cov.any() else None),
                main_covered_cols_share=round(float(main_cov.mean()), 4)), nst_col


def column_profile(R, keep=None):
    """Shares of classes R0 to R3 per column over the kept band rows: dict class -> (W,) array (a column with no kept
    row reads 0 in every class)."""
    if keep is None:
        n = R.shape[0]
        return {c: (R == c).sum(axis=0) / n for c in (0, 1, 2, 3)}
    n = np.maximum(keep.sum(axis=0), 1)
    return {c: ((R == c) & keep).sum(axis=0) / n for c in (0, 1, 2, 3)}


def evaluate(owner, tier, valid, occ, names, registration, exclude=None):
    """The rule on one region (arrays already cut to the band rows and the facade columns): ``(result, R, profile)``.
    ``exclude`` (bool, the shape of ``owner``) marks the cells that leave the denominator; ``None`` = every cell."""
    q = station_quality(names, registration)
    R = classify(owner, tier, {k: q[n] for k, n in enumerate(names)})
    keep = None if exclude is None else ~exclude
    sh = shares_of(R if keep is None else R[keep])
    g, u = grade_of(sh)
    k = names.index("main")
    Rm = main_alone(valid[k], occ[k])
    shm = shares_of(Rm if keep is None else Rm[keep])
    gm, um = grade_of(shm)
    prof = column_profile(R, keep)
    unt_col = prof[0] + prof[3]
    return dict(station_quality=q, shares=sh, untrusted=u, grade=g, main_alone=dict(shares=shm, untrusted=um, grade=gm),
                null_holds=ORDER[g] <= ORDER[gm], columns_untrusted_share=round(float((unt_col > COL_UNTRUSTED).mean()), 4),
                cells=int(R.size if keep is None else keep.sum()),
                cells_excluded=0 if keep is None else int(exclude.sum())), R, prof


def facade_columns(tag, facade):
    """The facade columns ``[c0, c1]`` of an ``extent`` record and its source string; ``None`` = all columns, with
    ``[FALLBACK ALERT]``: the caller has no record, or the record frames no column."""
    if facade is not None and facade["extent_cols"] is not None:
        return facade["extent_cols"], "facade_extent%s.json %s..%s m" % (tag, facade["extent_m"][0], facade["extent_m"][1])
    print("[FALLBACK ALERT] grade.facade_columns: no framed facade columns, the letter reads every column", flush=True)
    return None, "no facade record: all columns"


def residual_crowns(tag, crowns):
    """The crowns no station clears, named as the cause of R3; an empty list for tagged runs and for ``crowns=None``.
    Listed: merged crowns, crowns with ``f_union_pred < 1``, and crowns with no depth that are not merged (an ambiguous
    match or no evidence), each with its ``cause`` and, for an ambiguous one, the candidate counts per neighbour. The
    list is reported beside the grade; it changes no class and no grade."""
    if tag or crowns is None:
        return []
    out = []
    for cr in crowns:
        f = cr.get("f_union_pred")
        entry = dict(x_m=[cr["x_left_m"], cr["x_right_m"]], width_m=cr["width_m"], merged=bool(cr.get("merged")),
                     z_m=cr.get("z_m"), f_union_pred=f)
        if cr.get("merged"):
            entry["cause"] = "merged run: no z"
        elif f is not None and f < 1.0:
            entry["cause"] = "cleared in part: f_union_pred %.3f" % f
        elif cr.get("z_m") is None:
            amb = [(n, v.get("flag")) for n, v in cr.get("neighbours", {}).items()
                   if str(v.get("flag", "")).startswith("ambiguous")]
            entry["cause"] = ("%s (%s)" % (amb[0][1], ", ".join(n for n, _ in amb))) if amb else str(cr.get("z_source"))
            entry["candidates"] = {n: len(v.get("candidates") or []) for n, v in cr.get("neighbours", {}).items()}
        else:
            continue
        out.append(entry)
    return out


def record(rec, z, case, occ_ids, tag="", facade=None, crowns=None, owner_key="owner_oa", tier_key="tier_oa",
           alignment=None, foot_source=None):
    """The reliability record of one case: ``(record, xs, profile)``.

    ``rec`` the composition record (``px_per_m``, ``band_rows_px``, ``registration``, ``feet_m``, ``d_img_m``); ``z`` the
    composition arrays (``names`` with ``"main"`` first, ``x0``, ``y0``, ``labels``, ``valid``, and the owner and tier
    maps under ``owner_key`` and ``tier_key``); ``occ_ids`` the occluder class ids of the owner module; ``facade`` an
    ``extent`` record (``None`` = all columns); ``crowns`` a crown list or ``None``; ``alignment`` the output of
    ``align.alignment`` on the same composition or ``None``. The alignment is stored as its own field and never enters
    the letter (whether it enters, and with what threshold, is not decided; its 3 px threshold is ours, not sourced). ``None`` leaves the record exactly as in the earlier version.
    ``foot_source`` how the foot row was found, copied into the record as given."""
    names = [str(n) for n in z["names"]]
    assert names[0] == "main", names
    y0, x0 = int(z["y0"]), int(z["x0"])
    ppm = rec["px_per_m"]
    ye, yb = rec["band_rows_px"]
    r0, r1 = int(round(ye - y0)), int(round(yb - y0))
    W = z["labels"].shape[2]
    cols, cols_src = facade_columns(tag, facade)
    c0, c1 = (0, W - 1) if cols is None else (int(cols[0]), int(cols[1]))
    sl = slice(c0, c1 + 1)
    valid = z["valid"][:, r0:r1, sl]
    labels = z["labels"][:, r0:r1, sl]
    occ = np.isin(labels, occ_ids) & valid
    owner = z[owner_key][r0:r1, sl]
    tier = z[tier_key][r0:r1, sl]
    M, heights = base_mask(labels, valid, ppm)
    res, R, prof = evaluate(owner, tier, valid, occ, names, rec["registration"], exclude=M)
    cov, nst_col = station_count(valid, R, names.index("main"), prof)
    res.update(cov)
    xs = (np.arange(c0, c1 + 1) + x0) / ppm
    feet = {n: rec["feet_m"][n] for n in names if n in rec["feet_m"]}
    cols_with = np.where(heights > 0)[0]
    base = dict(base_cells=int(M.sum()), base_share=round(float(M.mean()), 4),
                base_h_max_m=round(float(heights.max() / ppm), 2),
                base_cols_m=(None if cols_with.size == 0
                             else [round(float(xs[cols_with.min()]), 1), round(float(xs[cols_with.max()]), 1)]),
                base_labels={n: int(((labels == IDS[n]) & valid & M[None]).sum()) for n in BASE_CLASSES},
                base_rule="base run per column from the bottom band row: every valid station labels the cell %s, "
                          "capped at %.1f m (%d rows)" % ("/".join(BASE_CLASSES), BASE_MAX_M, int(round(BASE_MAX_M * ppm))))
    out = dict(case=case, tag=tag, stations=names, feet_m=feet, d_img_m=rec["d_img_m"], px_per_m=ppm,
               band_rows_local=[r0, r1], facade_cols=[c0, c1], facade_m=[round(float(xs[0]), 2), round(float(xs[-1]), 2)],
               facade_source=cols_src, residual_crowns=residual_crowns(tag, crowns), foot_source=foot_source, **base, **res)
    if alignment is not None:
        out["alignment"] = alignment
    return out, xs, prof
