"""Station ownership on the wall plane: which station shows each cell of the orthophoto window, and with which confidence.

What it does
  Every station window comes out of ``warp`` in the main station's frame, with its validity mask and the per-station
  semantic labels (19 Cityscapes classes). This module decides, cell by cell, the station whose pixel is shown (the
  ``owner``), and records why (the ``tier``):

  A1  nearest foot: per column the station whose foot (the main frame column its optical axis maps to) is nearest and
      whose window is valid at the cell. Seams fall at the midpoints of adjacent feet. This is the
      data term of the
      photomontage of Agarwala, Agrawala, Cohen, Salesin and Szeliski ("Photographing Long Scenes with Multi-Viewpoint
      Panoramas", ACM Transactions on Graphics 25(3), 2006) collapsed to the nearest camera.
  B1  visibility classes per cell: no station pixel, the owner's pixel is clear, the owner's pixel is an occluder but
      another station is clear (recoverable), every station that sees the cell shows an occluder.
  C1  occluder aware owner: the nearest foot among the stations that are valid AND clear at the cell, in three tiers:
      tier 1 clear in the dilated occluder mask, tier 2 clear in the raw labels only, tier 3 no clear station (the
      nearest valid pixel). The fill from the station that sees the surface follows Amhar, Jansa and Ries ("The
      Generation of True Orthophotos Using a 3D Building Model in Conjunction With a Conventional DTM", International
      Archives of Photogrammetry and Remote Sensing 32(4), 1998).
  C2  the margin ``m`` dilates every occluder mask by a ``(2m + 1)`` square before the choice, so the mixed halo at the
      edge of a crown is taken from the clear station too.
  V1  ``vehicle_rule="keep"``: a cell that rule C1 would move away from its nearest valid station, where that station
      labels a vehicle or a person inside the margin, keeps that station (tier 4) and is hatched: no vehicle or person
      changes perspective.
  The display rule ``tier3_display`` masks every tier 4 cell and, under the default ``mask_classes="all"``, every tier 3 cell
  (under ``"vehicles_people"`` only the tier 3 cells whose owner label is a vehicle or a person): by default nothing is
  reprojected where every valid station labels an occluder, or where a vehicle or a person stands in the nearest view.

Inputs
  ``labels`` (K, H, W) Cityscapes ids, ``valid`` (K, H, W) bool, ``feet`` (K,) px, the window origin ``x0``, ``y0`` and the
  station ``names``; the images are optional, so the owner, tier and class maps can be recomputed without tiles. No
  surveyed distance, no height and no survey value is read by this module; the only metric inputs are the scale ``ppm`` (px per metre) and the band half
  width ``half_m`` (metres) of the optional seam cut (``seam_cut`` of ``compose_drawn``, applied by ``min_error_seams``).

What it refuses to claim
  The tiers are classes of the segmentation, not a visibility test: on a sparse crown the hatch can cover wall that is
  visible through the leaves, and a cell is "clear" when its label is not an occluder class, never because the wall was
  proven visible. The owner is the station nearest in the image, not the plane of the target building: where two
  buildings stand in one window this module does not separate them (two observed cases: the optical axis on a gap, and two buildings averaged).

Choices that are ours, not sourced
  * The 13 occluder classes ``OCCLUDERS`` and the 8 moving classes ``VEHICLES_PEOPLE``.
  * The default margin of 8 px of the composition (``compose_arrays(margins=(0, 8))``).
  * Tier 4 and the hatch.
  * Rule A1 orders the stations with NumPy's default (unstable) ``argsort`` and rule C1 with a stable one; the tie column
    between two feet can therefore differ between A1 and C1. Kept unchanged, because previously stored compositions depend on it.

References
  Agarwala, A., Agrawala, M., Cohen, M., Salesin, D. and Szeliski, R., "Photographing Long Scenes with Multi-Viewpoint
      Panoramas", ACM Transactions on Graphics 25(3), 2006.
  Amhar, F., Jansa, J. and Ries, C., "The Generation of True Orthophotos Using a 3D Building Model in Conjunction With a
      Conventional DTM", International Archives of Photogrammetry and Remote Sensing 32(4), 1998.
  Cordts, M. et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.
  Efros, A. A. and Freeman, W. T., "Image Quilting for Texture Synthesis and Transfer", SIGGRAPH 2001.
  Hu, X. and Mordohai, P., "A Quantitative Evaluation of Confidence Measures for Stereo Vision", IEEE Transactions on
      Pattern Analysis and Machine Intelligence 34(11), 2012.
  Xiao, J., Fang, T., Tan, P., Zhao, P., Ofek, E. and Quan, L., "Image-based Facade Modeling", ACM Transactions on
      Graphics 27(5) (SIGGRAPH Asia), 2008.
"""
import cv2
import numpy as np

CITYSCAPES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation", "terrain", "sky",
              "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
"""The 19 evaluation classes of Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016,
in their id order (the labels of every station window carry these ids)."""
IDS = {n: i for i, n in enumerate(CITYSCAPES)}
OCCLUDERS = {"vegetation", "car", "truck", "bus", "train", "motorcycle", "bicycle", "person", "rider", "pole", "fence", "traffic sign", "traffic light"}
"""Classes that hide the wall (ours, not sourced)."""
OCC_IDS = np.array(sorted(IDS[n] for n in OCCLUDERS if n in IDS))
VEHICLES_PEOPLE = ("car", "truck", "bus", "train", "motorcycle", "bicycle", "person", "rider")
"""The moving members of ``OCCLUDERS``: the class set of ``mask_classes="vehicles_people"`` and of rule V1. Ours, not sourced."""
MASK_CLASSES = ("all", "vehicles_people")
VP_IDS = np.array(sorted(IDS[n] for n in VEHICLES_PEOPLE))
VEHICLE_RULES = ("swap", "keep")
"""Values of ``vehicle_rule``. ``swap``: rule C1. ``keep``: rule V1, a cell that rule C1 would move away from its nearest valid
station at tier 1 or 2, where that station labels a vehicle or a person inside the margin, keeps that station. Ours, not sourced."""
TIER_VP_KEPT = 4
"""Tier of rule V1: a cell that rule C1 would move off its nearest valid station, kept at that station because it labels a vehicle
or a person at or within ``margin`` px of the cell; no perspective change; hatched. Distinct from tier 3, which
means every valid station labels an occluder. Ours, not sourced."""
BUILD, SKY, VEG = IDS["building"], IDS["sky"], IDS["vegetation"]        # 2, 10, 8
NO_SOURCE, CLEAR_OWNER, RECOVERABLE, UNSEEN_ALL = 0, 1, 2, 3
CLASS_NAMES = {NO_SOURCE: "no station pixel", CLEAR_OWNER: "owner's pixel is not an occluder",
               RECOVERABLE: "occluder for the owner, clear for another station (recoverable)", UNSEEN_ALL: "occluder for every station that sees the cell"}
SELECT_KEYS = ("horizontal", "angle3d")
"""Station selection keys. ``horizontal``: smallest ``|x - foot|`` per column. ``angle3d``: smallest ``hypot(x_s, y_s)`` per pixel,
the tangent of the 3D in-front angle of Agarwala et al. (2006) up to the common focal length ``F``."""


def masks(labels, valid):
    """``(occ, bld)``: occluder and building masks per station, both restricted to valid pixels."""
    occ = np.isin(labels, OCC_IDS) & valid
    bld = (labels == BUILD) & valid
    return occ, bld


def _check_select(select, poses, names):
    """Validate ``select``; ``angle3d`` needs the poses of every station (no fallback to the horizontal key)."""
    if select not in SELECT_KEYS:
        raise ValueError("unknown select %r, expected one of %r" % (select, SELECT_KEYS))
    if select == "angle3d":
        if poses is None or names is None:
            raise ValueError("select='angle3d' needs poses and names (the fitted a, b, c of every station)")
        missing = [n for n in names if n not in poses]
        if missing:
            raise ValueError("select='angle3d': no pose for station(s) %r" % (missing,))


def rank_angle3d(x0, y0, H, W, poses, names):
    """Per-pixel station order by the 3D in-front angle, nearest first: array ``(H, W, K)`` of station indices.

    Station ``k`` sees main-frame pixel ``(X, Y)`` at ``x_s = a X + b``, ``y_s = a Y + c`` (the similarity of ``register``;
    main is the identity). On pitch 0 canvases of a common focal length ``F`` the tangent of the angle between the ray and the
    wall normal is ``hypot(x_s, y_s) / F``, so ``hypot`` ranks like the angle and no arctangent is needed. The stable argsort
    breaks exact ties by station index, as the stable argsort of rule C1 does for the horizontal key."""
    X = x0 + np.arange(W, dtype=np.float64)
    Y = y0 + np.arange(H, dtype=np.float64)
    key = np.empty((H, W, len(names)), np.float64)
    for k, n in enumerate(names):
        p = poses[n]
        key[:, :, k] = np.hypot((p["a"] * X + p["b"])[None, :], (p["a"] * Y + p["c"])[:, None])
    return np.argsort(key, axis=2, kind="stable")


def owner_nearest(valid, feet, x0, y0, imgs=None, select="horizontal", poses=None, names=None):
    """Rule A1 on warped windows: per column the nearest foot whose window is valid at the pixel, painted from the farthest
    station to the nearest so the nearest wins. ``imgs`` (list of warped BGR windows) fills the mosaic when given, else
    ``mosaic`` is ``None``.

    ``select="angle3d"`` ranks the stations per PIXEL by ``rank_angle3d`` (needs ``poses`` and ``names``) with the same far to
    near painting; the returned dict then also carries ``select``. ``seams`` is the horizontal seam (the feet midpoints) in every case: under ``angle3d`` the owner boundary is not a
    vertical line, so there ``seams`` is only a reference.

    The horizontal rank uses NumPy's default ``argsort`` (not stable): the tie column between two feet follows that order,
    as in the stored compositions."""
    _check_select(select, poses, names)
    order = np.argsort(feet)
    seams = [(feet[order[k]] + feet[order[k + 1]]) / 2.0 for k in range(len(order) - 1)]
    h, w = valid[0].shape
    mosaic = None if imgs is None else np.zeros((h, w) + imgs[0].shape[2:], imgs[0].dtype)
    owner = np.full((h, w), -1, np.int32)
    if select == "horizontal":
        xs = x0 + np.arange(w, dtype=np.float64)
        rank = np.argsort(np.abs(xs[:, None] - feet[None, :]), axis=1)
        for k in range(len(valid) - 1, -1, -1):
            for j in range(w):
                i = rank[j, k]
                ok = valid[i][:, j]
                if mosaic is not None:
                    mosaic[ok, j] = imgs[i][ok, j]
                owner[ok, j] = i
    else:
        rank3 = rank_angle3d(x0, y0, h, w, poses, names)
        for k in range(len(valid) - 1, -1, -1):
            i = rank3[:, :, k]
            ok = np.take_along_axis(valid, i[None], 0)[0]
            owner[ok] = i[ok]
        if mosaic is not None:
            for j in range(len(valid)):
                m = owner == j
                mosaic[m] = imgs[j][m]
    warped = None if imgs is None else [(imgs[k], valid[k]) for k in range(len(valid))]
    out = dict(mosaic=mosaic, owner=owner, warped=warped, feet=list(map(float, feet)), seams=seams, x0=x0, y0=y0)
    if select != "horizontal":
        out["select"] = select
    return out


def visibility(comp, idx, valid6, occ6, bld6, feet6):
    """Rule B1: per-cell classes of one composition; ``idx`` = global station indices used, ``comp['owner']`` indexes into
    ``idx``. ``filled`` and ``src_g`` (the fill from the nearest clear station) are computed only when the composition
    carries the warped images."""
    H, W = comp["owner"].shape
    owner_g = np.full((H, W), -1, np.int32)
    has = comp["owner"] >= 0
    owner_g[has] = np.array(idx)[comp["owner"][has]]
    valid, occ, bld = valid6[idx], occ6[idx] & valid6[idx], bld6[idx] & valid6[idx]
    n_valid, n_occ = valid.sum(0), occ.sum(0)
    own = np.clip(comp["owner"], 0, None)
    occ_owner = np.take_along_axis(occ, own[None], 0)[0] & has
    unseen_all = (n_valid >= 1) & (n_occ == n_valid)
    recoverable = occ_owner & ~unseen_all
    other_bld = np.zeros((H, W), bool)
    for j in range(len(idx)):
        other_bld |= bld[j] & (comp["owner"] != j)
    cls = np.full((H, W), NO_SOURCE, np.int8)
    cls[has] = CLEAR_OWNER
    cls[recoverable] = RECOVERABLE
    cls[unseen_all] = UNSEEN_ALL
    X = comp["x0"] + np.arange(W)
    fill_src = np.full((H, W), -1, np.int8)
    dist_best = np.full((H, W), np.inf)
    for j, g in enumerate(idx):
        cand = recoverable & valid[j] & ~occ[j]
        dist = np.abs(X - feet6[g])[None, :].repeat(H, 0)
        better = cand & (dist < dist_best)
        dist_best[better], fill_src[better] = dist[better], j
    filled, src_g = None, None
    if comp.get("warped") is not None and comp.get("mosaic") is not None:
        filled = comp["mosaic"].copy()
        src_g = owner_g.copy()
        for j, (img, ok) in enumerate(comp["warped"]):
            m = fill_src == j
            filled[m] = img[m]
            src_g[m] = idx[j]
    return dict(cls=cls, owner_g=owner_g, src_g=src_g, filled=filled, fill_src=fill_src, n_valid=n_valid, clear_mult=n_valid - n_occ,
                occ_owner=occ_owner, unseen_all=unseen_all, recoverable=recoverable, recoverable_bld=recoverable & other_bld)


def _zncc_patch_map(a, b, ok, half, var_eps):
    """Zero mean NCC of the (2 * half + 1)^2 patch centred at every pixel, over the patch pixels where ``ok`` holds, and the count of those pixels.

    ``a``, ``b`` grey arrays, ``ok`` bool (pixels valid and raw clear in BOTH stations). Per centre: ``sum((a - ma)(b - mb)) / sqrt(sum((a - ma)^2)
    sum((b - mb)^2))`` with ``ma``, ``mb`` the means over the ok pixels of the patch (Hu and Mordohai 2012, zero mean NCC; the patch similarity of
    Xiao et al. 2008, Algorithm 1). Box filter sums on the globally centred arrays, exact up to rounding. Returns ``(z, n)``: ``n`` int count of ok pixels
    in the patch, ``z`` NaN where either grey variance over the ok pixels is not above ``var_eps`` (the caller applies the minimum count)."""
    k = 2 * half + 1
    ok = np.asarray(ok, bool)
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if ok.any():
        a = a - float(a[ok].mean())
        b = b - float(b[ok].mean())
    a = np.where(ok, a, 0.0)
    b = np.where(ok, b, 0.0)

    def box(x):
        return cv2.boxFilter(x, cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)

    n = np.rint(box(ok.astype(np.float64))).astype(np.int32)
    sa, sb = box(a), box(b)
    nn = np.maximum(n, 1).astype(np.float64)
    cov = box(a * b) - sa * sb / nn
    va = box(a * a) - sa * sa / nn
    vb = box(b * b) - sb * sb / nn
    with np.errstate(invalid="ignore", divide="ignore"):
        z = cov / np.sqrt(va * vb)
    z[(n < 1) | ~(va / nn > var_eps) | ~(vb / nn > var_eps)] = np.nan
    return z, n


def occluder_aware(imgs, valid6, occ6, feet, x0, margin, select="horizontal", poses=None, names=None, y0=None,
                   vehicle_rule="swap", labels=None):
    """Rules C1 and C2: owner = nearest foot among valid and clear stations, three tiers; returns
    ``(mosaic, owner, unseen, occ_used, tier)``; the mosaic is ``None`` when ``imgs`` is ``None``. The stable argsort decides
    the tie column between two feet.

    ``select="angle3d"`` replaces the per-column foot order by the per-pixel order of ``rank_angle3d`` inside every tier (needs
    ``poses``, ``names`` and ``y0``).

    ``vehicle_rule`` (default ``"swap"`` = rule C1: an occluder of any class in ``occ6``,
    vehicles and people included, moves the cell to the nearest clear station). ``"keep"`` is rule V1, for the case where a
    vehicle or a person detected in front of the wall must not change the perspective:
    a cell whose NEAREST VALID station (the rank the tier loop uses) has a ``VEHICLES_PEOPLE`` label inside the same margin
    dilated mask as tier 1 (square kernel ``2 * margin + 1``, restricted to valid) keeps that station as owner and gets tier
    ``TIER_VP_KEPT`` (4): no perspective change, hatched by ``tier3_display``. Only the cells rule C1 would MOVE away from the
    nearest station at tier 1 or 2 are kept; a cell every valid station labels an occluder stays tier 3. Every other cell
    follows rule C1 exactly, so a tree still sends the cell to a clear station. ``keep`` needs ``labels`` ((K, H, W) raw
    Cityscapes ids); otherwise ``ValueError`` (no fallback). ``unseen`` stays ``tier == 3`` only. Ours, not sourced.

    The tier loop reads the whole occluder mask ``occ6``, so any occluder in it can move a cell to a clear station, as in
    rule C1. ``occ_used`` is the dilated mask of every class."""
    _check_select(select, poses, names)
    if vehicle_rule not in VEHICLE_RULES:
        raise ValueError("unknown vehicle_rule %r, expected one of %r" % (vehicle_rule, VEHICLE_RULES))
    if vehicle_rule == "keep" and labels is None:
        raise ValueError("vehicle_rule='keep' needs labels (the raw Cityscapes labels of every station)")
    keeps = vehicle_rule == "keep"
    if select == "angle3d" and y0 is None:
        raise ValueError("select='angle3d' needs y0 (the window's first row in the centred frame)")
    K, H, W = valid6.shape
    if margin > 0:
        ker = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
        occ_m = np.stack([cv2.dilate(occ6[k].astype(np.uint8), ker).astype(bool) for k in range(K)]) & valid6
    else:
        occ_m = occ6 & valid6
    X = x0 + np.arange(W, dtype=np.float64)
    rank = np.argsort(np.abs(X[:, None] - feet[None, :]), axis=1, kind="stable")   # (W, K) nearest first
    owner = np.full((H, W), -1, np.int32)
    tier = np.zeros((H, W), np.int8)
    rank3 = rank_angle3d(x0, y0, H, W, poses, names) if select == "angle3d" else None
    occ_c, occ_cm = occ6, occ_m
    cands = ((1, valid6 & ~occ_cm), (2, valid6 & ~occ_c), (3, valid6))
    if keeps:
        vp = np.isin(labels, VP_IDS) & valid6
        vp_m = np.stack([cv2.dilate(vp[k].astype(np.uint8), ker).astype(bool) for k in range(K)]) & valid6 if margin > 0 else vp
        nearest = np.full((H, W), -1, np.int32)
        for k in range(K):
            idx = np.broadcast_to(rank[:, k][None, :], (H, W)) if rank3 is None else rank3[:, :, k]
            c = np.take_along_axis(valid6, idx[None], 0)[0]
            first = (nearest < 0) & c
            nearest[first] = idx[first]
        # Only cells that rule C1 would compose at tier 1 or 2 (some valid station raw clear): a cell no valid station sees clear
        # stays tier 3, so tier 4 never takes the "unseen by all" meaning.
        keep = (nearest >= 0) & np.take_along_axis(vp_m, np.clip(nearest, 0, None)[None], 0)[0] & (valid6 & ~occ_c).any(0)
    for t, cand in cands:
        for k in range(K):
            idx = np.broadcast_to(rank[:, k][None, :], (H, W)) if rank3 is None else rank3[:, :, k]
            c = np.take_along_axis(cand, idx[None], 0)[0]
            take = (owner < 0) & c
            owner[take] = idx[take]
            tier[take] = t
    if keeps:
        # Only the cells rule C1 MOVES away from the nearest station are kept there and hatched. A halo cell that C1 already
        # composes at the nearest station (tier 1 or 2, owner == nearest) never changed perspective, so it stays as rule C1
        # shows it. Ours, not sourced.
        keep &= (owner != nearest) & ((tier == 1) | (tier == 2))
        owner[keep] = nearest[keep]
        tier[keep] = TIER_VP_KEPT
    unseen = tier == 3
    mosaic = None
    if imgs is not None:
        mosaic = np.zeros_like(imgs[0])
        for k in range(K):
            m = owner == k
            mosaic[m] = imgs[k][m]
    return mosaic, owner, unseen, occ_m, tier


def swap_record(owner, tier, valid, feet, x0, scale, F, labels, rank3=None):
    """Per-cell record of the occluder swap of rule C1. Pure function: it reads the output of ``occluder_aware`` and changes no
    pixel, no owner and no tier.

    A cell is ``moved`` when it is composed at tier 1 or 2 and its owner is not the nearest VALID station, the station chosen
    with no occluder under the stable column rank of ``occluder_aware`` on ``x0 + column`` (first valid station in that rank; rule
    A1 can differ at an exact tie column). Only tier 1 and 2 cells can be moved. Tier 3 cells are not counted (with ``mask_classes="all"``
    ``tier3_display`` masks every one of them), nor tier 4 cells (their owner is the nearest valid station by construction).

    Obliquity of station ``k`` at main-frame column ``X``: station ``k`` sees the column at ``x_s = a_k X + b_k`` (foot
    ``-b_k / a_k``), so the angle between its ray and the wall normal obeys ``tan(theta) = a_k |X - foot_k| / F`` on pitch 0
    canvases of a common focal length ``F``; this is the 2D in-front angle that Agarwala et al. (2006, section on the data cost)
    approximate by the distance from the cell to the camera foot.

    ``owner`` (H, W) int, -1 where no station; ``tier`` (H, W) int8; ``valid`` (K, H, W) bool; ``feet`` (K,) px; ``x0`` the first
    window column in the centred frame; ``scale`` (K,) the station scales ``a_k`` (main = 1); ``F`` the focal length in px;
    ``labels`` (K, H, W) raw Cityscapes labels; ``rank3`` (H, W, K) optional, the per-pixel order of ``rank_angle3d``: when given,
    the nearest valid station follows that order. Returns ``dict`` of (H, W) arrays: ``moved`` bool; ``nearest`` int32 (-1 where
    none valid); ``obliq_owner_deg`` and ``obliq_nearest_deg`` float64, NaN where no station; ``nearest_label`` int16, -1 where
    none. Obliquity is a property of the selection geometry, never an error in metres. Raises ``ValueError`` on inconsistent
    shapes."""
    K, H, W = valid.shape
    feet = np.asarray(feet, np.float64)
    scale = np.asarray(scale, np.float64)
    if feet.shape != (K,) or scale.shape != (K,) or owner.shape != (H, W) or tier.shape != (H, W) or labels.shape != (K, H, W):
        raise ValueError("swap_record: shapes disagree (valid %r, feet %r, scale %r, owner %r, tier %r, labels %r)"
                         % (valid.shape, feet.shape, scale.shape, owner.shape, tier.shape, labels.shape))
    X = x0 + np.arange(W, dtype=np.float64)
    rank = np.argsort(np.abs(X[:, None] - feet[None, :]), axis=1, kind="stable")   # (W, K) nearest first, the column rank of occluder_aware
    nearest = np.full((H, W), -1, np.int32)
    for k in range(K):
        idx = np.broadcast_to(rank[:, k][None, :], (H, W)) if rank3 is None else rank3[:, :, k]
        c = np.take_along_axis(valid, idx[None], 0)[0]
        take = (nearest < 0) & c
        nearest[take] = idx[take]
    moved = ((tier == 1) | (tier == 2)) & (owner >= 0) & (nearest >= 0) & (owner != nearest)

    def obliquity(st):
        s = np.clip(st, 0, None)
        dx = np.abs(X[None, :] - feet[s])
        deg = np.degrees(np.arctan(scale[s] * dx / F))
        return np.where(st >= 0, deg, np.nan)

    lab = np.take_along_axis(labels, np.clip(nearest, 0, None)[None], 0)[0]
    return dict(moved=moved, nearest=nearest, obliq_owner_deg=obliquity(owner), obliq_nearest_deg=obliquity(nearest),
                nearest_label=np.where(nearest >= 0, lab, -1).astype(np.int16))


def tier3_display(owner, tier, labels, valid, mask_classes="all"):
    """Display rule: a tier 3 cell, where every valid station labels an occluder, is MASKED, so nothing is reprojected there. ``owner``
    (provenance) is NOT changed; this function returns the display map beside it.

    ``mask_classes="all"``: every tier 3 cell is masked (at tier 3 the owner's label is an ``OCC_IDS`` label by construction;
    every valid station shows one). ``mask_classes="vehicles_people"``: a tier 3 cell is masked only when the owner's raw
    label is in ``VEHICLES_PEOPLE``. Any other value raises ``ValueError`` (no fallback). ``labels`` and ``valid`` are (K, H, W).
    The hatch means "every valid station labels an occluder here", never "no station sees the wall": the label is a class of
    the segmentation, not a visibility test. Tiers 1 and 2 are untouched (Amhar, Jansa and Ries 1998: fill where another image
    sees the surface). Tier 4 cells are ALWAYS masked: no vehicle or person is reprojected on the wall.
    The hatch is ours, not sourced. Returns ``(owner_shown, masked)``: ``owner_shown`` equal to ``owner`` where not masked and
    -1 where masked."""
    if mask_classes not in MASK_CLASSES:
        raise ValueError("unknown mask_classes %r, expected one of %r" % (mask_classes, MASK_CLASSES))
    masked = tier == 3
    if mask_classes == "vehicles_people":
        own = np.clip(owner, 0, None)
        lab = np.take_along_axis(labels, own[None], 0)[0]
        ok = np.take_along_axis(valid, own[None], 0)[0] & (owner >= 0)
        masked = masked & ok & np.isin(lab, VP_IDS)
    masked = masked | (tier == TIER_VP_KEPT)
    owner_shown = np.where(masked, -1, owner).astype(owner.dtype)
    return owner_shown, masked


def compose_arrays(labels, valid, feet, x0, y0, names, imgs=None, margins=(0, 8), gray_by_owner=None, select="horizontal", poses=None,
                   mask_classes="all", vehicle_rule="swap"):
    """The whole ownership stage on the warped arrays: masks, the nearest-foot owner (A1), the visibility classes (B1), the
    occluder aware owner (C1, C2, and V1) at every margin, the display maps, the grey mosaics. Returns
    ``dict(comp, vis, oa, gray, occ, bld, valid, shown)``: ``oa`` = ``{"m<margin>": (mosaic, owner, unseen, occ_used, tier)}``,
    ``shown`` = ``{"m<margin>": (owner_shown, masked)}``; ``gray`` is empty without images unless ``gray_by_owner`` supplies it.

    ``select`` and ``poses`` choose the station key of rules A1 and C1 (see ``owner_nearest``); the B1 classes keep their
    horizontal ``fill_src`` under both keys. ``vehicle_rule`` (default ``"swap"``) is passed to every ``occluder_aware`` call
    with ``labels``.
"""
    occ, bld = masks(labels, valid)
    if select == "horizontal":
        comp = owner_nearest(valid, feet, x0, y0, imgs)
        vis = visibility(comp, list(range(len(names))), valid, occ, bld, feet)
        oa = {f"m{m}": occluder_aware(imgs, valid, occ, feet, x0, m, vehicle_rule=vehicle_rule, labels=labels)
              for m in sorted(set(margins))}
    else:
        comp = owner_nearest(valid, feet, x0, y0, imgs, select=select, poses=poses, names=names)
        vis = visibility(comp, list(range(len(names))), valid, occ, bld, feet)
        oa = {f"m{m}": occluder_aware(imgs, valid, occ, feet, x0, m, select=select, poses=poses, names=names, y0=y0,
                                      vehicle_rule=vehicle_rule, labels=labels)
              for m in sorted(set(margins))}
    gray = dict(gray_by_owner or {})
    if imgs is not None:
        gray.update({k: cv2.cvtColor(v[0], cv2.COLOR_BGR2GRAY) for k, v in oa.items()})
    shown = {k: tier3_display(v[1], v[4], labels, valid, mask_classes) for k, v in oa.items()}
    out = dict(comp=comp, vis=vis, oa=oa, gray=gray, occ=occ, bld=bld, valid=valid, shown=shown)
    return out


def instance_draw(nb_inst_by_plane, planes, own):
    """Which plane draws each cell of one neighbour, and with which instance: a cell takes instance i on i's chosen plane
    where the map of that plane holds i and the own plane has no instance there or its instance left (when two moved
    instances claim the same cell, the later one in ``planes`` order draws it); elsewhere it keeps the own plane, unless the own plane's instance there moved
    to another plane, in which case the cell is drawn by no instance of this neighbour (plane -1). Where two instances
    claim a cell on different planes, the nearer plane is not known here, so the own plane's claim stands where its instance
    stays on the own plane, and between two moved instances the later one in ``planes`` wins (ours).
    Returns ``(plane (H, W) int, instance (H, W) int)``."""
    own_map = nb_inst_by_plane[own]
    plane = np.full(own_map.shape, own, np.int32)
    inst = own_map.copy()
    left = np.zeros(own_map.shape, bool)
    for i, r in planes.items():
        if r["plane"] != own:
            left |= own_map == i
    plane[left] = -1
    inst[left] = 0
    for i, r in planes.items():
        q = r["plane"]
        if q == own:
            continue
        claim = (nb_inst_by_plane[q] == i) & ((own_map == 0) | left)
        plane[claim] = q
        inst[claim] = i
    return plane, inst


CONTRADICTION_PARAMS = dict(
    main_ids=(BUILD,),          # main labels a move needs: the main sees a wall there
    neighbour_ids=(VEG,),       # a tree only the neighbour sees stands off the plane; neighbour sky is not a contradiction (see ``class_contradiction``)
)
"""Rule 7. Ours, not sourced."""


def class_contradiction(owner, valid, k, label_main, label_k, main_clear, main=0, params=None):
    """Rule 7: a cell owned by neighbour ``k`` where the main is valid, in ``main_clear`` (``compose_drawn`` passes "valid and
    not an occluder class") and labelled one of ``main_ids`` (building), while the neighbour's drawn label is one of
    ``neighbour_ids`` (vegetation), goes to ``main``. The main is the reference view: a tree only the neighbour sees
    stands off the plane. Neighbour sky is not a contradiction: what the main labels building above or beside the wall
    plane is a roof or a farther building, and printing it from the main doubled dormers and domes the neighbour already
    drew. Independent of any photometric score (the per cell ZNCC does not separate the two cases). Called by ``compose_drawn`` once
    per key of ``zdraw``. Returns ``(owner_new, moved)``."""
    p = dict(CONTRADICTION_PARAMS, **(params or {}))
    moved = ((owner == k) & valid[main] & main_clear & np.isin(label_main, p["main_ids"])
             & np.isin(label_k, p["neighbour_ids"]))
    out = owner.copy()
    out[moved] = main
    return out, moved


# ---------------------------------------------------------------------------------------------------------------------
# The product composition: rule 3 (plane of each neighbour instance by ZNCC), then compose_drawn: rule keep, rule 7 (class
# contradiction), and the optional island merge and minimum error seam cut.
# ---------------------------------------------------------------------------------------------------------------------
ZNCC_PARAMS = dict(
    half=7,                 # half side of the ZNCC patch, px
    min_px=113,             # clear cells of the 225 cell patch a defined score needs (half the patch)
    sd_floor=4.0,           # grey standard deviation under which a patch is flat on either side
    margin=0.10,            # rule 3: mean ZNCC by which a plane must beat the own plane (ours)
    min_defined=2000,       # rule 3: defined cells both planes need (ours)
)
"""Parameters of rule 3. Ours."""
ZNCC_MIN_VARIANCE = 1e-9
"""Grey variance at or below which a ZNCC patch counts as zero variance (``_zncc_patch_map``). Ours."""


def gray(img):
    """Grey levels of a BGR image as float64."""
    return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2GRAY).astype(np.float64)


def sd_map(g, ok, half=ZNCC_PARAMS["half"]):
    """Grey standard deviation over the ``ok`` cells of the ``(2 half + 1)^2`` patch at every cell."""
    k = 2 * half + 1

    def box(a):
        return cv2.boxFilter(a, cv2.CV_64F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)

    gc = np.where(ok, g - (float(g[ok].mean()) if ok.any() else 0.0), 0.0)
    n = np.maximum(box(ok.astype(np.float64)), 1.0)
    m = box(gc) / n
    return np.sqrt(np.maximum(box(gc * gc) / n - m * m, 0.0))


def score_draw(gm, clear_m, img_k, ok_k, params=None):
    """Zero mean NCC between the main grey ``gm`` and one neighbour drawing ``img_k``, on the cells clear on both sides.
    A score is defined where it is finite, its patch holds ``min_px`` cells and neither side is under the ``sd_floor``.
    Returns ``(z, n, defined, main_flat, neighbour_flat)``."""
    p = dict(ZNCC_PARAMS, **(params or {}))
    gk = gray(img_k)
    ok = clear_m & ok_k
    z, n = _zncc_patch_map(gm, gk, ok, p["half"], ZNCC_MIN_VARIANCE)
    m_flat = sd_map(gm, ok, p["half"]) < p["sd_floor"]
    k_flat = sd_map(gk, ok, p["half"]) < p["sd_floor"]
    return z, n, np.isfinite(z) & (n >= p["min_px"]) & ~m_flat & ~k_flat, m_flat, k_flat


def instance_planes_zncc(maps, z_by_plane, defined_by_plane, own, params=None):
    """Rule 3: the plane of each neighbour instance, by mean ZNCC against the main. Ranks the planes by
    the score against the main, not by overlap with the main instances.

    ``maps`` one (H, W) instance map per candidate plane, ``z_by_plane`` and ``defined_by_plane`` the scores of the
    neighbour drawn on that plane, ``own`` the own plane index. An instance leaves the own plane only when the own plane
    and the candidate both have ``min_defined`` defined cells on it and the candidate's mean beats the own mean by
    ``margin``; among such candidates the highest mean wins, the first on a tie. Returns
    ``{instance id: dict(plane, match, area, S, defined)}``; ``match`` is always ``None``, since rule 3 pairs no instance with a main instance.
    ``instance_draw`` reads only ``plane``."""
    p = dict(ZNCC_PARAMS, **(params or {}))
    out = {}
    for i in [int(v) for v in np.unique(maps[own]) if v > 0]:
        scores = []
        for q in range(len(maps)):
            sel = (maps[q] == i) & defined_by_plane[q]
            scores.append((float(z_by_plane[q][sel].mean()) if sel.any() else None, int(sel.sum())))
        best = own
        cand = [q for q in range(len(maps)) if q != own and scores[q][0] is not None]
        if scores[own][0] is not None and scores[own][1] >= p["min_defined"]:
            for q in cand:
                if (scores[q][1] >= p["min_defined"] and scores[q][0] - scores[own][0] >= p["margin"]
                        and scores[q][0] > (scores[best][0] if best != own else -9)):
                    best = q
        out[i] = dict(plane=int(best), match=None, area=float((maps[own] == i).sum()) / maps[own].size,
                      S=[None if s is None else round(s, 4) for s, _ in scores], defined=[c for _, c in scores])
    return out


def draw_planes(per_plane, plane_drawn, own):
    """One drawing of a neighbour from its per plane fields. ``per_plane`` a list of dicts of (H, W, ...) arrays with the
    same keys, ``plane_drawn`` the plane of each cell from ``instance_draw``; a cell left by every instance (-1) reads the
    own plane. Returns ``(fields, number of left cells)``, the second value an int count of the cells left by every instance."""
    out = {key: val.copy() for key, val in per_plane[own].items()}
    for q, fields in enumerate(per_plane):
        if q != own:
            sel = plane_drawn == q
            for key in out:
                out[key][sel] = fields[key][sel]
    if (plane_drawn < 0).any():
        print("[FALLBACK ALERT] owner draw_planes: %d cells left by every instance read the own plane" % int((plane_drawn < 0).sum()), file=__import__("sys").stderr)
    return out, int((plane_drawn < 0).sum())


def merge_owner_islands(owner, valid, labels, max_cells, enclosure):
    """Hand every small island of one owner to the owner around it. Switch ``config.OWNER_ISLANDS_MERGE`` (motivated
    by one stored Paris facade: a 915 cell island of main inside the sky that a side station owns cut the roof cap of the
    left building as a white wedge; sky lies on no plane, so no geometric rule can align two stations there).

    An island is a connected part (8 neighbours, one ``cv2.connectedComponentsWithStats`` per owner) of the cells an owner
    holds that is not that owner's largest part. It goes to the owner ``s`` that holds most of the one pixel ring around it when
    all four tests pass: at most ``max_cells`` cells; ``s`` holds at least ``enclosure`` of the ring (ring cells owned by nobody
    count against it; ring cells outside the window are clipped, not counted at all, so an island that touches the window border
    meets the test on the part of its ring that lies inside, which makes it easier to pass);
    ``s`` is valid on every cell of the island; ``s`` shows no occluder
    label on any cell of it (a tree or a car is why another station owns a cell, so those islands stay). The rule is not limited
    to cells outside the ``building`` mask: 24 % of the island of that facade lies inside it. Ours, unsourced.

    ``owner`` (H, W) station index or -1, ``valid`` and ``labels`` (K, H, W). Returns ``(owner, merged, record)``: a copy of
    ``owner``, the bool map of the cells that changed owner, and ``dict(max_cells, enclosure, islands, cells, merged,
    refused)`` with ``merged`` one ``dict(frm, to, cells, bbox)`` per island (bbox ``[x, y, w, h]`` in window cells) and
    ``refused`` the count of islands that passed the size test and failed another, by reason."""
    out = owner.copy()
    merged = np.zeros(owner.shape, bool)
    clear = ~np.isin(labels, OCC_IDS)
    ker = np.ones((3, 3), np.uint8)
    rec = dict(max_cells=int(max_cells), enclosure=float(enclosure), islands=0, cells=0, merged=[],
               refused=dict(enclosure=0, not_valid=0, occluder=0, no_ring=0))
    for k in (int(v) for v in np.unique(owner) if v >= 0):
        n, cc, st, _ = cv2.connectedComponentsWithStats((owner == k).astype(np.uint8), connectivity=8)
        if n <= 2:
            continue
        area = st[1:, cv2.CC_STAT_AREA]
        big = int(np.argmax(area)) + 1
        for i in (int(v) + 1 for v in np.flatnonzero(area <= max_cells)):
            if i == big:
                continue
            rec["islands"] += 1
            x, y, w, h = (int(v) for v in st[i, :4])
            x0, y0 = max(x - 1, 0), max(y - 1, 0)
            win = (slice(y0, y + h + 1), slice(x0, x + w + 1))
            sub = cc[win] == i
            ring = cv2.dilate(sub.astype(np.uint8), ker).astype(bool) & ~sub
            vals = owner[win][ring]
            vals = vals[vals >= 0]
            if vals.size == 0:
                rec["refused"]["no_ring"] += 1
                continue
            s = int(np.bincount(vals).argmax())
            if s == k or (vals == s).sum() / float(ring.sum()) < enclosure:
                rec["refused"]["enclosure"] += 1
                continue
            if not valid[s][win][sub].all():
                rec["refused"]["not_valid"] += 1
                continue
            if not clear[s][win][sub].all():
                rec["refused"]["occluder"] += 1
                continue
            cells = np.zeros(owner.shape, bool)
            cells[win] = sub
            out[cells] = s
            merged |= cells
            rec["cells"] += int(area[i - 1])
            rec["merged"].append(dict(frm=k, to=s, cells=int(area[i - 1]), bbox=[x, y, w, h]))
    return out, merged, rec


def compose_drawn(labels, valid, feet, x0, y0, names, imgs, margins, zdraw, ddraw, params=None, mask_classes="all", islands=None,
                  seam_cut=None):
    """The product owner on the drawn windows: rule keep (V1), then rule 7. ``compose_arrays`` stops at rule keep, so it
    does not compute the product; this is the function a product composition calls. Rule 4, the ZNCC reject, is out of the
    product: it tore aligned facades, and the price is that on low correlation cells the neighbour's view of content off
    the wall stays (a sign offset on one stored facade). ``rejected`` stays in the result, always empty.

    ``labels``, ``valid``, ``imgs`` the K windows after the planes were chosen and the watermark suppressed, station 0 the
    main; ``zdraw`` and ``ddraw`` from ``score_draw``: rule 7 runs once per key of ``zdraw``, on the owner each neighbour
    left, and the scores themselves are no longer read. Moved cells are masked only where the main is an occluder. Returns
    ``dict(owner, mosaic, masked, shown, tier, moved_rule7, rejected, keep, uncertain)``, plus ``islands`` and ``min_error``
    when those steps run, ``keep`` being the ``compose_arrays`` result and ``shown`` the owner with -1 on the mask, what
    ``render.finish`` reads as ``owner_shown``. ``tier`` is the tier of ``keep`` under the owner returned here: rule 7 gives the cell to the main and needs the
    main clear, so a moved cell is tier 1 outside the main's dilated occluder mask and tier 2 inside it, and tier 2 on a
    moved cell means the station shown is near an occluder.

    ``mask_classes`` (ours, design decision: a cell no station sees clear may be shown as photographed by its owner, with a
    dashed outline drawn by ``render``): ``"all"`` (default) masks every tier 3 cell and every moved cell
    over a main occluder; ``"vehicles_people"`` masks them only where the owner (tier 3) or the main (moved cell) shows a
    vehicle or a person, see ``tier3_display``. The result always carries ``uncertain``: the cells shown although no
    station sees them clear, tier 3 or moved over a main occluder, and not masked; under ``"all"`` it is empty unless
    ``islands`` unmasks a moved cell.

    ``islands`` (``dict(max_cells, enclosure)``, switch ``config.OWNER_ISLANDS_MERGE``): after rule 7, ``merge_owner_islands``
    hands each small enclosed island to the owner around it; its cells are shown (not masked) and get tier 2 inside the dilated
    occluder mask of the new owner, tier 1 outside it, and the result carries ``islands``, the record of that step. ``None``
    (the function default) skips the step and adds no key; the pipeline passes the dict whenever ``config.OWNER_ISLANDS_MERGE``
    is True, which is the shipped value.

    ``seam_cut`` (``dict(ppm, half_m)``, ``config.SEAM_CUT_HALF_M``): after the islands, when ``half_m`` is positive, each
    column seam between two stations adjacent in foot order moves onto the path of least difference (``min_error_seams``, which
    keeps the seams where the cut is not cheaper); the moved cells keep their mask and get tier 1, or 2 inside the dilated occluder mask of their new owner, and the
    result carries ``min_error`` (the record). ``None``, or a ``half_m`` of zero or less, keeps the column seams and adds no
    key."""
    key = "m%d" % max(margins)
    keep = compose_arrays(labels, valid, feet, x0, y0, names, imgs, margins, mask_classes=mask_classes, vehicle_rule="keep")
    own = keep["oa"][key][1].copy()
    ref_ok = valid[0] & ~np.isin(labels[0], OCC_IDS)
    moved7 = np.zeros(own.shape, bool)
    for k in zdraw:
        own, mv = class_contradiction(own, valid, k, labels[0], labels[k], ref_ok)
        moved7 |= mv
    rejected = np.zeros(own.shape, bool)
    moved = moved7 | rejected
    masked = keep["shown"][key][1].copy()
    hide_ids = OCC_IDS if mask_classes == "all" else VP_IDS
    masked[moved] = np.isin(labels[0][moved], hide_ids)
    moved_occ = moved & np.isin(labels[0], OCC_IDS)
    merged, islands_rec = np.zeros(own.shape, bool), None
    if islands is not None:
        own, merged, islands_rec = merge_owner_islands(own, valid, labels, **islands)
        masked[merged] = False
    cut, cut_rec = np.zeros(own.shape, bool), None
    if seam_cut is not None and float(seam_cut["half_m"]) > 0:
        own, cut, cut_rec = min_error_seams(own, imgs, valid, labels, feet, x0, seam_cut["ppm"], seam_cut["half_m"],
                                            margin=max(margins), masked=masked)
    mosaic = np.zeros_like(imgs[0])
    for s in range(len(imgs)):
        sel = own == s
        mosaic[sel] = imgs[s][sel]
    shown = np.where(masked, -1, own).astype(own.dtype)
    m = max(margins)
    main_occ = masks(labels[0], valid[0])[0]
    main_halo = cv2.dilate(main_occ.astype(np.uint8), np.ones((2 * m + 1, 2 * m + 1), np.uint8)).astype(bool) & valid[0]
    tier = keep["oa"][key][4].copy()
    tier[moved] = np.where(main_halo[moved], 2, 1)
    for s in (np.unique(own[merged]) if merged.any() else ()):
        halo_s = cv2.dilate(masks(labels[s], valid[s])[0].astype(np.uint8), np.ones((2 * m + 1, 2 * m + 1), np.uint8)).astype(bool)
        sel = merged & (own == s)
        tier[sel] = np.where(halo_s[sel], 2, 1)
    for s in (np.unique(own[cut]) if cut.any() else ()):
        halo_s = cv2.dilate(masks(labels[s], valid[s])[0].astype(np.uint8), np.ones((2 * m + 1, 2 * m + 1), np.uint8)).astype(bool)
        sel = cut & (own == s)
        tier[sel] = np.where(halo_s[sel], 2, 1)
    uncertain = ((tier == 3) | moved_occ) & ~masked
    out = dict(owner=own, mosaic=mosaic, masked=masked, shown=shown, tier=tier, moved_rule7=moved7, rejected=rejected, keep=keep,
               uncertain=uncertain)
    if islands_rec is not None:
        out["islands"] = islands_rec
    if cut_rec is not None:
        out["min_error"] = cut_rec
    return out


# Minimum error seam: a cell the cut may not take costs SEAM_CUT_BIG. The cut avoids such cells whenever a clean path exists,
# provided SEAM_CUT_BIG exceeds the cost of a whole clean path, i.e. H rows of at most 3 * 255 ** 2 + SEAM_CUT_PULL * h each
# (h the half band in px); 1e9 covers windows up to about 5000 rows.
SEAM_CUT_BIG = 1e9
# Cost per px of distance from the rule seam column: far below the squared difference of any visible
# edge (a 10 grey level step costs 300), so it only breaks ties and keeps the straight seam on flat, agreeing wall. Ours.
SEAM_CUT_PULL = 1.0


def min_error_seams(own, imgs, valid, labels, feet, x0, ppm, half_m, margin=0, masked=None):
    """Move every column seam between two stations onto the path of least difference between them.

    Efros, A. A. and Freeman, W. T., "Image Quilting for Texture Synthesis and Transfer", SIGGRAPH 2001, section 2.1: on the
    overlap of two blocks the error surface is ``e = (B1 - B2) ** 2`` and the minimal vertical cut is found by dynamic
    programming, ``E[i, j] = e[i, j] + min(E[i-1, j-1], E[i-1, j], E[i-1, j+1])``, traced back from the least value of the
    last row. Here the overlap is the band of ``half_m`` metres on each side of the seam column, the error is the squared
    difference summed over the three channels of the gained images, and the cut runs over the whole window height.

    A seam is the column where the owner held by most of the window's owned rows changes from one station ``a`` to another
    ``b``, ``a`` left of the column and ``b`` right of it as the majority found them (no swap by foot order); only
    stations adjacent in foot order are cut. A cell costs
    ``SEAM_CUT_BIG`` where ``a`` or ``b`` does not see it, lies within ``margin`` px (square kernel) of an occluder (``OCC_IDS``)
    of ``a`` or ``b``, is in ``masked``, or where the current owner is neither ``a`` nor ``b`` (a cell an occluder rule gave to
    a third station); every cell also pays ``SEAM_CUT_PULL`` per px of distance from the seam column. Only cells owned by ``a``
    or ``b`` and valid and clear in both change owner: left of the path ``a``, right of it ``b``. When both mean costs exist and
    the cut's is not below the straight column's, the cut is not applied and the seam is kept.

    ``own`` (H, W) station index or -1, ``imgs`` K gained BGR windows, ``valid`` and ``labels`` (K, H, W), ``feet`` K foot x
    in canvas px, ``x0`` the window's first canvas column, ``ppm`` px per metre. Returns ``(owner, changed, record)``, with
    ``record = dict(half_m, seams=[dict(a, b, col, kept, ...)])``: a cut seam adds ``path_min, path_max, cost_col, cost_cut,
    cells``, a kept seam adds ``reason`` (and ``cost_col, cost_cut`` when the cut was not cheaper than the straight seam); the
    cost is the mean of ``e`` over the rows where both stations see the cell clear, on the column before and on the path after
    (``None`` when no such row exists)."""
    out = own.copy()
    changed = np.zeros(own.shape, bool)
    rec = dict(half_m=float(half_m), seams=[])
    H, W = own.shape
    h = int(round(float(half_m) * float(ppm)))
    if h < 1:
        return out, changed, rec
    feet = np.asarray(feet, np.float64)
    # Clear = valid, outside the occluder mask dilated by the tier margin m (square kernel 2m + 1) and not in ``masked``, so the
    # cut never undoes an occluder rule.
    ker = np.ones((2 * int(margin) + 1, 2 * int(margin) + 1), np.uint8)
    clear = np.stack([valid[s] & ~cv2.dilate(masks(labels[s], valid[s])[0].astype(np.uint8), ker).astype(bool)
                      for s in range(valid.shape[0])])
    if masked is not None:
        clear &= ~np.asarray(masked, bool)[None]
    rank = np.empty(len(feet), np.int64)
    rank[np.argsort(np.asarray(feet, np.float64), kind="stable")] = np.arange(len(feet))
    cols = []
    major = np.full(W, -1, np.int64)
    for x in range(W):
        v = own[:, x]
        v = v[v >= 0]
        if v.size:
            major[x] = np.bincount(v).argmax()
    for x in range(1, W):
        a, b = int(major[x - 1]), int(major[x])
        if a >= 0 and b >= 0 and a != b:
            cols.append((x, a, b))
    for x, a, b in cols:
        # a is the station left of the column, b the one right of it, as the majority found them (no swap).
        s = dict(a=int(a), b=int(b), col=int(x), kept=False)
        if abs(int(rank[a]) - int(rank[b])) != 1:
            # Only a seam the geometric rule can make (feet adjacent) is cut.
            s["kept"] = True
            s["reason"] = "stations not adjacent in foot order (an occluder rule or a third station)"
            rec["seams"].append(s)
            continue
        lo, hi = max(0, x - h), min(W, x + h)
        ia = imgs[a][:, lo:hi].astype(np.float64)
        ib = imgs[b][:, lo:hi].astype(np.float64)
        e = ((ia - ib) ** 2).sum(axis=2)
        both = clear[a][:, lo:hi] & clear[b][:, lo:hi]
        mine = np.isin(own[:, lo:hi], (a, b))
        cost = np.where(both & mine, e, SEAM_CUT_BIG) + SEAM_CUT_PULL * np.abs(np.arange(lo, hi) - x)[None, :]
        n = cost.shape[1]
        acc = cost.copy()
        back = np.zeros(cost.shape, np.int8)
        for r in range(1, H):
            prev = acc[r - 1]
            left = np.concatenate(([np.inf], prev[:-1]))
            right = np.concatenate((prev[1:], [np.inf]))
            stack = np.stack([left, prev, right])
            choice = stack.argmin(0)
            acc[r] += stack[choice, np.arange(n)]
            back[r] = choice.astype(np.int8) - 1
        path = np.zeros(H, np.int64)
        path[-1] = int(acc[-1].argmin())
        for r in range(H - 1, 0, -1):
            path[r - 1] = path[r] + back[r, path[r]]
        path += lo
        xs = np.arange(lo, hi)
        new = np.where(xs[None, :] < path[:, None], a, b)
        rows = np.arange(H)
        ok_c = both[:, x - lo] if lo <= x < hi else np.zeros(H, bool)
        ok_p = both[rows, path - lo]
        c_col = float(e[:, x - lo][ok_c].mean()) if (lo <= x < hi and ok_c.any()) else None
        c_cut = float(e[rows, path - lo][ok_p].mean()) if ok_p.any() else None
        if c_col is not None and c_cut is not None and c_cut >= c_col:
            # The cut is not cheaper than the straight seam, so the straight seam stays.
            s.update(kept=True, reason="cut not cheaper than the straight seam", cost_col=round(c_col, 1),
                     cost_cut=round(c_cut, 1))
            rec["seams"].append(s)
            continue
        move = both & mine & (own[:, lo:hi] != new)
        sub = out[:, lo:hi]
        sub[move] = new[move]
        changed[:, lo:hi] |= move
        ok_col = both[:, x - lo] if lo <= x < hi else np.zeros(H, bool)
        e_col = e[:, x - lo] if lo <= x < hi else np.zeros(H)
        rows = np.arange(H)
        ok_cut = both[rows, path - lo]
        e_cut = e[rows, path - lo]
        s.update(path_min=int(path.min()), path_max=int(path.max()),
                 cost_col=round(float(e_col[ok_col].mean()), 1) if ok_col.any() else None,
                 cost_cut=round(float(e_cut[ok_cut].mean()), 1) if ok_cut.any() else None, cells=int(move.sum()))
        rec["seams"].append(s)
    return out, changed, rec
