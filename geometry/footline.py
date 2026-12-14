"""Wall foot row of a levelled street-level tile, from a semantic label map (module 3).

What it does
  Given the Cityscapes label map of a LEVEL tile (pitch 0, roll 0, known horizontal field of view), returns the image
  row, in rows below the horizon, where the facade meets the ground at the optical axis column, or a named rejection.
  ``level_tile`` produces such a tile from a module 1a crop and a module 0 tilt measurement and refuses unless the tilt
  is MEASURED. At the axis column of a level pinhole, row = F tan(e) with e the elevation of the foot below the horizon
  (``camera.elevation_of_pixel``; F = (W/2) / tan(FOV/2), the formula of ``camera.focal_px``), so the camera height above the foot is
  h = D * row / F for a ground distance D (pinhole geometry, Hartley and Zisserman 2004, chapter 6).

How (method)
  Per column c with |c - c_x| <= window, r_b is the lowest building pixel below the horizon; the column is accepted only
  if the label of row r_b + 1 is ground (road, sidewalk, terrain). Its foot is y_c = (r_b + 0.5) - c_y rows below the
  horizon. The wall/ground intersection of a planar wall on planar ground is a straight image line, so the accepted
  (c, y_c) are fitted by RANSAC (band +-band rows, ``draws`` draws, seed ``seed``) then least squares on the inliers;
  the foot row is the line at the axis. Optional edge variant (``record["B1e"]``) uses the grey image.
  Guards (a wall turned by psi from the image plane gives a foot line of slope -(a / F) tan psi at the axis; derived
  here, not stated in the source: the wall's horizontal direction d = (cos psi, 0, sin psi) has vanishing point
  v = K d (Hartley and Zisserman 2004, section 8.6.1, result 8.20) on the horizon at x = F cot psi, and the foot line
  joins (0, a) to that point): G1 the inlier columns bracket the axis; G2 |b| - k_se * se_b <= (|a| / F) tan psi_max.
  Rejections: no_ground_contact, too_few_inliers, axis_not_bracketed, slope_out_of_bound.
  ``detect`` is the default configuration: the rule above, then G3z on the zone |c - c_x| <= 20. Each
  zone column is ``+`` (on the line), ``-`` (off it: accepted and off, or no accepted contact but a floor behind the plane,
  the floor test) or ``.`` (unknown); R-a ``axis_off_line`` (n_off >= 8 and n_off >= n_in), R-b ``axis_core_off_line``
  (the axis run holds 8 OFF columns), R-c ``axis_unsupported`` (n_in < 8). Two blocks are recorded after the verdict and
  never set the rejection: ``floor_shadow`` (the G3z verdict with the floor test off) and ``ls_band`` (zone columns within
  the band of the published least-squares line). ``detect_from_labels`` stays the rule above (no G3z).

Sources
  Rule: Yan, Y. and Huang, B. (2022), "Estimation of building height using a single street view image via deep neural
  networks", ISPRS J. Photogramm. Remote Sens. 192, 83-98 (p.4: the bottom end point of a building line is "a lower
  pixel that lies on the border with the ground"; p.12: "the sidewalk and the road classes were regarded as ground").
  Labels: Cheng et al., CVPR 2022 (Mask2Former); Cordts et al., CVPR 2016 (Cityscapes), as module 2 loads them.
  Window, band, min_inliers, edge_half, k_se and psi_max are our own choices, not sourced; their sensitivity was
  measured. G3z (zone +-20 columns, m_ev = 8, the floor behind the plane) is our own, not sourced; the consensus
  argument is Fischler, M. A. and Bolles, R. C. (1981), Commun. ACM 24(6), 381-395, p.383; the ground-behind-the-plane geometry y = F h / d is Yan and Huang (2022) eq. 15, p.87; m_ev = 8 follows the Mask2Former
  mask stride, Cheng et al. (2022), CVPR, section 4.1, p.5 (one mask cell is 2.5 columns of a 640 px tile).

Scope of the implementation
  The base detector and guards (B1, G1, G2) and the guards added later (G3z and the floor test, the two record blocks)
  are implemented as one default configuration. Only the code that the default configuration executes is kept: a
  coverage run on 74 stored label maps decides, and on those maps ``detect_from_labels`` and ``detect`` reproduce the
  records of the earlier base detector and default configuration field for field. A further guard G3, a refit R and a
  between-station variant (which needs registered neighbours) are not implemented, because the default configuration
  never reaches them.

What it never does
  The target, by definition: the foot of the first surface labelled "building" at the optical
  axis. Low walls, fences and hedges in front are not targets; a boundary wall that the segmenter labels "building" is
  the target, and a building set back behind it gets the wall's foot. It does not know a sloping street, nor a
  tile with no facade at the axis. ``detect`` rejects a recessed bay; a recessed front at the axis beside a
  projecting shop and a door threshold behind a bollard are read on the first building surface. No accepted foot
  has a metric truth; against a blind human reference 0.71 of the accepted feet lie within 3 rows (measured on a
  stored set of tiles).
  It accepts only levelled tiles: it cannot check this itself, so the caller must pass a tile
  from ``level_tile`` (or a tile whose tilt it has measured). It never reads the network and never loads a model
  unless ``detect_from_image`` is called without a segmenter (then module 2 on CPU, offline). It does not use the row
  when ``ok`` is False. Pixels of a levelled tile with no source pixel (``LevelTile.valid`` False) must be passed as
  ``valid=`` to ``detect`` (or ``detect_from_labels``): they are then treated exactly like the tile bottom (no ground below).

References
  Hartley, R. and Zisserman, A. (2004), "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press.
  Yan, Y. and Huang, B. (2022), "Estimation of building height using a single street view image via deep neural
    networks", ISPRS Journal of Photogrammetry and Remote Sensing 192, 83-98.
  Fischler, M. A. and Bolles, R. C. (1981), "Random sample consensus: a paradigm for model fitting with applications to
    image analysis and automated cartography", Communications of the ACM 24(6), 381-395.
  Cheng, B., Misra, I., Schwing, A. G., Kirillov, A. and Girdhar, R. (2022), "Masked-attention Mask Transformer for
    Universal Image Segmentation", CVPR 2022.
  Cordts, M. et al. (2016), "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .. import config
from . import camera as _camera


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("footline needs OpenCV: pip install .[tilt] or .[seg] (opencv)") from exc
    return cv2


WINDOW, BAND, MIN_INLIERS, EDGE_HALF, DRAWS, SEED = 160, 3.0, 40, 4, 500, 0
K_SE, PSI_MAX_DEG = 3.0, 20.0
BUILDING = ("building",)
GROUND = ("road", "sidewalk", "terrain")

# Rejection reasons, in the order they are tested.
NO_GROUND_CONTACT = "no_ground_contact"        # fewer than two columns where a building pixel sits on ground
TOO_FEW_INLIERS = "too_few_inliers"            # the RANSAC line has fewer than min_inliers columns
AXIS_NOT_BRACKETED = "axis_not_bracketed"      # G1 false: the inlier columns do not span the axis
SLOPE_OUT_OF_BOUND = "slope_out_of_bound"      # G2 false: the line turns more than psi_max from the image plane


@dataclass
class FootResult:
    """Foot of the wall at the axis column. ``row`` is in rows below the horizon, None when no line was fitted or the
    line kept fewer than ``min_inliers`` columns, and KEPT when a guard or a G3z rule rejects the line (for diagnosis):
    a caller uses ``row`` only when ``ok`` is True. ``rejection`` is None when the row passed both guards (or
    ``use_guard`` is False) and, in ``detect`` with ``half`` not None, the G3z rules. ``record`` holds the fields of the json records of a run;
    the arrays are per column of the window: ``cols``, ``y_c`` (foot candidate), ``accepted`` (building on ground),
    ``inlier`` (on the line; False where not accepted); ``ground_mask`` is the (h, w) mask of the ground labels."""
    row: float = None
    rejection: str = None
    record: dict = field(default_factory=dict)
    cols: np.ndarray = None
    y_c: np.ndarray = None
    accepted: np.ndarray = None
    inlier: np.ndarray = None
    ground_mask: np.ndarray = None

    @property
    def ok(self):
        return self.rejection is None


def geometry(h, w, fov_deg=90.0):
    """``(c_y, c_x, F)`` of a level pinhole image of h x w pixels and horizontal field of view ``fov_deg``.

    ``c_y`` and ``c_x`` are in INDEX coordinates ((h - 1) / 2, (w - 1) / 2), the corner coordinate centre h / 2, w / 2
    of ``camera.py`` minus half a pixel, because the rows and columns of this module are array indices."""
    return (h - 1) / 2.0, (w - 1) / 2.0, (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def column_feet(lab, building_ids, ground_ids, c_y, c_x, window=WINDOW):
    """``(cols, y_c, accepted, reason)`` over |c - c_x| <= window; reason is the label id under the lowest building
    pixel, -1 where the building reaches the image bottom, -2 where there is no building below the horizon."""
    h, w = lab.shape
    # Clipped to the image (at the default window of 160, a width under 320 asked for columns that do not exist); a no-op
    # at 640.
    cols = np.arange(max(0, int(np.ceil(c_x - window))), min(w - 1, int(np.floor(c_x + window))) + 1)
    sub = lab[:, cols]
    isb = np.isin(sub, building_ids) & (np.arange(h) > c_y)[:, None]
    has = isb.any(axis=0)
    r_b = h - 1 - np.argmax(isb[::-1], axis=0)
    under = np.where(r_b + 1 < h, sub[np.minimum(r_b + 1, h - 1), np.arange(len(cols))], -1)
    reason = np.where(has, under, -2)
    accepted = has & np.isin(reason, ground_ids)
    return cols, (r_b + 0.5) - c_y, accepted, reason


def fit_line(c, y, c_x, band=BAND, draws=DRAWS, seed=SEED):
    """RANSAC line ``y = a + b (c - c_x)`` then least squares on the inliers; ``(a, b, inlier mask)`` or ``None``."""
    if len(c) < 2:
        return None
    x = np.asarray(c, float) - c_x
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(draws):
        i, j = rng.choice(len(x), 2, replace=False)
        if x[i] == x[j]:
            continue
        b = (y[j] - y[i]) / (x[j] - x[i])
        inl = np.abs(y - (y[i] + b * (x - x[i]))) <= band
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 2:
        return None
    b, a = np.polyfit(x[best], y[best], 1)
    return float(a), float(b), best


def edge_feet(grey, cols, y_c, c_y, half=EDGE_HALF):
    """Per column the border row of the largest |forward difference| of the smoothed grey within +-half rows."""
    cv2 = _cv2()
    g = cv2.GaussianBlur(grey.astype(np.float32), (3, 3), 0)
    d = np.abs(np.diff(g, axis=0))            # d[r] sits on the border between rows r and r + 1
    out = []
    for c, y in zip(cols, y_c):
        rb = int(round(y + c_y - 0.5))        # r_b of the label border
        r0, r1 = max(0, rb - half), min(d.shape[0] - 1, rb + half)
        out.append(r0 + int(np.argmax(d[r0:r1 + 1, c])) + 0.5 - c_y)
    return np.asarray(out)


def guard(cols, y, a, b, c_x, focal, k_se=K_SE, psi_max_deg=PSI_MAX_DEG):
    """``dict(G1, G2, guard, se_b, bound, span)`` for the inlier columns, their rows and the fitted line a + b x."""
    x = np.asarray(cols, float) - c_x
    y = np.asarray(y, float)
    n = len(x)
    r = y - (a + b * x)
    sxx = float(np.sum((x - x.mean()) ** 2))
    se_b = float(np.sqrt(np.sum(r ** 2) / (n - 2) / sxx)) if n > 2 and sxx > 0 else float("inf")
    bound = abs(a) / focal * np.tan(np.radians(psi_max_deg))
    g1 = bool(x.min() <= 0.0 <= x.max())
    g2 = bool(abs(b) - k_se * se_b <= bound)
    return dict(G1=g1, G2=g2, guard=g1 and g2, se_b=round(se_b, 5), bound=round(float(bound), 5),
                span=[float(x.min() + c_x), float(x.max() + c_x)])


def _mask_invalid(labels, valid):
    """Labels with the pixels of ``valid`` False replaced by the sentinel -1 of the tile bottom;
    ``valid=None`` returns ``labels`` untouched. Shared by ``detect_from_labels`` and ``detect`` so that the rule and the
    zone test of ``detect`` read the same masked map."""
    if valid is None:
        return labels
    valid = np.asarray(valid, bool)
    if valid.shape != labels.shape:
        raise ValueError("valid %s and labels %s differ in shape" % (valid.shape, labels.shape))
    return np.where(valid, labels, -1)


def detect_from_labels(labels, label_names, grey=None, fov_deg=90.0, window=WINDOW, band=BAND,
                       min_inliers=MIN_INLIERS, ground=GROUND, building=BUILDING, use_guard=True, valid=None):
    """Foot of the wall from a label map ``labels`` (h, w) whose ids index ``label_names`` (the segmenter's id2label
    in id order). ``grey`` (h, w) enables the edge variant ``record["B1e"]``. ``valid`` (h, w) bool, optional: False
    where the tile has no source pixel (``LevelTile.valid``); those labels are replaced by the sentinel -1 that
    ``column_feet`` already uses for the tile bottom, so a column whose building ends at an invalid pixel has no ground
    contact, exactly as at the tile bottom, and an invalid pixel is neither building nor ground. ``valid=None`` leaves
    the labels untouched. Returns a ``FootResult``."""
    names = list(label_names)
    missing = [n for n in tuple(building) + tuple(ground) if n not in names]
    if missing:
        raise ValueError("label classes %s are not in the segmenter's labels %s" % (missing, names))
    building_ids = [names.index(n) for n in building]
    ground_ids = [names.index(n) for n in ground]
    # int64 at entry: in a uint8 map the sentinels -1 and -2 of column_feet wrap to 255 and 254.
    labels = _mask_invalid(np.asarray(labels).astype(np.int64, copy=False), valid)
    if grey is not None and np.shape(grey) != labels.shape:
        raise ValueError("grey %s and labels %s differ in shape" % (np.shape(grey), labels.shape))
    c_y, c_x, focal = geometry(labels.shape[0], labels.shape[1], fov_deg)
    cols, y_c, acc, reason = column_feet(labels, building_ids, ground_ids, c_y, c_x, window)
    rec = dict(n_cols=int(len(cols)), n_accepted=int(acc.sum()),
               reasons={names[k] if k >= 0 else ("tile_bottom" if k == -1 else "no_building"): int(n)
                        for k, n in zip(*np.unique(reason[~acc], return_counts=True))})
    res = FootResult(record=rec, cols=cols, y_c=y_c, accepted=acc, inlier=np.zeros(len(cols), bool),
                     ground_mask=np.isin(labels, ground_ids))
    fit = fit_line(cols[acc], y_c[acc], c_x, band)
    if fit is None or fit[2].sum() < min_inliers:
        rec.update(B1=None, B1e=None, inliers=0 if fit is None else int(fit[2].sum()), no_foot="inliers")
        res.rejection = NO_GROUND_CONTACT if acc.sum() < 2 else TOO_FEW_INLIERS
        return res
    a, b, inl = fit
    rec.update(B1=round(a, 3), slope=round(b, 5), inliers=int(inl.sum()))
    res.row = a
    res.inlier[np.flatnonzero(acc)[inl]] = True
    if grey is not None:
        ce, ye = cols[acc][inl], edge_feet(grey, cols[acc][inl], y_c[acc][inl], c_y)
        fe = fit_line(ce, ye, c_x, band)
        rec["B1e"] = None if fe is None or fe[2].sum() < min_inliers else round(fe[0], 3)
        rec["B1e_inliers"] = 0 if fe is None else int(fe[2].sum())
    else:
        rec.update(B1e=None, B1e_inliers=None)    # same keys with or without grey
    if use_guard:
        rec.update(guard(cols[acc][inl], y_c[acc][inl], a, b, c_x, focal))
        if not rec["G1"]:
            res.rejection = AXIS_NOT_BRACKETED
        elif not rec["G2"]:
            res.rejection = SLOPE_OUT_OF_BOUND
    return res


# --------------------------------------------------------------------------- default configuration
# Zone states, axis core, zone support, rules, floor shadow and least-squares band of the default configuration. A
# coverage run of the default configuration on 74 stored label maps decides what is kept: the axis support guard (G3),
# the refit functions (R) and the between-station variant are never reached and are not implemented.
HALF = MIN_INLIERS // 2                          # the zone is about the minimum consensus
M_EV = 8                                         # first integer above 7.5 columns: one wrong mask cell, half a cell of
#                                                  interpolation each side and one cell of margin (3 cells of 2.5 columns)
FLOOR_EXTRA = ("wall",)                          # a mislabelled floor or a free standing wall
AXIS_OFF_LINE = "axis_off_line"                  # R-a
AXIS_CORE_OFF_LINE = "axis_core_off_line"        # R-b
AXIS_UNSUPPORTED = "axis_unsupported"            # R-c
IN, OFF, UNKNOWN = "+", "-", "."


def zone_states(labels, label_names, result, c_y, c_x, half=HALF, band=BAND, building=BUILDING, ground=GROUND):
    """``(cols, states, floor_off)`` of the zone |c - c_x| <= half for a fitted ``FootResult`` (``row`` not None).
    ``states`` is a string, one of ``IN``, ``OFF``, ``UNKNOWN`` per zone column; ``floor_off`` marks the ``OFF``
    columns that come from a floor behind the plane (not accepted)."""
    names = list(label_names)
    missing = [n for n in tuple(building) + tuple(ground) + FLOOR_EXTRA if n not in names]
    if missing:
        raise ValueError("label set lacks the classes G3z needs: %s" % missing)
    lab = np.asarray(labels).astype(np.int64, copy=False)
    b_ids = [names.index(n) for n in building]
    g_ids = [names.index(n) for n in ground]
    f_ids = [names.index(n) for n in tuple(ground) + FLOOR_EXTRA]
    zone = np.abs(result.cols - c_x) <= half
    cols, y_c, _, reason = column_feet(lab, b_ids, g_ids, c_y, c_x, half)   # once
    keep = np.isin(cols, result.cols)                              # the zone clipped to the line's window
    cols, y_c, reason = cols[keep], y_c[keep], reason[keep]
    if not np.array_equal(cols, result.cols[zone]):
        raise ValueError("zone columns %s differ from the result's %s" % (cols, result.cols[zone]))
    acc, inl = result.accepted[zone], result.inlier[zone]
    r_b = np.rint(y_c + c_y - 0.5).astype(int)                     # lowest building row (column_feet: y_c = r_b + 0.5 - c_y)
    rows = np.arange(lab.shape[0])[:, None]
    floor = np.isin(lab[:, cols], f_ids) & (rows > r_b[None, :])
    f = np.argmax(floor, axis=0)                                   # first floor row under the building
    y_f = f - 0.5 - c_y
    line = result.row + result.record["slope"] * (cols - c_x)
    floor_off = ~acc & (reason != -2) & floor.any(axis=0) & (y_f < line - band)
    states = np.where(inl, IN, np.where(acc | floor_off, OFF, UNKNOWN))
    return cols, "".join(states), floor_off


def axis_core(cols, states, c_x):
    """``OFF`` columns of the axis run, the longest over the axis columns (|c - c_x| <= 0.5). An ``OFF`` axis column:
    its run of consecutive ``OFF`` columns. An ``UNKNOWN`` axis column (occluded: a pole, the edge of a car): the
    interval of non-``IN`` columns around it, counting its ``OFF`` columns, so the nearest measured columns on each
    side stand for the axis (a 1-2 column occluder at the axis would otherwise give 0 and
    reopen recessed bays). An ``IN`` axis column: 0."""
    best = 0
    for i in np.flatnonzero(np.abs(cols - c_x) <= 0.5):
        if states[i] == IN:
            continue
        joins = (OFF,) if states[i] == OFF else (OFF, UNKNOWN)
        lo, hi = i, i
        while lo > 0 and states[lo - 1] in joins:
            lo -= 1
        while hi < len(states) - 1 and states[hi + 1] in joins:
            hi += 1
        best = max(best, states[lo:hi + 1].count(OFF))
    return best


def zone_support(labels, label_names, result, c_y, c_x, half=HALF, m_ev=M_EV, band=BAND, building=BUILDING,
                 ground=GROUND):
    """G3z on a fitted ``FootResult``: ``dict(rejection, n_in, n_off, n_off_floor, n_unknown, core, zone, states)``,
    ``rejection`` None when no rule fires."""
    cols, states, floor_off = zone_states(labels, label_names, result, c_y, c_x, half, band, building, ground)
    n_in, n_off = states.count(IN), states.count(OFF)
    core = axis_core(cols, states, c_x)
    if n_off >= m_ev and n_off >= n_in:
        rej = AXIS_OFF_LINE
    elif core >= m_ev:
        rej = AXIS_CORE_OFF_LINE
    elif n_in < m_ev:
        rej = AXIS_UNSUPPORTED
    else:
        rej = None
    return dict(rejection=rej, n_in=n_in, n_off=n_off, n_off_floor=int(floor_off.sum()),
                n_unknown=states.count(UNKNOWN), core=int(core),
                zone=[int(cols.min()), int(cols.max())] if len(cols) else None, states=states)


def rules(cols, states, c_x, m_ev=M_EV):
    """The G3z rules on a zone state string, as ``zone_support`` above: R-a, then R-b, then R-c; None when no rule
    fires."""
    n_in, n_off = states.count(IN), states.count(OFF)
    if n_off >= m_ev and n_off >= n_in:
        return AXIS_OFF_LINE
    if axis_core(cols, states, c_x) >= m_ev:
        return AXIS_CORE_OFF_LINE
    if n_in < m_ev:
        return AXIS_UNSUPPORTED
    return None


def floor_shadow(labels, label_names, res, c_y, c_x, half=HALF, m_ev=M_EV, band=BAND, building=BUILDING,
                 ground=GROUND):
    """``dict(rejection, n_off_floor, agrees)``: the G3z verdict with the floor test OFF (floor-off columns read
    ``UNKNOWN``), the number of floor-off columns, and whether it equals the G3z verdict ``res.record["zone"]
    ["rejection"]``. ``building`` and ``ground`` must be the caller's, as ``detect`` passes them to ``zone_support``,
    or the shadow sees another floor set."""
    cols, states, floor_off = zone_states(labels, label_names, res, c_y, c_x, half, band, building, ground)
    shadow = "".join(UNKNOWN if f else s for s, f in zip(states, floor_off))
    off = rules(cols, shadow, c_x, m_ev)
    return dict(rejection=off, n_off_floor=int(floor_off.sum()), agrees=off == res.record["zone"]["rejection"])


def ls_band_mask(res, c_x, half=HALF, band=BAND):
    """``(cols, accepted, near)`` over the zone |c - c_x| <= half: ``near`` marks the accepted columns within ``band``
    of the published line y = row + slope (c - c_x). One expression for ``ls_band`` and the overlays."""
    zone = np.abs(res.cols - c_x) <= half
    acc = res.accepted[zone]
    line = res.row + res.record["slope"] * (res.cols[zone] - c_x)
    return res.cols[zone], acc, acc & (np.abs(res.y_c[zone] - line) <= band)


def ls_band(res, c_x, half=HALF, band=BAND):
    """``dict(n_ls_band, n_accepted)``: accepted zone columns within ``band`` of the published line
    y = row + slope (c - c_x), and all accepted zone columns."""
    _, acc, near = ls_band_mask(res, c_x, half, band)
    return dict(n_ls_band=int(near.sum()), n_accepted=int(acc.sum()))


def detect(labels, label_names, grey=None, fov_deg=90.0, half=HALF, m_ev=M_EV, valid=None, **kw):
    """The default configuration: ``detect_from_labels`` (footline, G1, G2), then G3z with the floor test on
    a row that passed them, plus ``record["floor_shadow"]`` and ``record["ls_band"]`` on every record that reached
    G3z. ``half=None`` skips G3z and the blocks and returns ``detect_from_labels`` untouched. A G3z rule that fires sets
    ``rejection`` (``axis_off_line``, ``axis_core_off_line`` or ``axis_unsupported``); the two blocks never do.
    ``valid`` is the validity mask of ``level_tile``: it is applied once, so the rule and the zone test read the same
    map. Other keywords (window, band, min_inliers, ground, building, use_guard) go to ``detect_from_labels`` and,
    where the zone test uses them (band, building, ground), to the zone test."""
    labels = _mask_invalid(np.asarray(labels).astype(np.int64, copy=False), valid)
    res = detect_from_labels(labels, label_names, grey, fov_deg, **kw)
    if half is None or not res.ok:
        return res
    c_y, c_x, _ = geometry(*np.shape(labels), fov_deg)
    band = kw.get("band", BAND)
    z = zone_support(labels, label_names, res, c_y, c_x, half, m_ev, band, kw.get("building", BUILDING),
                     kw.get("ground", GROUND))
    res.record["zone"] = z
    if z["rejection"] is not None:
        res.rejection = z["rejection"]
    res.record["floor_shadow"] = floor_shadow(labels, label_names, res, c_y, c_x, half, m_ev, band,
                                              kw.get("building", BUILDING), kw.get("ground", GROUND))
    res.record["ls_band"] = ls_band(res, c_x, half, band)
    return res


def detect_from_image(img_bgr, segmenter=None, fov_deg=90.0, **kw):
    """Foot of the wall from a level BGR image. ``segmenter(img_bgr) -> (labels, id2label, ...)``; by default module 2
    (``segmentation.model.segment``, height 1024 setting, checkpoint loaded once per process on the CPU and offline:
    ``load(device="cpu", offline=True)``, the configuration of the reference runs; labels from the GPU have not
    been compared with the CPU recipe; BGR is converted to RGB for it). The rule is ``detect``, the default
    (``half=None`` in ``kw`` gives the rule of ``detect_from_labels``). Returns ``(FootResult, labels)``."""
    cv2 = _cv2()
    if segmenter is None:
        from ..segmentation import model as _seg
        from ..segmentation.labels import CITYSCAPES_LABELS
        seg_model = _seg.load(device="cpu", offline=True)

        def segmenter(img):
            return (_seg.segment(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), seg_model),
                    dict(enumerate(CITYSCAPES_LABELS)))
    out = segmenter(img_bgr)
    labels, id2label = out[0], out[1]
    names = [id2label[i] for i in range(len(id2label))]
    grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return detect(labels, names, grey, fov_deg, **kw), labels


# ------------------------------------------------------------------------------------------------ level tile
# The foot rule reads rows below the horizon, so its tile must be pitch 0 and roll 0. Module 0 provides the homography
# and the tilt measurement; ``level_tile`` applies them to an image.
TILT_NOT_MEASURED = "tilt_not_measured"        # the tilt verdict is not MEASURED: the level frame is unknown


@dataclass
class LevelTile:
    """``image`` is the levelled tile (same size as the crop; pixels with no source are 0), None on rejection.
    ``valid`` (H, W) bool is True where every source pixel of the bilinear sample exists; False on the band that the
    rotation leaves without a source (pass it to ``detect_from_labels(valid=...)``). ``rejection`` is None when the tile
    was produced. ``fov_deg`` is the horizontal field of view of the tile (that of the crop; a pure rotation keeps it)
    and ``homography`` the index coordinate matrix given to ``cv2.warpPerspective``."""
    image: np.ndarray = None
    rejection: str = None
    fov_deg: float = None
    homography: np.ndarray = None
    valid: np.ndarray = None

    @property
    def ok(self):
        return self.rejection is None


def level_tile(image, camera, tilt_estimate):
    """Warp a module 1a crop to pitch 0, roll 0 and zero offset at the same heading.

    ``image``: (H, W) or (H, W, 3) uint8, square. ``camera``: the dict of ``camera.camera_from_sidecar`` (width_px,
    fov_deg, heading_deg, pitch_deg). ``tilt_estimate``: the ``tilt.TiltEstimate`` of this panorama at this heading.
    The matrix is ``camera.to_index_homography(camera.homography_to_pitch_zero(width, fov, pitch, roll, offset))``,
    applied with bilinear interpolation. Refuses (``LevelTile.rejection == TILT_NOT_MEASURED``) unless the tilt verdict
    is MEASURED. Raises ValueError for an image that is not square or whose width differs from ``camera["width_px"]``,
    and for a tilt measured at another heading than the crop's (``config.TILT_HEADING_TOL_DEG``)."""
    cv2 = _cv2()
    img = np.asarray(image)
    if img.ndim not in (2, 3) or img.shape[0] != img.shape[1]:
        raise ValueError("level_tile needs a square image, got shape %s" % (img.shape,))
    width = int(camera["width_px"])
    if img.shape[1] != width:
        raise ValueError("image width %d differs from camera width_px %d" % (img.shape[1], width))
    if tilt_estimate.verdict != "MEASURED":
        return LevelTile(rejection=TILT_NOT_MEASURED, fov_deg=float(camera["fov_deg"]))
    est_heading, crop_heading = tilt_estimate.heading_deg, float(camera["heading_deg"])
    if est_heading is None or not (math.isfinite(est_heading) and math.isfinite(crop_heading)):
        raise ValueError("level_tile: heading must be finite (estimate %r, crop %r)" % (est_heading, crop_heading))
    if abs((crop_heading - est_heading + 180.0) % 360.0 - 180.0) > config.TILT_HEADING_TOL_DEG:
        raise ValueError("level_tile: the crop has heading %r, the tilt was estimated for heading %r: a tilt is defined "
                         "in the frame of one heading" % (crop_heading, est_heading))
    h_corner = _camera.homography_to_pitch_zero(width, camera["fov_deg"], camera["pitch_deg"], tilt_estimate.roll_deg,
                                                tilt_estimate.pitch_offset_deg)
    h_index = _camera.to_index_homography(h_corner)
    interp = cv2.INTER_LINEAR
    tile = cv2.warpPerspective(img, h_index, (img.shape[1], img.shape[0]), flags=interp,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.full(img.shape[:2], 255, np.uint8)
    valid = cv2.warpPerspective(ones, h_index, (img.shape[1], img.shape[0]), flags=interp,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0) == 255
    return LevelTile(image=tile, fov_deg=float(camera["fov_deg"]), homography=h_index, valid=valid)
