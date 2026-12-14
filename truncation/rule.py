"""Truncation: is the top of the central building inside the frame?

What it does
    One verdict per view, ``TRUNCATED``, ``COMPLETE``, ``OCCLUDED`` or ``NO_FACADE``, with every value it used. It reads
    the outputs of other v3 modules and computes only the two reads that no v3 module provides:
    1. the bounding box, area and centre column of the main building blob (whole blob rule);
    2. per column of the axis zone, the highest building row and the state of its top: visible (sky directly above),
       hidden (another class directly above), cut (the building reaches the cap row) or no vote (building above);
       the zone is the one of ``geometry.footline.zone_states``, whose ``column_feet`` reads the LOWEST building row of
       the same columns.

Inputs (computed elsewhere, never recomputed here)
    ``main_blob``  a binary building mask. Since 3.4.0 the run (``run/frames.py``) and ``pipeline.verdict_frame``
                   pass the building class of module 2's label map, ``segment(...) == segmentation.BUILDING``; the
                   earlier rule and its zero diff check (the thesis) read module 2's tuned mask,
                   ``segmentation.building_mask_tuned(prob, largest_only=True)``. Either mask is reduced to its largest
                   4-connected component (``segmentation.largest_component``) before the bbox is read.
    ``label_map``  module 2, ``segmentation.segment``: Cityscapes trainIds, read in the band above each column top.
    ``axis_mask``  optional: the separator's central building (``separation.separate(...).central``); when it is None
                   the axis reader uses the label map's building class, as the pitch study's "lab" variant.
    ``cap_row``    optional: rows above it are treated as absent (the pitch policy's zenith cap; 0 = no cap). The cap
                   belongs to the pitch policy, which passes it.

Method and sources
    Whole blob rule: the rule of an earlier implementation (Mask2Former variant), ported operation by
    operation: the blob touches the top edge (first row <= tolerance), its bbox centre lies in a central band of the
    width, and either (A) its bbox is tall and wide enough or (B) its area is dominant. Thresholds in
    ``config.TRUNCATION_WHOLE``. Zero diff measured on 859 TRAIN and VALIDATION masks (the thesis).
    Axis top reader: the zone |c - c_x| <= half of the pitch study, with ``half`` taken from module 3
    (``geometry.footline.HALF``). Each column votes with the dominant class of the ``band_px`` rows directly above its
    highest building row, the per column top state of an earlier implementation:
    band 40 px, frame top tolerance 3 px. The zone state applies the order of that implementation: the frame touch
    gate (at least 0.30 of the building columns cut), then the hidden share, then the sky share. Shares stay over the
    zone columns, where the earlier rule used the voting columns (the thesis).
    Cityscapes classes: Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.

What it never does
    It never segments, separates or loads a model; it never decides the next action (raise the pitch, move, fetch a
    second photo), which belongs to the caller (``pipeline.facade_views`` carries it as a flag); it never decides what
    a hidden top means (a tree, a pole, a wall): it reports OCCLUDED and the hiding classes, and the obstacles module
    or the view policy decides.
"""
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np

from .. import config
from ..geometry.footline import HALF as AXIS_HALF
from ..segmentation.labels import BUILDING, CITYSCAPES_LABELS
from ..segmentation.postprocess import largest_component

SKY = CITYSCAPES_LABELS.index("sky")
VEGETATION = CITYSCAPES_LABELS.index("vegetation")
TRUNCATED, COMPLETE, OCCLUDED, NO_FACADE = "TRUNCATED", "COMPLETE", "OCCLUDED", "NO_FACADE"
CLEAR, NOT_CLEAR, NO_BUILDING = "CLEAR", "NOT_CLEAR", "NO_BUILDING"
VISIBLE, HIDDEN, CUT, NO_VOTE = "VISIBLE", "HIDDEN", "CUT", "NO_VOTE"
# Column states of the whole width reader (3.3), the names of an earlier width rule.
W_SKY, HIDDEN_VEG, HIDDEN_BLD, HIDDEN_OTHER = "SKY", "HIDDEN_VEG", "HIDDEN_BLD", "HIDDEN_OTHER"
BLD_TO_TOP, STACK_FRAMED, NEIGHBOUR = "BLD_TO_TOP", "STACK_FRAMED", "NEIGHBOUR"
WIDTH_STATES = (CUT, W_SKY, HIDDEN_VEG, HIDDEN_BLD, HIDDEN_OTHER, BLD_TO_TOP, STACK_FRAMED, NEIGHBOUR)


@dataclass
class TruncationVerdict:
    """One view's answer. ``verdict`` is the combined one; ``whole``, ``axis`` and ``width`` keep each read with its
    values (``width`` empty when no separator mask is given)."""
    verdict: str
    combine: str
    whole: dict = field(default_factory=dict)
    axis: dict = field(default_factory=dict)
    width: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    version: str = config.TRUNCATION_VERSION


def _binary(mask, name):
    """A 2-D 0/1 view of ``mask``: bool or integer as given (non zero = 1); float only when every value is 0 or 1
    (a probability map or NaN is refused, never thresholded here)."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError("%s must be 2-D, got shape %s" % (name, m.shape))
    if m.dtype.kind == "f" and not np.isin(m, (0.0, 1.0)).all():
        raise ValueError("%s is a float array with values other than 0 and 1 (probability map or NaN)" % name)
    if m.dtype.kind not in "biuf":
        raise ValueError("%s has dtype %s, expected bool, integer or 0/1 float" % (name, m.dtype))
    return m != 0


def _cap(cap_row, h):
    if isinstance(cap_row, (bool, np.bool_)) or not (isinstance(cap_row, (Integral, np.integer)) or
                                                      (isinstance(cap_row, (float, np.floating)) and
                                                       float(cap_row).is_integer())):
        raise ValueError("cap_row must be an integer row, got %r" % (cap_row,))
    cap = int(cap_row)
    if not 0 <= cap < h:
        raise ValueError("cap_row %r outside the image height %d" % (cap_row, h))
    return cap


def blob_values(main_blob):
    """``dict(found, min_row, min_col, max_row, max_col, area, centre_col, height, width, dropped_px)`` of the main blob.

    The input is first reduced to its largest 4-connected component (``segmentation.largest_component``), as the
    earlier implementation read one region; ``dropped_px`` counts the pixels of the other components (0 for module 2's
    ``largest_only=True`` mask). ``max_row`` and ``max_col`` are exclusive, as ``skimage.measure.regionprops(...).bbox``;
    ``centre_col`` is the bbox centre ``(min_col + max_col) / 2``, as the earlier implementation. An empty blob gives
    ``found`` False and None values."""
    full = _binary(main_blob, "main_blob")
    h, w = full.shape
    m = largest_component(full).astype(bool) if full.any() else full
    dropped = int(full.sum() - m.sum())
    rows = np.flatnonzero(m.any(axis=1))
    if rows.size == 0:
        return dict(found=False, min_row=None, min_col=None, max_row=None, max_col=None, area=0, centre_col=None,
                    height=h, width=w, dropped_px=dropped)
    cols = np.flatnonzero(m.any(axis=0))
    min_r, max_r, min_c, max_c = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    return dict(found=True, min_row=min_r, min_col=min_c, max_row=max_r, max_col=max_c, area=int(m.sum()),
                centre_col=(min_c + max_c) / 2.0, height=h, width=w, dropped_px=dropped)


def whole_blob_truncated(values, params=None):
    """The earlier implementation's rule on ``blob_values``: True when the blob indicates significant truncation.
    An empty blob is never truncated (the earlier implementation returned False for a missing region)."""
    p = params if params is not None else config.TRUNCATION_WHOLE
    if not values["found"]:
        return False
    h, w = values["height"], values["width"]
    if not values["min_row"] <= p["tolerance_top_edge_pixels"]:
        return False
    if not w * p["central_band_start_ratio"] <= values["centre_col"] <= w * p["central_band_end_ratio"]:
        return False
    bbox_h = values["max_row"] - values["min_row"]
    bbox_w = values["max_col"] - values["min_col"]
    scenario_a = (bbox_h / h if h > 0 else 0) >= p["min_visible_height_ratio_A"] and \
                 (bbox_w / w if w > 0 else 0) >= p["significant_width_ratio_A"]
    scenario_b = (values["area"] / (h * w) if h * w > 0 else 0) >= p["dominant_pixel_area_B"]
    return bool(scenario_a or scenario_b)


def column_top_state(column_labels, r_b, cap, band_px, tol_px=None):
    """``(state, vote)`` of one column whose highest building row is ``r_b``: ``r_b <= cap + tol_px`` = CUT (the top
    touches the cap row or the frame top, within the earlier ``frame_top_tol_px``; default
    ``config.TRUNCATION_AXIS["frame_top_tol_px"]``); otherwise the vote is the dominant class of the rows
    ``max(cap, r_b - band_px)`` to ``r_b - 1`` (ties to the smallest class id, as ``np.unique`` then ``argmax`` in the
    earlier implementation): sky = VISIBLE, building = NO_VOTE, any other class = HIDDEN."""
    tol = config.TRUNCATION_AXIS["frame_top_tol_px"] if tol_px is None else tol_px
    if r_b <= cap + tol:
        return CUT, None
    band = column_labels[max(cap, r_b - band_px):r_b]
    vals, counts = np.unique(band, return_counts=True)
    vote = int(vals[np.argmax(counts)])
    if vote == SKY:
        return VISIBLE, vote
    if vote == BUILDING:
        return NO_VOTE, vote
    return HIDDEN, vote


def axis_top(mask, label_map, cap_row=0, half=AXIS_HALF, params=None):
    """Axis top reader. For each column with |c - c_x| <= ``half`` (c_x = (W - 1) / 2): r_b = highest ``mask`` row at
    or below ``cap_row`` and its top state (``column_top_state``).

    Returns ``dict(state, reason, n_cols, share_building, share_top_visible, share_hidden, share_cut, share_no_vote,
    share_touch, share_vegetation_above, hidden_by, top_row_median, top_row_median_all, cap_row)``. Shares are over
    the zone columns, rounded to 3 decimals, except ``share_touch``, the CUT columns over the columns WITH building
    (the earlier ``frac_touch``); ``share_vegetation_above`` is the share of columns whose vote is vegetation;
    ``hidden_by`` maps each hiding class name to its share. ``state`` (``reason``): NO_BUILDING when the building share
    is below ``min_share`` ("no_building"); else NOT_CLEAR when ``share_touch`` is at least ``frame_top_column_frac``
    ("frame_touch", the earlier frame touch gate); else OCCLUDED when the hidden share is at least ``occluded_share``
    ("hidden"); else CLEAR when the top visible share is at least ``min_share`` ("top_visible"); else NOT_CLEAR
    ("no_majority"). ``top_row_median`` is the median r_b over the VISIBLE columns (the roof row; None when there is
    none); ``top_row_median_all`` over every column with building."""
    p = params if params is not None else config.TRUNCATION_AXIS
    m = _binary(mask, "mask")
    lab = np.asarray(label_map)
    if lab.ndim != 2 or lab.dtype.kind not in "iu":
        raise ValueError("label_map must be a 2-D integer array of trainIds, got shape %s dtype %s"
                         % (lab.shape, lab.dtype))
    h, w = m.shape
    if lab.shape != (h, w):
        raise ValueError("mask %s and label map %s differ in size" % (m.shape, lab.shape))
    cap = _cap(cap_row, h)
    c_x = (w - 1) / 2.0
    cols = np.flatnonzero(np.abs(np.arange(w) - c_x) <= half)
    sub = m[cap:, cols]
    has = sub.any(axis=0)
    r_b = cap + np.argmax(sub, axis=0)                      # highest building row per column (meaningful where has)
    states, votes = [], []
    for j, c in enumerate(cols):
        s, v = column_top_state(lab[:, c], int(r_b[j]), cap, p["band_px"], p["frame_top_tol_px"]) if has[j] \
            else (None, None)
        states.append(s)
        votes.append(v)
    n = len(cols)
    share = lambda s: round(sum(x == s for x in states) / n, 3)
    hidden_votes = [v for s, v in zip(states, votes) if s == HIDDEN]
    hidden_by = {CITYSCAPES_LABELS[k]: round(hidden_votes.count(k) / n, 3) for k in sorted(set(hidden_votes))}
    visible_rows = [int(r_b[j]) for j in range(n) if states[j] == VISIBLE]
    out = dict(n_cols=n, share_building=round(has.sum() / n, 3), share_top_visible=share(VISIBLE),
               share_hidden=share(HIDDEN), share_cut=share(CUT), share_no_vote=share(NO_VOTE),
               share_touch=round(states.count(CUT) / has.sum(), 3) if has.any() else 0.0,
               share_vegetation_above=round(sum(v == VEGETATION for v in votes) / n, 3), hidden_by=hidden_by,
               top_row_median=float(np.median(visible_rows)) if visible_rows else None,
               top_row_median_all=float(np.median(r_b[has])) if has.any() else None, cap_row=cap)
    if out["share_building"] < p["min_share"]:
        out["state"], out["reason"] = NO_BUILDING, "no_building"
    elif out["share_touch"] >= p["frame_top_column_frac"]:
        out["state"], out["reason"] = NOT_CLEAR, "frame_touch"
    elif out["share_hidden"] >= p["occluded_share"]:
        out["state"], out["reason"] = OCCLUDED, "hidden"
    elif out["share_top_visible"] >= p["min_share"]:
        out["state"], out["reason"] = CLEAR, "top_visible"
    else:
        out["state"], out["reason"] = NOT_CLEAR, "no_majority"
    return out


def width_column_state(column_labels, r_b, cap, params=None):
    """State of one column of the target mask whose highest row is ``r_b`` (the column rule of an earlier width reader).

    CUT when ``r_b <= cap + frame_top_tol_px``; SKY when a sky pixel lies in rows ``max(cap, r_b - sky_adjacent_px - 1)``
    to ``r_b - 1``; otherwise by the class right above the top: vegetation HIDDEN_VEG; building walked up through its
    building pixels to row ``r``: BLD_TO_TOP when ``r <= cap + frame_top_tol_px`` (the building above reaches the
    frame top), STACK_FRAMED when a sky pixel lies in rows ``max(cap, r - sky_adjacent_px)`` to ``r``, else HIDDEN_BLD;
    any other class HIDDEN_OTHER. Both sky windows hold ``sky_adjacent_px + 1`` rows: exact windows of the earlier rule,
    kept so that the labels reproduce."""
    p = params if params is not None else config.TRUNCATION_WIDTH
    tol, adj = p["frame_top_tol_px"], p["sky_adjacent_px"]
    if r_b <= cap + tol:
        return CUT
    if np.any(column_labels[max(cap, r_b - adj - 1):r_b] == SKY):
        return W_SKY
    above = column_labels[r_b - 1]
    if above == VEGETATION:
        return HIDDEN_VEG
    if above != BUILDING:
        return HIDDEN_OTHER
    r = r_b - 1
    while r >= cap and column_labels[r] == BUILDING:
        r -= 1
    if r <= cap + tol:
        return BLD_TO_TOP
    if np.any(column_labels[max(cap, r - adj):r + 1] == SKY):
        return STACK_FRAMED
    return HIDDEN_BLD


def width_top(mask, label_map, cap_row=0, params=None):
    """Whole width reader: the top state over EVERY column of ``mask`` (the separator's central building), not only the
    axis zone, so that a facade cut at one end and framed in the middle is seen as cut.

    Per column with mask pixels at or below ``cap_row``: r_b = highest mask row, state ``width_column_state``. Then the
    runs of adjacent BLD_TO_TOP columns starting or ending within ``side_edge_cols`` of the mask's first or last column
    become NEIGHBOUR (the taller building the target abuts, or the target leaving the frame sideways, which is not
    truncation) and leave the count. Returns ``dict(state, reason, label, n_cols, n_counted, counts, framed_share,
    top_row_median, cap_row)``; ``counts`` maps every state in ``WIDTH_STATES`` to its number of columns. ``state``
    (``reason``, ``label``): NO_BUILDING for an empty mask ("no_building", None); NOT_CLEAR when CUT plus BLD_TO_TOP
    columns are at least ``cut_columns_min`` ("frame_touch" when any column is CUT, else "building_to_top"; "N");
    CLEAR when (SKY + STACK_FRAMED) over the non NEIGHBOUR columns is at least ``min_share`` ("top_visible", "Y");
    else OCCLUDED ("hidden", "O"). ``top_row_median`` is the median r_b of the SKY columns (None when there is none)."""
    p = params if params is not None else config.TRUNCATION_WIDTH
    m = _binary(mask, "mask")
    lab = np.asarray(label_map)
    if lab.ndim != 2 or lab.dtype.kind not in "iu":
        raise ValueError("label_map must be a 2-D integer array of trainIds, got shape %s dtype %s"
                         % (lab.shape, lab.dtype))
    h, w = m.shape
    if lab.shape != (h, w):
        raise ValueError("mask %s and label map %s differ in size" % (m.shape, lab.shape))
    cap = _cap(cap_row, h)
    sub = m[cap:]
    cols = np.flatnonzero(sub.any(axis=0))
    counts = dict.fromkeys(WIDTH_STATES, 0)
    if cols.size == 0:
        return dict(state=NO_BUILDING, reason="no_building", label=None, n_cols=0, n_counted=0, counts=counts,
                    framed_share=0.0, top_row_median=None, cap_row=cap)
    r_b = cap + np.argmax(sub[:, cols], axis=0)
    st = {int(c): width_column_state(lab[:, c], int(r), cap, p) for c, r in zip(cols, r_b)}
    lo, hi, edge = int(cols[0]), int(cols[-1]), p["side_edge_cols"]
    runs = []
    for c in sorted(c for c, s in st.items() if s == BLD_TO_TOP):
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    for a, z in runs:
        if a - lo <= edge or hi - z <= edge:
            for c in range(a, z + 1):
                st[c] = NEIGHBOUR
    for s in st.values():
        counts[s] += 1
    n = len(st) - counts[NEIGHBOUR]
    framed = (counts[W_SKY] + counts[STACK_FRAMED]) / n if n else 0.0
    sky_rows = [int(r) for c, r in zip(cols, r_b) if st[int(c)] == W_SKY]
    out = dict(n_cols=len(st), n_counted=n, counts=counts, framed_share=round(framed, 3),
               top_row_median=float(np.median(sky_rows)) if sky_rows else None, cap_row=cap)
    if counts[CUT] + counts[BLD_TO_TOP] >= p["cut_columns_min"]:
        out["state"], out["label"] = NOT_CLEAR, "N"
        out["reason"] = "frame_touch" if counts[CUT] else "building_to_top"
    elif framed >= p["min_share"]:
        out["state"], out["reason"], out["label"] = CLEAR, "top_visible", "Y"
    else:
        out["state"], out["reason"], out["label"] = OCCLUDED, "hidden", "O"
    return out


def verdict(main_blob, label_map=None, axis_mask=None, cap_row=0, combine=None, whole_params=None, axis_params=None,
            width_params=None):
    """The view's verdict from the outputs of module 2 (and the separator, when ``axis_mask`` is given).

    ``combine`` (default ``config.TRUNCATION_COMBINE``):
      "whole"  NO_FACADE when the main blob is empty, TRUNCATED when the whole blob rule fires, else COMPLETE;
      "axis"   NO_FACADE when the axis has no building, OCCLUDED when its top is hidden, COMPLETE when its top is
               visible, else TRUNCATED;
      "both"   NO_FACADE when the main blob is empty or the axis has no building; TRUNCATED when the whole blob rule
               fires; then COMPLETE when the axis top is visible, OCCLUDED when it is hidden, else TRUNCATED.
               ``whole["truncated"]`` stays in the answer, so a caller can see a firing whole rule under NO_FACADE.
      "width"  the whole width reader on ``axis_mask`` (3.3): NO_FACADE when the mask is empty, TRUNCATED when a column
               is cut or runs to the frame top, COMPLETE when the framed share is reached, else OCCLUDED.
    The axis read needs ``label_map``; in "whole" mode it is computed only when ``label_map`` is given (reported). The
    width read needs ``label_map`` and ``axis_mask``; it is computed (reported) whenever both are given."""
    mode = combine if combine is not None else config.TRUNCATION_COMBINE
    if mode not in config.TRUNCATION_COMBINE_MODES:
        raise ValueError("combine must be one of %s, got %r" % (config.TRUNCATION_COMBINE_MODES, mode))
    if mode == "width" and axis_mask is None:
        raise ValueError("combine 'width' needs axis_mask, the separator's central building")
    wp = whole_params if whole_params is not None else config.TRUNCATION_WHOLE
    ap = axis_params if axis_params is not None else config.TRUNCATION_AXIS
    dp = width_params if width_params is not None else config.TRUNCATION_WIDTH
    values = blob_values(main_blob)
    whole = dict(values, truncated=whole_blob_truncated(values, wp))
    axis, width = {}, {}
    if label_map is not None:
        lab = np.asarray(label_map)
        if lab.shape != (values["height"], values["width"]):
            raise ValueError("main_blob %s and label map %s differ in size"
                             % ((values["height"], values["width"]), lab.shape))
        mask = axis_mask if axis_mask is not None else (lab == BUILDING)
        axis = dict(axis_top(mask, lab, cap_row, AXIS_HALF, ap), mask="separator_central" if axis_mask is not None
                    else "label_building")
        if axis_mask is not None:
            width = width_top(axis_mask, lab, cap_row, dp)
    elif mode != "whole" or axis_mask is not None:
        raise ValueError("combine %r with axis_mask needs the module 2 label map" % mode if axis_mask is not None
                         else "combine %r needs the module 2 label map" % mode)
    if mode == "whole":
        v = NO_FACADE if not values["found"] else TRUNCATED if whole["truncated"] else COMPLETE
    elif mode == "width":
        v = {NO_BUILDING: NO_FACADE, OCCLUDED: OCCLUDED, CLEAR: COMPLETE}.get(width["state"], TRUNCATED)
    elif mode == "axis":
        v = {NO_BUILDING: NO_FACADE, OCCLUDED: OCCLUDED, CLEAR: COMPLETE}.get(axis["state"], TRUNCATED)
    elif not values["found"] or axis["state"] == NO_BUILDING:
        v = NO_FACADE
    elif whole["truncated"]:
        v = TRUNCATED
    else:
        v = {OCCLUDED: OCCLUDED, CLEAR: COMPLETE}.get(axis["state"], TRUNCATED)
    return TruncationVerdict(verdict=v, combine=mode, whole=whole, axis=axis, width=width,
                             params=dict(whole=dict(wp), axis=dict(ap), width=dict(dp), axis_half=AXIS_HALF))
