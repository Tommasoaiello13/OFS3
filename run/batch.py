"""A group of targets through the steps, in order. Metadata and frames in threads, GPU steps serial, compositions at most
``COMPOSE_WORKERS`` (two, ``--workers``) at once: two peak at 8.5 GB of commit, measured, next to the other work.

Each step is a function over the group: a step that does not apply to a target leaves its ``status`` alone. A target stops
at its first refusal, reason in its log. No stored choice decides, except the rungs of ``--rung-selection``.
"""
import gc
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import psutil
from PIL import Image

from .. import config, pipeline, weights
from ..geometry import geodesy, street_direction as sd
from ..orthophoto import canvas, extent, owner, product
from ..storeys import plane_check
from ..view_class import model as view_class
from . import buildings, case as case_module, decisions, frames as frames_module, grid, principal, select, sources
from .decisions import note

SELECT_WORKERS = 4
COMPOSE_WORKERS = 2
EDGE_PX = 2                 # a central instance this close to the frame edge is cut by the frame. Ours, unsourced
# Folder of ``<case>/plane_check.json`` files (``run --rung-selection``): a case whose file selects a rung is composed at
# that rung (``plane_check.forced_planes_of``, ``register.force_station``). None = every case at the run's own plane.
RUNG_SELECTION_DIR = None


@dataclass
class Target:
    name: str
    point: tuple
    label: str = ""
    status: str = "PENDING"
    reason: str = ""
    log: list = field(default_factory=list)
    occlusion: dict = field(default_factory=dict)     # role -> LOW / TALL / FULL, occlusion_class on the pitch 0 frame
    choice: select.Choice = None
    heading: float = None
    tiles: dict = field(default_factory=dict)
    frames30: list = field(default_factory=list)
    frames30_side: dict = field(default_factory=dict)  # {neighbour pano_id: owned FOV 30 frames} (config.SIDE_FROM_FOV30)
    seconds: float = None
    answers: dict = field(default_factory=dict)
    alerts: list = field(default_factory=list)        # [FALLBACK ALERT] lines printed while this target was composed
    d_foot_street: float = None                       # street reference (run/street.py street_reference): when set, it
                                                      # replaces the station's own foot distance as the depth bound of
                                                      # orthophoto/register.py (the street command's second pass)
    rule: str = ""                                    # "principal" or "neighbours", set when the main frame has been read
    sides: list = field(default_factory=list)         # sides the principal building asks for, "plus" and "minus"
    chained: dict = field(default_factory=dict)       # {outer role: the role before it in the chain, registered through}


class Clock:
    """Wall clock of each step, frames, cost and peak memory of the process."""

    def __init__(self):
        self.seconds, self.t0 = {}, time.time()

    def step(self, name, function, *args):
        t = time.time()
        out = function(*args)
        self.seconds[name] = self.seconds.get(name, 0.0) + time.time() - t
        print(f"[step] {name}: {time.time() - t:.1f} s", flush=True)
        return out

    def table(self):
        return dict(seconds={k: round(v, 1) for k, v in self.seconds.items()}, total_s=round(time.time() - self.t0, 1),
                    peak_mb=round(psutil.Process().memory_info().peak_wset / 1e6),
                    peak_commit_mb=round(psutil.Process().memory_info().peak_pagefile / 1e6))


ALERT_PREFIX = "[FALLBACK ALERT]"
_alert_owner = {}       # thread id -> Target whose composition that thread is running


class AlertTap:
    """A text stream that passes every write to ``stream`` unchanged and hands each whole line starting with
    ``ALERT_PREFIX`` to ``sink``. Partial lines are kept apart per thread, since compositions print from a pool."""

    def __init__(self, stream, sink):
        self._stream, self._sink = stream, sink
        self._bufs, self._lock = {}, threading.Lock()

    def write(self, s):
        self._stream.write(s)
        with self._lock:
            key = threading.get_ident()
            *lines, rest = (self._bufs.pop(key, "") + s).split("\n")
            if rest:
                self._bufs[key] = rest
        for line in lines:
            if line.lstrip().startswith(ALERT_PREFIX):
                self._sink(line.rstrip("\r").strip())
        return len(s)

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextmanager
def routed_alerts(run_alerts):
    """While open, every alert line printed on stdout or stderr is recorded: in the ``alerts`` of the target whose
    composition the printing thread is running (``_alert_owner``), which ``product.save`` writes into its run record,
    else in ``run_alerts``, which goes into ``run.json`` (alerts of the steps that serve the whole group)."""
    def sink(line):
        t = _alert_owner.get(threading.get_ident())
        (t.alerts if t is not None else run_alerts).append(line)

    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = AlertTap(saved[0], sink), AlertTap(saved[1], sink)
    try:
        yield run_alerts
    finally:
        sys.stdout, sys.stderr = saved


def live(targets):
    return [t for t in targets if t.status == "PENDING"]


def stop(t, word, reason):
    t.status, t.reason = word, reason
    note(t.log, "stop", word, "run.batch", reason=reason)


def select_group(targets, lookup, owned):
    def one(t):
        try:
            t.choice = select.choose(lookup, t.point, t.log, owned=owned.panoramas)
        except sd.TransportFailure as e:
            return stop(t, "TRANSPORT", str(e))
        if t.choice.status != "OK":
            stop(t, t.choice.status, t.choice.reason)
    with ThreadPoolExecutor(SELECT_WORKERS) as pool:
        list(pool.map(one, live(targets)))


def owned_tiles_group(targets, owned):
    """Frames from the owned set. A main station without owned FOV 30 tiles gives way to the nearest owned panorama that has
    them; the neighbours are chosen again by the rule on the owned panoramas alone, so the replay composes what it can."""
    for t in live(targets):
        st = t.choice.stations
        usable = [p for p in t.choice.pool if owned.has(p["pano_id"])
                  and owned.tiles30(p["pano_id"], owned.heading_of(p["pano_id"])[0])]
        if usable and st["main"]["pano_id"] not in {p["pano_id"] for p in usable}:
            main = min(usable, key=lambda p: abs(p["s_m"] - st["main"]["s_m"]))
            note(t.log, "main station", main["pano_id"], "owned panoramas with FOV 30 tiles", replaces=st["main"]["pano_id"])
            st = t.choice.stations = dict(st, main=main)
        if not owned.has(st["main"]["pano_id"]):
            stop(t, "MAIN_NOT_OWNED", f"main station {st['main']['pano_id']} chosen, no frame owned")
            continue
        heading = owned.heading_of(st["main"]["pano_id"])[0]
        t.heading = heading
        note(t.log, "capture heading", heading, "owned frames", round(geodesy.angle_diff(heading, t.choice.heading_deg), 2),
             rule_heading_deg=round(t.choice.heading_deg, 2))
        pool = [p for p in t.choice.pool if owned.tiles90(p["pano_id"], heading)]
        picks = select.pick_neighbours(st["main"], pool)
        for role in ("plus_t", "minus_t"):
            was = st.get(role, {}).get("pano_id")
            now = picks.get(role, {}).get("pano_id")
            if was != now:
                note(t.log, role, now, "owned panoramas only", replaces=was)
        t.choice.stations = stations = dict(main=st["main"], **picks)
        t.tiles = {r: owned.tiles90(p["pano_id"], heading) for r, p in stations.items()}
        t.frames30 = owned.tiles30(st["main"]["pano_id"], heading)
        side30_of(t, owned)
        rule = set(config.TRUNCATION_PRODUCT_PITCHES)
        have = {q for _, q in t.tiles["main"]}
        note(t.log, "pitches", sorted(have), "owned frames", rule_pitches=sorted(rule), differ=sorted(have ^ rule))


def view_probe_ready():
    """Whether the view decision can run. The probe (``view_class.PROBE_FILE``) is fitted on Street View frames and is
    not in the git tree (docs/DATA_AND_WEIGHTS.md, "Model weights"). Absent: a ``[FALLBACK ALERT]`` and False, and the run
    goes on without the decision, which is logged only and drops no frame (README, "Wiring limits"). Present: it is
    loaded and its SHA-256 checked now, so a wrong file raises before any frame is bought, not after."""
    try:
        view_class.load_probe()
        return True
    except weights.WeightsUnavailable:
        print("[FALLBACK ALERT] view decision probe not found (README, \"Model weights\"): the view decision is skipped, logged only", flush=True)
        return False


def view_rule_ready(view_rule):
    """Whether the three way view rule c1 runs, for ``view_rule`` in ``config.VIEW_RULES`` (an unknown value raises
    ``ValueError``). ``off``: False. The c1 file (``view_class.C1_FILE``) is fitted on Street View frames and is not
    distributed; absent, a ``[FALLBACK ALERT]`` and False, and the run goes on without the rule. Present: loaded and its
    SHA-256 checked now, so a wrong file raises before any frame is bought."""
    if view_rule not in config.VIEW_RULES:
        raise ValueError("view rule %r, expected one of %s" % (view_rule, ", ".join(config.VIEW_RULES)))
    if view_rule == "off":
        return False
    try:
        view_class.load_c1()
        return True
    except weights.WeightsUnavailable:
        print("[FALLBACK ALERT] view rule c1 not found (README, 'Model weights'): the rule is skipped, no station is judged", flush=True)
        return False


def models_group(targets, reader, view=True, c1=False, apply=False, fresh=False):
    """Module 2, separator, truncation and foot on every FOV 90 frame of the group, one frame at a time on the GPU; then
    the keep view on the pitch 0 frames as one batch. With ``view`` False (probe absent, ``view_probe_ready``) the keep
    view is logged as skipped and its reject causes are not read; the occlusion height class still runs.

    With ``c1`` True (``view_rule_ready``) the three way rule c1 is read on the same features and the occlusion class
    of each pitch 0 frame and logged per station; with ``apply`` also True, a main station judged NOT_MAIN ends its
    target with status VIEW_NOT_MAIN here, before any later frame or tile of that target is asked.

    With ``fresh`` True only the frames not read yet are read, and the pitch 0 decisions run on those alone: the
    staged purchase of the principal building rule reads the main frame first, then the sides, then the outer stations."""
    new = []
    for t in live(targets):
        for role, tiles in t.tiles.items():
            for path, pitch in tiles:
                if fresh and (role, pitch) in t.answers:
                    continue
                t.answers[(role, pitch)] = reader.read(path, pitch)
                new.append((t, role, path, pitch))
    level = [(t, r, p) for t, r, p, q in new if q == 0.0]
    if not level:
        return
    if view or c1:
        with_images = [Image.open(p).convert("RGB") for _, _, p in level]
        features = view_class.embed(with_images, device=reader.models["device"], offline=True)
    if view:
        decided = view_class.decide_features(features)
        for (t, role, _), d in zip(level, decided):
            note(t.log, "keep view", d.keep, "view_class", round(d.probability, 3), role=role, threshold=d.threshold)
    else:
        for t, role, _ in level:
            note(t.log, "keep view", None, "view_class probe absent: decision skipped", role=role)
    for t, role, _ in level:
        cls, shares = occlusion_class(t.answers[(role, 0.0)].labels)
        t.occlusion[role] = cls
        note(t.log, "occlusion height", cls, "module 2 labels, central third", role=role, shares=shares)
        if cls == "FULL" and role == "main":
            note(t.log, "MAIN_OCCLUDED", True, "occlusion height", shares=shares, swap="not built")
    if c1:
        actions = view_class.c1_decide(features, [t.occlusion[role] for t, role, _ in level])
        for (t, role, _), a in zip(level, actions):
            note(t.log, "view rule c1", a.action, "view_class c1", round(a.p_drop, 3), role=role,
                 p_hidden=round(a.p_hidden, 3), p_keep=round(a.p_keep, 3), occlusion=a.occlusion,
                 full_override=a.full_override, t_drop=a.t_drop, t_hid=a.t_hid, model_sha256=a.model_sha256,
                 applied=bool(apply and role == "main"))
        if apply:
            for (t, role, _), a in zip(level, actions):
                if role == "main" and a.action == "NOT_MAIN" and t.status == "PENDING":
                    stop(t, "VIEW_NOT_MAIN", "view rule c1: main station NOT_MAIN (P(DROP) %.3f, occlusion %s)"
                         % (a.p_drop, a.occlusion))
    if not view:
        return
    rejected = [(t, role, im, d) for (t, role, _), im, d in zip(level, with_images, decided) if not d.keep]
    if rejected:
        causes = reject_causes([im for _, _, im, _ in rejected], [t.answers[(role, 0.0)].labels for t, role, _, _ in rejected],
                               [d.probability for _, _, _, d in rejected], device=reader.models["device"])
        for (t, role, _, d), c in zip(rejected, causes):
            note(t.log, "view reject cause", c["cause"], "view_class band lift and module 2 labels", round(d.probability, 3),
                 role=role, threshold=d.threshold, lift=c["lift"], occluders=c["occluders"])
            print(f"[VIEW REJECT] {t.name} {role} p={d.probability:.3f} < {d.threshold:.3f} | cause: {c['cause']} | "
                  f"lift if greyed: {c['lift']} | occluders (central third): {c['occluders']}", flush=True)


def occlusion_class(labels):
    """How high the occluders reach on one pitch 0 frame (design decision). Occluder share of each band of
    ``config.VIEW_REJECT_BANDS`` over the central third of the columns, classes ``orthophoto.owner.OCCLUDERS``. At FOV 90
    the row shares 0.35 and 0.65 lie at +-16.7 degrees: upper = +16.7 to +45, lower = -16.7 to -45 (street, parked cars),
    middle (0.33 to 0.67) = about +-18.8, camera height. Returns (class, shares): FULL when upper and middle are both at
    least ``config.VIEW_OCCLUSION_FULL``, TALL when upper alone is at least ``config.VIEW_OCCLUSION_TALL``, LOW otherwise."""
    h, w = labels.shape
    occ = np.isin(labels, owner.OCC_IDS)[:, w // 3:2 * w // 3]
    shares = {band: round(float(occ[int(r0 * h):int(r1 * h)].mean()), 3) for band, (r0, r1) in config.VIEW_REJECT_BANDS.items()}
    if shares["upper"] >= config.VIEW_OCCLUSION_FULL and shares["middle"] >= config.VIEW_OCCLUSION_FULL:
        return "FULL", shares
    if shares["upper"] >= config.VIEW_OCCLUSION_TALL:
        return "TALL", shares
    return "LOW", shares


def reject_causes(images, label_maps, probabilities, device=None):
    """Why each rejected pitch 0 frame scored under the view_class threshold. Diagnosis only: nothing is decided here.

    view_class answers KEEP or not KEEP and never says why (the thesis), so the reason is read
    from outside, two ways:
    * band lift: the frame is scored again with one horizontal band (``config.VIEW_REJECT_BANDS``) replaced by the
      frame's mean colour; the band whose removal raises the probability most, by at least ``config.VIEW_REJECT_LIFT``,
      is named as the cause (occlusion sensitivity: Zeiler and Fergus, "Visualizing and Understanding Convolutional Networks", ECCV 2014). No band over the bar = the whole frame.
    * occluders: the share of each occluder class (``orthophoto.owner.OCCLUDERS``) of the module 2 label map inside each
      band, over the central third of the columns, listed from ``config.VIEW_REJECT_MIN_SHARE``.
    Returns one dict per frame: ``cause``, ``lift`` {band: probability change}, ``occluders`` {band: {class: share}}."""
    greyed, keys = [], []
    for i, im in enumerate(images):
        a = np.asarray(im)
        h = a.shape[0]
        for band, (r0, r1) in config.VIEW_REJECT_BANDS.items():
            b = a.copy()
            b[int(r0 * h):int(r1 * h)] = a.reshape(-1, 3).mean(0).astype(np.uint8)
            greyed.append(Image.fromarray(b))
            keys.append((i, band))
    lifted = view_class.probability(view_class.embed(greyed, device=device, offline=True))
    out = [dict(lift={}, occluders={}) for _ in images]
    for (i, band), p in zip(keys, lifted):
        out[i]["lift"][band] = round(float(p) - float(probabilities[i]), 3)
    for i, labels in enumerate(label_maps):
        h, w = labels.shape
        for band, (r0, r1) in config.VIEW_REJECT_BANDS.items():
            region = labels[int(r0 * h):int(r1 * h), w // 3:2 * w // 3]
            shares = {n: round(float((region == owner.IDS[n]).mean()), 3) for n in sorted(owner.OCCLUDERS)}
            out[i]["occluders"][band] = {n: s for n, s in sorted(shares.items(), key=lambda x: -x[1])
                                         if s >= config.VIEW_REJECT_MIN_SHARE}
        best = max(out[i]["lift"], key=out[i]["lift"].get)
        if out[i]["lift"][best] >= config.VIEW_REJECT_LIFT:
            named = ", ".join(out[i]["occluders"][best]) or "no occluder class"
            out[i]["cause"] = f"{best} band ({named})"
        else:
            out[i]["cause"] = "whole frame, no band over the lift bar"
    return out


def outward_edge(frame, role, ds_m, d_m):
    """True when the main building, seen in a neighbour's frame, runs into the frame edge away from the main station: the
    building goes on past this neighbour. The instance is the one at the column of the main station's axis, ``col = c +
    f ds / d``: the central instance of a neighbour is whatever stands in front of it, often the next building.
    ``plus_t`` is the viewer's left, so its outward edge is column 0."""
    if frame.silent or not d_m or d_m != d_m:
        return False
    width = frame.instances.shape[1]
    col = int(min(max(width / 2.0 + frames_module.FOV90_FOCAL_PX * ds_m / d_m, 0), width - 1))
    ids = frame.instances[:, col]
    ids = ids[ids > 0]
    if ids.size == 0:
        return False
    cols = (frame.instances == np.bincount(ids).argmax()).any(axis=0).nonzero()[0]
    return bool(cols[0] <= EDGE_PX) if role == "plus_t" else bool(cols[-1] >= width - 1 - EDGE_PX)


def wants_move(t, role):
    level, main = t.answers.get((role, 0.0)), t.answers.get(("main", 0.0))
    if level is None or main is None:
        return False
    st = t.choice.stations
    ds = st[role]["s_m"] - st["main"]["s_m"]
    return outward_edge(level, role, ds, frames_module.wall_distance_m(main.foot_row, config.CAMERA_HEIGHT_M))


def move_reason(t, role):
    """The rule behind a move, for the log."""
    return "main building at the outward frame edge"


def react_group(targets):
    """The reaction to the models' answers. Truncation at the highest frame, and the move a neighbour would make. A
    target that ran the principal building rule has its ``principal side`` lines and gets no ``move`` line: the edge test
    of ``outward_edge`` knows the two direct neighbours only."""
    for t in live(targets):
        for role, tiles in t.tiles.items():
            top_path, top_pitch = tiles[-1]
            word = t.answers[(role, top_pitch)].verdict
            note(t.log, "truncation", word, "truncation", pitch=top_pitch, role=role,
                 climb=word in config.TRUNCATION_CLIMB_ON and top_pitch < max(config.TRUNCATION_CLIMB_PITCHES))
            level = t.answers.get((role, 0.0))
            if role != "main" and t.rule != "principal" and level is not None and wants_move(t, role):
                note(t.log, "move", role, move_reason(t, role), silent=level.silent, k=level.k)


def grid_group(targets):
    """The grid the images ask for; logged against the tiles owned, the composition uses what is there."""
    for t in live(targets):
        level = t.answers.get(("main", 0.0))
        if level is None:
            stop(t, "NO_LEVEL_FRAME", "main station without a frame at pitch 0")
            continue
        e_lo, source = frames_module.lowest_elevation(level, config.CAMERA_HEIGHT_M)
        e_top = frames_module.top_elevation([(t.answers[("main", p)], p) for _, p in t.tiles["main"]], level)
        if e_lo is None or e_top is None:
            note(t.log, "grid", None, "frames", reason="no building read on the main station")
            continue
        tiles, uncovered = grid.tiles_for(grid.lower_elevation(e_lo), grid.upper_elevation(e_top))
        mine = {(x["yaw_deg"], x["pitch_deg"]) for x in tiles}
        have = {(f["yaw_deg"], f["pitch_deg"]) for f in t.frames30}
        note(t.log, "grid", len(tiles), source, uncovered, e_lo=round(e_lo, 2), e_top=round(e_top, 2), owned=len(have),
             shared=len(mine & have), d_m=round(frames_module.wall_distance_m(level.foot_row, config.CAMERA_HEIGHT_M), 2))


def code_sha():
    """Hash of the package's python sources: the code this process imported, within the seconds since it started."""
    h = hashlib.sha256()
    for f in sorted(Path(pipeline.__file__).parent.rglob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def raised_top(result, built):
    """The wall band of a second composition when the first ends on wall, else None (the thesis).

    The first window takes its top from the main FOV 90 tiles (``extent.row_band_from_tiles``); a crown labelled vegetation
    there stops it below the wall the FOV 30 tiles show. When the cornice is row 0 of the window and that row is not sky
    (``extent.window_top_open``, a valid cell needed), the top becomes the elevation the FOV 30 grid was planned to cover,
    ``grid.upper_elevation(e_top)``, so the second window asks only for rows the run owns. Canvas row of an elevation:
    ``y = -F tan(e)``, F the focal of the main pitch 0 tile (``canvas.focal_px``, the rule of ``row_band_from_tiles``).
    Returns ``dict(band=(ye2, yb), e_top, e2, share)``."""
    crop = result.get("crop") or {}
    if result.get("status") != "OK" or crop.get("cornice") != 0:
        return None
    top = extent.window_top_open(result["labels"][0], result["valid"][0])
    if top["share"] is None or not top["open"]:
        return None
    level = [lab for lab, p in built["main_tile_labels"] if float(p) == 0.0][0]
    f = canvas.focal_px(level.shape[1], config.PROFILES["facade_fov90"]["fov_deg"])
    e_top = float(np.degrees(np.arctan2(-float(result["record"]["ye"]), f)))
    e2 = grid.upper_elevation(e_top)
    if e2 <= e_top:
        return None
    return dict(band=(-f * float(np.tan(np.radians(e2))), float(result["record"]["yb"])), e_top=e_top, e2=e2,
                share=top["share"])


def skyline_top(result):
    """The window row where the orthophoto should start when the cornice rule found none, else None
    (the thesis; constants ``config.SKYLINE_TOP``).

    Applies only to a composed result whose crop cornice is row 0 of the window. Reads the plain mosaic (never the
    hatched image) and the segmentation already in the result, on the crop columns:
    1. sky = main station labelled ``sky``, or labelled ``vegetation`` with a sky colour above the wall top of its
       column (sky seen through a crown); the wall top is the first ``wall_run_m`` run of ``building`` in any station;
    2. a column is read when sky lies in its top ``persist_m``; its roof row is the first non sky row whose next
       ``body_m`` hold less than ``sky_below`` sky with a median saturation below ``s_body``;
    3. columns whose roof row is not flat within ``flat_m`` over ``neigh_m`` either side are dropped;
    4. with at least ``min_cols`` of the columns kept, the top is the ``q`` percentile of their roof rows minus
       ``margin_px``.
    Returns ``dict(top, kept, columns)``, ``top`` a window row, or ``dict(top=None, ...)`` when it abstains."""
    crop = result.get("crop") or {}
    if result.get("status") != "OK" or crop.get("cornice") != 0 or result.get("image") is None:
        return None
    c = config.SKYLINE_TOP
    ppm = float(result["ppm"])
    (_, r1), (c0, c1) = crop["rows"], crop["cols"]
    im = np.asarray(result["mosaic"][:r1, c0:c1]).astype(np.int16)
    labels, valid = np.asarray(result["labels"][:, :r1, c0:c1]), np.asarray(result["valid"][:, :r1, c0:c1])
    H, W = im.shape[:2]
    V, S = im.max(2), im.max(2) - im.min(2)
    blue = (im[..., 0] == V) & (im[..., 0] - im[..., 2] >= c["blue_br"]) & (V >= c["blue_v"])
    colour = (V >= c["v_min"]) & ((S <= c["s_max"]) | blue)
    building = ((labels == extent.BUILDING) & valid).any(0)
    n = max(1, int(round(c["wall_run_m"] * ppm)))
    cs = np.vstack([np.zeros((1, W), np.int32), np.cumsum(building, 0, dtype=np.int32)])
    run = (cs[n:] - cs[:-n]) == n
    wall_top = np.where(run.any(0), run.argmax(0), H)
    veg = labels[0] == extent.CITYSCAPES_LABELS.index("vegetation")
    sky = valid[0] & ((labels[0] == extent.SKY) | (veg & colour & (np.arange(H)[:, None] < wall_top[None, :])))
    B = min(H - 1, max(1, int(round(c["body_m"] * ppm))))
    P = max(1, int(round(c["persist_m"] * ppm)))
    cs = np.vstack([np.zeros((1, W), np.int32), np.cumsum(sky, 0, dtype=np.int32)])
    ok = (cs[B:] - cs[:-B]) / B < c["sky_below"]
    for r in np.unique(np.nonzero(ok)[0]):
        cols = np.nonzero(ok[r])[0]
        ok[r, cols] = np.median(S[r:r + B, cols], axis=0) < c["s_body"]
    ok &= ~sky[:H - B + 1]
    first = np.where(ok.any(0), ok.argmax(0), -1)
    read = sky[:P].any(0) & (first > 0)
    K = max(1, int(round(c["neigh_m"] * ppm)))
    diffs = np.full((2 * K, W), np.nan)
    for i, sh in enumerate([k for k in range(1, K + 1) for k in (k, -k)]):
        j = np.arange(W) - sh
        inside = (j >= 0) & (j < W)
        other = np.where(inside, j, 0)
        both = inside & read & read[other]
        diffs[i, both] = np.abs(first[both] - first[other][both])
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isnan(diffs).all(0), np.inf, diffs), 0) if diffs.size else np.full(W, np.inf)
    kept = read & (med < c["flat_m"] * ppm)
    if kept.sum() < c["min_cols"] * W:
        return dict(top=None, kept=int(kept.sum()), columns=W)
    return dict(top=max(0, int(np.percentile(first[kept], c["q"])) - c["margin_px"]), kept=int(kept.sum()), columns=W)


def trim_top(result, top):
    """``result`` with the orthophoto starting at window row ``top``: rows are only removed from the top of the images
    already cropped (``image``, ``image_hatched``) and ``crop["rows"]`` moves with them, so every map saved in window
    coordinates and the image frame of ``product.to_image_frame`` stay aligned. ``crop["skyline_top"]`` records the row,
    so ``product.save`` no longer flags the building as reaching the top edge. Nothing else changes."""
    r0, r1 = result["crop"]["rows"]
    k = top - r0
    if k <= 0 or k >= r1 - r0:
        return result
    crop = dict(result["crop"], rows=(r0 + k, r1), skyline_top=int(top))
    if crop.get("image") is not None:
        crop["image"] = crop["image"][k:]
    out = dict(result, crop=crop, image=result["image"][k:])
    if result.get("image_hatched") is not None:
        out["image_hatched"] = result["image_hatched"][k:]
    return out


def forced_for(name):
    """The rungs ``RUNG_SELECTION_DIR / <name> / plane_check.json`` selects for case ``name``, as
    ``plane_check.forced_planes_of`` returns them (``None`` when none is selected, the product is not ``suspect`` or the
    switch is off). With no ``RUNG_SELECTION_DIR`` it returns ``None``; a missing file prints a ``[FALLBACK ALERT]``."""
    if not RUNG_SELECTION_DIR:
        return None
    path = Path(RUNG_SELECTION_DIR) / name / "plane_check.json"
    if not path.exists():
        print(f"{ALERT_PREFIX} {name}: --rung-selection given, no plane_check.json for this case, composed at the run's plane",
              flush=True)
        return None
    return plane_check.forced_planes_of(json.loads(path.read_text(encoding="utf-8")))


def note_rung_selection(log, forced):
    """The decision line of a case composed at the selected rungs: the rung per side, the bay period in pixels and the
    selection folder."""
    note(log, "rung selection", {r: s["rung"] for r, s in forced["sides"].items()}, "plane_check.json",
         p_px=forced["p_px"], selection_dir=str(RUNG_SELECTION_DIR))


def compose_group(targets, reader, out_dir, workers):
    model = reader.serial_model()
    sha = code_sha()

    short = []

    def one(t):
        key = threading.get_ident()
        _alert_owner[key], t.alerts = t, []     # a second attempt after an out of memory records its own alerts
        try:
            compose_one(t)
        finally:
            _alert_owner.pop(key, None)

    def compose_one(t):
        t0 = time.time()
        dest = Path(out_dir) / t.name
        dest.mkdir(parents=True, exist_ok=True)
        note(t.log, "code", sha, "sha256 of the package sources")
        try:
            built = case_module.build(t.name, t.choice.stations, t.tiles, t.heading, t.frames30, reader, t.frames30_side)
            if t.chained:
                built["chained"] = {r: p for r, p in t.chained.items() if r in built["tiles"] and p in built["tiles"]}
            if t.d_foot_street is not None:
                print(f"[FALLBACK ALERT] {t.name}: depth bound from the street reference {t.d_foot_street:.2f} m, not "
                      f"from this station's foot ({built['d_foot_source']})", flush=True)
                note(t.log, "depth bound", round(t.d_foot_street, 3), "street reference", replaced=built["d_foot_source"],
                     replaced_m=None if built["d_foot_m"] is None else round(built["d_foot_m"], 3))
                built = dict(built, d_foot_m=t.d_foot_street, d_foot_source="street reference")
            forced = forced_for(t.name)
            if forced:
                built["forced_planes"] = forced
                note_rung_selection(t.log, forced)
            result = pipeline.compose_case(built, model, lambda m: None)
            raise_to = raised_top(result, built)
            raised = False
            if raise_to is not None:
                note(t.log, "window top", round(raise_to["e2"], 2), "grid upper elevation", e_top=round(raise_to["e_top"], 2),
                     top_row_non_sky=round(raise_to["share"], 3), first_cornice_row=0)
                # The first pass is released before the second: holding both crossed the memory cap on one case (peak working
                # set 5545 MB against 5120). If the second fails, the first is composed again (same inputs, same product).
                foot = result["foot_source"]
                result = None
                gc.collect()
                again = pipeline.compose_case(dict(built, row_band=raise_to["band"]), model, lambda m: None)
                if again.get("status") == "OK":
                    result = dict(again, foot_source=foot)
                    again = None
                    raised = True
                else:
                    note(t.log, "window top", None, "second composition", status=str(again.get("status")))
                    again = None
                    gc.collect()
                    result = pipeline.compose_case(built, model, lambda m: None)
            sky_top = skyline_top(result)
            if raised and sky_top is not None and sky_top["top"] is None and raise_to["e2"] >= canvas.PITCH_CAP_DEG:
                # A window raised to the pitch cap on which the skyline reads no roof line stands on nothing: one stored
                # case rose to 85 degrees, the skyline kept 0 of 1509 columns and the product was 4059 rows of
                # stretched tower and sky. The first window is composed again from the same inputs and kept. Below the
                # cap the raise stays: on two facades of a bench of 26 (73 and 61 degrees) crowns hide the sky, the
                # skyline abstains, and the raise brought the top floors in (ours, a sharp line at the cap: the case above gained
                # nothing, the four raises below did gain; none measured from 73 to 85).
                print(f"[FALLBACK ALERT] {t.name}: the skyline reads no roof line on the raised window, the first is kept",
                      flush=True)
                note(t.log, "window top", None, "first window kept: the skyline reads no roof line on the raised window",
                     kept_columns=sky_top["kept"], columns=sky_top["columns"])
                result = None
                gc.collect()
                result = pipeline.compose_case(built, model, lambda m: None)
                sky_top = skyline_top(result)
            if sky_top is not None:
                note(t.log, "skyline", sky_top["top"], "roof line under the sky", kept_columns=sky_top["kept"],
                     columns=sky_top["columns"], ppm=round(float(result["ppm"]), 3))
                if sky_top["top"] is not None:
                    result = trim_top(result, sky_top["top"])
            t.seconds = round(time.time() - t0, 1)
            product.save(result, dest, dict(target=t.label or t.name, point=list(t.point), heading=t.heading), t.seconds,
                         round(psutil.Process().memory_info().peak_wset / 1e6), alerts=t.alerts, capture=product.capture_from_tiles(result.get("names"), t.tiles))
            t.status = str(result["status"])
            if t.status != "OK":
                note(t.log, "composition", t.status, "compose_case")
        except case_module.Refused as e:
            stop(t, "REFUSED", str(e))
        except Exception as e:  # noqa: BLE001 - one composition failing does not stop the group; the log names it
            if isinstance(e, MemoryError) or (isinstance(e, cv2.error) and "alloc" in str(e)):
                short.append(t)
                return
            stop(t, "ERROR", f"{type(e).__name__}: {e}")
        before = round(psutil.Process().memory_info().private / 1e6)
        cache = reader.release()
        note(t.log, "memory", round(psutil.Process().memory_info().private / 1e6), "psutil", unit="MB, process commit after the release",
             before_release_mb=before, gpu_cache_mb=cache)
        decisions.write(t.log, dest / "decisions.jsonl")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, live(targets)))
    again, short[:] = list(short), []
    for t in again:     # out of memory next to a second composition or next to the other work: alone, one at a time
        gc.collect()
        print(f"[compose] {t.name}: out of memory, composed again alone", flush=True)
        one(t)
    for t in short:
        stop(t, "OUT_OF_MEMORY", "composed alone, out of memory again")
        decisions.write(t.log, Path(out_dir) / t.name / "decisions.jsonl")


def buy_round(targets, paid, wanted):
    """One purchase for the whole group. ``wanted(t)`` gives ``[(role, pitch, view), ...]``; frames join ``t.tiles``."""
    asked = [(t, r, q, v) for t in live(targets) for r, q, v in wanted(t)]
    paths = paid.buy([v for *_, v in asked]) if asked else {}
    for t, role, pitch, view in asked:
        if view in paths:
            t.tiles.setdefault(role, []).append((paths[view], float(pitch)))
        else:
            note(t.log, "frame", None, "acquisition", role=role, pitch=pitch, reason="not supplied")


def climb_rounds(targets, paid, reader):
    """Higher pitches while the last frame says a verdict of ``config.TRUNCATION_CLIMB_ON`` (TRUNCATED, or OCCLUDED: a crown
    above the top hides whether it is in frame), every role of the group at each rung, one purchase per rung."""
    for pitch in config.TRUNCATION_CLIMB_PITCHES:
        def wanted(t):
            out = []
            for role, tiles in t.tiles.items():
                if not tiles:                   # an outer station whose frame was not supplied (move_round)
                    continue
                last = tiles[-1]
                word = reader.read(last[0], last[1]).verdict if last[1] < pitch else None
                if word in config.TRUNCATION_CLIMB_ON:
                    note(t.log, "climb", pitch, "truncation", role=role, from_pitch=last[1], verdict=word)
                    out.append((role, pitch, sources.views90(t.choice.stations[role], t.heading, [pitch])[0]))
            return out
        buy_round(targets, paid, wanted)


def move_round(targets, paid, reader, lookup):
    """One move per neighbour: the next panorama outward joins as the outer station of the side, with its frames at the
    pitches of the near one, which stays."""
    def wanted(t):
        out = []
        for role in [r for r in t.tiles if r != "main" and wants_move(t, r)]:
            st = t.choice.stations
            near, outer = principal.SIDES[principal.SIDE_OF[role]][:2]
            if role != near or outer in st:
                # Only a near station gets an outer one here, and only into an empty slot: an outer role would be
                # chained to itself, and a slot the principal rule filled would lose its station and bought frames.
                note(t.log, "move", None, move_reason(t, role), role=role,
                     refused="outer role" if role != near else "outer slot filled")
                continue
            select.extend_pool(lookup, t.choice, t.log)
            nxt = select.next_out(st["main"], st[role], role, t.choice.pool)
            note(t.log, "move", nxt and nxt["pano_id"], move_reason(t, role), role=role, was=st[role]["pano_id"])
            if nxt:
                # The near station stays and the next panorama joins as the outer station of the side, chained
                # through the near one (``principal.SIDES``, ``register.register_chained``). Replacing the near
                # station left a wedge of |ds| - 2 d of the wall seen by no station (a FOV 90 frame covers +-d at
                # the foot): 7.9 m, 6.5 % of the product, on a measured case (ds 20.43 m, d 6.26 m).
                # An outer station that does not register is left out by ``register_chained`` with its alert and
                # the near side is untouched. The outer station depends on the near one: when the near station
                # is rejected in composition, the outer one is left out with it ("parent not kept") and the
                # side contributes nothing.
                pitches = [q for _, q in t.tiles[role]]
                st[outer], t.chained[outer] = nxt, role
                t.tiles[outer] = []
                out += [(outer, q, sources.views90(nxt, t.heading, [q])[0]) for q in pitches]
        return out
    buy_round(targets, paid, wanted)


def refuse_after_level(targets):
    """What the pitch 0 frame of the main station settles before anything else of the target is bought (the principal
    building rule reads that frame alone first)."""
    for t in live(targets):
        level = t.answers.get(("main", 0.0))
        if level is None:
            stop(t, "NO_LEVEL_FRAME", "main station without a frame at pitch 0")
        elif not (level.labels == frames_module.segmentation.BUILDING).any():
            stop(t, "NO_BUILDING", "no building read on the main station at pitch 0")
    refuse_empty_main(targets)


EMPTY_MAIN_REASON = "the building mask of the main station at pitch 0 is empty"


def refuse_empty_main(targets):
    """Refuse a target whose main frame at pitch 0 shows no building to compose: the separator's central mask is empty.

    That mask is the whole tuned building mask of module 2 when the frame is silent (``separation.model.decide``), so it
    is empty exactly when ``pipeline.building_mask`` (the area floored mask) is: the alert "the building mask is empty"
    of ``separation/model.py``. The argmax label test of ``refuse_after_level`` misses those frames, because a few
    pixels labelled building survive in the label map below the area floor. Cause: two random Paris
    points (a panorama taken from a boat on the Seine, a park) were composed with no building in them and closed OK.
    A main frame silent with a non empty mask (a facade behind trees) is not refused. A target without the frame is
    left to the caller."""
    for t in live(targets):
        level = t.answers.get(("main", 0.0))
        if level is not None and not np.asarray(level.central).any():
            stop(t, "NO_BUILDING", EMPTY_MAIN_REASON)


def principal_choice(t, available, find=None, searched=None):
    """What the main frame of ``t`` asks for. ``available`` ``{role: panorama}``, the neighbours that can be used;
    ``find(role)`` gives the next panorama outward of the main station on that side, or None, and what it gives for an
    asked side without a neighbour joins ``available``. ``searched`` names in the alert where ``find`` looked.

    Sets ``t.rule`` and ``t.sides`` and returns the neighbour roles to keep: all of them. ``t.sides`` holds the sides
    the principal building asks for, and only those are followed outward (``principal_outer_round``). The neighbour
    of a side not asked stays as a view that does not move: the order is about where the run moves (``run/principal.py``,
    module docstring), and the composition keeps its two direct views as in the release.
    Separator silent at the main station: the principal building is unknown, the target runs the rule of the release
    with every neighbour, and the alert says so. Asked side with no panorama within ``select.MAX_MOVED_DS_M``: the
    side is not served and the alert says so."""
    main = t.answers[("main", 0.0)]
    sides = principal.asked_sides(main)
    if sides is None:
        t.rule = "neighbours"
        print(f"[FALLBACK ALERT] {t.name}: separator silent at the main station, principal building unknown; "
              "the neighbour rule of the release runs", flush=True)
        note(t.log, "principal", "unknown", "separator silent at the main station", rule="neighbours", stations=sorted(available))
        return list(available)
    t.rule = "principal"
    left, right = principal.edges_touched(main.central)
    s_main = t.choice.stations["main"]["s_m"]
    missing = []
    for side in sides:
        near = principal.SIDES[side][0]
        if near in available:
            continue
        found = find(near) if find else None
        if found:
            available[near] = found
            note(t.log, near, found["pano_id"], "asked side without a neighbour: the next panorama outward of the main station",
                 ds_m=round(found["s_m"] - s_main, 2))
        else:
            missing.append(side)
    t.sides = [s for s in sides if s not in missing]
    asked = [principal.SIDES[s][0] for s in t.sides]
    views = [r for r in available if r not in asked]
    if missing:
        where = searched or f"within {select.MAX_MOVED_DS_M:g} m of the main station"
        print(f"[FALLBACK ALERT] {t.name}: the principal building asks for the {' and the '.join(missing)} side, no panorama "
              f"there {where}; that side is not served", flush=True)
    note(t.log, "principal", sides, "central building of the main frame", left=left, right=right, k=main.k, stations=asked, views=views,
         no_panorama=missing)
    return asked + views


def main_wall_distance(t):
    """Wall distance read at the main station, nan when the foot was not read; the alert of the inward edge fallback."""
    d = frames_module.wall_distance_m(t.answers[("main", 0.0)].foot_row, config.CAMERA_HEIGHT_M)
    if t.sides and d != d:
        print(f"[FALLBACK ALERT] {t.name}: no wall distance at the main station, the principal building is followed "
              "through the instance at the inward edge of each side frame", flush=True)
    return d


def main_span(t):
    """Column span ``(first, last)`` of the principal building (the central mask) on the main frame at pitch 0."""
    cols = np.flatnonzero(t.answers[("main", 0.0)].central.any(axis=0))
    return (int(cols[0]), int(cols[-1])) if cols.size else None


def side_note(t, side, role, state, d, outer=None, reason=None):
    extra = {} if reason is None else dict(reason=reason)
    note(t.log, "principal side", state, "principal building projected on the side frame", side=side, role=role, outer=outer,
         no_wall_distance=d != d, **extra)


def side_reading(t, side, role, level, d):
    """What the frame at pitch 0 of a side station says of the principal building. A frame where the separator is
    silent is not followed, as ``outward_edge`` of the release does: its instances cover a minority of the building.
    The span of the principal building on the main frame is passed (``main_cols``): a side frame where it is not in
    view says ``NOT_VISIBLE`` instead of reading the next building (``run/principal.py``)."""
    if level.silent:
        return principal.SILENT
    st = t.choice.stations
    return principal.side_state(side, level.instances, st[role]["s_m"] - st["main"]["s_m"], d, main_cols=main_span(t))


def chain_span(t, side, role, d):
    """Column span of the principal building on the frame at pitch 0 of the station ``role`` of ``side``: on the near
    station, the instance that ``side_reading`` picked over the projected main span; on a chained one, the
    instance picked over the span of its parent, projected by ``f (s_role - s_parent) / d``. None when a frame of the
    chain is missing or silent, when there is no wall distance or main span, or when no instance was picked there."""
    parent = t.chained.get(role)
    ref = main_span(t) if parent is None else chain_span(t, side, parent, d)
    level = t.answers.get((role, 0.0))
    if level is None or level.silent or ref is None or not d or d != d:
        return None
    width = level.instances.shape[1]
    continues = ref[0] <= principal.EDGE_PX if side == "plus" else ref[1] >= width - 1 - principal.EDGE_PX
    st = t.choice.stations
    origin = "main" if parent is None else parent
    span = principal.span_instance(level.instances, st[role]["s_m"] - st[origin]["s_m"], d, ref, continues)
    return span if isinstance(span, tuple) else None


def outer_reading(t, side, outer, near, level, d):
    """What the frame at pitch 0 of an outer station says of the principal building, judged against the station before
    it in the chain, ``near``: the span that frame holds is projected by ``f (s_outer - s_near) / d``, as
    ``side_reading`` projects the main span onto the near frame. Projected from the main station instead, an outer
    station more than about two wall distances out reads ``NOT_VISIBLE`` whatever its frame shows.
    Where the span before cannot be read, the reading from the main station is kept and a
    ``[FALLBACK ALERT]`` is printed."""
    if level.silent:
        return principal.SILENT
    ref = chain_span(t, side, near, d)
    st = t.choice.stations
    if d != d:
        print(f"[FALLBACK ALERT] {t.name}: no wall distance, the outer station {outer} is read at the inward edge column",
              flush=True)
        return side_reading(t, side, outer, level, d)
    if ref is None:
        print(f"[FALLBACK ALERT] {t.name}: no span of the principal building on {near}, the outer station {outer} is "
              "judged against the main frame", flush=True)
        return side_reading(t, side, outer, level, d)
    return principal.side_state(side, level.instances, st[outer]["s_m"] - st[near]["s_m"], d, main_cols=ref)


def asked_side_state(t, side, role, level, d):
    """The state that decides whether an asked side takes a station beyond its first one.

    The main frame has already shown that the principal building reaches the edge of this side (``t.sides``). When the
    separator is silent at the side frame, that frame cannot say where the building ends, so the main frame's reading
    stands and the side is treated as reaching beyond: one more station, chained through the neighbour, and from it up
    to ``principal.CHAIN_MAX`` per side (``principal_outer_round``). Opt in per target (``t.silent_side_beyond = True``, a choice made by hand and logged);
    the default keeps the release rule, a silent side frame is not followed. Cause: a Milan point (main
    moved one station right): the left side was silent at ``plus_t`` and the composition cut about 10 m of the
    building's left end."""
    state = side_reading(t, side, role, level, d)
    if state == principal.SILENT and getattr(t, "silent_side_beyond", False):
        print(f"[FALLBACK ALERT] {t.name}: separator silent at {role}; the main frame asked the {side} side, "
              "so a station beyond is taken", flush=True)
        note(t.log, "principal side", principal.BEYOND, "main frame asked the side, separator silent at the side frame",
             side=side, role=role, opt_in="silent_side_beyond")
        return principal.BEYOND
    return state


def principal_start(targets, lookup):
    """After the main frame: the stations of each target are the main one and its neighbours, and ``t.sides`` the
    sides the principal building asks for. An asked side without a neighbour takes the next panorama outward of the
    main station, the pool extended first."""
    for t in live(targets):
        st = t.choice.stations
        have = {r: p for r, p in st.items() if r != "main"}

        def find(role, t=t, main=st["main"]):
            select.extend_pool(lookup, t.choice, t.log)
            return select.next_out(main, main, role, t.choice.pool)

        try:
            keep = principal_choice(t, have, find)
        except sd.TransportFailure as e:
            stop(t, "TRANSPORT", f"extending the pool for an asked side: {e}")
            continue
        t.choice.stations = dict(main=st["main"], **{r: have[r] for r in keep})


def chain_tip(t, side):
    """``(role, depth)`` of the last station of the chain of ``side``: depth 0 is the near station, then one per
    station beyond (``principal.SIDES``)."""
    roles = [r for r in principal.SIDES[side] if r in t.choice.stations]
    return roles[-1], len(roles) - 1


def tip_state(t, side, tip, level, d):
    """The state of the last station of a chain: the near one as ``asked_side_state`` reads it, a chained one against
    the station before it (``outer_reading``)."""
    if tip in t.chained:
        return outer_reading(t, side, tip, t.chained[tip], level, d)
    return asked_side_state(t, side, tip, level, d)


def next_station(t, side, tip, pool):
    """The panorama beyond the chain tip ``tip``, the near station or a chained one, within ``select.MAX_DS_M`` beyond
    it, as a neighbour stands from the main station. Earlier the first hop
    was bounded within ``select.MAX_MOVED_DS_M`` of the main station: a near station 18 m out with the next panorama at
    31 m ended its side with no station, the gap one stored case showed one hop further. Bounded from the tip, a near station close
    to the main reaches less far than before: the first hop reaches the near station's distance plus 15 m (near at
    10 m: 25 m from the main, near at 2 m: 17 m; was 30 m in both), on owned frames as on bought ones. The same lane is
    still preferred, but only inside that window: a same lane panorama further out no longer beats an other lane one
    within it."""
    near = principal.SIDES[side][0]
    st = t.choice.stations
    return select.next_out(st["main"], st[tip], near, pool, reach_m=select.MAX_DS_M)


def principal_outer_round(targets, paid, lookup, depth=1):
    """Round ``depth`` of the chain beyond the first station of each side (1 to ``principal.CHAIN_MAX``): where the
    principal building still reaches the outward edge at the station ``depth - 1`` of a side, the next panorama outward
    joins as a station registered through it (``register.register_chained``). One purchase for the group. Every round
    extends the pool around the tip of the chain (``select.QUERY_STEPS_M``, which cover the ``select.MAX_DS_M`` beyond
    it that ``next_station`` searches); earlier the first round walked around the main station.
    A metadata failure of that walk at depth 2 or 3 ends the chain of that side at its tip, with a ``[FALLBACK ALERT]``,
    and keeps the building, whose stations up to the tip are bought; at depth 1 it stops the target,
    as before."""
    def wanted(t):
        if t.rule != "principal":
            return []
        out, st = [], t.choice.stations
        d = main_wall_distance(t) if depth == 1 else frames_module.wall_distance_m(t.answers[("main", 0.0)].foot_row,
                                                                                   config.CAMERA_HEIGHT_M)
        for side in t.sides:
            tip, k = chain_tip(t, side)
            if k != depth - 1:
                continue
            level = t.answers.get((tip, 0.0))
            if level is None:
                note(t.log, "principal side", None, "acquisition", side=side, role=tip, reason="frame at pitch 0 not supplied")
                continue
            state = tip_state(t, side, tip, level, d)
            nxt = None
            if state == principal.BEYOND:
                try:
                    select.extend_pool(lookup, t.choice, t.log, around=st[tip])
                except sd.TransportFailure as e:
                    if depth == 1:
                        stop(t, "TRANSPORT", f"extending the pool for {tip}: {e}")
                        return []
                    why = f"pool not extended around {tip}: {e}"
                    print(f"[FALLBACK ALERT] {t.name}: {why}; the {side} chain ends at {tip}, the building is kept",
                          flush=True)
                    side_note(t, side, tip, state, d, None, reason=why)
                    continue
                nxt = next_station(t, side, tip, t.choice.pool)
                if nxt:
                    role = principal.SIDES[side][depth]
                    st[role], t.chained[role] = nxt, tip
                    out.append((role, 0.0, sources.views90(nxt, t.heading, [0.0])[0]))
            side_note(t, side, tip, state, d, nxt and nxt["pano_id"])
        return out
    buy_round(targets, paid, wanted)


def principal_end(targets):
    """How each side ends at the last station of a full chain (depth ``principal.CHAIN_MAX``): whole, or still at the
    edge, where a station beyond would be needed and none is taken. A shorter chain was read by its last round."""
    for t in live(targets):
        if t.rule != "principal":
            continue
        d = frames_module.wall_distance_m(t.answers[("main", 0.0)].foot_row, config.CAMERA_HEIGHT_M)
        for side in t.sides:
            tip, k = chain_tip(t, side)
            if k != principal.CHAIN_MAX:
                continue
            level = t.answers.get((tip, 0.0))
            if level is None:
                note(t.log, "principal side", None, "acquisition", side=side, role=tip, reason="frame at pitch 0 not supplied")
            else:
                side_note(t, side, tip, tip_state(t, side, tip, level, d), d)


def principal_owned_group(targets, owned, reader, view=False, c1=False):
    """The rule on owned frames: every neighbour stays, and an asked side still at its outward edge takes the next
    owned panorama outward as a chained station. A station the owned frames lack is logged, never bought. ``view`` and
    ``c1`` as in ``models_group``, for the frames of the stations this rule adds."""
    for t in live(targets):
        if ("main", 0.0) not in t.answers:
            continue
        st = t.choice.stations
        have = {r: p for r, p in st.items() if r != "main" and t.tiles.get(r)}
        pool = [p for p in t.choice.pool if owned.tiles90(p["pano_id"], t.heading)]
        keep = principal_choice(t, have, lambda role, main=st["main"]: select.next_out(main, main, role, pool),
                                f"among the owned panoramas within {select.MAX_MOVED_DS_M:g} m of the main station")
        if t.rule != "principal":
            continue
        t.choice.stations = st = {**{r: p for r, p in st.items() if r not in have}, **{r: have[r] for r in keep}}
        for role in [r for r in keep if not t.tiles.get(r)]:        # a station found for an asked side without a neighbour
            t.tiles[role] = owned.tiles90(st[role]["pano_id"], t.heading)
        models_group([t], reader, view, c1, fresh=True)
        d = main_wall_distance(t)
        for depth in range(1, principal.CHAIN_MAX + 1):        # the chain beyond the near station, round by round as the paid run
            if depth > 1:
                models_group([t], reader, view, c1, fresh=True)
            for side in t.sides:
                tip, k = chain_tip(t, side)
                if k != depth - 1:
                    continue
                level = t.answers.get((tip, 0.0))
                if level is None:
                    note(t.log, "principal side", None, "owned frames", side=side, role=tip, reason="no frame at pitch 0")
                    continue
                state = tip_state(t, side, tip, level, d)
                nxt = next_station(t, side, tip, pool) if state == principal.BEYOND else None
                side_note(t, side, tip, state, d, nxt and nxt["pano_id"])
                role = principal.SIDES[side][depth]
                if state == principal.BEYOND and not nxt:
                    note(t.log, "principal side", None, "owned frames", side=side, role=role,
                         reason="asked, not bought: no owned panorama outward")
                if nxt:
                    st[role], t.chained[role] = nxt, tip
                    t.tiles[role] = owned.tiles90(nxt["pano_id"], t.heading)
        models_group([t], reader, view, c1, fresh=True)
        principal_end([t])


def side30_of(t, owned):
    """``t.frames30_side``: the owned FOV 30 frames of every neighbour panorama of the target, keyed by ``pano_id`` so a
    station added later (``move_round``) never draws another panorama's tiles; read
    by ``case.build`` only when ``config.SIDE_FROM_FOV30`` is on. A neighbour with none keeps its FOV 90 draw, with the
    [FALLBACK ALERT] of ``orthophoto/pipeline.py`` ``_side30``."""
    if config.SIDE_FROM_FOV30:
        t.frames30_side = {p["pano_id"]: owned.tiles30_any(p["pano_id"], t.heading)
                           for r, p in t.choice.stations.items() if r != "main"}


def owned_on_disk(data_dir):
    """``sources.Owned`` of every frame already in an ``acquisition`` data dir (``street.owned_index`` on its sidecars)."""
    import tempfile
    from . import street      # street imports batch: imported here, at call time, to keep the import order acyclic
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "owned_index.json"
        street.owned_index(data_dir, index)
        return sources.Owned.from_index(index)


def tiles30_round(targets, paid):
    """The FOV 30 grid of every target of the group, one purchase. Then, with ``config.SIDE_FROM_FOV30`` on, the FOV 30
    frames of the neighbour panoramas already in the data dir (``side30_of``); none is bought here."""
    asked = []
    for t in live(targets):
        level = t.answers.get(("main", 0.0))
        if level is None:
            stop(t, "NO_LEVEL_FRAME", "main station without a frame at pitch 0")
            continue
        e_lo, source = frames_module.lowest_elevation(level, config.CAMERA_HEIGHT_M)
        e_top = frames_module.top_elevation([(t.answers[("main", p)], p) for _, p in t.tiles["main"]], level)
        if e_lo is None or e_top is None:
            stop(t, "NO_BUILDING", "no building read on the main station")
            continue
        tiles, uncovered = grid.tiles_for(grid.lower_elevation(e_lo), grid.upper_elevation(e_top))
        note(t.log, "grid", len(tiles), source, uncovered, e_lo=round(e_lo, 2), e_top=round(e_top, 2))
        asked += [(t, v) for v in sources.views30(t.choice.stations["main"], t.heading, tiles)]
    paths = paid.buy([v for _, v in asked]) if asked else {}
    for t, v in asked:
        if v in paths:
            yaw = round((v.heading_deg - t.heading + 180.0) % 360.0 - 180.0, 2)
            t.frames30.append(dict(path=paths[v], yaw_deg=yaw, pitch_deg=v.pitch_deg, heading_ref_deg=t.heading))
    if config.SIDE_FROM_FOV30:
        on_disk = owned_on_disk(paid.data_dir)
        for t in live(targets):
            side30_of(t, on_disk)


def read_answers(targets, reader):
    for t in live(targets):
        t.answers = {(r, q): reader.read(p, q) for r, tiles in t.tiles.items() for p, q in tiles}


def survey_targets(sides, paid, reader, log):
    """One frame per station of each side, one purchase, then the buildings read on them, one target each."""
    asked = [(k, st, sources.views90(st, side.heading_deg, [0.0])[0]) for k, side in enumerate(sides) for st in side.stations]
    paths = paid.buy([v for *_, v in asked]) if asked else {}
    answers = {}
    for k, st, view in asked:
        if view in paths:
            answers.setdefault(k, {})[st["pano_id"]] = reader.read(paths[view], 0.0)
    out = []
    for k, side in enumerate(sides):
        found = buildings.targets_of(side, answers.get(k, {}))
        note(log, "buildings", len(found), "separator on survey frames", heading=round(side.heading_deg, 1),
             closed=sum(b["closed"] for b in found), widths=[round(b["width_m"], 1) for b in found])
        out += [Target(f"side{k}_b{j}", (b["lat"], b["lon"]), f"side {k} building {j}") for j, b in enumerate(found)]
    return out


def run_paid(targets, lookup, paid, cache_dir, out_dir, *, models=None, workers=COMPOSE_WORKERS, view=None, c1=None,
             view_rule=config.VIEW_RULE_DEFAULT, rule="neighbours"):
    """``_run_paid`` with every alert line recorded (``routed_alerts``): per target in its run record, the rest in
    ``run.json``. ``c1``: the answer of ``view_rule_ready`` when the caller has asked it before an earlier purchase.
    ``rule``: how the stations are chosen, one of ``config.STATION_RULES`` (``_run_paid``)."""
    if rule not in config.STATION_RULES:
        raise ValueError(f"rule {rule!r}: one of {config.STATION_RULES}")
    with routed_alerts([]) as run_alerts:
        c1 = view_rule_ready(view_rule) if c1 is None else c1
        return _run_paid(targets, lookup, paid, cache_dir, out_dir, models=models, workers=workers, view=view, c1=c1,
                         apply=view_rule == "apply", run_alerts=run_alerts, rule=rule)


def _run_paid(targets, lookup, paid, cache_dir, out_dir, *, models, workers, view, c1, apply, run_alerts, rule="neighbours"):
    """The group from the free metadata to the composition, every frame through ``paid``. Pitches: the product pair, then
    the climb. The caller has printed the estimate and holds the ceiling. ``view``: the answer of ``view_probe_ready``
    when the caller has already asked it before an earlier purchase; None asks it here, before any frame is bought.

    ``rule`` ``"principal"``: the main frame at pitch 0 is bought alone and read first; its central building decides the
    sides that get a station, the side frames at pitch 0 follow, and an asked side still at its outward edge takes chained
    stations beyond, up to ``principal.CHAIN_MAX`` (``run/principal.py``); a silent main takes the neighbour moves. Then the upper
    pitches of every station, and the climb. ``"neighbours"``: the main frame at pitch 0 alone (empty: ``refuse_empty_main``),
    then every other station and product pitch at once, then the climb and one move each."""
    clock = Clock()
    view = view_probe_ready() if view is None else view
    empty = sources.Owned([], [])
    clock.step("select", select_group, targets, lookup, empty)
    for t in live(targets):
        t.heading = t.choice.heading_deg
    models = models or clock.step("load models", pipeline.load)
    reader = frames_module.Reader(cache_dir, models)
    pitches = config.TRUNCATION_PRODUCT_PITCHES
    if rule == "principal":
        upper = [q for q in pitches if q != 0.0]
        clock.step("main frame at pitch 0", buy_round, targets, paid, lambda t: [
            ("main", 0.0, sources.views90(t.choice.stations["main"], t.heading, [0.0])[0])])
        clock.step("models", models_group, targets, reader, view, c1, apply)
        refuse_after_level(targets)
        clock.step("principal building", principal_start, targets, lookup)
        clock.step("side frames at pitch 0", buy_round, targets, paid, lambda t: [
            (r, 0.0, sources.views90(p, t.heading, [0.0])[0]) for r, p in t.choice.stations.items() if r != "main"])
        clock.step("models on the sides", models_group, targets, reader, view, c1, apply, True)
        for depth in range(1, principal.CHAIN_MAX + 1):        # the chain beyond each asked side
            tag = "" if depth == 1 else f" {depth}"
            clock.step("outer stations" + tag, principal_outer_round, targets, paid, lookup, depth)
            clock.step("models on the outer stations" + tag, models_group, targets, reader, view, c1, apply, True)
        principal_end(targets)
        clock.step("moves", move_round, [t for t in targets if t.rule == "neighbours"], paid, reader, lookup)
        clock.step("upper frames", buy_round, targets, paid, lambda t: [
            (r, q, sources.views90(t.choice.stations[r], t.heading, [q])[0]) for r, tiles in t.tiles.items() if tiles for q in upper])
        clock.step("climb", climb_rounds, targets, paid, reader)
    else:
        # The main frame at pitch 0 first, alone, so a target with no building there is refused before the other
        # frames are bought. Same frames in total, one purchase round more.
        clock.step("main frame at pitch 0", buy_round, targets, paid, lambda t: [
            ("main", 0.0, sources.views90(t.choice.stations["main"], t.heading, [0.0])[0])])
        clock.step("models", models_group, targets, reader, view, c1, apply)
        refuse_after_level(targets)         # as the principal branch: no main frame, or nothing to compose, ends here
        clock.step("frames", buy_round, targets, paid, lambda t: [
            (r, q, sources.views90(p, t.heading, [q])[0]) for r, p in t.choice.stations.items() for q in pitches
            if (r, q) != ("main", 0.0)])
        clock.step("models on the other frames", models_group, targets, reader, view, c1, apply, True)
        clock.step("climb", climb_rounds, targets, paid, reader)
        clock.step("moves", move_round, targets, paid, reader, lookup)
    clock.step("models after moves", read_answers, targets, reader)
    clock.step("tiles", tiles30_round, targets, paid)
    clock.step("compose", compose_group, targets, reader, out_dir, workers)
    table = clock.table()
    table["frames_read_by_models"], table["frames_bought"] = reader.computed, paid.bought
    table["usd"] = round(paid.bought * config.USD_PER_IMAGE, 3)
    table["status"] = {t.name: t.status for t in targets}
    table["alerts"] = list(run_alerts)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "run.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print("[run]", json.dumps({k: v for k, v in table.items() if k != "status"}), flush=True)
    return table


def run_owned(targets, lookup, owned, cache_dir, out_dir, *, models=None, workers=COMPOSE_WORKERS, compose=True,
              view_rule=config.VIEW_RULE_DEFAULT, rule="neighbours"):
    """The group on owned frames. Writes one folder per target and returns the clock's table. Every alert line is
    recorded (``routed_alerts``): per target in its run record, the rest in ``run.json``. ``rule`` as in ``run_paid``;
    with ``"principal"`` a station the owned frames lack is logged as asked, never bought."""
    if rule not in config.STATION_RULES:
        raise ValueError(f"rule {rule!r}: one of {config.STATION_RULES}")
    with routed_alerts([]) as run_alerts:
        return _run_owned(targets, lookup, owned, cache_dir, out_dir, models=models, workers=workers, compose=compose,
                          view_rule=view_rule, run_alerts=run_alerts, rule=rule)


def _run_owned(targets, lookup, owned, cache_dir, out_dir, *, models, workers, compose, view_rule, run_alerts, rule="neighbours"):
    clock = Clock()
    view = view_probe_ready()
    c1 = view_rule_ready(view_rule)
    clock.step("select", select_group, targets, lookup, owned)
    clock.step("owned frames", owned_tiles_group, targets, owned)
    models = models or clock.step("load models", pipeline.load)
    reader = frames_module.Reader(cache_dir, models)
    clock.step("models", models_group, targets, reader, view, c1, view_rule == "apply")
    refuse_empty_main(targets)
    if rule == "principal":
        clock.step("principal building", principal_owned_group, targets, owned, reader, view, c1)
    clock.step("react", react_group, targets)
    clock.step("grid", grid_group, targets)
    if compose:
        clock.step("compose", compose_group, targets, reader, out_dir, workers)
    table = clock.table()
    table["frames_read_by_models"] = reader.computed
    table["frames_bought"], table["usd"] = 0, 0.0
    table["status"] = {t.name: t.status for t in targets}
    table["alerts"] = list(run_alerts)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "run.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    for t in targets:
        if not compose or t.status not in ("OK",):
            dest = Path(out_dir) / t.name
            dest.mkdir(parents=True, exist_ok=True)
            decisions.write(t.log, dest / "decisions.jsonl")
    print("[run]", json.dumps({k: v for k, v in table.items() if k != "status"}), flush=True)
    return table

