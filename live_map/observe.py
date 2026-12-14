"""Follow a run on the live map while it works: ``python -m ofs3.live_map follow --map DIR -- <ofs3.run arguments>``.

The package writes its decisions once per case, at the end (``run/decisions.py``, ``run/batch.py`` compose_group), and keeps
frames, masks, warped windows and the mosaic in memory. ``Observer`` makes them visible without editing any file of the
package: for the life of one process it replaces a few module attributes with wrappers that call the original with the same
arguments, return its result untouched, and then append events to ``DIR/events.jsonl`` (format in ``server.py``) and small
pictures to ``DIR/cases/<case>/film/``. On exit every attribute is put back. The attributes, all looked up at call time by
their callers:

* ``run.batch.run_owned`` and ``run.batch.run_paid``: the targets, so every decision log is bound to its case once
  (``case_start``).
* ``run.select.choose``: its ``lookup`` argument is passed on behind a recorder, so every free metadata query of the case
  is a ``query`` event (the query point, the radius, the status, the pano id); after it, the candidate pool (``pool``).
* ``note`` as bound in ``run.batch``, ``run.select``, ``run.walk``, ``run.street``: each decision is a ``decision`` event
  as soon as it is taken.
* ``run.batch.owned_tiles_group`` and, for a purchase run, ``run.batch.buy_round``: the stations kept and the frame path
  of each role and pitch (``stations``; a purchase round writes a new one only when it changed the stations or frames of
  the case).
* ``run.frames.Reader.read``: with the film on, each frame read gives a ``frame`` event, its module 2 mask (``mask``, a
  png) and the separator's buildings with the target one (``separation``, a png, ``k`` and ``silent``).
* ``pipeline.compose_case``, ``orthophoto.warp.stage``, ``orthophoto.owner.compose_drawn``: the registration of the
  neighbours (``register``: kept, inliers, wall distance, scale), and, with the film on, the warped window of each
  station (``warp``) and the merged mosaic with the station of each cell (``merge``), per composition pass.
* ``run.decisions.write``: the end of a case; the orthophoto and its layers are copied and ``case_end`` is written.

The view check, the occlusion bands, the top check, the grid and the passes need no wrapper: they are decisions the run
already notes, streamed as ``decision`` events, and the page draws them. The observer's own time per wrapper is written
in ``run_end`` (``observer_cost_s``), so what it adds to a run is measured, not assumed.

What this observer never writes to disk: the Street View frames (the page reads each one from the path its ``frame`` event
names, ``server.py`` ``/frame``) and the station positions of the map, held in ``KNOWN_POSITIONS`` for the server of the
same process (a later ``serve`` resolves the pano ids again with the free metadata call). Pano positions are stored by
other modules, so a run can be re-read offline: the frame sidecars (acquisition/streetview.py) and run/street.py files.

A purchase is never started from here: ``follow`` refuses ``--buy`` and needs ``--owned`` (``--owned-data`` for a
street).

``python -m ofs3.run`` opens this map by itself for every run that composes (``auto_map``): the same ``Observer``, the
server in a process of its own (``daemon.py``), the browser opened once by that server. The observer never fails a run:
the original's result is always returned, and an exception in the observer's own code prints one
``[FALLBACK ALERT] live map: <wrapper>: <ExcType>`` and turns the observer off for the rest of the run.

References
----------
Cordts, M., Omran, M., Ramos, S., Rehfeld, T., Enzweiler, M., Benenson, R., Franke, U., Roth, S., Schiele, B.,
"The Cityscapes Dataset for Semantic Urban Scene Understanding", IEEE Conference on Computer Vision and Pattern
Recognition (CVPR), 2016.
Okabe, M. and Ito, K., "Color Universal Design", 2008.
"""
import argparse
import contextlib
import functools
import http.client
import io
import json
import queue
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import errors, server

FILM_WIDTH_PX = 480         # width of the pictures of the film; the panel shows them at about 300 px, ours
# Cityscapes colours of the 19 trainIds, in the order of ``segmentation/labels.py`` CITYSCAPES_LABELS: the official table of
# cityscapesScripts ``helpers/labels.py`` (Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding",
# CVPR 2016; see References). RGB.
CITYSCAPES_RGB = ((128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153),
                  (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
                  (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32))
TARGET_EDGE_BGR = (59, 45, 123)     # published bordeaux #7B2D3B, the outline of the target building
# Colours of the separator's other buildings: the colour blind safe set of Okabe and Ito ("Color Universal Design", 2008; see References),
# without its vermillion, too close to the bordeaux of the target building, and without its black. BGR, cycled over the
# instance ids.
INSTANCE_BGR = ((0, 159, 230), (233, 180, 86), (115, 158, 0), (66, 228, 240), (178, 114, 0), (167, 121, 204))
NO_BUILDING_BGR = (232, 232, 232)   # pixels of no instance (fully transparent in the separation overlay)
# Opacity (0 to 255) of the separation overlay laid on the frame: display choices, not measurements. Instances at 45 %,
# so the facade stays readable under its colour; the target at 55 %, so it stands out from its neighbours.
INSTANCE_ALPHA, TARGET_ALPHA = 115, 140
PICTURE_QUEUE_MAX = 64              # pictures waiting for the writer thread; a picture offered past this is dropped, ours
DRAIN_TIMEOUT_S = 30.0              # longest wait at the end of a run for the writer to empty its queue, ours
KNOWN_POSITIONS = {}                # pano id -> (lat, lon), in memory only (see the module text)
_KNOWN_LOCK = threading.Lock()


def _small(image, nearest=False):
    """``image`` scaled to ``FILM_WIDTH_PX`` wide when wider (area, or nearest for label maps)."""
    import cv2
    h, w = image.shape[:2]
    if w <= FILM_WIDTH_PX:
        return image
    size = (FILM_WIDTH_PX, max(1, round(h * FILM_WIDTH_PX / w)))
    return cv2.resize(image, size, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def mask_picture(labels, central=None):
    """BGR picture of a module 2 label map in the Cityscapes colours, the target building outlined in bordeaux."""
    import cv2
    lut = np.array([c[::-1] for c in CITYSCAPES_RGB] + [(0, 0, 0)], np.uint8)
    pic = lut[np.clip(np.asarray(labels, np.int64), 0, len(CITYSCAPES_RGB))]
    if central is not None and np.asarray(central).any():
        edge = cv2.morphologyEx(np.asarray(central, np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
        pic[edge] = TARGET_EDGE_BGR
    return pic


def separation_picture(instances, central, silent):
    """BGRA overlay of the separator's answer on one frame (``run/frames.py`` ``Frame``), drawn by the page on top of
    the frame itself: each building instance in its own colour, semi transparent (``INSTANCE_ALPHA``), pixels of no
    instance fully transparent. The target building (``central``) is filled bordeaux (``TARGET_ALPHA``) when the
    separator picked it; when it is ``silent`` its ``central`` is the whole building mask (``Frame`` docstring), so it is
    only outlined and no single building is claimed. Outlines are opaque. The overlay holds no frame pixel: the Street
    View frame is never copied to disk, the page lays the overlay on the frame it serves. One lookup table over the id
    map: no loop over the image."""
    import cv2
    ids = np.asarray(instances, np.int64)
    top = int(ids.max()) if ids.size else 0
    lut = np.array([NO_BUILDING_BGR + (0,)] + [INSTANCE_BGR[(i - 1) % len(INSTANCE_BGR)] + (INSTANCE_ALPHA,)
                                               for i in range(1, top + 1)], np.uint8)
    pic = lut[np.clip(ids, 0, top)]
    edges = cv2.morphologyEx(ids.astype(np.uint16), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    pic[edges & (ids > 0)] = (255, 255, 255, 255)   # an opaque white line on the border of every instance
    mask = np.asarray(central, bool)
    if mask.any():
        if not silent:
            pic[mask] = TARGET_EDGE_BGR + (TARGET_ALPHA,)
        edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8)) > 0
        pic[edge] = TARGET_EDGE_BGR + (255,)
    return pic


def registration_summary(rec):
    """The registration of one composition pass, from the record ``orthophoto.warp.stage`` returns (``rec["registration"]``,
    ``register.register_station``): per neighbour whether it was kept, which fit was used, its inliers and matches and the
    wall distance it gives; then the image distance, the scale and the wall band rows. Numbers only, no array."""
    reg = rec.get("registration") or {}
    kept = list(reg.get("kept") or [])
    sides = {}
    for role, side in (reg.get("sides") or {}).items():
        used = side.get("used") if isinstance(side, dict) else None
        fit = side.get(used) if used else None
        fit = fit if isinstance(fit, dict) else {}
        sides[role] = dict(kept=role in kept, used=used, inliers=fit.get("inliers"), matches=fit.get("matches"),
                           d_main_m=None if fit.get("d_main_m") is None else round(float(fit["d_main_m"]), 2))
    num = lambda k, n: None if rec.get(k) is None else round(float(rec[k]), n)  # noqa: E731
    return dict(status=rec.get("status"), sides=sides, d_img_m=num("d_img_m", 2), ppm=num("ppm", 2),
                band_rows=None if rec.get("ye") is None else [num("ye", 1), num("yb", 1)], main_source=rec.get("main_source"))


def _bgr8(image):
    a = np.asarray(image)
    if a.dtype != np.uint8:
        a = np.clip(np.rint(a.astype(np.float32)), 0, 255).astype(np.uint8)
    return a


def warp_picture(image, valid):
    """The warped window of one station as a small BGR picture, pixels outside the window white."""
    pic = _bgr8(image).copy()
    pic[~np.asarray(valid, bool)] = 255
    return _small(pic)


def owner_picture(owner_map, colours):
    """The station of each cell of the merge as a small BGR picture: ``colours[k]`` (BGR) where the owner is ``k``."""
    owner_map = np.asarray(owner_map)
    pic = np.full(owner_map.shape + (3,), 255, np.uint8)
    for k, colour in enumerate(colours):
        pic[owner_map == k] = colour
    return _small(pic, nearest=True)


def observer_only(name):
    """Mark a method of ``Observer`` as the observer's own code, the part that runs around the original call of a wrapper.
    It does nothing once the observer is off, and an exception in it is caught: ``Observer._fail`` prints one alert and
    turns the observer off, so the run that called the wrapper is never changed by it."""
    def mark(method):
        @functools.wraps(method)
        def guarded(self, *args, **kwargs):
            if self.disabled:
                return None
            try:
                return method(self, *args, **kwargs)
            except Exception as exc:
                self._fail(name, exc)
                return None
        return guarded
    return mark


class Observer:
    """Context manager: wraps the attributes listed in the module text, writes the events of ``map_dir``, restores on exit.

    ``background`` (the map of a real run, ``follow`` and ``auto_map``): the run's threads do no disk work and no picture
    work. A wrapper only puts the event dict, or copies of the arrays of a picture, on a queue; one writer thread writes the
    events in order and makes and writes the pictures. A picture offered while ``PICTURE_QUEUE_MAX`` are waiting is dropped
    and counted (``dropped``, in ``run_end`` and one alert at the end); the run never waits. Events are small and never
    dropped. At the end the writer is given ``DRAIN_TIMEOUT_S`` to empty its queue. With ``background`` false (the default)
    every write is made at once on the calling thread, so a test reads the events as soon as they are emitted. Measured
    on one stored Paris case on a slow disk: the writes on the run's threads made the run 5 to 8 times longer.

    ``film``: with it false the Observer records the results, the decisions, the metadata queries and pool, the chosen
    stations and the registration, and no picture. It does not read the arrays of a frame, does not copy one, does not
    queue a picture and writes no ``film`` folder; the events ``frame``, ``mask``, ``separation``, ``warp`` and ``merge``
    are not written. ``settings``
    carries ``film`` so the page says that the film is off. ``ofs3.run --map-film`` turns it on; a bare ``Observer`` has it
    on, as the tests of the pictures need it. ``on_start``: called once, on the run's thread, when the run first calls
    ``run_owned`` or ``run_paid``, that is after its command line and its key have passed; the map opens its browser there."""

    def __init__(self, map_dir, background=False, film=True, on_start=None):
        self.film = film
        self._on_start = on_start
        self.background = background
        self._queue = queue.Queue()
        self._writer = None
        self._pictures = 0          # pictures queued and not yet written
        self.dropped = 0            # pictures not queued because the writer was behind
        self._writer_failed = False
        self.map_dir = Path(map_dir)
        self.map_dir.mkdir(parents=True, exist_ok=True)
        self.events = self.map_dir / "events.jsonl"
        self._t0 = time.monotonic()
        self._seq = 0
        self._lock = threading.Lock()
        self._cases = {}            # id(target.log) -> case name
        self._paths = {}            # str(frame path) -> dict(case, role, pano, heading, pitch)
        self._frames = {}           # case -> number of frames emitted
        self._stations_sent = {}    # case -> what its last ``stations`` event said (one event per change)
        self._passes = {}           # case -> composition passes started
        self._local = threading.local()
        self._saved = []
        self.cost = {}              # wrapper -> [seconds spent in the observer's own code around the original, calls]
        self.disabled = False       # True once the observer's own code failed: it records nothing more (see ``_fail``)
        self._fail_lock = threading.Lock()

    def _fail(self, wrapper, exc):
        """Turn the observer off for the rest of the run and say so once (a fallback: the run goes on unobserved)."""
        with self._fail_lock:
            first, self.disabled = not self.disabled, True
        if first:
            print("[FALLBACK ALERT] live map: %s: %s" % (wrapper, type(exc).__name__), flush=True)

    def _spent(self, name, t0):
        """Add the time since ``t0`` (``time.perf_counter``) to the observer's own cost under ``name``."""
        dt = time.perf_counter() - t0
        with self._lock:
            c = self.cost.setdefault(name, [0.0, 0])
            c[0] += dt
            c[1] += 1

    # -- events ---------------------------------------------------------------------------------------------------
    def emit(self, kind, case=None, **fields):
        self._emit(kind, case, None, fields)

    def emit_lazy(self, kind, case, make, **fields):
        """As ``emit``, with the field ``payload`` made by ``make()`` when the event is written (on the writer thread in
        the background: the case end reads and copies files)."""
        self._emit(kind, case, make, fields)

    def _emit(self, kind, case, make, fields):
        with self._lock:
            self._seq += 1
            event = dict(kind=kind, seq=self._seq, t=round(time.monotonic() - self._t0, 3), **fields)
            if case is not None:
                event["case"] = case
            self._submit(("event", event, make))     # inside the lock: the queue keeps the order of ``seq``

    def _submit(self, item):
        if not self.background:
            self._write_item(item)
            return
        if self._writer is None:
            self._writer = threading.Thread(target=self._write_loop, name="live-map-writer", daemon=True)
            self._writer.start()
        self._queue.put(item)

    def _write_item(self, item):
        """The disk work of one queued item: an event line, or a picture made and written."""
        if item[0] == "event":
            _, event, make = item
            if make is not None:
                try:
                    event["payload"] = make()
                except Exception as exc:         # one bad case end is one event with an error, never the writer
                    event["payload"], event["error"] = None, type(exc).__name__
                    print("[FALLBACK ALERT] live map: the %s payload of %s could not be built (%s); the event is written without it"
                          % (event.get("kind"), event.get("case"), type(exc).__name__), flush=True)
            server.append_event(self.events, event)
        else:
            import cv2
            _, path, make, arrays = item
            image = make(*arrays)
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), image)

    def _write_loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                if not self._writer_failed:
                    self._write_item(item)
            except Exception as exc:
                self._writer_failed = True      # what is queued is dropped; the run is not touched
                self._fail("writer", exc)
            finally:
                if item[0] == "film":
                    with self._lock:
                        self._pictures -= 1

    def close(self):
        """End of the run: let the writer empty its queue (``DRAIN_TIMEOUT_S``), and say what was dropped."""
        if self._writer is not None:
            self._queue.put(None)
            self._writer.join(DRAIN_TIMEOUT_S)
            if self._writer.is_alive():
                print("[FALLBACK ALERT] live map: the writer did not empty its queue in %g s; the map may miss its last events"
                      % DRAIN_TIMEOUT_S, flush=True)
        if self.dropped:
            print("[FALLBACK ALERT] live map: %d pictures were dropped because the writer was behind; the run was not slowed"
                  % self.dropped, flush=True)

    def _film(self, case, name, make, *arrays):
        """The path (relative to the map folder) of the picture ``make(*arrays)`` will be written to. In the background the
        arrays are copied here and ``make`` and the write run on the writer thread; the picture is dropped, and counted,
        when ``PICTURE_QUEUE_MAX`` are already waiting: None is returned, and the caller writes no event for it, so the page
        never asks for a picture that does not exist."""
        rel = "cases/%s/film/%s" % (case, name)
        path = self.map_dir / rel
        if not self.background:
            self._write_item(("film", path, make, arrays))
            return rel
        with self._lock:
            room = self._pictures < PICTURE_QUEUE_MAX
            if room:
                self._pictures += 1
            else:
                self.dropped += 1
        if not room:
            return None
        self._submit(("film", path, make, tuple(np.array(a) for a in arrays)))
        return rel

    def case_of(self, log):
        return self._cases.get(id(log))

    # -- patching -------------------------------------------------------------------------------------------------
    def _patch(self, owner, name, make):
        original = getattr(owner, name)
        self._saved.append((owner, name, original))
        setattr(owner, name, make(original))

    def __enter__(self):
        from .. import pipeline
        from ..orthophoto import owner, warp
        from ..run import batch, decisions, frames, select, street, walk
        try:
            self._patch(batch, "run_owned", self._run_owned)
            self._patch(batch, "run_paid", self._run_owned)     # a purchase run: the same cases, its frames from ``buy_round``
            self._patch(batch, "buy_round", self._buy_round)
            self._patch(select, "choose", self._choose)
            for module in (batch, select, walk, street):
                self._patch(module, "note", self._note)
            self._patch(batch, "owned_tiles_group", self._owned_tiles)
            self._patch(frames.Reader, "read", self._read)
            self._patch(pipeline, "compose_case", self._compose_case)
            self._patch(warp, "stage", self._stage)
            self._patch(owner, "compose_drawn", self._compose_drawn)
            self._patch(decisions, "write", self._write)
        except BaseException:
            self._restore()     # a half patched package must never reach the run
            raise
        self._settings()
        return self

    @observer_only("settings")
    def _settings(self):
        """The constants the page needs to draw the decisions, read from the package once (never written into the page):
        the frame geometry of ``orthophoto/canvas.py`` elevation_of_row and the view check thresholds of ``config``."""
        from .. import config
        from ..run import frames
        self.emit("settings", film=bool(self.film), frame_focal_px=float(frames.FOV90_FOCAL_PX),
                  principal_centre=bool(config.PRINCIPAL_POINT_INDEX_CENTRE),
                  occlusion_full=config.VIEW_OCCLUSION_FULL, occlusion_tall=config.VIEW_OCCLUSION_TALL,
                  reject_lift=config.VIEW_REJECT_LIFT, bands={k: list(v) for k, v in config.VIEW_REJECT_BANDS.items()})

    def _restore(self):
        for owner, name, original in reversed(self._saved):
            setattr(owner, name, original)
        self._saved.clear()

    def __exit__(self, *exc):
        self._restore()
        self._run_end()
        self.close()
        return False

    @observer_only("run_end")
    def _run_end(self):
        """The observer's own time, per wrapper: what its own code added to the run around each original call (before it
        for the server start, inside it for each metadata query, after it for the rest)."""
        self.emit("run_end", observer_cost_s={k: dict(seconds=round(s, 3), calls=n) for k, (s, n) in sorted(self.cost.items())},
                  observer_total_s=round(sum(s for s, _ in self.cost.values()), 3), observer_dropped_pictures=self.dropped)

    # -- wrappers (each calls the original with the same arguments, except ``choose``, whose ``lookup`` is wrapped so each
    # metadata answer is recorded unchanged, and returns its result as it is; the observer's own code, run before the
    # original for ``run_owned`` and ``compose_case``, inside it for each metadata query of ``choose`` and after it
    # elsewhere, is in the ``observer_only`` methods below each wrapper, so no exception of it can reach the run) --------
    def _run_owned(self, original):
        def run_owned(targets, *args, **kwargs):
            self._before_run(targets)
            return original(targets, *args, **kwargs)
        return run_owned

    @observer_only("run_owned")
    def _before_run(self, targets):
        start, self._on_start = self._on_start, None
        if start is not None:
            t0 = time.perf_counter()
            try:
                start()
            finally:
                self._spent("start_server", t0)
        for t in targets:
            self._cases[id(t.log)] = t.name
            self.emit("case_start", t.name, point=[float(v) for v in t.point], label=t.label or t.name)

    def _choose(self, original):
        def choose(lookup, target, log, *args, **kwargs):
            case = self.case_of(log)
            if case is None or self.disabled:
                return original(lookup, target, log, *args, **kwargs)

            def recorded(lat, lon, radius_m):
                answer = lookup(lat, lon, radius_m)
                self._after_query(case, lat, lon, radius_m, answer)
                return answer

            choice = original(recorded, target, log, *args, **kwargs)
            self._after_choose(case, choice)
            return choice
        return choose

    @observer_only("query")
    def _after_query(self, case, lat, lon, radius_m, answer):
        t0 = time.perf_counter()
        a = answer if isinstance(answer, dict) else {}
        pano = a.get("pano_id")
        if pano and a.get("lat") is not None and a.get("lon") is not None:
            with _KNOWN_LOCK:
                KNOWN_POSITIONS[pano] = (float(a["lat"]), float(a["lon"]))
        self.emit("query", case, at=[float(lat), float(lon)], radius_m=radius_m, status=a.get("status"), pano=pano)
        self._spent("query", t0)

    @observer_only("pool")
    def _after_choose(self, case, choice):
        t0 = time.perf_counter()
        pool = [dict(pano=p.get("pano_id"), s_m=p.get("s_m"), d_m=p.get("d_m"), date=p.get("date"))
                for p in getattr(choice, "pool", None) or []]
        chosen = {r: s.get("pano_id") for r, s in (getattr(choice, "stations", None) or {}).items()}
        self.emit("pool", case, status=getattr(choice, "status", None), candidates=pool, chosen=chosen)
        self._spent("pool", t0)

    def _note(self, original):
        def note(log, *args, **kwargs):
            result = original(log, *args, **kwargs)
            self._after_note(log)
            return result
        return note

    @observer_only("decision")
    def _after_note(self, log):
        case = self.case_of(log)
        if case is not None and log:
            t0 = time.perf_counter()
            self.emit("decision", case, **log[-1])
            self._spent("decision", t0)

    def _owned_tiles(self, original):
        def owned_tiles_group(targets, owned):
            result = original(targets, owned)
            self._after_tiles(targets)
            return result
        return owned_tiles_group

    def _buy_round(self, original):
        def buy_round(targets, *args, **kwargs):
            result = original(targets, *args, **kwargs)
            self._after_tiles(targets)       # the frames just bought join ``t.tiles``: the same event as for owned frames
            return result
        return buy_round

    @observer_only("stations")
    def _after_tiles(self, targets):
        for t in targets:
            tiles = getattr(t, "tiles", None)
            if not tiles or self.case_of(t.log) is None or getattr(t, "choice", None) is None:
                continue
            stations = {r: s.get("pano_id") for r, s in t.choice.stations.items()}
            for role, views in tiles.items():
                for path, pitch in views:
                    self._paths[str(path)] = dict(case=t.name, role=role, pano=stations.get(role),
                                                  heading=t.heading, pitch=float(pitch))
            frames = {r: [float(p) for _, p in v] for r, v in tiles.items()}
            signature = (tuple(sorted(stations.items())), tuple(sorted((r, tuple(v)) for r, v in frames.items())))
            if self._stations_sent.get(t.name) == signature:
                continue                      # a purchase round that changed nothing for this case: no second line in the timeline
            self._stations_sent[t.name] = signature
            self.emit("stations", t.name, chosen=stations, heading=t.heading, frames=frames)

    def _read(self, original):
        observer = self

        def read(reader, path, pitch):
            frame = original(reader, path, pitch)
            observer._after_read(path, frame)
            return frame
        return read

    @observer_only("frame")
    def _after_read(self, path, frame):
        if not self.film:
            return
        info = self._paths.get(str(path))
        if info is None:
            return
        t0 = time.perf_counter()
        try:
            self._frame_events(info, path, frame)
        finally:
            self._spent("frame", t0)

    def _frame_events(self, info, path, frame):
        """``frame``, ``mask`` and ``separation`` of one frame read, the pictures made from the arrays the read returned."""
        from ..segmentation import BUILDING
        case, role, pitch = info["case"], info["role"], info["pitch"]
        with self._lock:
            n = self._frames[case] = self._frames.get(case, 0) + 1
        self.emit("frame", case, n=n, role=role, pano=info["pano"], heading=info["heading"], pitch=pitch, path=str(path))
        labels = np.asarray(frame.labels)
        file = self._film(case, "mask_%s_p%g.png" % (role, pitch), lambda lab, cen: _small(mask_picture(lab, cen), nearest=True),
                          labels, frame.central)
        if file is not None:
            self.emit("mask", case, n=n, role=role, pitch=pitch, file=file, h=int(labels.shape[0]), w=int(labels.shape[1]),
                      building_share=round(float((labels == BUILDING).mean()), 3), verdict=frame.verdict,
                      separated=not bool(frame.silent))
        central = np.asarray(frame.central, bool)
        silent = bool(frame.silent)
        file = self._film(case, "separation_%s_p%g.png" % (role, pitch),
                          lambda ins, cen: _small(separation_picture(ins, cen, silent), nearest=True), frame.instances, central)
        if file is not None:
            self.emit("separation", case, n=n, role=role, pitch=pitch, file=file, k=int(frame.k), silent=bool(frame.silent),
                      central_share=round(float(central.mean()), 3))

    def _compose_case(self, original):
        def compose_case(case, model=None, log=None):
            self._begin_pass(case)
            try:
                return original(case, model, log)
            finally:
                self._local.case = None
        return compose_case

    @observer_only("compose_case")
    def _begin_pass(self, case):
        name = case.get("name") if isinstance(case, dict) else None
        with self._lock:
            n = self._passes[name] = self._passes.get(name, 0) + 1
        self._local.case, self._local.n = name, n

    def _stage(self, original):
        def stage(*args, **kwargs):
            rec, arrays = original(*args, **kwargs)
            self._after_stage(rec, arrays)
            return rec, arrays
        return stage

    @observer_only("warp")
    def _after_stage(self, rec, arrays):
        case, n = getattr(self._local, "case", None), getattr(self._local, "n", 0)
        if not case:
            return
        t0 = time.perf_counter()
        if isinstance(rec, dict):
            self.emit("register", case, composition=n, **registration_summary(rec))
        if arrays is not None and self.film:
            for role, (image, valid) in zip(arrays["names"], arrays["warped"]):
                file = self._film(case, "warp_%s_pass%d.png" % (role, n), warp_picture, image, valid)
                if file is not None:
                    self.emit("warp", case, role=role, file=file, composition=n)
        self._spent("warp", t0)

    def _compose_drawn(self, original):
        def compose_drawn(*args, **kwargs):
            res = original(*args, **kwargs)
            self._after_merge(args, kwargs, res)
            return res
        return compose_drawn

    @observer_only("merge")
    def _after_merge(self, args, kwargs, res):
        case, n = getattr(self._local, "case", None), getattr(self._local, "n", 0)
        if self.film and case and isinstance(res, dict) and res.get("mosaic") is not None:
            t0 = time.perf_counter()
            names = list(args[5]) if len(args) > 5 else list(kwargs.get("names") or [])
            file = self._film(case, "merge_pass%d.png" % n, lambda m: _small(_bgr8(m)), res["mosaic"])
            colours, legend = [], []
            for role in names:
                colour = server.STATION_COLOUR.get(role, "#7C8791")
                colours.append(server._rgb(colour)[::-1])
                legend.append([colour, server.ROLE_WORDS.get(role, role)])
            owner_file = self._film(case, "owner_pass%d.png" % n, lambda o: owner_picture(o, colours), res["owner"])
            if file is not None and owner_file is not None:
                self.emit("merge", case, file=file, owner_file=owner_file, legend=legend, composition=n)
            self._spent("merge", t0)

    def _write(self, original):
        def write(log, path):
            result = original(log, path)
            self._after_write(log, path)
            return result
        return write

    @observer_only("case_end")
    def _after_write(self, log, path):
        case = self.case_of(log)
        if case is not None:
            t0 = time.perf_counter()
            case_dir, map_dir = Path(path).parent, self.map_dir
            self.emit_lazy("case_end", case, lambda: server.case_end_payload(case_dir, map_dir))
            self._spent("case_end", t0)


def follow(map_dir, run_argv, port=server.DEFAULT_PORT, serve=True, browser=False):
    """Run ``ofs3.run`` with ``run_argv`` under an ``Observer`` writing ``map_dir``; with ``serve`` the map is served from
    this process while the run goes on, then handed to a detached map server (``daemon.py``) once the run has ended.
    Returns 2 for ``--buy``, for a run without ``--owned`` (``--owned-data`` for a street), and for a map folder that
    already holds events; else the run's own code. ``--map-film`` among the run arguments turns the film of the frames on
    (``Observer``), as for ``ofs3.run``."""
    from .. import config
    from ..run import __main__ as run_main
    from . import daemon
    run_argv, flags = run_main.split_flags(list(run_argv))
    film = "--map-film" in flags
    if any(a == "--buy" or a.startswith("--buy=") for a in run_argv):
        print(errors.terminal_text("follow_refused", "follow never buys: run the purchase in a terminal, then follow it "
                                                     "with --owned"), flush=True)
        return 2
    # A street side composes owned frames with --owned-data DIR (run/street.py); every other run with --owned INDEX.
    owned_flag = "--owned-data" if run_argv[:1] == ["street"] else "--owned"
    if owned_flag not in run_argv and not any(a.startswith(owned_flag + "=") for a in run_argv):
        print(errors.terminal_text("follow_refused", "follow needs %s: it composes frames already bought" % owned_flag),
              flush=True)
        return 2
    events = Path(map_dir) / "events.jsonl"
    if events.exists() and events.stat().st_size:
        print(errors.terminal_text("events_exist", "%s already holds events; follow into a new folder" % events),
              flush=True)
        return 2
    argv = list(run_argv)
    # One composition at a time, so the film stays in the order of the run. ``--no-map``: this process already serves the
    # map of the run, ``ofs3.run`` must not open a second one.
    if "--" in argv:
        argv[argv.index("--"):argv.index("--")] = ["--workers", "1", "--no-map"]
    else:
        argv += ["--workers", "1", "--no-map"]
    if serve:
        srv = server.make_server(map_dir, port, use_inputs=True)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = "http://%s:%d/" % (server.LOCAL_NAME, srv.server_address[1])
        print(map_line(url, film, "http://127.0.0.1:%d/" % srv.server_address[1]), flush=True)
        if browser:
            import webbrowser
            webbrowser.open(url)
    with Observer(map_dir, background=True, film=film):
        code = run_main.main(argv)
    if not serve:
        print("run finished", flush=True)
        return code
    # The models of the run live in this process (3.3 GB private measured while it idled). Once the run
    # has ended the page is handed to the detached map server of ``daemon.py`` on the same folder and the same port, and this
    # process exits and frees them. The daemon stops by itself after ``config.LIVE_MAP_IDLE_STOP_S`` without a request, as the map
    # of ``ofs3.run`` does, so a run started from the page leaves no process serving for ever. The address the page was given stays.
    port_bound = srv.server_address[1]
    srv.shutdown()
    srv.server_close()
    try:
        daemon.start(map_dir, port=port_bound, browser=False)
        print("run finished; the map stays at the address above, served by a process of its own, until %d min without a request"
              % (config.LIVE_MAP_IDLE_STOP_S // 60), flush=True)
    except OSError as exc:
        print("[FALLBACK ALERT] live map: the map could not be handed to a process of its own (%s); it stops with this run"
              % type(exc).__name__, flush=True)
    return code


def follow_main(args):
    return follow(args.map, args.run_args, args.port, serve=not args.no_serve, browser=not args.no_browser)


# -- the map that opens with every run (``python -m ofs3.run``) ----------------------------------


def run_options(argv):
    """The few options of an ``ofs3.run`` command line that the map needs (``out``, ``owned``, ``owned_data``,
    ``data_dir``, ``buy``), read before the ``--`` that ends the options; ``None`` when they cannot be read (the run then
    reports its own usage error). Nothing is printed and no argument is changed."""
    head = argv[:argv.index("--")] if "--" in argv else list(argv)
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("--out", "--owned", "--owned-data", "--data-dir"):
        ap.add_argument(name)
    ap.add_argument("--buy", action="store_true")
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return ap.parse_known_args(head)[0]
    except SystemExit:
        return None


def map_line(url, film, direct=None, keeps=False):
    """The terminal line printed when the map opens: its address (``direct``: the 127.0.0.1 form too, as ``serve`` prints it),
    what it shows, how to get the film or to run without the map, and with
    ``keeps`` that the map outlives the run."""
    where = "live map at %s" % url + (" (also %s)" % direct if direct else "")
    if film:
        text = "%s : results, decisions, stations and the film of the frames in real time; --no-map to run without it" % where
    else:
        text = ("%s : results, decisions and stations in real time; frame film off (--map-film to turn it on); "
                "--no-map to run without it" % where)
    if keeps:
        from .. import config
        text += "; the map keeps running after the run; it stops after %d min idle" % (config.LIVE_MAP_IDLE_STOP_S // 60)
    return text


def fresh_map_dir(out):
    """The map folder of the run ``out``: ``<out>_map`` as ``show`` names it, or ``<out>_map_2``, ``_3``... when that folder
    already holds events (a second run into the same output folder never mixes with the first)."""
    folder, n = server.default_map_dir(out), 1
    base = folder
    while (folder / "events.jsonl").is_file() and (folder / "events.jsonl").stat().st_size:
        n += 1
        folder = base.with_name("%s_%d" % (base.name, n))
    return folder


def auto_map(argv, main, port=server.DEFAULT_PORT, browser=True, film=False):
    """Run ``main(argv)`` (the ``ofs3.run`` entry point) with its live map: the same ``Observer`` as ``follow`` writes the events
    of ``<out>_map``, and the server of that folder runs in a process of its own (``daemon.py``), started when the run first
    calls ``run_owned`` or ``run_paid`` (``Observer`` ``on_start``), so a usage error or a missing key opens no tab and prints no
    address (the folder still holds ``settings`` and ``run_end``, so the next run takes ``_map_2``). The run never serves, never
    waits for the server and never sleeps for it: at its end the observer drains its writer
    (``DRAIN_TIMEOUT_S``) and the run returns its own code. The server keeps serving and stops by itself after
    ``config.LIVE_MAP_IDLE_STOP_S`` seconds without a request, or on ``ofs3-map --stop --run OUT``; it opens the browser once.
    The map is for a run that composes (``--owned``, ``--owned-data`` or ``--buy`` with an ``--out`` folder); any other command
    (the free survey that buys nothing, a usage error) is run as it is. ``--workers`` is the user's own. The page's Run button
    works on the frames of the run (``--owned``; ``--data-dir`` or ``--owned-data``). A failure of the map (no port, no process,
    no observer) prints a ``[FALLBACK ALERT]`` and the run goes on without it. ``port``: the first port tried. ``film``: the
    film of the frames (``--map-film``), off by default. The time ``on_start`` takes (starting the process) is part of
    ``observer_cost_s``; the browser is opened by the server process, not here."""
    from .. import config
    from . import daemon
    opts = run_options(argv)
    if opts is None or not opts.out or not (opts.owned or opts.owned_data or opts.buy):
        return main(argv)
    map_dir = fresh_map_dir(opts.out)
    started = []

    def announce():
        if started:
            return
        started.append(True)
        try:
            first = daemon.free_port(port, server.PORT_TRIES) if port else None
            info = daemon.start(map_dir, owned=opts.owned, data_dir=opts.data_dir or opts.owned_data, browser=browser, port=first)
        except OSError as exc:
            started.clear()
            started.append(False)
            print("[FALLBACK ALERT] live map: server not started (%s); the run goes on without the map" % type(exc).__name__,
                  flush=True)
            return
        started[:] = [info["port"]]
        print(map_line("http://%s:%d/" % (server.LOCAL_NAME, info["port"]), film, "http://127.0.0.1:%d/" % info["port"], keeps=True),
              flush=True)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(Observer(map_dir, background=True, film=film, on_start=announce))
        except Exception as exc:
            print("[FALLBACK ALERT] live map: observer not started (%s)" % type(exc).__name__, flush=True)
        code = main(argv)
    if started and started[0] is not False:
        again = "--run %s" % opts.out
        if map_dir != server.default_map_dir(opts.out):
            again += " --out %s" % map_dir
        print("run finished; the map is at http://%s:%d/ and keeps running, it stops after %d min idle; "
              "to show it again later: ofs3-map %s; to stop it now: ofs3-map --stop %s"
              % (server.LOCAL_NAME, started[0], config.LIVE_MAP_IDLE_STOP_S // 60, again, again), flush=True)
    return code


if __name__ == "__main__":
    sys.exit("use: python -m ofs3.live_map follow --map DIR -- <ofs3.run arguments>")
