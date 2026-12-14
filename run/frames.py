"""What the models say about one frame, once. Module 2, the separator, the truncation verdict and the foot of the wall,
cached on disk by file name and separator md5, so a frame read twice costs one read of a file.

``pipeline.verdict_frame`` runs module 2 a second time for the label map; here the verdict reads the map already computed.
Module 2 runs twice per frame and that stays: the label map uses the 1024 setting, the separator's building mask the
processor default, the mask it was measured on.

GPU steps are serial: ``read`` takes the lock around the forward passes, and ``serial_model`` gives the composition a
module 2 whose forward pass takes the same lock, with ``orthophoto`` untouched.
"""
import gc
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .. import pipeline, segmentation, separation, truncation
from ..geometry import footline
from ..orthophoto import canvas, extent
from ..segmentation.labels import CITYSCAPES_LABELS

FOV90_FOCAL_PX = canvas.focal_px(640, 90.0)


@dataclass
class Frame:
    """``foot_row``: rows below the horizon of the wall foot, nan when not read or at another pitch. ``verdict``: truncation
    word. ``central``: the separator's central mask, the whole building mask when ``silent``."""
    labels: np.ndarray
    instances: np.ndarray
    central: np.ndarray
    silent: bool
    k: int
    verdict: str
    foot_row: float


class _SerialForward:
    """The network behind a lock; every other attribute of the model is reached through it."""

    def __init__(self, network, lock):
        self._network, self._lock = network, lock

    def __call__(self, **inputs):
        with self._lock:
            return self._network(**inputs)

    def __getattr__(self, name):
        return getattr(self._network, name)


class Reader:
    def __init__(self, cache_dir, models):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.models = models
        self.md5 = str(separation.model.CHECKPOINT_MD5)
        self.gpu = threading.Lock()
        self.computed = 0

    def serial_model(self):
        seg = self.models["segmentation"]
        return SimpleNamespace(processor=seg.processor, device=seg.device, model=_SerialForward(seg.model, self.gpu))

    def release(self):
        """Hand the GPU cache back: on Windows it counts against the system commit, about 750 MB per composition if kept.
        Returns the MB held before."""
        with self.gpu:
            held = torch.cuda.memory_reserved() / 1e6 if torch.cuda.is_available() else 0.0
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return round(held)

    def _load(self, f):
        with np.load(f, allow_pickle=False) as z:
            if str(z["md5"]) != self.md5:
                return None
            return Frame(z["labels"], z["instances"], z["central"], bool(z["silent"]), int(z["k"]), str(z["verdict"]),
                         float(z["foot_row"]))

    def read(self, path, pitch):
        f = self.dir / (Path(path).stem + ".npz")
        if f.exists():
            frame = self._load(f)
            if frame is not None:
                return frame
        rgb = np.ascontiguousarray(cv2.imread(str(path), cv2.IMREAD_COLOR)[:, :, ::-1])
        with self.gpu:
            labels = segmentation.segment(rgb, self.models["segmentation"])
            cut = pipeline.run_frame(rgb, self.models)
        self.computed += 1
        word = truncation.verdict(labels == segmentation.BUILDING, label_map=labels,
                                  axis_mask=np.asarray(cut.central, bool), cap_row=0).verdict
        foot = float("nan")
        if float(pitch) == 0.0:
            res = footline.detect(labels, CITYSCAPES_LABELS)
            if res.ok:
                foot = float(res.row)
        frame = Frame(labels.astype(np.int16), cut.labels.astype(np.int32), np.asarray(cut.central, bool), bool(cut.silent),
                      int(cut.k), str(word), foot)
        np.savez_compressed(f, labels=frame.labels, instances=frame.instances, central=frame.central, silent=frame.silent,
                            k=frame.k, verdict=frame.verdict, foot_row=foot, md5=np.array(self.md5))
        return frame


def wall_distance_m(foot_row, camera_h):
    """Distance to the wall from the foot row at pitch 0 of a FOV 90 frame: ``d = f h / row`` (the camera height law of the
    foot module), nan when the foot was not read."""
    return float("nan") if not foot_row or np.isnan(foot_row) else FOV90_FOCAL_PX * camera_h / foot_row


def top_elevation(frames, level):
    """Elevation in degrees of the wall top seen from the main station: the top rule of the composition (``extent``) over
    ``frames`` ``[(Frame, pitch), ...]``, on the columns of the central mask of ``level``, the frame at pitch 0. A building
    cut by the top of the highest frame gives that frame's top: the truth is above it. None when no frame holds building pixels or the top rule finds no top."""
    columns = np.flatnonzero(np.asarray(level.central).any(axis=0))
    cols = None
    if columns.size:
        half = level.central.shape[1] / 2.0
        cols = (int(columns[0] - half), int(columns[-1] + 1 - half))
    tiles = [(f.labels, p) for f, p in frames]
    if not any((f.labels == segmentation.BUILDING).any() for f, _ in frames):
        return None
    try:
        top, _ = extent.row_band_from_tiles(tiles, CITYSCAPES_LABELS)(1.0, 1.0, cols)
    except ValueError:
        return None
    return float(np.degrees(np.arctan2(-top, FOV90_FOCAL_PX)))


def lowest_elevation(frame, camera_h):
    """Elevation of the wall foot at pitch 0. The foot read; else the lowest building row with an alert: the row sits above
    the true foot behind cars, so the grid may lose the street line."""
    if frame.foot_row and not np.isnan(frame.foot_row):
        return -np.degrees(np.arctan2(frame.foot_row, FOV90_FOCAL_PX)), "foot"
    rows = np.flatnonzero((frame.labels == segmentation.BUILDING).any(axis=1))
    if rows.size == 0:
        return None, "none"
    print("[FALLBACK ALERT] grid: no foot read at pitch 0, lower elevation from the lowest building row", flush=True)
    return canvas.elevation_of_row(float(rows[-1]), frame.labels.shape[0], FOV90_FOCAL_PX, 0.0), "lowest building row"
