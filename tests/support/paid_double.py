"""A stand-in for ``run.sources.Paid`` and for the models, so the paid path runs with no purchase, no network and no GPU.

Synthetic by construction: every frame is a small black image, every answer is scripted. It judges the purchase log only,
which panorama and pitch were bought in which round; it says nothing about image quality.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from ofs3.run import frames as frames_module, select

SIZE = 640
BUILDING_ID = 2     # "building" in the Cityscapes label order


def frame(verdict="COMPLETE", foot_row=80.0, columns=(200, 440)):
    """A scripted answer: one building instance on ``columns``, from row 100 to the bottom of the frame."""
    instances = np.zeros((SIZE, SIZE), np.int32)
    instances[100:, columns[0]:columns[1]] = 1
    labels = np.zeros((SIZE, SIZE), np.int16)
    labels[100:, columns[0]:columns[1]] = BUILDING_ID
    return frames_module.Frame(labels=labels, instances=instances, central=instances > 0, silent=False, k=1, verdict=verdict,
                               foot_row=foot_row)


def panorama(pano_id, s_m, d_m=0.0, date="2025-10"):
    return dict(pano_id=pano_id, lat=48.86 + s_m * 1e-5, lon=2.34, date=date, s_m=s_m, d_m=d_m)


MAIN, PLUS, MINUS, PLUS_OUT = "main0000000000000000aa", "plus0000000000000000aa", "minus000000000000000aa", "plusout00000000000000a"


def choice():
    """A selection with a main station, two neighbours 10 m away, and one panorama further out on the ``plus_t`` side."""
    stations = dict(main=panorama(MAIN, 0.0), plus_t=panorama(PLUS, 10.0), minus_t=panorama(MINUS, -10.0))
    return select.Choice("OK", heading_deg=150.0, bearing_deg=60.0, stations=stations,
                         pool=list(stations.values()) + [panorama(PLUS_OUT, 14.0)], s_target_m=0.0, origin=(48.86, 2.34))


class DoublePaid:
    """``buy`` writes a small image per view and logs the round. ``refuse(view)``: views it does not supply."""

    def __init__(self, folder, refuse=lambda view: False):
        self.folder, self.refuse = Path(folder), refuse
        self.data_dir = self.folder         # read by batch.tiles30_round for side FOV 30 frames: no sidecars, none found
        self.rounds, self.bought = [], 0

    def buy(self, views):
        self.rounds.append([(v.pano_id, float(v.pitch_deg), float(v.fov_deg)) for v in views])
        out = {}
        for k, v in enumerate(views):
            if not self.refuse(v):
                path = self.folder / f"{len(self.rounds):02d}_{k:03d}_{v.pano_id}_p{float(v.pitch_deg):g}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8)).save(path)
                out[v] = str(path)
                self.bought += 1
        return out


class ScriptedReader:
    """``Reader`` whose answers come from ``script(pano_id, pitch)``."""

    def __init__(self, script):
        self.script, self.computed = script, 0
        self.models = dict(device="cpu")

    def read(self, path, pitch):
        return self.script(Path(path).stem.split("_")[2], float(pitch))

    def serial_model(self):
        return None

    def release(self):
        return 0
