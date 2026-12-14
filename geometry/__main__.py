"""Entry point: ``python -m ofs3.geometry`` runs the offline self checks of the geometry package."""
import sys

import numpy as np

from .. import config
from . import camera, tilt
from .street_direction import self_check

self_check()
camera.self_check()
tilt.self_check()
try:
    import cv2  # noqa: F401
except ImportError:
    print("[tilt] LSD smoke check skipped: install the tilt extra")
else:
    blank = np.zeros((config.TILT_SYNTH_SIZE_PX, config.TILT_SYNTH_SIZE_PX), dtype=np.uint8)
    found = tilt.segments(blank, 0.0, config.TILT_SYNTH_FOV_DEG)
    if found.shape != (0, 4):
        raise AssertionError(f"LSD smoke check FAILED: a blank image returned segments of shape {found.shape}")
    print("[tilt] LSD smoke check HELD: a blank image gives no segment")
sys.exit(0)
