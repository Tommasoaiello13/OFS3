"""The null of `relief/null.py`: synthetic cases with no data, and the negative result on the development wall with the stored map.

Set `RELIEF_WA_ROOT` to the folder that holds the run folders; without it the data test skips and says why. It pins the
failure: WIDE on the second window does not separate. If a change makes it pass, the change needs its own prediction, written before the run.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from ofs3.relief import null as N

ROOT = Path(os.environ.get("RELIEF_WA_ROOT", "__RELIEF_WA_ROOT_not_set__"))
WHOLE = ROOT / "2026-11-06_relief_v3/results/gap2/whole_minus_t.npz"
REGION = (-96.0, -74.0, 4.5, 21.2)
BAYS = [(-93.70, -91.30, 10.20, 19.95), (-86.30, -83.05, 9.55, 19.80)]
L2N = [(-81.45, -77.95, 11.52, 12.42), (-77.35, -74.05, 11.52, 12.42)]
# Every front and wall window of the reference depth search on the development wall, image frame, metres
NAMED = BAYS + L2N + [
    (-93.7, -91.3, 10.2, 12.4), (-93.7, -91.3, 13.35, 16.2), (-93.7, -91.3, 17.15, 19.95), (-95.45, -94.4, 9.0, 19.9), (-90.05, -89.25, 13.0, 19.9),
    (-86.3, -83.05, 9.55, 12.4), (-86.3, -83.05, 13.45, 16.15), (-86.3, -83.05, 16.9, 19.8), (-82.75, -81.65, 9.6, 19.8), (-88.2, -86.8, 9.15, 10.15),
    (-88.2, -86.8, 12.62, 13.62), (-81.3, -74.05, 8.07, 9.02), (-81.05, -78.45, 9.15, 10.3), (-76.95, -74.55, 9.15, 10.3), (-88.95, -86.45, 8.07, 9.02),
    (-88.9, -86.45, 11.52, 12.52), (-81.05, -78.45, 12.55, 13.7), (-76.95, -74.55, 12.55, 13.7), (-81.45, -77.95, 14.87, 15.77), (-77.35, -74.05, 14.87, 15.77),
    (-81.05, -78.45, 15.9, 16.8), (-76.95, -74.55, 15.9, 16.8), (-81.45, -74.05, 18.17, 18.97), (-81.0, -80.35, 19.1, 19.95), (-79.4, -78.9, 19.1, 19.95),
    (-77.4, -75.1, 19.1, 19.95)]


def flat_map(noise=0.0, seed=1):
    """A 20 by 10 m wall at 6.0 m, row 0 at z 10, column 0 at s 0, at 0.05 m cells."""
    rng = np.random.default_rng(seed)
    dep = 6.0 + rng.uniform(-noise, noise, (200, 400)) if noise else np.full((200, 400), 6.0)
    return N.CellMap(dep=dep, keep=np.ones_like(dep, dtype=bool), s_left=0.0, z_top=10.0, cell_m=0.05)


FAST = N.NullParams(min_cells=50, min_boxes=30, step_s=1.0, step_z=0.5)


def test_a_box_above_the_map_has_no_cells():
    """The wrap that voided the upper facade of the open wall: a strip above the array read the whole column."""
    m = flat_map()
    assert len(m.cells((1.0, 2.0, 10.5, 11.0))) == 0
    assert len(m.cells((30.0, 31.0, 1.0, 2.0))) == 0
    assert N.read(m, [(1.0, 2.0, 9.5, 9.9)], FAST) is None


def test_band_returns_a_value_on_noise():
    """On a flat wall with noise and no element, WIDE returns a value inside its band from every box: it cannot separate."""
    m = flat_map(noise=1.0)
    box = (2.0, 6.0, 3.0, 3.9)
    v = N.read(m, [box], FAST)
    assert 0.3 < v["wide"] < 0.7                                     # half of the kept band, on pure noise
    assert abs(v["signed"]) < 0.15                               # strip median of about 1700 cells of uniform noise, sd near 0.04
    r = N.slide(m, v["wide"], 4.0, (0.0, 20.0, 0.0, 10.0), [box], "wide", FAST)
    assert r["answer"] == "does not separate"
    r = N.slide(m, v["signed"], 4.0, (0.0, 20.0, 0.0, 10.0), [box], "signed", FAST)
    assert r["answer"] == "does not separate"                        # a flat wall's zero matches a flat wall


def test_a_real_step_is_not_refuted_and_a_small_wall_says_too_few():
    m = flat_map(noise=0.02)
    box = (2.0, 6.0, 3.0, 3.9)
    dep = m.dep.copy()
    dep[122:141, 40:121] -= 0.5                                      # z 3.0 to 3.9
    m = N.CellMap(dep=dep, keep=m.keep, s_left=0.0, z_top=10.0, cell_m=0.05)
    v = N.read(m, [box], FAST)
    assert abs(v["signed"] - 0.5) < 0.03
    r = N.slide(m, v["signed"], 4.0, (0.0, 20.0, 0.0, 10.0), [box], "signed", FAST)
    assert r["answer"] == "not refuted"
    r = N.slide(m, v["signed"], 4.0, (0.0, 8.0, 0.0, 4.0), [box], "signed", FAST)
    assert r["answer"] == "too few"


@pytest.mark.skipif(not WHOLE.exists(), reason="stored whole wall map not found: set RELIEF_WA_ROOT")
def test_open_wall_negative_is_pinned():
    """Pinned negative result of the second window, minus_t side. WIDE reads 0.39 and 108 of 287 free boxes match it; SIGNED reads 0.37 and none do."""
    d = np.load(WHOLE)
    m = N.CellMap(dep=d["dep"], keep=d["keep"], s_left=REGION[0], z_top=REGION[3])
    v = N.read(m, L2N, N.NullParams())
    assert v["wide"] == 0.39 and v["signed"] == 0.37
    width = max(f[1] for f in L2N) - min(f[0] for f in L2N)
    wide = N.slide(m, v["wide"], width, REGION, NAMED, "wide")
    assert (wide["within"], wide["boxes"], wide["answer"]) == (108, 287, "does not separate")
    signed = N.slide(m, v["signed"], width, REGION, NAMED, "signed")
    assert (signed["within"], signed["boxes"], signed["answer"]) == (0, 288, "not refuted")
