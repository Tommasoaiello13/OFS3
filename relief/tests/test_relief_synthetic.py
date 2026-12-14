"""Relief reader on synthetic scenes: no data needed, so these run in a fresh install.

A wall of vertical stripes at a known depth with a box of known relief, seen by a main and a side panorama of one tile
each. Occlusion by the box sides is ignored: these tests check geometry, not rendering.
"""
import numpy as np
import pytest

from ofs3.relief import parallax as P

WALL = 6.0
RELIEF = 0.50
BOX = (-1.0, 1.0, 5.0, 7.0)
C2 = np.array([-3.0, 0.0, 0.0])
YAW_SIDE = 26.0
PITCH = 32.0
GAP = 0.25                      # keeps the stretch of the box between the first and the second rendering out of the test


def pattern(x, seed=3):
    """Aperiodic texture along the wall, constant along z: vertical features only."""
    rng = np.random.default_rng(seed)
    freq, phase = rng.uniform(30.0, 130.0, 40), rng.uniform(0.0, 6.28, 40)   # 5 to 20 cm bars: a smooth texture fails uniqueness
    return 128.0 + 90.0 * np.tanh(np.sum(np.sin(np.outer(x, freq) + phase), axis=1) / 3.0)


def render(C, yaw, pitch):
    """One 640 px tile of the scene from centre C."""
    Rt = P.tile_rotation(yaw, pitch)
    u, v = np.meshgrid(np.arange(640.0), np.arange(640.0))
    d = np.stack([(u - 320.0) / P.F_PX, (v - 320.0) / P.F_PX, np.ones_like(u)], -1).reshape(-1, 3) @ Rt.T
    t = (WALL - C[2]) / d[:, 2]
    X = C + t[:, None] * d
    g = pattern(X[:, 0])
    t2 = (WALL - RELIEF - C[2]) / d[:, 2]
    F = C + t2[:, None] * d
    # Box face: seen where the ray at the face depth lands inside the box, as image frame coordinates of the main view.
    z = 2.5 - F[:, 1] * WALL / (WALL - RELIEF)
    s = F[:, 0] * WALL / (WALL - RELIEF)
    on = (s >= BOX[0]) & (s < BOX[1]) & (z >= BOX[2]) & (z < BOX[3])
    g[on] = pattern(F[on, 0] + 11.0, seed=7)
    grey = g.reshape(640, 640).astype(np.float32)
    im = np.repeat(grey[:, :, None], 3, axis=2).astype(np.uint8)
    return P.Tile(im, grey, Rt)


@pytest.fixture(scope="module")
def scene():
    sw = P.Sweep(np.round(np.arange(5.0, 7.0001, 0.01), 3), WALL, 0.0, 2.5)
    return sw, [render(np.zeros(3), 0.0, PITCH)], [render(C2, YAW_SIDE, PITCH)]


def test_box_and_wall_depths(scene):
    sw, tm, ts = scene
    R = np.eye(3)
    S, Z = sw.cell_grid((BOX[0] + GAP, BOX[1] - GAP, BOX[2] + GAP, BOX[3] - GAP))
    fr = sw.depth_search(tm, ts, R, C2, S, Z)
    S2, Z2 = sw.cell_grid((1.3, 2.2, 5.0, 7.0))
    wa = sw.depth_search(tm, ts, R, C2, S2, Z2)
    assert fr["keep"].sum() >= 500 and wa["keep"].sum() >= 500
    v = P.element_value([(fr["dep"], fr["keep"])], [(wa["dep"], wa["keep"])], (0.10, 1.20), sw.depths)
    assert v["status"] == "VALUE"
    assert abs(v["relief_m"] - RELIEF) <= 0.02
    assert abs(v["wall"] - WALL) <= 0.02


def test_flat_patch_returns_no_value(scene):
    sw, _, _ = scene
    dep, keep = np.full((30, 30), 6.0, np.float32), np.zeros((30, 30), bool)
    v = P.element_value([(dep, keep)], [(dep, keep)], (0.10, 1.20), sw.depths)
    assert v["status"] == "NO VALUE"


def test_pinned_wall_returns_no_value(scene):
    sw, _, _ = scene
    dep, keep = np.full((40, 40), float(sw.depths[1]), np.float32), np.ones((40, 40), bool)
    v = P.element_value([(dep, keep)], [(dep, keep)], (0.10, 1.20), sw.depths)
    assert v["status"] == "NO VALUE" and "pinned" in v["why"]
