"""Offline tests of module 2 post-processing on synthetic maps, and of the import discipline of the package."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ofs3.segmentation import BUILDING, building_mask

ROOT = Path(__file__).resolve().parent.parent.parent


def test_importing_the_package_loads_no_model_runtime():
    code = (
        "import sys, importlib\n"
        "importlib.import_module('ofs3.segmentation')\n"
        "importlib.import_module('ofs3.segmentation.__main__') if False else None\n"
        "banned = ('torch', 'transformers', 'cv2', 'PIL', 'scipy', 'skimage')\n"
        "hit = [m for m in banned if m in sys.modules]\n"
        "print('LOADED', hit)\n"
        "sys.exit(1 if hit else 0)\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_public_api_names():
    import ofs3.segmentation as s
    for name in ("load", "release", "segment", "building_probability", "building_mask", "apply_chain", "largest_component",
                 "building_mask_tuned", "CITYSCAPES_LABELS", "BUILDING", "free_commit_mb"):
        assert hasattr(s, name), name


def test_building_mask():
    labels = np.array([[0, BUILDING, 5], [BUILDING, 10, BUILDING]], dtype=np.int64)
    m = building_mask(labels)
    assert m.dtype == np.uint8 and m.tolist() == [[0, 1, 0], [1, 0, 1]]


# --- the chain (OpenCV) --------------------------------------------------------------------------------------------
@pytest.fixture
def chain():
    pytest.importorskip("cv2")
    from ofs3.segmentation import postprocess
    return postprocess


def test_threshold_is_inclusive(chain):
    prob = np.array([[0.79, 0.80], [0.81, 0.0]], dtype=np.float32)
    got = chain.apply_chain(prob, t=0.80, k_open=0, k_close=0, min_area_ratio=0.0)
    assert got.dtype == np.uint8 and got.tolist() == [[0, 1], [1, 0]]


def test_closing_fills_a_hole(chain):
    prob = np.zeros((40, 40), dtype=np.float32)
    prob[5:30, 5:30] = 0.95
    prob[17, 17] = 0.0
    assert chain.apply_chain(prob, 0.8, 0, 0, 0.0)[17, 17] == 0
    assert chain.apply_chain(prob, 0.8, 0, 9, 0.0)[17, 17] == 1


def test_small_component_is_dropped_and_large_kept(chain):
    prob = np.zeros((50, 50), dtype=np.float32)
    prob[5:30, 5:30] = 0.95   # 625 px
    prob[40:42, 40:42] = 0.95  # 4 px, below 0.008 * 2500 = 20
    got = chain.apply_chain(prob, 0.8, 0, 0, 0.008)
    assert got[10, 10] == 1 and got[40, 40] == 0
    assert chain.apply_chain(prob, 0.8, 0, 0, 0.0)[40, 40] == 1


def test_kernel_below_two_disables_the_step(chain):
    prob = np.zeros((20, 20), dtype=np.float32)
    prob[5, 5] = 0.95
    assert chain.apply_chain(prob, 0.8, 1, 1, 0.0)[5, 5] == 1
    assert chain.apply_chain(prob, 0.8, 3, 0, 0.0)[5, 5] == 0  # a 3 x 3 opening removes a single pixel


def test_largest_component_picks_the_biggest(chain):
    m = np.zeros((12, 12), dtype=np.uint8)
    m[1:3, 1:3] = 1
    m[6:11, 6:11] = 1
    got = chain.largest_component(m)
    assert got.dtype == np.uint8 and int(got.sum()) == 25 and got[7, 7] == 1 and got[1, 1] == 0


def test_largest_component_is_4_connected(chain):
    # A diagonal pair is two components under 4-connectivity (one under 8): the larger of the two wins alone.
    m = np.zeros((6, 6), dtype=np.uint8)
    m[0:2, 0:2] = 1      # 4 px
    m[2, 2] = 1          # touches the block only by a corner
    got = chain.largest_component(m)
    assert int(got.sum()) == 4 and got[2, 2] == 0


def test_largest_component_tie_goes_to_the_first_in_raster_order(chain):
    m = np.zeros((6, 6), dtype=np.uint8)
    m[0, 4:6] = 1        # first component met in a raster scan
    m[4, 0:2] = 1        # same area, later
    got = chain.largest_component(m)
    assert got[0, 4] == 1 and got[4, 0] == 0


def test_largest_component_of_an_empty_mask_is_all_zeros(chain):
    got = chain.largest_component(np.zeros((5, 5), dtype=np.uint8))
    assert got.shape == (5, 5) and got.dtype == np.uint8 and not got.any()


def test_largest_component_matches_scipy_on_random_masks(chain):
    ndimage = pytest.importorskip("scipy.ndimage")
    measure = pytest.importorskip("skimage.measure")
    rng = np.random.RandomState(7)
    for _ in range(40):
        m = (rng.rand(30, 40) > 0.55).astype(np.uint8)
        labeled, n = ndimage.label(m)
        if n == 0:
            expected = np.zeros_like(m)
        else:
            best = max(measure.regionprops(labeled), key=lambda r: r.area)
            expected = (labeled == best.label).astype(np.uint8)
        assert np.array_equal(chain.largest_component(m), expected)


def test_building_mask_tuned(chain):
    prob = np.zeros((50, 50), dtype=np.float32)
    prob[5:30, 5:30] = 0.95
    prob[35:45, 35:45] = 0.95
    allc = chain.building_mask_tuned(prob)
    assert allc[10, 10] == 1 and allc[40, 40] == 1
    big = chain.building_mask_tuned(prob, largest_only=True)
    assert big[10, 10] == 1 and big[40, 40] == 0 and big.dtype == np.uint8
    empty = chain.building_mask_tuned(np.zeros((20, 20), dtype=np.float32), largest_only=True)
    assert empty is not None and empty.shape == (20, 20) and not empty.any()
    custom = chain.building_mask_tuned(prob, params={"t": 0.99, "k_open": 0, "k_close": 0, "min_area_ratio": 0.0})
    assert not custom.any()


# --- mutants of apply_chain that the solid-square fixtures above cannot see --------------------
def test_closing_uses_the_elliptical_kernel_not_the_rectangular_one():
    cv2 = pytest.importorskip("cv2")
    from ofs3.segmentation.postprocess import apply_chain
    prob = np.zeros((40, 40), dtype=np.float32)
    prob[10:30, 10:30] = 1.0
    prob[19:21, 19:21] = 0.0   # a 2 x 2 hole
    prob[10:13, 10:13] = 0.0   # a notch at the corner, which only a rectangle closes
    base = (prob >= 0.5).astype(np.uint8)
    ell = cv2.morphologyEx(base, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    rect = cv2.morphologyEx(base, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    assert not np.array_equal(ell, rect), "fixture must tell ellipse from rectangle"
    got = apply_chain(prob, t=0.5, k_open=0, k_close=9, min_area_ratio=0)
    assert np.array_equal(got, ell) and not np.array_equal(got, rect)


def test_opening_uses_the_elliptical_kernel_not_the_rectangular_one():
    cv2 = pytest.importorskip("cv2")
    from ofs3.segmentation.postprocess import apply_chain
    prob = np.zeros((40, 40), dtype=np.float32)
    prob[10:30, 10:30] = 1.0
    base = (prob >= 0.5).astype(np.uint8)
    ell = cv2.morphologyEx(base, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    rect = cv2.morphologyEx(base, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    assert not np.array_equal(ell, rect), "fixture must tell ellipse from rectangle"
    got = apply_chain(prob, t=0.5, k_open=9, k_close=0, min_area_ratio=0)
    assert np.array_equal(got, ell)


def test_area_filter_joins_diagonal_neighbours_8_connectivity():
    pytest.importorskip("cv2")
    from ofs3.segmentation.postprocess import apply_chain
    prob = np.zeros((20, 20), dtype=np.float32)
    prob[2:5, 2:5] = 1.0   # 9 px
    prob[5:8, 5:8] = 1.0   # 9 px, touching the first one at a corner only
    # floor 0.03 * 400 = 12 px: each piece alone is dropped, the 8-connected union (18 px) is kept
    got = apply_chain(prob, t=0.5, k_open=0, k_close=0, min_area_ratio=0.03)
    assert np.array_equal(got, (prob >= 0.5).astype(np.uint8))
