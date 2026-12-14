"""The package against the record it was ported from: the development wall, tag c of the reference depth search, cell for cell.

The stored reference arrays (the reference depth search on the sparse pose, and the lidar check) are three run folders
kept outside this repository; their names are the constants L86, L87 and L88 below. Set
`RELIEF_WA_ROOT` to the folder that holds the three run folders; without it every test that needs them skips and says why.
`RELIEF_FULL=1` runs every window; the default runs the three smallest, which takes about a minute.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from ofs3.relief import parallax as P
from ofs3.relief import pose as Q

ROOT = Path(os.environ.get("RELIEF_WA_ROOT", "__RELIEF_WA_ROOT_not_set__"))
L86 = ROOT / "2026-10-23_leg86_lidarval"
L87 = ROOT / "2026-10-23_leg87_relief"
L88 = ROOT / "2026-10-23_leg88_element/results"
S_MAIN = -82.27
D_REF = 6.42
DEPTHS = np.round(np.arange(5.30, 7.5001, 0.01), 3)
NEEDED = [L88 / "element_minus_t_c.npz", L88 / "element_plus_t_c.npz", L87 / "results/tie_minus_t.npz"]
need_data = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="W_A record not found: set RELIEF_WA_ROOT")


def refs(station):
    out = []
    if station == "main":
        m86 = json.load(open(L86 / "datasets/gsv/manifest86_fov30.json", encoding="utf-8"))
        out += [(L86 / "datasets/gsv/gsv_fov30" / i["saved"], i["yaw_deg"], i["pitch_deg"]) for i in m86["images"] if i["saved"]]
    m87 = json.load(open(L87 / "datasets/gsv/manifest87_fov30.json", encoding="utf-8"))
    out += [(L87 / "datasets/gsv/gsv_fov30" / i["saved"], i["yaw_deg"], i["pitch_deg"]) for i in m87["images"]
            if i["saved"] and i["case"] == f"C1{station}"]
    return out


def windows(store):
    return sorted({k[:-2] for k in store.files if k.endswith("_S")})


def box_of(store, key):
    S, Z = store[f"{key}_S"], store[f"{key}_Z"]
    return float(S.min()), float(S.max()), float(Z.min()), float(Z.max())


@need_data
@pytest.mark.parametrize("station", ["minus_t", "plus_t"])
def test_cells_equal_the_record(station):
    store = np.load(L88 / f"element_{station}_c.npz")
    tie = np.load(L87 / f"results/sweep_{station}_a.npz", allow_pickle=True)
    R, C2 = tie["R"], tie["C2"]
    tm, ts = P.load_tiles(refs("main")), P.load_tiles(refs(station))
    sw = P.Sweep(DEPTHS, D_REF, S_MAIN, 2.5)
    keys = windows(store)
    if os.environ.get("RELIEF_FULL") != "1":
        keys = sorted(keys, key=lambda k: store[f"{k}_S"].size)[:3]
    for key in keys:
        S, Z = store[f"{key}_S"], store[f"{key}_Z"]
        r = sw.depth_search(tm, ts, R, C2, S, Z)
        for name in ("mask", "keep"):
            assert np.array_equal(r[name], store[f"{key}_{name}"]), (key, name)
        for name in ("dep", "best", "second"):
            assert np.array_equal(r[name], store[f"{key}_{name}"], equal_nan=True), (key, name)


def test_rotations_match_the_acquisition_convention():
    """A tile pitched up looks up, y down: the forward axis of the tile has negative y in the reference frame."""
    R = P.tile_rotation(30.0, 20.0)
    f = np.array([0.0, 0.0, 1.0]) @ R.T
    assert f[1] < 0 and f[0] > 0


def test_sparse_pose_recovers_a_known_rotation():
    """Synthetic wall with relief patches, side camera 9.9 m along it, yawed 1 deg, pitched 0.3 deg, 0.5 px noise."""
    rng = np.random.default_rng(1)
    n = 1500
    s, z = rng.uniform(-14, 4, n), rng.uniform(4.5, 20, n)
    rel = np.where((np.mod(s, 3.0) < 1.5) & (np.mod(z, 3.2) < 1.2), 0.55, 0.0)
    X = np.c_[s, -(z - 2.5), 7.09 - rel]
    C2 = np.array([9.9, 0.0, 0.13])
    Rt = Q.rodrigues(np.radians([0.3, 1.0, 0.0]))
    r1 = X / np.linalg.norm(X, axis=1, keepdims=True)
    d2 = (X - C2) @ Rt
    r2 = d2 / np.linalg.norm(d2, axis=1, keepdims=True)
    noise = np.radians(0.5 / P.F_PX * 180 / np.pi)
    r1 = r1 + rng.normal(0, noise, r1.shape)
    r2 = r2 + rng.normal(0, noise, r2.shape)
    r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
    r2 /= np.linalg.norm(r2, axis=1, keepdims=True)
    k = (r1[:, 2] > 0.2) & (r2[:, 2] > 0.2)
    R, _, _, _ = Q.solve_pose(r1[k], r2[k], 9.9, np.array([9.9, 0.0, 0.1]))
    assert np.degrees(np.linalg.norm(Q.cv2.Rodrigues(R @ Rt.T)[0])) <= 0.05
