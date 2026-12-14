"""Relative pose of a side panorama on a main panorama, from the images, and the wall plane of the pair.

Every FOV 30 tile of a panorama is a pure rotation of that panorama, so a tile pixel is a ray in the panorama reference
frame. A side tile is first turned by the exact rotation homography to the main tile's direction, so the pair differs by
the baseline only. Matches: SIFT (Lowe 2004, ratio 0.8) with a mutual check. Outliers: essential matrix RANSAC
(Nister 2004; Fischler and Bolles 1981) as a filter only; the rotation is not read from it, because on a near planar
scene its decomposition picked a 70 degree wrong candidate in a self test, while panoramas are levelled and their headings known to a few degrees, so a
least squares refinement of the angular residual starts from the identity. The baseline LENGTH is an input: images give
the direction only. Scale error of that length scales every depth and every relief by the same factor.

Facades repeat, and SIFT matches one bay to the next; those matches are mutually consistent and triangulate to a phantom
wall. A match is kept only if, under the nominal pose, its rays meet inside the forward distance band given by the
caller. The wall is the depth layer that COVERS the facade: count of features depends on texture, coverage on geometry.
The rotation homography and the two view geometry follow Hartley and Zisserman (2004).

References
  Lowe, D. G. (2004), "Distinctive image features from scale-invariant keypoints", International Journal of Computer
    Vision 60(2), 91-110.
  Nister, D. (2004), "An efficient solution to the five-point relative pose problem", IEEE Transactions on Pattern
    Analysis and Machine Intelligence 26(6), 756-770.
  Fischler, M. A. and Bolles, R. C. (1981), "Random sample consensus: a paradigm for model fitting with applications to
    image analysis and automated cartography", Communications of the ACM 24(6), 381-395.
  Hartley, R. and Zisserman, A. (2004), "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from .parallax import F_PX, tile_rotation

K_MAT = np.array([[F_PX, 0, 320.0], [0, F_PX, 320.0], [0, 0, 1.0]])
# Constants other than RATIO are our own choices, not taken from a source.
RATIO = 0.8                 # Lowe 2004
RANSAC_DEG = 0.12           # 1.5 px at f 1194 is 0.072 deg, widened for tile edges and panorama stitching
PLANE_TOL_M = 0.05          # wall plane tolerance
MODE_BIN_M = 0.05           # depth histogram bin of the wall layer search
MODE_WIN_M = 0.15           # depth window summed around each bin
WALL_TILT_DEG = 5.0         # the wall normal may leave the case heading by this much
MIN_SHARED = 30             # wall samples two tiles must share to be matched
WARP_SIZE = 1280            # canvas of the rotated side tile: +-28.2 deg about the main direction at F_PX (the main
#                             tile spans +-15 deg), so a side tile turned by up to about 13 deg keeps all its content
GUIDE_DEG = 1.0             # angular residual a guided match may keep under the coarse nominal pose
YAW_GRID = [k * 0.25 for k in range(-16, 17)]   # coarse relative yaw search, +-4 deg
COVER_CELL_M = 1.0          # coverage grid of the wall rule
COVER_TOL_M = 0.10          # a point belongs to a candidate depth layer within this distance
EPI_PX = 3.0                # side keypoints within this distance of the epipolar segment are candidates
NBR_R_M = 0.5               # neighbour radius on the facade of the depth consistency
NBR_MIN = 4                 # a point needs this many neighbours to be judged, else it is dropped
NBR_TOL_M = 0.25            # forward depth must agree with the neighbours' median within this distance


@dataclass(frozen=True)
class PairCase:
    """What the caller states about one main plus side pair. No field comes from a registry in production use."""
    baseline_m: float           # length, from metadata
    c_dir0: tuple               # baseline direction in the main frame, from metadata
    band_m: tuple               # forward distance band of a point of this wall
    z_reg_m: tuple              # heights above the street allowed in the wall plane
    cam_h: float = 2.5


def to_rays(uv, yaw, pitch):
    d = np.c_[(uv[:, 0] - 320.0) / F_PX, (uv[:, 1] - 320.0) / F_PX, np.ones(len(uv))]
    r = d @ tile_rotation(yaw, pitch).T
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def inside(points, yaw, pitch, margin_px=16.0):
    """Reference frame points or directions seen inside a tile, with the seam margin of the acquisition grid."""
    cam = points @ tile_rotation(yaw, pitch)
    front = cam[:, 2] > 1e-9
    z = np.where(front, cam[:, 2], 1.0)
    u, v = F_PX * cam[:, 0] / z + 320.0, F_PX * cam[:, 1] / z + 320.0
    return front & (u >= margin_px) & (u <= 640.0 - margin_px) & (v >= margin_px) & (v <= 640.0 - margin_px)


def tile_pairs(main_refs, side_refs, main_points, side_points):
    """Tile pairs sharing at least MIN_SHARED of the same wall samples, given as points in each station's own frame."""
    wm = [set(np.where(inside(main_points, y, p))[0]) for _, y, p in main_refs]
    ws = [set(np.where(inside(side_points, y, p))[0]) for _, y, p in side_refs]
    return [(pm, ps) for pm, a in zip(main_refs, wm) for ps, b in zip(side_refs, ws) if len(a & b) >= MIN_SHARED]


def rot_homography(yaw_m, pitch_m, yaw_s, pitch_s, shift):
    """Pixel map side tile to a canvas looking where the main tile looks: same panorama, exact, no parallax."""
    R = tile_rotation(yaw_m, pitch_m).T @ tile_rotation(yaw_s, pitch_s)
    T = np.array([[1, 0, shift], [0, 1, shift], [0, 0, 1.0]])
    return T @ K_MAT @ R @ np.linalg.inv(K_MAT)


def _sift_pair(pm, ps):
    (fm, ym, qm), (fs, ys, qs) = pm, ps
    shift = (WARP_SIZE - 640) / 2.0
    H = rot_homography(ym, qm, ys, qs, shift)
    gm = cv2.cvtColor(cv2.imread(str(fm)), cv2.COLOR_BGR2GRAY)
    gs = cv2.warpPerspective(cv2.cvtColor(cv2.imread(str(fs)), cv2.COLOR_BGR2GRAY), H, (WARP_SIZE, WARP_SIZE))
    sift = cv2.SIFT_create()
    km, dm = sift.detectAndCompute(gm, None)
    ks, ds = sift.detectAndCompute(gs, None)
    return H, km, dm, ks, ds


def match_pair(pm, ps):
    """SIFT matches between a main tile and a side tile turned to the main direction."""
    H, km, dm, ks, ds = _sift_pair(pm, ps)
    if dm is None or ds is None or len(km) < 8 or len(ks) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    fwd = [m for m, n in (x for x in bf.knnMatch(dm, ds, k=2) if len(x) == 2) if m.distance < RATIO * n.distance]
    bwd = {m.queryIdx: m.trainIdx for m, n in (x for x in bf.knnMatch(ds, dm, k=2) if len(x) == 2)
           if m.distance < RATIO * n.distance}
    mm = [m for m in fwd if bwd.get(m.trainIdx) == m.queryIdx]
    if not mm:
        return np.zeros((0, 2)), np.zeros((0, 2))
    um = np.array([km[m.queryIdx].pt for m in mm])
    uw = np.array([ks[m.trainIdx].pt for m in mm])
    us = cv2.perspectiveTransform(uw.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    return um, us


def rodrigues(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def triangulate(r1, r2, R, C2):
    """Midpoint triangulation in the main frame. r1 main rays, r2 side rays in the side frame, R side to main directions,
    C2 the side centre in the main frame. Returns points, angular residuals and the two ray parameters."""
    d2 = r2 @ R.T
    w0 = -C2
    a, b, c = np.ones(len(r1)), np.sum(r1 * d2, 1), np.ones(len(r1))
    d, e = np.sum(r1 * w0, 1), np.sum(d2 * w0, 1)
    den = a * c - b * b
    t1 = (b * e - c * d) / den
    t2 = (a * e - b * d) / den
    X = 0.5 * (t1[:, None] * r1 + (C2 + t2[:, None] * d2))
    v1 = X / np.linalg.norm(X, axis=1, keepdims=True)
    v2 = X - C2
    v2 = v2 / np.linalg.norm(v2, axis=1, keepdims=True)
    res = np.degrees(np.arccos(np.clip(np.sum(v1 * r1, 1), -1, 1))) + \
        np.degrees(np.arccos(np.clip(np.sum(v2 * d2, 1), -1, 1)))
    return X, res, t1, t2


def solve_pose(r1, r2, base_len, c_dir0):
    """Essential matrix as the outlier filter, then refinement of the angular residual over rotation and baseline
    direction from the identity. The baseline length stays fixed to base_len."""
    p1 = r1[:, :2] / r1[:, 2:3]
    p2 = r2[:, :2] / r2[:, 2:3]
    thr = math.radians(RANSAC_DEG) * 2.0
    _, mask = cv2.findEssentialMat(p1, p2, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.9999, threshold=thr)
    inl = mask.ravel().astype(bool)

    def unpack(x):
        R = rodrigues(x[:3])
        th, ph = x[3], x[4]
        c = np.array([math.cos(ph) * math.cos(th), math.sin(ph), math.cos(ph) * math.sin(th)])
        return R, c * base_len

    def resid(x, idx):
        R, C2 = unpack(x)
        _, res, t1, t2 = triangulate(r1[idx], r2[idx], R, C2)
        return np.where((t1 > 0) & (t2 > 0), res, 5.0)

    c0 = np.asarray(c_dir0, float) / np.linalg.norm(c_dir0)
    x0 = np.r_[0.0, 0.0, 0.0, math.atan2(c0[2], c0[0]), math.asin(np.clip(c0[1], -1, 1))]
    sol = least_squares(resid, x0, args=(np.where(inl)[0],), loss="soft_l1", f_scale=10 * RANSAC_DEG)
    inl2 = inl
    for scale in (4.0, 2.0):                    # shrink the inlier band twice, refit each time
        R, C2 = unpack(sol.x)
        _, res, t1, t2 = triangulate(r1, r2, R, C2)
        inl2 = (res < scale * RANSAC_DEG) & (t1 > 0) & (t2 > 0)
        sol = least_squares(resid, sol.x, args=(np.where(inl2)[0],), loss="soft_l1", f_scale=RANSAC_DEG)
    R, C2 = unpack(sol.x)
    return R, C2, inl, inl2


def plane_wall_mode(X, sel, cam_h, tol=PLANE_TOL_M, iters=3000, seed=0):
    """Wall plane by coverage: of the candidate depth layers, the one whose points span the most 1 m cells of the facade.
    Largest consensus lands on decorated fronts, which carry most features; rearmost mode lands on window frames behind
    the wall. Then a RANSAC plane on that layer with its normal within WALL_TILT_DEG of the case heading (if no sample
    passes, the plane normal to the heading through the layer's mean), refitted by SVD on its points within ``tol``
    when there are at least 3 (the refit is not tilt checked again). Returns n, d and a dict (forward, layers, plane_points,
    mode_points)."""
    P = X[sel]
    f = P[:, 2]
    edges = np.arange(f.min(), f.max() + MODE_BIN_M, MODE_BIN_M)
    cnt = np.array([((f >= e - MODE_WIN_M / 2) & (f < e + MODE_WIN_M / 2)).sum() for e in edges])
    peaks = [i for i in range(len(cnt)) if cnt[i] > 0 and cnt[i] >= cnt[max(i - 1, 0)] and cnt[i] >= cnt[min(i + 1, len(cnt) - 1)]]
    hz, al = cam_h - P[:, 1], P[:, 0]
    cover = []
    for i in peaks:
        k = np.abs(f - edges[i]) < COVER_TOL_M
        cells = set(zip(np.floor(hz[k] / COVER_CELL_M).astype(int), np.floor(al[k] / COVER_CELL_M).astype(int)))
        cover.append((len(cells), int(k.sum()), i))
    f0 = float(edges[max(cover)[2]])
    Q = P[np.abs(f - f0) < 2 * MODE_WIN_M]
    rng = np.random.default_rng(seed)
    best = (0, np.array([0.0, 0.0, 1.0]), Q.mean(0))
    for _ in range(iters):
        a, c1, c2 = Q[rng.choice(len(Q), 3, replace=False)]
        n = np.cross(c1 - a, c2 - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        if abs(n[2]) < math.cos(math.radians(WALL_TILT_DEG)):
            continue
        k = (np.abs((Q - a) @ n) < tol).sum()
        if k > best[0]:
            best = (k, n, a)
    _, n, a = best
    W = Q[np.abs((Q - a) @ n) < tol]
    cen = W.mean(0)
    n = np.linalg.svd(W - cen)[2][2] if len(W) >= 3 else n
    n = n if n[2] > 0 else -n
    layers = [(round(float(edges[c[2]]), 2), c[0], c[1]) for c in sorted(cover, reverse=True)[:6]]
    return n, float(n @ cen), dict(forward=f0, layers=layers, plane_points=len(W), mode_points=len(Q))


def epipolar_matches(pm, ps, R, C2, band_m):
    """Densification with the solved pose. For every main keypoint, the side keypoints within EPI_PX of the segment its
    ray traces between the band ends are the only candidates; the ratio test runs against the second best ON THAT SEGMENT,
    as a global ratio test rejects every repeated pattern. Each side keypoint keeps its best main keypoint only."""
    (_, ym, qm), _ = pm, ps
    H, km, dm, ks, ds = _sift_pair(pm, ps)
    if dm is None or ds is None or len(km) < 8 or len(ks) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    shift = (WARP_SIZE - 640) / 2.0
    um_all = np.array([k.pt for k in km])
    uk = np.array([k.pt for k in ks])
    rays = to_rays(um_all, ym, qm)
    Rm_t = tile_rotation(ym, qm).T
    T = np.array([[1, 0, shift], [0, 1, shift], [0, 0, 1.0]])

    def canvas(Xm):
        dsd = (Xm - C2) @ R                     # main frame point to side panorama direction
        q = (T @ K_MAT @ (Rm_t @ dsd.T)).T
        return q[:, :2] / q[:, 2:3], q[:, 2]
    a, za = canvas(rays * (band_m[0] / rays[:, 2:3]))
    c, zc = canvas(rays * (band_m[1] / rays[:, 2:3]))
    best = {}
    for i in range(len(um_all)):
        if za[i] <= 0 or zc[i] <= 0:
            continue
        seg = c[i] - a[i]
        L2 = float(seg @ seg)
        if L2 < 1e-6:
            continue
        tt = ((uk - a[i]) @ seg) / L2
        dist = np.linalg.norm(uk - (a[i] + tt[:, None] * seg), axis=1)
        cand = np.where((dist < EPI_PX) & (tt >= 0.0) & (tt <= 1.0))[0]
        if not len(cand):
            continue
        dd = np.linalg.norm(ds[cand] - dm[i], axis=1)
        o = np.argsort(dd)
        if len(o) > 1 and dd[o[0]] >= RATIO * dd[o[1]]:
            continue
        j = int(cand[o[0]])
        if j not in best or dd[o[0]] < best[j][1]:
            best[j] = (i, float(dd[o[0]]))
    if not best:
        return np.zeros((0, 2)), np.zeros((0, 2))
    js = np.array(list(best.keys()))
    is_ = np.array([best[j][0] for j in js])
    us = cv2.perspectiveTransform(uk[js].reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    return um_all[is_], us


def _report(X, res, inl, R, C2, n, d, wall, case):
    height = case.cam_h - X[:, 1]
    delta = d - X @ n                           # positive toward the street
    keep = inl & (height > case.z_reg_m[0]) & (np.abs(delta) < 0.25)
    return dict(final_inliers=int(inl.sum()), rotation_deg=round(math.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])), 3),
                baseline=[round(float(v), 3) for v in C2],
                residual_p90_px=round(float(np.percentile(res[inl], 90) / 2 * math.pi / 180 * F_PX), 2),
                plane_n=[round(float(v), 4) for v in n], plane_D=round(d, 3),
                wall_delta_p90_abs=round(float(np.percentile(np.abs(delta[keep]), 90)), 3) if keep.any() else None, wall=wall)


def solve_sparse(pairs, case, log=print):
    """Pose of a pair from guided SIFT matches. Returns R, C2 and a report."""
    r1, r2 = [], []
    for pm, ps in pairs:
        um, us = match_pair(pm, ps)
        if len(um):
            r1.append(to_rays(um, pm[1], pm[2]))
            r2.append(to_rays(us, ps[1], ps[2]))
    if not r1:
        raise ValueError("no matches between the stations")
    r1, r2 = np.vstack(r1), np.vstack(r2)
    c_dir0 = np.asarray(case.c_dir0, float)
    c_nom = c_dir0 / np.linalg.norm(c_dir0) * case.baseline_m

    def guided(yw):
        Xn, rn, a1, a2 = triangulate(r1, r2, rodrigues(np.radians([0.0, yw, 0.0])), c_nom)
        return (a1 > 0) & (a2 > 0) & (rn < GUIDE_DEG) & (Xn[:, 2] > case.band_m[0]) & (Xn[:, 2] < case.band_m[1])
    score = [int(guided(yw).sum()) for yw in YAW_GRID]
    yaw0 = YAW_GRID[int(np.argmax(score))]
    g = guided(yaw0)
    log(f"guided filter: coarse relative yaw {yaw0:+.2f} deg, kept {int(g.sum())} of {len(r1)}")
    r1, r2 = r1[g], r2[g]
    R, C2, inl_e, inl = solve_pose(r1, r2, case.baseline_m, c_dir0)
    X, res, _, _ = triangulate(r1, r2, R, C2)
    height = case.cam_h - X[:, 1]
    sel = inl & (height > case.z_reg_m[0]) & (height < case.z_reg_m[1]) & (X[:, 2] > case.band_m[0]) & (X[:, 2] < case.band_m[1])
    n, d, wall = plane_wall_mode(X, sel, case.cam_h)
    out = _report(X, res, inl, R, C2, n, d, wall, case)
    out.update(coarse_yaw_deg=yaw0, guided_kept=int(g.sum()), essential_inliers=int(inl_e.sum()))
    return R, C2, out


def solve_dense(pairs, case, R, C2, log=print):
    """Epipolar densification with the sparse pose, pose refit on the enlarged set, depth consistency, wall plane. Its
    plane is the one to read a wall distance from: the sparse plane rests on too few points."""
    r1, r2 = [], []
    for pm, ps in pairs:
        um, us = epipolar_matches(pm, ps, R, C2, case.band_m)
        if len(um):
            r1.append(to_rays(um, pm[1], pm[2]))
            r2.append(to_rays(us, ps[1], ps[2]))
    if not r1:
        raise ValueError("no dense matches between the stations")
    r1, r2 = np.vstack(r1), np.vstack(r2)
    Rd, Cd, inl_e, inl = solve_pose(r1, r2, case.baseline_m, np.array(C2, float))
    X, res, _, _ = triangulate(r1, r2, Rd, Cd)
    inl = inl & (X[:, 2] > case.band_m[0]) & (X[:, 2] < case.band_m[1])
    height = case.cam_h - X[:, 1]
    # False matches on a long epipolar segment over repetitive stone are uniform in depth; a real surface agrees with
    # its neighbours. Two passes, each judged on the survivors of the previous one.
    for _ in range(2):
        idx = np.where(inl)[0]
        F2 = np.c_[X[idx, 0], height[idx]]
        keep = np.zeros(len(idx), bool)
        for j in range(len(idx)):
            nb = np.where(np.hypot(F2[:, 0] - F2[j, 0], F2[:, 1] - F2[j, 1]) < NBR_R_M)[0]
            nb = nb[nb != j]
            if len(nb) >= NBR_MIN and abs(X[idx[j], 2] - np.median(X[idx[nb], 2])) < NBR_TOL_M:
                keep[j] = True
        inl[idx[~keep]] = False
    n, d, wall = plane_wall_mode(X, inl & (height > case.z_reg_m[0]) & (height < case.z_reg_m[1]), case.cam_h)
    out = _report(X, res, inl, Rd, Cd, n, d, wall, case)
    out.update(dense_matches=int(len(r1)), essential_inliers=int(inl_e.sum()))
    return Rd, Cd, out
