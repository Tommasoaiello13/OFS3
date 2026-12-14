"""Reference view sweep along main rays, on vertically textured cells, for a window named by the caller.

Physics. Every usable Street View station of a street stands on one lane at one camera height, so the baseline is
horizontal. A point at height z, projecting p from a wall at distance D, seen from a camera at height h, lands on the
wall plane displaced vertically by (z - h) p / (D - p), the same for every station, and horizontally by an amount that
differs between stations. Only the horizontal part is parallax, so depth is measurable only where texture varies
horizontally: vertical features such as railing bars and jambs. The window is tall for that reason.

Frame. The main panorama reference frame: x right, y down, z forward along the case heading. A cell is the image frame
coordinate (s_img, z_img) of a main ray on the plane z = d_ref, and the point at forward depth Dh on that ray is
X = (s_img - s_origin, -(z_img - cam_h), d_ref) * Dh / d_ref. A side panorama sees X along (X - C2) R, with (R, C2) from
`relief.pose`. The depth found does not depend on d_ref; d_ref only names the rectification on which windows are drawn.

Matching. Normalised cross correlation (Lewis 1995, the box filter form) over a tall window, with a uniqueness test
against the best rival at least `rival_m` away from the peak, as a periodic facade otherwise matches one period over.

Multi view geometry conventions follow Hartley and Zisserman (2004).

References
  Lewis, J. P. (1995), "Fast Normalized Cross-Correlation", Vision Interface '95, 120-123.
  Hartley, R. and Zisserman, A. (2004), "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

F_PX = 320.0 / math.tan(math.radians(15.0))     # focal length of a 640 px FOV 30 tile
TILE_PX = 640.0


@dataclass(frozen=True)
class Params:
    """Estimator constants, frozen on the development wall. None was fitted to a depth of the held
    out wall."""
    cell_m: float = 0.01        # facade cell
    win_w: int = 11             # NCC window width, cells
    win_h: int = 51             # NCC window height, cells: vertical features are constant along z
    vert_share: float = 0.65    # share of horizontal gradient energy for a cell to count as vertical
    e_min: float = 6.0          # rms horizontal gradient, grey levels per cell, below which a cell carries no match
    ncc_min: float = 0.5        # confidence floor
    uniq_min: float = 0.10      # best NCC minus best rival
    rival_m: float = 0.10       # a rival depth counts at least this far from the peak
    min_cells: int = 500        # kept cells for an element or a wall to be gradable
    edge_bins: int = 3          # a wall median this close to a range end is pinned, no value
    edge_px: float = 8.0        # a tile sample lies at least this far inside the tile


@dataclass
class Tile:
    """One tile of a panorama: colour image, grey image, tile to reference rotation."""
    image: np.ndarray
    grey: np.ndarray
    rotation: np.ndarray


def rotation_x(pitch_deg):
    """Directions from a frame pitched up by p to the pitch 0 frame, y down."""
    t = math.radians(pitch_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_y(yaw_deg):
    """Directions from a frame turned right by yaw to the unturned frame, y down."""
    t = math.radians(yaw_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def tile_rotation(yaw_deg, pitch_deg):
    """Tile to reference rotation: pitch in the camera, then the heading turn about the world vertical."""
    return rotation_y(yaw_deg) @ rotation_x(pitch_deg)


def load_tiles(refs):
    """Tiles from (path, yaw_deg, pitch_deg) triples."""
    out = []
    for path, yaw, pitch in refs:
        im = cv2.imread(str(path))
        if im is None:
            raise FileNotFoundError(path)
        out.append(Tile(im, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), tile_rotation(yaw, pitch)))
    return out


def sample(tiles, dirs, shape, edge_px, colour=False):
    """Sample a panorama along reference frame directions (N x 3), each from the tile holding it farthest from the edge."""
    n = len(dirs)
    best = np.full(n, -1.0, np.float32)
    which = np.full(n, -1, np.int32)
    uv = np.zeros((n, 2), np.float32)
    for k, t in enumerate(tiles):
        cam = dirs @ t.rotation
        front = cam[:, 2] > 1e-6
        zc = np.where(front, cam[:, 2], 1.0)
        u = F_PX * cam[:, 0] / zc + 320.0
        v = F_PX * cam[:, 1] / zc + 320.0
        margin = np.minimum(np.minimum(u, TILE_PX - u), np.minimum(v, TILE_PX - v))
        ok = front & (margin > edge_px) & (margin > best)
        best[ok] = margin[ok]
        which[ok] = k
        uv[ok, 0], uv[ok, 1] = u[ok], v[ok]
    img = np.zeros((n, 3) if colour else n, np.float32)
    for k, t in enumerate(tiles):
        m = which == k
        if not m.any():
            continue
        cnt = int(m.sum())
        pad = (-cnt) % 1024                     # cv2.remap maps must stay under 32767 per side
        mx = np.r_[uv[m, 0], np.zeros(pad, np.float32)].reshape(-1, 1024)
        my = np.r_[uv[m, 1], np.zeros(pad, np.float32)].reshape(-1, 1024)
        src = t.image.astype(np.float32) if colour else t.grey
        img[m] = cv2.remap(src, mx, my, cv2.INTER_LINEAR).reshape((-1, 3) if colour else -1)[:cnt]
    return img.reshape(shape + ((3,) if colour else ())), (which >= 0).reshape(shape)


@dataclass(frozen=True)
class Sweep:
    """One facade: depth hypotheses, the rectification distance, the origin of the image frame, the camera height."""
    depths: np.ndarray
    d_ref: float
    s_origin: float
    cam_h: float
    params: Params = field(default_factory=Params)

    def cell_grid(self, box):
        s0, s1, z0, z1 = box
        s = np.arange(s0, s1 + 1e-9, self.params.cell_m)
        z = np.arange(z1, z0 - 1e-9, -self.params.cell_m)      # rows top down
        return np.meshgrid(s, z)

    def ray_points(self, S, Z, Dh):
        """Point at forward depth Dh on the main ray through the image frame cell (s_img, z_img)."""
        D = np.broadcast_to(self.d_ref, S.shape)
        X = np.stack([S - self.s_origin, -(Z - self.cam_h), D], axis=-1).reshape(-1, 3)
        return X * (np.asarray(Dh, dtype=float) / self.d_ref)

    def sample_at(self, tiles, S, Z, D, R=None, C2=None):
        X = self.ray_points(S, Z, D)
        if R is not None:
            X = (X - C2) @ R
        return sample(tiles, X / np.linalg.norm(X, axis=1, keepdims=True), S.shape, self.params.edge_px)

    def ncc_tall(self, a, b, valid):
        k = (self.params.win_w, self.params.win_h)
        ma, mb = cv2.blur(a, k), cv2.blur(b, k)
        saa = cv2.blur(a * a, k) - ma * ma
        sbb = cv2.blur(b * b, k) - mb * mb
        sab = cv2.blur(a * b, k) - ma * mb
        out = sab / np.sqrt(np.maximum(saa * sbb, 1e-6))
        out[~valid | (saa < 4.0) | (sbb < 4.0)] = -1.0          # flat patches, std under 2 grey levels, carry no match
        return out

    def vertical_mask(self, grey, valid):
        """Image only texture mask: rms horizontal gradient and its share of the gradient energy over the NCC window."""
        k = (self.params.win_w, self.params.win_h)
        gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        ex, ey = cv2.blur(gx * gx, k), cv2.blur(gy * gy, k)
        share = ex / np.maximum(ex + ey, 1e-6)
        return valid & (share >= self.params.vert_share) & (np.sqrt(ex) >= self.params.e_min), share, np.sqrt(ex)

    def depth_search(self, tm, ts, R, C2, S, Z):
        """Per cell, a main ray, the best depth over the hypotheses. The main sample is the same at every depth, so the
        texture mask is computed once on exactly the pixels that are matched. Two passes: the first finds the peak, the
        second the best NCC at least rival_m from that peak. Comparing with a running best misses flank rivals."""
        p = self.params
        gref, vref = self.sample_at(tm, S, Z, self.d_ref)
        mask, share, erms = self.vertical_mask(gref, vref)
        best = np.full(S.shape, -2.0, np.float32)
        dep = np.full(S.shape, np.nan, np.float32)
        second = np.full(S.shape, -2.0, np.float32)
        for D in self.depths:
            gs, vs = self.sample_at(ts, S, Z, float(D), R, C2)
            c = self.ncc_tall(gref, gs, vref & vs)
            c[~(vref & vs)] = -2.0
            up = c > best
            best[up], dep[up] = c[up], D
        for D in self.depths:
            gs, vs = self.sample_at(ts, S, Z, float(D), R, C2)
            c = self.ncc_tall(gref, gs, vref & vs)
            c[~(vref & vs)] = -2.0
            far = np.abs(dep - D) > p.rival_m + 1e-6
            second = np.where(far & (c > second), c, second)
        keep = mask & (best >= p.ncc_min) & ((best - second) >= p.uniq_min)
        return dict(dep=dep, best=best, second=second, mask=mask, keep=keep, share=share, erms=erms, grey=gref)


def element_value(fronts, walls, band, depths, params=Params()):
    """Relief of one element from its windows, the wall being local to the element.

    fronts, walls: lists of (dep, keep) arrays of its windows. band: (lo, hi) relief in metres, exclusive. Returns a dict
    with status VALUE, or NO VALUE and the reason. Relief is positive toward the street."""
    wall = np.concatenate([d[k] for d, k in walls]) if walls else np.zeros(0)
    if len(wall) < params.min_cells:
        return dict(status="NO VALUE", why=f"wall cells {len(wall)} < {params.min_cells}")
    wd = float(np.median(wall))
    ib = int(np.argmin(np.abs(depths - wd)))
    if ib < params.edge_bins or ib > len(depths) - 1 - params.edge_bins:
        return dict(status="NO VALUE", why=f"wall median {wd:.3f} pinned at the depth range end", wall=wd)
    rel = np.concatenate([wd - d[k] for d, k in fronts])
    rel = rel[(rel > band[0]) & (rel < band[1])]
    if len(rel) < params.min_cells:
        return dict(status="NO VALUE", why=f"front cells in band {len(rel)} < {params.min_cells}", wall=wd, n_wall=len(wall))
    return dict(status="VALUE", wall=round(wd, 3), n_wall=len(wall), n_front=len(rel), relief_m=round(float(np.median(rel)), 3),
                p25=round(float(np.percentile(rel, 25)), 3), p75=round(float(np.percentile(rel, 75)), 3))
