"""Station canvas: un-warp the pitched Street View tiles of one station into a single pitch 0 frame.

What it does
  Every tile of one panorama shares the optical centre of that panorama, so moving between two tiles is a pure
  rotation and the mapping between them is exact:

      H = K R K^-1          Hartley and Zisserman, Multiple View Geometry in Computer Vision, 2nd ed., 2004,
                            section 8.4.2, p. 204 (homography induced by a pure rotation)

  with K the intrinsics of the tile and R its rotation. The destination is the camera of the station at pitch 0. On a
  vertical wall parallel to that image plane, a point at height z above the camera and distance d lands at row
  f z / d, linear in z: the pitch 0 frame is already an orthophoto of the wall at f / d pixels per metre (same book,
  Example 8.13, p. 205). Pasting several un-warped tiles into it is planar panoramic mosaicing, exact for the same
  reason, no parallax (Example 8.14, p. 206).

  Two canvases are built here:
  * ``rectify``: tiles of one heading at several pitches (the FOV 90 station canvas). Per pixel the tile with the most
    source resolution wins. Our choice. A criterion that picks the image per camera, by its viewing direction against the
    surface normal, cannot separate tiles that share one optical centre; this one chooses per pixel, by source
    resolution.
  * ``render``: tiles of any yaw and pitch (the FOV 30 grid), each mapped by ``H = K_t R^T K_out^-1`` from canvas to
    tile; per pixel the tile delivering the most source pixels wins. The density rule (``|det J| = 1 / w^3`` after the
    homography is normalised to ``det = 1``) is derived here: ours, not sourced.

Inputs
  Images and the pose they were REQUESTED at (pitch, field of view, and for ``render`` the yaw relative to a
  reference heading). A station's capture heading is recorded beside its tiles, supplied by the caller (the footprint
  normal on the 26 Paris facades of the validation set), and only fixes the frame. No distance, no eaves height, no
  survey value enters this module.

What it refuses to claim
  Proportions, yes; metres, no: the scale f / d needs d, which this module never sees. A wall that is not planar or
  not parallel to the image plane breaks the premise.

Known open points
  * Principal point: K puts it at W / 2 and the homography is applied in index coordinates (pixel centre at i), while
    a corner convention puts the centre at i + 0.5. Measured against ``ofs3.geometry.camera``: median
    row offset 0.12 px at pitch 15 to 1.02 px at pitch 85 (FOV 90). This convention holds only with both switches below
    off. ``config.PRINCIPAL_POINT_INDEX_CENTRE`` (FOV 30 and FOV 90, with
    ``rectify`` and ``station_canvas`` on the same convention) puts it at ``(W - 1) / 2``. In ``config`` it is True, so a
    default run uses ``(W - 1) / 2`` on both fields of view.
  * ``main_window`` resamples tiles of focal about 1194 px down to focal 320 (about 3.73 times) with LANCZOS4 and no
    prefilter: aliasing is accepted, and the native detail is lost on this canvas (``display_window`` keeps it).
  * ``WM_ROWS = 28`` was sized by eye on one tile; the logo extent measured later on 225 FOV 90 tiles (rows 617 to
    639) lies inside it. ``rectify`` lowers them through ``logo_weight`` when ``wm_penalty < 1`` (``station_canvas`` passes
    ``WM_PENALTY``; the bare ``rectify`` default 1 leaves them); what stays on a FOV 90 canvas is masked downstream, in
    the polish step. Marks printed in the panorama itself are beyond any geometric mask (declared residual).
  * The resolution score of ``rectify`` depends on the row only, and that is exact: for a rotation about x the third
    component of ``G q`` is ``sin(p) (y - c_y) / f + cos(p)``, free of the column.
  * LANCZOS4 blends a tile's edge with the black border while the nearest neighbour mask still counts it covered (a
    dark line at tile edges): ``station_canvas`` erodes each warped mask by ``MASK_ERODE_PX``, the bare ``rectify``
    default 0 does not. Open: ``source_mask`` drops a FOV 90 tile
    pitched below -5 deg because ``tan(ceiling - pitch)`` changes sign past 90 deg.

References
----------
Hartley, R., Zisserman, A., Multiple View Geometry in Computer Vision, 2nd ed., Cambridge University Press, 2004.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from .. import config  # switches read at call time (config.PRINCIPAL_POINT_INDEX_CENTRE)
# Pitch beyond which the projection degenerates toward the zenith row: the Street View API allows 90, and 85 avoids the
# degenerate zenith row.
PITCH_CAP_DEG = 85.0
# A tan() beyond this means a canvas taller than any useful image: the canvas top is cut there. tan(85) = 11.4, so the
# pitch cap above is the binding limit in practice. Ours, not sourced.
MAX_TAN = 24.0

# FOV 90 station canvas.
STATION_FOV_DEG = 90.0         # field of view of every tile of a station canvas, deg (request value)

# FOV 30 grid (ours, not sourced unless stated).
SIZE_PX = 640                  # tile side, px (request value)
FOV_TILE_DEG = 30.0            # field of view of a narrow tile, deg (request value)
VALID_MARGIN_PX = 1.0          # a canvas pixel samples a tile only this far inside its border
STRIP = 1024                   # canvas rows per strip, so a tall canvas never sits whole in memory
WM_ROWS = 28                   # bottom tile rows carrying the provider logos, sized by eye on one tile
WM_PENALTY = 1e-3              # weight of the logo strip: used only where no other tile covers the pixel
MASK_ERODE_PX = 4              # CANVAS px eroded by ``station_canvas`` (dark line at a tile edge); ``rectify`` alone defaults to 0, which
                               # reproduces the earlier output byte for byte. LANCZOS4 support is 4 SOURCE px each side: magnified tile edges keep a ripple, so the erosion counts canvas px
CHAIN_CANVAS_FOCAL = 320.0     # focal of every station canvas: a 640 px tile at FOV 90


@dataclass
class Crop:
    """One tile with the pose it was REQUESTED at, which is what it is un-warped by."""
    image: object                        # H x W x 3 uint8
    pitch_deg: float
    fov_deg: float = 90.0
    heading_deg: float | None = None     # not used by the un-warp, carried for provenance
    name: str = ""


@dataclass
class Orthophoto:
    """The mosaic and, beside it, the account of how each row was obtained."""
    image: object = None                 # H x W x 3 uint8
    source_index: object = None          # H x W int16, which kept crop (index into per_crop) won each pixel, -1 = none
    v0_row: int = 0                      # canvas row of the horizon, elevation zero
    v0: float | None = None              # exact horizon row, set only under config.PRINCIPAL_POINT_INDEX_CENTRE (v0_row truncates it)
    px_per_unit_z: float = 0.0           # f: rows per unit of (z / d), the uniform scale
    x_min: int = 0                       # canvas origin in the pitch 0 frame, kept so a single crop can be re-warped
    y_min: int = 0
    elevation_top_deg: float = 0.0
    elevation_bottom_deg: float = 0.0
    per_crop: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def focal_px(width_px, fov_deg):
    """Focal length in pixels of a rectilinear tile: f = (W / 2) / tan(FOV / 2). 640 px at 90 deg gives 320."""
    return (width_px / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def intrinsics(width_px, height_px, fov_deg):
    """K of a tile whose principal point is its centre (W / 2, H / 2) and whose pixels are square; ``((W - 1) / 2, (H - 1) / 2)``
    in index coordinates under ``config.PRINCIPAL_POINT_INDEX_CENTRE``."""
    f = focal_px(width_px, fov_deg)
    ic = config.PRINCIPAL_POINT_INDEX_CENTRE
    return np.array([[f, 0.0, (width_px - 1) / 2.0 if ic else width_px / 2.0],
                     [0.0, f, (height_px - 1) / 2.0 if ic else height_px / 2.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def rotation_x(pitch_deg):
    """Rotation about the horizontal axis, image convention with y DOWN.

    A ray straight ahead in a camera tilted up by p is, in the untilted frame, (0, -sin p, cos p), which is R_x(+p)
    applied to (0, 0, 1). So R_x(+p) carries directions FROM the pitched frame TO the pitch 0 frame."""
    t = math.radians(pitch_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, c, -s],
                     [0.0, s, c]], dtype=np.float64)


def homography_to_pitch_zero(width_px, height_px, pitch_deg, fov_deg):
    """H = K R_x(p) K^-1, mapping a tile taken at ``pitch_deg`` into the frame of the same camera at pitch 0."""
    k = intrinsics(width_px, height_px, fov_deg)
    return k @ rotation_x(pitch_deg) @ np.linalg.inv(k)


def elevation_of_row(row, height_px, f, pitch_deg):
    """Elevation angle, in degrees, of a row of a tile taken at ``pitch_deg``."""
    hc = (height_px - 1) / 2.0 if config.PRINCIPAL_POINT_INDEX_CENTRE else height_px / 2.0
    return pitch_deg + math.degrees(math.atan((hc - row) / f))


def source_resolution(elev_deg, pitch_deg):
    """Source pixels per output pixel for a wall point at ``elev_deg`` seen from a tile at ``pitch_deg``.

    Both frames are rectilinear, so the ratio is sec^2(a - p) / sec^2(a). A tile pointed AWAY from the point can carry
    more of it than one pointed at it, because a rectilinear projection over-samples away from its centre: at
    d = 4 m on a 25 m wall the top storey gets 12.5 px from a tile at pitch 40 and 7.4 px from one at pitch 80."""
    a = math.radians(elev_deg)
    if abs(math.cos(a)) < 1e-9:
        return 0.0
    dp = math.radians(elev_deg - pitch_deg)
    if abs(math.cos(dp)) < 1e-9:
        return 0.0
    return (1.0 / math.cos(dp) ** 2) / (1.0 / math.cos(a) ** 2)


def rectify(crops, max_elevation_deg=None, background=(16, 16, 16), mask_erode_px=0, wm_penalty=1.0):
    """Un-warp every crop of one heading into the shared pitch 0 frame and mosaic them (winner = most resolution).

    The elevation ceiling is not optional: a tile at pitch 74 with a 90 deg field spans elevations 29 to 119, and
    everything above 90 is BEHIND the camera once expressed in the pitch 0 frame, so it would land mirrored on the far
    side of the canvas. Those source rows are masked out before the warp. The ceiling is ``PITCH_CAP_DEG`` when
    ``max_elevation_deg`` is None, else ``max_elevation_deg + 4`` deg capped at ``PITCH_CAP_DEG``; a crop pitched above
    ``PITCH_CAP_DEG`` is warped at the cap, with a ``[FALLBACK ALERT]``. Returns an ``Orthophoto``.

    ``mask_erode_px`` (dark line at a tile edge): LANCZOS4 blends the edge of a tile with the black border over its kernel support,
    while the nearest neighbour mask still counts those pixels as covered, so a dark band can win. A positive value
    erodes each warped mask by that many pixels before the winner score. Default 0 reproduces the earlier output byte for byte;
    ``MASK_ERODE_PX`` is the product value. ``wm_penalty``: see ``logo_weight``."""
    if not crops:
        raise ValueError("no crops given")
    h0, w0 = crops[0].image.shape[:2]
    f = focal_px(w0, crops[0].fov_deg)
    hc = (h0 - 1) / 2.0 if config.PRINCIPAL_POINT_INDEX_CENTRE else h0 / 2.0   # row of the principal point, as ``intrinsics``
    notes = []

    ceiling = PITCH_CAP_DEG if max_elevation_deg is None else \
        min(float(max_elevation_deg) + 4.0, PITCH_CAP_DEG)
    notes.append(f"elevation ceiling {ceiling:.1f} deg: source rows above it are masked, "
                 f"because past the zenith the projection folds back")

    def source_mask(pitch):
        """Rows of a crop at ``pitch`` that lie at or below the ceiling; None if the whole crop is above it."""
        m = np.zeros((h0, w0), np.uint8)
        # row r is at elevation pitch + atan((hc - r) / f), hc = h0 / 2 (``(h0 - 1) / 2`` under the index centre switch); solve for the row at the ceiling, drop the rows above
        t = math.tan(math.radians(ceiling - pitch))
        r_ceiling = hc - f * t
        r0 = max(0, int(math.ceil(r_ceiling)))
        if r0 >= h0:
            return None
        m[r0:, :] = 255
        return m

    # Canvas: the union of the un-warped corners of every crop, after the ceiling.
    xs, ys, per_crop, usable = [], [], [], []
    for c in crops:
        p = min(c.pitch_deg, PITCH_CAP_DEG)
        if c.pitch_deg > PITCH_CAP_DEG:
            notes.append(f"[FALLBACK ALERT] {c.name}: pitch {c.pitch_deg} capped at {PITCH_CAP_DEG}, the projection degenerates at the zenith")
            print(notes[-1], file=__import__("sys").stderr)  # one statement, no separate import line
        m = source_mask(p)
        if m is None:
            notes.append(f"{c.name}: entirely above the elevation ceiling, dropped")
            continue
        r0 = int(np.argmax(m[:, 0] > 0))
        corners = np.array([[0, r0, 1], [w0, r0, 1], [w0, h0, 1], [0, h0, 1]],
                           dtype=np.float64).T
        h = homography_to_pitch_zero(w0, h0, p, c.fov_deg)
        q = h @ corners
        if np.any(q[2] <= 1e-9):
            notes.append(f"{c.name}: a corner still folds past the zenith, dropped")
            continue
        u, v = q[0] / q[2], q[1] / q[2]
        xs += list(u)
        ys += list(v)
        usable.append((c, p, h, m))
        per_crop.append(dict(name=c.name, pitch_deg=c.pitch_deg, fov_deg=c.fov_deg,
                             applied_pitch_deg=p, first_row_kept=r0,
                             homography=h.tolist()))
    if not usable:
        raise ValueError("every crop was above the elevation ceiling")
    x_min, x_max = math.floor(min(xs)), math.ceil(max(xs))
    y_min, y_max = math.floor(min(ys)), math.ceil(max(ys))
    y_min = max(y_min, int(hc - f * MAX_TAN))
    out_w, out_h = int(x_max - x_min), int(y_max - y_min)
    if out_w <= 0 or out_h <= 0:
        raise ValueError(f"degenerate canvas {out_w}x{out_h}")
    notes.append(f"canvas {out_w}x{out_h} px, horizon at row {int(hc - y_min)}")

    shift = np.array([[1.0, 0.0, -x_min], [0.0, 1.0, -y_min], [0.0, 0.0, 1.0]])
    canvas = np.full((out_h, out_w, 3), background, dtype=np.uint8)
    winner = np.full((out_h, out_w), -1, dtype=np.int16)
    best = np.zeros((out_h, out_w), dtype=np.float32)

    # Elevation of every canvas row: the horizon row is elevation zero, a row dv away is atan(dv / f). This is where
    # the uniform scale lives.
    v0 = hc - y_min
    rows = np.arange(out_h, dtype=np.float64)
    elev = np.degrees(np.arctan((v0 - rows) / f))

    for i, (c, p, h_raw, m) in enumerate(usable):
        h = shift @ h_raw
        warped = cv2.warpPerspective(c.image, h, (out_w, out_h),
                                     flags=cv2.INTER_LANCZOS4,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(m, h, (out_w, out_h),
                                   flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=0) > 0
        if mask_erode_px > 0:
            k = 2 * int(mask_erode_px) + 1
            mask = cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        res = np.array([source_resolution(e, p) for e in elev], dtype=np.float32)
        score = np.repeat(res[:, None], out_w, axis=1) * logo_weight(h, h0, w0, (out_w, out_h), wm_penalty)
        score[~mask] = 0.0
        take = score > best
        canvas[take] = warped[take]
        winner[take] = i
        best[take] = score[take]

    covered = float((winner >= 0).mean())
    notes.append(f"{covered * 100:.1f} per cent of the canvas carries a source pixel")
    return Orthophoto(image=canvas, source_index=winner, v0_row=int(v0), v0=float(v0) if config.PRINCIPAL_POINT_INDEX_CENTRE else None,
                      x_min=int(x_min), y_min=int(y_min),
                      px_per_unit_z=f, elevation_top_deg=float(elev[0]),
                      elevation_bottom_deg=float(elev[-1]),
                      per_crop=per_crop, notes=notes)


def station_canvas(tiles, heading):
    """``(o, uc, v0)`` of one station from its FOV 90 tiles ``[(path, pitch_deg), ...]`` at one capture heading.

    Tiles are sorted by pitch; a tile that does not read raises ``FileNotFoundError``. ``o`` is the ``Orthophoto``,
    ``uc = W / 2 - o.x_min`` the canvas column of the optical axis, ``v0`` the horizon row (under
    ``config.PRINCIPAL_POINT_INDEX_CENTRE``: ``uc = W / 2 - 0.5 - o.x_min`` and the exact float ``o.v0``, the index coordinate of the
    principal point of ``intrinsics``). ``heading`` is the capture
    heading recorded beside the tiles, carried for provenance only."""
    crops = []
    for path, pitch in sorted(tiles, key=lambda t: float(t[1])):
        a = cv2.imread(path)
        if a is None:
            raise FileNotFoundError(path)
        crops.append(Crop(image=a, pitch_deg=float(pitch), fov_deg=STATION_FOV_DEG, heading_deg=heading,
                          name=os.path.basename(path)))
    o = rectify(crops, max_elevation_deg=None, mask_erode_px=MASK_ERODE_PX, wm_penalty=WM_PENALTY)
    if config.PRINCIPAL_POINT_INDEX_CENTRE:
        return o, CHAIN_CANVAS_FOCAL - 0.5 - o.x_min, float(o.v0)
    return o, CHAIN_CANVAS_FOCAL - o.x_min, float(o.v0_row)


# ---------------------------------------------------------------------------------------------------------------------
# FOV 30 grid: tiles of any yaw and pitch on one pitch 0 reference frame.
# ---------------------------------------------------------------------------------------------------------------------

F_TILE = focal_px(SIZE_PX, FOV_TILE_DEG)


def rotation_y(yaw_deg):
    """Turn about the vertical by ``yaw_deg``, positive to the right (heading increases clockwise).

    In the frame x right, y down, z forward, a camera turned right by h looks along (sin h, 0, cos h); this matrix
    carries (0, 0, 1) there, so it maps tile directions into the reference frame."""
    t = math.radians(yaw_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def tile_rotation(yaw_deg, pitch_deg):
    """Tile to reference rotation: pitch in the camera, then the heading turn about the world vertical."""
    return rotation_y(yaw_deg) @ rotation_x(pitch_deg)


def k_mat(f):
    """Pinhole intrinsics of a ``SIZE_PX`` tile, centre ``SIZE_PX / 2``; ``(SIZE_PX - 1) / 2`` (index coordinates) under ``config.PRINCIPAL_POINT_INDEX_CENTRE``."""
    c = (SIZE_PX - 1) / 2.0 if config.PRINCIPAL_POINT_INDEX_CENTRE else SIZE_PX / 2.0
    return np.array([[f, 0, c], [0, f, c], [0, 0, 1.0]])


def render(tiles, f_out, x0, y0, W, H, masks=None):
    """Compose ``tiles`` onto a canvas of focal ``f_out`` and size ``(H, W)`` whose top left is ``(x0, y0)`` in
    reference pixels. Each tile is a dict with ``img`` (BGR, ``SIZE_PX`` square) and ``R`` (tile to reference
    rotation). ``masks`` is optional, one boolean ``SIZE_PX`` square array per tile, carried to the canvas with the
    winning tile (nearest neighbour).

    Returns ``dict(rgb, sky, win, dens, x0, y0, f_out)``: ``rgb`` uint8 (H, W, 3); ``sky`` bool (H, W) or ``None``;
    ``win`` int8 index of the winning tile (-1 where no tile covers); ``dens`` float32 linear source pixels per canvas
    pixel of the winner, unpenalised.

    Raises ``ValueError`` for more than 127 tiles: ``win`` is int8, and a larger index would wrap negative and read as
    uncovered without any error."""
    if len(tiles) > 127:
        raise ValueError(f"render: {len(tiles)} tiles, but the winner index is int8 and holds at most 127")
    kt, ko_inv = k_mat(F_TILE), np.linalg.inv(np.array([[f_out, 0, 0], [0, f_out, 0], [0, 0, 1.0]]))
    rgb = np.zeros((H, W, 3), np.uint8)
    sky = np.zeros((H, W), bool) if masks is not None else None
    win = np.full((H, W), -1, np.int8)
    dens = np.zeros((H, W), np.float32)
    for s0 in range(0, H, STRIP):
        sh = min(STRIP, H - s0)
        shift = np.array([[1, 0, x0], [0, 1, y0 + s0], [0, 0, 1.0]])      # strip pixel -> reference pixel
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(sh, dtype=np.float64))
        best = np.zeros((sh, W), np.float32)
        dens_s = np.zeros((sh, W), np.float32)
        for ti, t in enumerate(tiles):
            hct = kt @ t["R"].T @ ko_inv @ shift
            hct = hct / np.cbrt(np.linalg.det(hct))                      # det(H) = 1, so density = 1 / w^3
            w = hct[2, 0] * uu + hct[2, 1] * vv + hct[2, 2]
            ok = w > 1e-9
            ws = np.where(ok, w, 1.0)
            us = (hct[0, 0] * uu + hct[0, 1] * vv + hct[0, 2]) / ws
            vs = (hct[1, 0] * uu + hct[1, 1] * vv + hct[1, 2]) / ws
            lo, hi = VALID_MARGIN_PX, SIZE_PX - 1 - VALID_MARGIN_PX
            ok &= (us >= lo) & (us <= hi) & (vs >= lo) & (vs <= hi)
            d_lin = np.where(ok, np.sqrt(np.abs(1.0 / ws ** 3)), 0).astype(np.float32)
            score = np.where(vs > SIZE_PX - WM_ROWS, d_lin * WM_PENALTY, d_lin)
            take = score > best
            if not take.any():
                continue
            mx, my = us.astype(np.float32), vs.astype(np.float32)
            px = cv2.remap(t["img"], mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            sl = slice(s0, s0 + sh)
            rgb[sl][take] = px[take]
            if masks is not None:
                ms = cv2.remap(masks[ti].astype(np.uint8), mx, my, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REPLICATE) > 0
                sky[sl][take] = ms[take]
            win[sl][take] = ti
            best[take] = score[take]
            dens_s[take] = d_lin[take]
        dens[s0:s0 + sh] = dens_s
    return dict(rgb=rgb, sky=sky, win=win, dens=dens, x0=x0, y0=y0, f_out=f_out)


def rotated_to_station(tiles30, heading_ref, heading_station):
    """Copies of ``tiles30`` whose rotation is re-expressed in the station's pitch 0 frame.

    A narrow tile was requested at heading ``heading_ref + yaw``; ``tile_rotation(yaw, pitch)`` turns right by ``yaw``
    from the ``heading_ref`` frame. The station frame is pitch 0 at ``heading_station`` (the capture heading of its FOV 90
    tiles), so the tile sits at ``yaw + delta`` from it, ``delta = heading_ref - heading_station`` wrapped to
    [-180, 180) (180 maps to -180; ``yaw + delta`` itself is not wrapped, the rotation is periodic). An error of 0.33 deg is about 1.8 px at focal 320. Both headings are request values of the acquisition."""
    delta = ((float(heading_ref) - float(heading_station) + 180.0) % 360.0) - 180.0
    return [dict(t, R=tile_rotation(t["yaw"] + delta, t["pitch"])) for t in tiles30]


def _window_render(tiles30, heading_ref, heading_station, win, f_out):
    """``render`` of the window ``win = (x0, x1, y0, y1)`` (centred canvas pixels at focal 320) at focal ``f_out``: the
    window is scaled by ``f_out / 320`` about the principal point, so rows and columns keep their angular meaning.

    Pixel convention: ``render`` samples canvas index ``j`` at reference ``x0 + j`` (index at the pixel centre, like
    ``cv2.remap``). Resampling the focal ``f_out`` window down to focal 320 maps native index ``i`` to the 320 index
    ``(i + 0.5) / s - 0.5``, so native index ``i`` sits at reference ``x0 s + i - 0.5 (s - 1)``: the render origin is
    ``x0 s - 0.5 (s - 1)`` (same for y). The term is 0 at ``s = 1``."""
    x0, x1, y0, y1 = win
    s = float(f_out) / CHAIN_CANVAS_FOCAL
    W, H = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
    half_px = -0.5 * (s - 1.0)
    return render(rotated_to_station(tiles30, heading_ref, heading_station), float(f_out), x0 * s + half_px,
                  y0 * s + half_px, W, H)


def main_window(tiles30, heading_ref, heading_station, win, f_out=CHAIN_CANVAS_FOCAL):
    """The main station's window rebuilt from FOV 30 tiles at focal 320, shaped like the FOV 90 window it replaces.

    Window pixel ``(i, j)`` is canvas ``x = x0 + j``, ``y = y0 + i`` (centred, focal 320). Returns ``(img, ok)``:
    ``img`` uint8 ``(H, W, 3)`` BGR, ``ok`` bool ``(H, W)`` true where a tile covers the pixel. LANCZOS4 without
    prefilter minifies the 1194 px tiles about 3.7 times here: aliasing is accepted on this canvas."""
    res = _window_render(tiles30, heading_ref, heading_station, win, f_out)
    return res["rgb"], res["win"] >= 0


def display_window(tiles30, heading_ref, heading_station, win, f_native=F_TILE):
    """The same window as ``main_window`` rendered at focal ``f_native`` (scaled by ``f_native / 320``, same rotations).
    Returns ``(img, ok)`` of shape ``(round(H s), round(W s), 3)`` with ``s = f_native / 320``."""
    res = _window_render(tiles30, heading_ref, heading_station, win, f_native)
    return res["rgb"], res["win"] >= 0


def logo_weight(h, h0, w0, size, wm_penalty):
    """Weight of the winner score of one tile in ``rectify``: ``wm_penalty`` on its logo rows, 1 elsewhere, the term ``render`` applies per
    pixel. The resolution score grows away from the tile centre, so the bottom rows of a higher pitch carry the most source pixels and
    would win over the interior of the tile below. ``h`` maps the tile (``h0`` x ``w0``) to the canvas of ``size``. ``wm_penalty`` 1 returns
    1 and warps nothing: the earlier output byte for byte. The logo rows are the last ``WM_ROWS`` rows of the tile,
    ``h0 - WM_ROWS`` to ``h0 - 1``; ``render`` penalises the continuous tile coordinate ``vs > SIZE_PX - WM_ROWS``,
    so the two bands differ by under one row at their upper edge (nearest neighbour rounding here, a strict threshold
    on a sub-pixel coordinate there). The nearest neighbour warp is the one of the coverage mask. Applies to FOV 90 tiles of the side ``WM_ROWS`` was sized on."""
    if wm_penalty == 1.0:
        return 1.0
    strip = np.zeros((h0, w0), np.uint8)
    strip[h0 - WM_ROWS:, :] = 255
    hit = cv2.warpPerspective(strip, h, size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return np.where(hit, float(wm_penalty), 1.0).astype(np.float32)
