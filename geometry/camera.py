"""Pinhole camera of a Street View crop: intrinsics, pose, rays, pixels and the homography to pitch zero (module 0).

What it does
  Turns a pixel of a crop into a unit direction in the local East, North, Up (ENU) frame and back, from the crop's
  declared width, field of view, heading, pitch, and an optional measured tilt of the whole panorama (pitch offset and
  roll, produced by ``tilt.py``). It also builds the homography that carries a crop to the same heading at pitch zero.
  Numpy only; it never imports OpenCV and never imports ``record``.

THE ONE CONVENTION (every function of this module obeys it)
  * Image coordinates: x right, y down, origin at the top left CORNER of the top left pixel; pixel (i, j) has its
    centre at (i + 0.5, j + 0.5). This is the API coordinate system of every function ("corner coordinates").
  * Index coordinates (numpy arrays, OpenCV ``warpPerspective``, OpenCV LSD at scale 1) = corner - 0.5.
  * Camera frame: x right, y down, z forward (optical axis).
  * K = [[f, 0, W/2], [0, f, H/2], [0, 0, 1]] in corner coordinates (Szeliski 2010, eq 2.59 of the draft, square pixels,
    no skew), f = (W/2) / tan(FOV/2) (eq 2.60). Non square sizes are refused: Google documents only the horizontal FOV.
  * World frame: local level East, North, Up (ENU), the same as module 1b's bearings (clockwise from TRUE north).
  * Heading h is clockwise from true north, pitch p is positive up, both as in the Street View Static request.
  * Tilt of a panorama, measured by ``tilt.py``, is expressed in the heading aligned level frame: pitch offset dp and
    roll phi. The tilt factor ``rot_x(dp) @ rot_z(phi)`` sits between the heading and the declared pitch, as in the
    model ``ray_level = tilt @ R_x(p) @ K^-1 pix``.

Sources of the elementary rotations (explicit matrices, image convention with y DOWN; each equals the Rodrigues
rotation, Szeliski 2010 draft eq 2.33, about the stated axis and with the sign of the matrix, which a test checks)
  * ``rot_x``, ``rot_y`` and ``rot_z`` are the explicit rotation matrices given in the docstrings below.
  * The validity mask of ``ray_to_pixel`` is camera z above ``CAMERA_Z_MIN``; ``elevation_of_pixel`` is exact off the
    central column.

What it never does
  Read an image, call the network, hold state, or accept a heading whose reference is not true north.

References
  Szeliski, R. (2010), "Computer Vision: Algorithms and Applications", Springer (equation numbers are those of the
    pre-publication draft).
  Hartley, R. and Zisserman, A. (2004), "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press.
"""
import math

import numpy as np

from .. import config

# Level frame (x right/east at heading 0, y down, z forward/north) to ENU: E = x, N = z, U = -y. A change of axes
# written once; it carries no tunable value.
_LEVEL_TO_ENU = np.array([[1.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0],
                          [0.0, -1.0, 0.0]])


def _check_fov(fov_deg):
    fov = np.asarray(fov_deg, dtype=np.float64)
    if not np.all((fov > config.FOV_MIN_DEG) & (fov < config.FOV_MAX_DEG)):
        raise ValueError(f"fov_deg must lie in the open interval ({config.FOV_MIN_DEG}, {config.FOV_MAX_DEG}): {fov_deg!r}")
    return fov


def _check_pitch(pitch_deg):
    pitch = np.asarray(pitch_deg, dtype=np.float64)
    if not np.all(np.abs(pitch) <= config.PITCH_LIMIT_DEG):
        raise ValueError(f"|pitch_deg| must not exceed {config.PITCH_LIMIT_DEG}: {pitch_deg!r}")


def focal_px(width_px, fov_deg):
    """Focal length in pixels of a rectilinear crop: f = (W/2) / tan(FOV/2) (Szeliski 2010 draft, eq 2.60)."""
    width = np.asarray(width_px, dtype=np.float64)
    if not np.all(width > 0):
        raise ValueError(f"width_px must be positive: {width_px!r}")
    fov = _check_fov(fov_deg)
    f = (width / 2.0) / np.tan(np.radians(fov) / 2.0)
    return float(f) if f.ndim == 0 else f


def intrinsics(width_px, height_px, fov_deg):
    """K in corner coordinates (Szeliski 2010 draft, eq 2.59): principal point at the centre, square pixels, no skew."""
    if width_px != height_px:
        raise ValueError(f"only square crops are supported (Google documents the horizontal FOV only): {width_px}x{height_px}")
    f = focal_px(width_px, fov_deg)
    if not np.isscalar(f):
        raise ValueError("intrinsics takes one field of view")
    cx = width_px / 2.0
    cy = height_px / 2.0
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_x(deg):
    """Rotation about x, y down: carries directions from a frame pitched up by ``deg`` to the level frame:
    R_x(p) @ (0, 0, 1) = (0, -sin p, cos p)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(deg):
    """Rotation about y: R_y(h) @ (0, 0, 1) = (sin h, 0, cos h), the heading."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(deg):
    """Rotation about the optical axis, the roll."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotation(heading_deg, pitch_deg, roll_deg=0.0, pitch_offset_deg=0.0):
    """R (3 x 3) mapping a camera frame direction to ENU.

    R = C @ rot_y(heading) @ rot_x(pitch_offset) @ rot_z(roll) @ rot_x(pitch), with C the level frame to ENU change of
    axes. The tilt factor rot_x(dp) @ rot_z(phi) is a tilt of the whole panorama in the frame of the crop's heading,
    shared by every pitch of that heading.
    """
    _check_pitch(pitch_deg)
    return (_LEVEL_TO_ENU @ rot_y(heading_deg) @ rot_x(pitch_offset_deg) @ rot_z(roll_deg) @ rot_x(pitch_deg))


def pixel_to_ray(x, y, width_px, fov_deg, heading_deg, pitch_deg, roll_deg=0.0, pitch_offset_deg=0.0):
    """Unit ENU directions of corner coordinate pixels (x, y), shape (..., 3). Arrays broadcast."""
    k = intrinsics(width_px, width_px, fov_deg)
    r = rotation(heading_deg, pitch_deg, roll_deg, pitch_offset_deg)
    xa, ya = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    cam = np.stack([(xa - k[0, 2]) / k[0, 0], (ya - k[1, 2]) / k[1, 1], np.ones_like(xa)], axis=-1)
    d = cam @ r.T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def ray_to_pixel(d_enu, width_px, fov_deg, heading_deg, pitch_deg, roll_deg=0.0, pitch_offset_deg=0.0):
    """Corner coordinate pixels of ENU directions: (x, y, valid).

    valid = camera z above ``CAMERA_Z_MIN``. Invalid x and y are NaN, never silent values.
    """
    k = intrinsics(width_px, width_px, fov_deg)
    r = rotation(heading_deg, pitch_deg, roll_deg, pitch_offset_deg)
    cam = np.asarray(d_enu, dtype=np.float64) @ r
    z = cam[..., 2]
    valid = z > config.CAMERA_Z_MIN
    safe = np.where(valid, z, 1.0)
    x = np.where(valid, k[0, 0] * cam[..., 0] / safe + k[0, 2], np.nan)
    y = np.where(valid, k[1, 1] * cam[..., 1] / safe + k[1, 2], np.nan)
    return x, y, valid


def homography_to_pitch_zero(width_px, fov_deg, pitch_deg, roll_deg=0.0, pitch_offset_deg=0.0):
    """H in CORNER coordinates carrying a crop at the given pose to the same heading at pitch 0, zero roll, zero offset.

    H = K (rot_x(dp) rot_z(phi) rot_x(p)) K^-1; the heading cancels (Hartley and Zisserman 2004, s.8.4.2 pure rotation).
    """
    _check_pitch(pitch_deg)
    k = intrinsics(width_px, width_px, fov_deg)
    rot = rot_x(pitch_offset_deg) @ rot_z(roll_deg) @ rot_x(pitch_deg)
    return k @ rot @ np.linalg.inv(k)


def to_index_homography(h_corner):
    """T^-1 H T with T the translation by +HALF_PIXEL (corner = index + 0.5), for ``cv2.warpPerspective``."""
    t = np.array([[1.0, 0.0, config.HALF_PIXEL], [0.0, 1.0, config.HALF_PIXEL], [0.0, 0.0, 1.0]])
    t_inv = np.array([[1.0, 0.0, -config.HALF_PIXEL], [0.0, 1.0, -config.HALF_PIXEL], [0.0, 0.0, 1.0]])
    return t_inv @ np.asarray(h_corner, dtype=np.float64) @ t


def elevation_of_pixel(x, y, width_px, fov_deg, pitch_deg, roll_deg=0.0, pitch_offset_deg=0.0):
    """Degrees above the level horizon of corner coordinate pixels: degrees(asin(U of pixel_to_ray)).

    Heading 0 is used: rot_y leaves the y (down) component unchanged, so the up component U = -y does not depend on
    the heading, tilt included. No row-only form is shipped.
    """
    d = pixel_to_ray(x, y, width_px, fov_deg, 0.0, pitch_deg, roll_deg, pitch_offset_deg)
    return np.degrees(np.arcsin(np.clip(d[..., 2], -1.0, 1.0)))


def camera_from_sidecar(sidecar):
    """dict(width_px, fov_deg, heading_deg, pitch_deg) from a module 1a sidecar (``acquisition/streetview.py``
    ``_sidecar_base``: fields ``size`` "WxH", ``fov_deg``, ``heading_deg``, ``pitch_deg``, ``heading_reference``).

    ValueError if ``heading_reference`` is not "true_north" (a grid or unknown heading cannot enter an ENU rotation),
    the size is not square or not positive, a field is missing or not a number, the heading is not finite, or the field
    of view or the pitch is outside the range of the pinhole model and of Street View (``_check_fov``, ``_check_pitch``).
    """
    reference = sidecar.get("heading_reference")
    if reference != "true_north":
        raise ValueError(f"heading_reference must be 'true_north' for an ENU rotation, got {reference!r}")
    try:
        width_text, height_text = str(sidecar["size"]).lower().split("x")
        width, height = int(width_text), int(height_text)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"unreadable sidecar size: {sidecar.get('size')!r}") from exc
    if width != height:
        raise ValueError(f"only square crops are supported: {width}x{height}")
    try:
        fov, heading, pitch = float(sidecar["fov_deg"]), float(sidecar["heading_deg"]), float(sidecar["pitch_deg"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"unreadable sidecar fov_deg, heading_deg or pitch_deg: {exc!r}") from exc
    if not math.isfinite(heading):
        raise ValueError(f"heading_deg must be finite: {heading!r}")
    focal_px(width, fov)
    _check_pitch(pitch)
    return {"width_px": width, "fov_deg": fov, "heading_deg": heading, "pitch_deg": pitch}


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def self_check():
    """Offline check of the camera model: f = 320 at 640 px and FOV 90, round trip, and the signs of the convention."""
    size, fov = 640, 90.0
    _require(abs(focal_px(size, fov) - 320.0) < 1e-9, f"focal_px(640, 90) = {focal_px(size, fov)}, expected 320")
    centre = size / 2.0
    for heading, pitch, roll, offset in ((0.0, 0.0, 0.0, 0.0), (137.0, 22.5, 0.0, 0.0), (250.0, -10.0, 0.7, -0.4)):
        xs, ys = np.array([10.0, 320.0, 600.0]), np.array([30.0, 320.0, 590.0])
        d = pixel_to_ray(xs, ys, size, fov, heading, pitch, roll, offset)
        x2, y2, valid = ray_to_pixel(d, size, fov, heading, pitch, roll, offset)
        _require(bool(np.all(valid)), "round trip: a visible pixel was marked invalid")
        _require(float(np.max(np.abs(x2 - xs))) < 1e-9 and float(np.max(np.abs(y2 - ys))) < 1e-9,
                 f"round trip failed at heading {heading}, pitch {pitch}")
    north = pixel_to_ray(centre, centre, size, fov, 0.0, 0.0)
    _require(np.allclose(north, [0.0, 1.0, 0.0], atol=1e-12), f"heading 0 must look north: {north}")
    east = pixel_to_ray(centre, centre, size, fov, 90.0, 0.0)
    _require(np.allclose(east, [1.0, 0.0, 0.0], atol=1e-12), f"heading 90 must look east: {east}")
    _require(pixel_to_ray(centre, centre, size, fov, 0.0, 10.0)[2] > 0.0, "positive pitch must look up")
    _require(pixel_to_ray(600.0, centre, size, fov, 0.0, 0.0)[0] > 0.0, "a pixel right of centre at heading 0 must point east")
    _require(pixel_to_ray(centre, 30.0, size, fov, 0.0, 0.0)[2] > 0.0, "a pixel above centre (smaller y) must point up")
    _require(abs(float(elevation_of_pixel(centre, centre, size, fov, 22.5)) - 22.5) < 1e-9, "elevation at the centre must equal the pitch")
    print("[camera] self-check HELD: f = 320 at 640 px and FOV 90, round trip < 1e-9 px, signs of the Z4 convention")
