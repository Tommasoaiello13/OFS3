"""Offline tests of module 0, camera model (``geometry/camera.py``).

Interface under test:

``camera``
    ``focal_px(width_px, fov_deg)``, ``intrinsics(width_px, height_px, fov_deg)`` (K in corner coordinates),
    ``rot_x(deg)``, ``rot_y(deg)``, ``rot_z(deg)``, ``rotation(heading_deg, pitch_deg, roll_deg=0, pitch_offset_deg=0)``
    (camera frame to ENU), ``pixel_to_ray(x, y, width_px, fov_deg, heading_deg, pitch_deg, roll_deg=0,
    pitch_offset_deg=0)`` -> unit ENU vectors (..., 3), ``ray_to_pixel(d_enu, width_px, fov_deg, heading_deg,
    pitch_deg, roll_deg=0, pitch_offset_deg=0)`` -> (x, y, valid), ``homography_to_pitch_zero(width_px, fov_deg,
    pitch_deg, roll_deg=0, pitch_offset_deg=0)`` (corner coordinates), ``to_index_homography(h_corner)``,
    ``elevation_of_pixel(x, y, width_px, fov_deg, pitch_deg, roll_deg=0, pitch_offset_deg=0)`` in degrees,
    ``camera_from_sidecar(sidecar)``.

Convention (Phase 2 specification Z4): corner coordinates, x right, y down, pixel centre at (i + 0.5, j + 0.5); camera
frame x right, y down, z forward; world ENU; heading clockwise from true north; pitch positive up.

The implementation under test is chosen by the environment variable OFS3_GEOM_IMPL (default
``ofs3.geometry``). If an import fails the test FAILS with the import error, never a skip.

The frozen reference values below were computed once by independent implementations (a
pointwise pair and a homography to pitch zero); this file imports nothing from either. Every fixture is synthetic: no real panorama, id or
coordinate appears here.
"""
import importlib
import math
import os

import numpy as np
import pytest

IMPL = os.environ.get("OFS3_GEOM_IMPL", "ofs3.geometry")


class _Geo:
    """Imports the implementation lazily, so a missing module fails the test body and not the fixture setup."""

    def __init__(self, base):
        self.name = base

    @property
    def cam(self):
        try:
            return importlib.import_module(f"{self.name}.camera")
        except Exception as exc:
            pytest.fail(f"cannot import {self.name}.camera: {type(exc).__name__}: {exc}", pytrace=False)


@pytest.fixture
def cam():
    return _Geo(IMPL).cam


def rodrigues(axis, deg):
    """Rodrigues rotation (Szeliski 2010 draft, eq 2.33) about a unit axis, written out here as the oracle."""
    n = np.asarray(axis, dtype=float)
    t = math.radians(deg)
    cross = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    return np.eye(3) + math.sin(t) * cross + (1.0 - math.cos(t)) * (cross @ cross)


# (x_idx, y_idx, fov, pitch, v2_x, v2_y, od_x, od_y, odm_x, odm_y), index coordinates, 640 x 640.
#   v2x, v2y: pitch-0 pixel of the pointwise reference; od : the reference homography H applied to the index pixel as it stands;
#   odm: the same H applied after the half pixel map (index + 0.5), minus 0.5.
FROZEN = [
    (600.0, 500.0, 90.0, 60.0, 603.2654438063946, 130.44632701150095, 603.6479136650566, 130.43391629017475, 603.2654438063947, 130.446327011501),
    (0.0, 639.0, 90.0, 35.0, 89.94647730184465, 375.6666950434771, 89.939100351768, 375.9084238680597, 89.9464773018446, 375.66669504347703),
    (639.0, 639.0, 90.0, 35.0, 549.0535226981553, 375.6666950434771, 549.3419593368313, 375.9084238680597, 549.0535226981553, 375.66669504347703),
    (319.5, 319.5, 90.0, 35.0, 319.5, 95.43358777289285, 319.3889441651477, 95.1876263373908, 319.5, 95.43358777289293),
    (50.0, 300.0, 90.0, 10.0, 42.8701611182106, 242.75070067858402, 42.779726426448896, 242.72374816285932, 42.870161118210596, 242.75070067858408),
    (10.0, 20.0, 45.0, 35.0, -199.1086892243618, -834.0927678465309, -199.76982115768882, -834.9975161171495, -199.1086892243619, -834.0927678465312),
    (630.0, 600.0, 45.0, 22.5, 611.6457138930916, 285.16394814724424, 611.7432564184692, 285.2212098899076, 611.6457138930915, 285.1639481472442),
    (200.0, 100.0, 45.0, -20.0, 204.24917822398157, 375.40346108702727, 204.291659479606, 375.43848614521005, 204.24917822398157, 375.4034610870272),
    (320.0, 0.0, 45.0, 10.0, 320.04764949914596, -172.0676586289419, 320.0, -172.16757242432473, 320.04764949914596, -172.06765862894187),
    (5.0, 5.0, 30.0, 10.0, -15.402751405804509, -231.14876641095668, -15.46115887431807, -231.21578821476103, -15.402751405804507, -231.14876641095663),
    (635.0, 630.0, 30.0, 22.5, 627.7936057261531, 153.2291096586051, 627.8532234293151, 153.25161522907555, 627.7936057261531, 153.22910965860518),
    (300.0, 400.0, 30.0, -35.0, 294.51568147034584, 1281.6384041818083, 294.38293972839824, 1281.3178595746047, 294.5156814703459, 1281.6384041818085),
    (0.0, 0.0, 90.0, -45.0, 93.40274493037492, 319.7501954652072, 93.72583002030477, 320.00000000000006, 93.40274493037491, 319.75019546520724),
]

POSES = [  # (heading, pitch, roll, pitch_offset)
    (0.0, 0.0, 0.0, 0.0), (90.0, 0.0, 0.0, 0.0), (37.0, 22.5, 0.0, 0.0), (-121.0, -20.0, 0.0, 0.0),
    (200.0, 35.0, 0.5, 1.0), (10.0, 60.0, -0.6, -0.7), (310.0, -35.0, 2.0, -1.5),
]


def _grid(w=640, n=9):
    xs = np.linspace(0.0, w, n)
    gx, gy = np.meshgrid(xs, xs)
    return gx, gy


def test_focal_values(cam):
    assert cam.focal_px(640, 90.0) == pytest.approx(320.0, abs=1e-12)
    # 320 / tan(15 deg) = 1194.2563 (the specification text says 1194.3524, a transcription slip; the formula is eq 2.60)
    assert cam.focal_px(640, 30.0) == pytest.approx(320.0 / math.tan(math.radians(15.0)), abs=1e-9)
    assert cam.focal_px(640, 30.0) == pytest.approx(1194.2563, abs=1e-4)
    assert cam.focal_px(640, 45.0) == pytest.approx(772.5483, abs=1e-4)
    k = cam.intrinsics(640, 640, 90.0)
    assert np.allclose(k, [[320.0, 0.0, 320.0], [0.0, 320.0, 320.0], [0.0, 0.0, 1.0]], atol=1e-12)


def test_refusals(cam):
    for fov in (0.0, 180.0, -5.0, 200.0):
        with pytest.raises(ValueError):
            cam.focal_px(640, fov)
    with pytest.raises(ValueError):
        cam.focal_px(0, 90.0)
    with pytest.raises(ValueError):
        cam.rotation(0.0, 91.0)
    with pytest.raises(ValueError):
        cam.rotation(0.0, -91.0)
    with pytest.raises(ValueError):
        cam.intrinsics(640, 480, 90.0)


@pytest.mark.parametrize("heading,pitch,roll,offset", POSES)
@pytest.mark.parametrize("fov", [30.0, 45.0, 90.0])
def test_round_trip(cam, heading, pitch, roll, offset, fov):
    gx, gy = _grid()
    d = cam.pixel_to_ray(gx, gy, 640, fov, heading, pitch, roll, offset)
    assert d.shape == gx.shape + (3,)
    assert np.allclose(np.linalg.norm(d, axis=-1), 1.0, atol=1e-14)
    x, y, valid = cam.ray_to_pixel(d, 640, fov, heading, pitch, roll, offset)
    assert valid.all()
    assert np.max(np.abs(x - gx)) < 1e-12
    assert np.max(np.abs(y - gy)) < 1e-12


def test_invalid_rays_are_nan(cam):
    behind = np.array([[0.0, -1.0, 0.0]])
    x, y, valid = cam.ray_to_pixel(behind, 640, 90.0, 0.0, 0.0)
    assert not valid[0] and np.isnan(x[0]) and np.isnan(y[0])


@pytest.mark.parametrize("heading,pitch,roll,offset", POSES)
def test_principal_point(cam, heading, pitch, roll, offset):
    d = cam.pixel_to_ray(320.0, 320.0, 640, 90.0, heading, pitch, roll, offset)
    assert np.allclose(d, cam.rotation(heading, pitch, roll, offset)[:, 2], atol=1e-12)
    if roll == 0.0 and offset == 0.0:
        h, p = math.radians(heading), math.radians(pitch)
        expected = [math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)]
        assert np.allclose(d, expected, atol=1e-12)


def test_signs(cam):
    east = cam.pixel_to_ray(320.0, 320.0, 640, 90.0, 90.0, 0.0)
    assert np.allclose(east, [1.0, 0.0, 0.0], atol=1e-12)
    north = cam.pixel_to_ray(320.0, 320.0, 640, 90.0, 0.0, 0.0)
    assert np.allclose(north, [0.0, 1.0, 0.0], atol=1e-12)
    up = cam.pixel_to_ray(320.0, 320.0, 640, 90.0, 0.0, 30.0)
    assert up[2] == pytest.approx(math.sin(math.radians(30.0)), abs=1e-12)
    assert cam.elevation_of_pixel(320.0, 100.0, 640, 90.0, 0.0) > cam.elevation_of_pixel(320.0, 200.0, 640, 90.0, 0.0)
    left = cam.pixel_to_ray(200.0, 320.0, 640, 90.0, 0.0, 0.0)
    right = cam.pixel_to_ray(440.0, 320.0, 640, 90.0, 0.0, 0.0)
    bearing = lambda v: math.degrees(math.atan2(v[0], v[1]))  # noqa: E731 clockwise from north
    assert bearing(right) > bearing(left)


def test_elevation_exact_off_centre(cam):
    assert cam.elevation_of_pixel(320.0, 0.0, 640, 90.0, 0.0) == pytest.approx(45.0, abs=1e-12)
    corner = cam.elevation_of_pixel(0.0, 0.0, 640, 90.0, 0.0)
    assert corner == pytest.approx(math.degrees(math.atan(1.0 / math.sqrt(2.0))), abs=1e-12)
    assert corner == pytest.approx(35.2644, abs=1e-4)  # the row-only form would say 45: a 9.7 degree gap


def test_elevation_independent_of_heading(cam):
    for heading in (0.0, 77.0, 250.0):
        d = cam.pixel_to_ray(100.0, 40.0, 640, 90.0, heading, 20.0, 0.5, 1.0)
        e = cam.elevation_of_pixel(100.0, 40.0, 640, 90.0, 20.0, 0.5, 1.0)
        assert e == pytest.approx(math.degrees(math.asin(d[2])), abs=1e-12)


@pytest.mark.parametrize("row", FROZEN)
def test_frozen_equivalence(cam, row):
    xi, yi, fov, pitch, v2x, v2y, odx, ody, omx, omy = row
    h = cam.homography_to_pitch_zero(640, fov, pitch)

    def apply(mat, x, y):
        q = mat @ np.array([x, y, 1.0])
        return q[0] / q[2], q[1] / q[2]

    # This module after the index map reproduces the earlier pointwise pitch 0 pixel (index coordinates).
    x, y = apply(cam.to_index_homography(h), xi, yi)
    assert abs(x - v2x) < 1e-9 and abs(y - v2y) < 1e-9
    # The corner matrix applied to the index pixel as it stands is what the earlier homography computed.
    x, y = apply(h, xi, yi)
    assert abs(x - odx) < 1e-9 and abs(y - ody) < 1e-9
    # The earlier matrix reproduces the pointwise pixel only after the +0.5 map; this module does the same by construction.
    x, y = apply(h, xi + 0.5, yi + 0.5)
    assert abs(x - 0.5 - omx) < 1e-9 and abs(y - 0.5 - omy) < 1e-9
    assert abs(omx - v2x) < 1e-9 and abs(omy - v2y) < 1e-9


def test_frozen_unmapped_gap_exists():
    # Without the map the earlier homography value differs from the pointwise one by far more than the tolerance (up to 1.837e-3 rad at FOV 90 pitch 60 over the whole grid; here the worst of the frozen cases).
    gaps = [math.hypot(r[6] - r[4], r[7] - r[5]) for r in FROZEN]
    assert max(gaps) > 0.3


def test_index_homography_matches_direct_index_computation(cam):
    h = cam.homography_to_pitch_zero(640, 90.0, 35.0, 0.4, -0.8)
    hi = cam.to_index_homography(h)
    for xi, yi in [(0.0, 0.0), (123.0, 456.0), (639.0, 17.0), (320.5, 99.25)]:
        q = h @ np.array([xi + 0.5, yi + 0.5, 1.0])
        direct = (q[0] / q[2] - 0.5, q[1] / q[2] - 0.5)
        r = hi @ np.array([xi, yi, 1.0])
        assert (r[0] / r[2], r[1] / r[2]) == pytest.approx(direct, abs=1e-9)


def test_homography_consistent_with_rays(cam):
    h = cam.homography_to_pitch_zero(640, 45.0, 22.5, 0.5, -0.7)
    q = h @ np.array([200.0, 300.0, 1.0])
    x0, y0 = q[0] / q[2], q[1] / q[2]
    d = cam.pixel_to_ray(200.0, 300.0, 640, 45.0, 55.0, 22.5, 0.5, -0.7)
    # the same ray seen by the untilted pitch 0 camera of that heading
    d_level = cam.pixel_to_ray(x0, y0, 640, 45.0, 55.0, 0.0)
    assert np.allclose(d, d_level, atol=1e-12)


def test_rotation_orthonormal(cam):
    for heading, pitch, roll, offset in POSES:
        r = cam.rotation(heading, pitch, roll, offset)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-14)


def test_elementary_rotations_equal_rodrigues(cam):
    for deg in (-37.0, 0.5, 22.5, 90.0, 150.0):
        assert np.allclose(cam.rot_x(deg), rodrigues([1, 0, 0], deg), atol=1e-14)
        assert np.allclose(cam.rot_y(deg), rodrigues([0, 1, 0], deg), atol=1e-14)
        assert np.allclose(cam.rot_z(deg), rodrigues([0, 0, 1], deg), atol=1e-14)


def _sidecar(**over):
    base = {"key": "synthetic", "pano_id": "SYNTHETIC_PANO", "heading_deg": 135.0, "pitch_deg": 10.0, "fov_deg": 90,
            "size": "640x640", "heading_reference": "true_north", "source": "outdoor"}
    base.update(over)
    return base


def test_camera_from_sidecar(cam):
    out = cam.camera_from_sidecar(_sidecar())
    assert out == {"width_px": 640, "fov_deg": 90.0, "heading_deg": 135.0, "pitch_deg": 10.0}
    for ref in ("grid", "unknown", None):
        with pytest.raises(ValueError):
            cam.camera_from_sidecar(_sidecar(heading_reference=ref))
    with pytest.raises(ValueError):
        cam.camera_from_sidecar(_sidecar(size="640x480"))
    with pytest.raises(ValueError):
        cam.camera_from_sidecar(_sidecar(size="garbage"))


def _without(key):
    sidecar = _sidecar()
    del sidecar[key]
    return sidecar


@pytest.mark.parametrize("key", ["fov_deg", "heading_deg", "pitch_deg", "size"])
def test_camera_from_sidecar_missing_field_is_a_value_error(cam, key):
    with pytest.raises(ValueError):
        cam.camera_from_sidecar(_without(key))


@pytest.mark.parametrize("field, value", [
    ("heading_deg", "nan"), ("heading_deg", float("inf")), ("heading_deg", None), ("heading_deg", "east"),
    ("fov_deg", 500), ("fov_deg", 0), ("fov_deg", 180), ("fov_deg", "nan"), ("fov_deg", None),
    ("pitch_deg", 91), ("pitch_deg", "nan"), ("pitch_deg", None),
    ("size", "-640x-640"), ("size", "0x0")])
def test_camera_from_sidecar_refuses_unusable_values(cam, field, value):
    """These used to be returned as valid and gave NaN rays or a negative focal length later."""
    with pytest.raises(ValueError):
        cam.camera_from_sidecar(_sidecar(**{field: value}))


def test_camera_from_sidecar_accepts_the_limits(cam):
    out = cam.camera_from_sidecar(_sidecar(pitch_deg=-90, fov_deg="120", heading_deg="-720"))
    assert out == {"width_px": 640, "fov_deg": 120.0, "heading_deg": -720.0, "pitch_deg": -90.0}
