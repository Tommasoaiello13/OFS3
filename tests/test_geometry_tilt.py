"""Offline tests of module 0, tilt of a panorama (``geometry/tilt.py``).

Interface under test:

``tilt``
    ``chi2_sf(x, k)`` (exact survival function, integer degrees of freedom), ``segments(image, pitch_deg, fov_deg)``
    -> (N, 4) corner coordinate end points (needs OpenCV), ``estimate(crops, heading_deg)`` with crops = list of
    (image, pitch_deg, fov_deg, name, crop_heading_deg) and ``estimate_from_segments(list of (segs, pitch_deg, fov_deg,
    name, width_px, crop_heading_deg), heading_deg)`` -> ``TiltEstimate`` (``verdict`` MEASURED | NOT_MEASURABLE,
    ``pitch_offset_deg``, ``roll_deg``, ``sigma_pitch_offset_deg``, ``sigma_roll_deg``, ``n_candidates``,
    ``n_inliers``, ``per_crop``, ``per_crop_agree_2sigma``, ``chi2_p_pitch_offset``, ``chi2_p_roll``,
    ``rule_pv2b_holds``, ``systematic_floor_deg``, ``heading_deg``), ``synthetic_crop_lines(pitch_deg,
    pitch_offset_deg, roll_deg, seed, heading_deg=0)``, ``self_check()``, and the private ``_angles`` and ``_fit_v``
    (``_angles`` is what the mutant test patches). A tilt is valid for ONE heading: a crop of another heading and a
    non square image raise ValueError; MEASURED needs ``TILT_MIN_INLIERS`` inliers.

Convention (Phase 2 specification Z4): corner coordinates, pixel centre at (i + 0.5, j + 0.5); OpenCV drawing works
in index coordinates (corner - 0.5). The estimate (pitch_offset, roll) feeds ``camera.rotation`` directly.

The implementation under test is chosen by the environment variable OFS3_GEOM_IMPL (default
``ofs3.geometry``). If an import fails the test FAILS with the import error, never a skip.

Tests that need OpenCV carry the marker ``tilt`` (``pip install .[tilt]``); the others run without it, so
``pytest -m "not tilt"`` is the run of a machine without the extra. The rendered image test draws 24 dark vertical
wall lines (3D verticals 5 m in front of the camera, ``cv2.line`` anti aliased) into 640 x 640 light images at an
injected tilt and runs the FULL path, LSD included. The roll sign mutant negates the roll inside the estimator and
the rendered check must fail; "mutant FAILED as required" is printed when it does (run with ``-s`` to see it).
Every fixture is synthetic: no real panorama, id or coordinate appears here.
"""
import importlib
import math
import os

import numpy as np
import pytest

IMPL = os.environ.get("OFS3_GEOM_IMPL", "ofs3.geometry")
PACKAGE = IMPL.rsplit(".", 1)[0]

SIZE = 640
FOV = 90.0
WALL_DISTANCE_M = 5.0
N_LINES = 24
LINE_X_HALF_RANGE_M = 4.8
GROUND_Y_M = 2.5
TOP_Y_M = -40.0
N_SAMPLES = 4000
BACKGROUND, INK = 235, 20
SHIFT_BITS = 4
RENDER_TOL_DEG = 0.10
RENDER_CASES = ((1.0, 0.5), (-0.7, -0.6))
RENDER_PITCHES = (0.0, 30.0)


def _load(sub):
    try:
        return importlib.import_module(f"{IMPL}.{sub}")
    except Exception as exc:
        pytest.fail(f"cannot import {IMPL}.{sub}: {type(exc).__name__}: {exc}", pytrace=False)


def _config():
    try:
        return importlib.import_module(f"{PACKAGE}.config")
    except Exception as exc:
        pytest.fail(f"cannot import {PACKAGE}.config: {type(exc).__name__}: {exc}", pytrace=False)


@pytest.fixture
def tilt():
    return _load("tilt")


@pytest.fixture
def cam():
    return _load("camera")


# ----------------------------------------------------------------------------------------------- chi-square

@pytest.mark.parametrize("k, quantile", [(1, 3.841), (2, 5.991), (3, 7.815), (4, 9.488), (5, 11.070)])
def test_chi2_sf_matches_tabulated_095_quantiles(tilt, k, quantile):
    assert tilt.chi2_sf(quantile, k) == pytest.approx(0.05, abs=1e-3)


def test_chi2_sf_edges_and_closed_forms(tilt):
    assert tilt.chi2_sf(0.0, 3) == 1.0
    assert tilt.chi2_sf(-1.0, 2) == 1.0
    assert tilt.chi2_sf(2.0, 2) == pytest.approx(math.exp(-1.0), abs=1e-15)
    assert tilt.chi2_sf(1.0, 1) == pytest.approx(math.erfc(math.sqrt(0.5)), abs=1e-15)
    assert tilt.chi2_sf(50.0, 4) < 1e-9
    values = [tilt.chi2_sf(x, 5) for x in (0.5, 1.0, 5.0, 20.0)]
    assert values == sorted(values, reverse=True)
    with pytest.raises(ValueError):
        tilt.chi2_sf(1.0, 0)


@pytest.mark.parametrize("bad_k", [0, -2, 2.5, float("nan"), "x", None])
def test_chi2_sf_refuses_a_non_integer_or_non_positive_k(tilt, bad_k):
    with pytest.raises(ValueError):
        tilt.chi2_sf(3.0, bad_k)


def test_chi2_sf_accepts_integral_floats_and_numpy_integers(tilt):
    assert tilt.chi2_sf(5.991, 2.0) == tilt.chi2_sf(5.991, 2) == tilt.chi2_sf(5.991, np.int64(2))


@pytest.mark.parametrize("x, k, expected", [
    (2000.0, 300, 1.5656593867277108e-248), (600.0, 300, 3.2908366136170686e-22), (400.0, 299, 8.28802410424771e-05),
    (50.0, 4, 3.610865404890647e-10), (300.0, 5, 1.0015302305957817e-62)])
def test_chi2_sf_large_arguments_are_finite_and_exact(tilt, x, k, expected):
    """Reference values: scipy.stats.chi2.sf 1.17.1, computed once. The first one overflowed before."""
    assert tilt.chi2_sf(x, k) == pytest.approx(expected, rel=1e-9)


def test_chi2_sf_infinite_argument_is_zero(tilt):
    assert tilt.chi2_sf(float("inf"), 3) == 0.0


# -------------------------------------------------------------------------------------- synthetic, no OpenCV

def _draft_rx(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _draft_rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _draft_lines(pitch, dp, phi, seed, cfg):
    """A reference generator written out here from its own matrices, as the oracle."""
    f = (SIZE / 2.0) / math.tan(math.radians(FOV) / 2.0)
    k = np.array([[f, 0.0, SIZE / 2.0], [0.0, f, SIZE / 2.0], [0.0, 0.0, 1.0]])
    m = k @ (_draft_rx(dp) @ _draft_rz(phi) @ _draft_rx(pitch)).T
    rng = np.random.default_rng(seed)
    segs, tries = [], 0
    while len(segs) < 20 and tries < 5000:
        tries += 1
        x = rng.uniform(-9.0, 9.0)
        ys = np.linspace(2.5, -40.0, 4000)
        pw = np.stack([np.full_like(ys, x), ys, np.full_like(ys, 5.0)])
        q = m @ pw
        good = q[2] > 1e-6
        u, v = q[0, good] / q[2, good], q[1, good] / q[2, good]
        inside = (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
        if inside.sum() < 2:
            continue
        u, v = u[inside], v[inside]
        if math.hypot(u[-1] - u[0], v[-1] - v[0]) < 100:
            continue
        e = rng.normal(0.0, cfg.TILT_ENDPOINT_SIGMA_PX, 4)
        segs.append([u[0] + e[0], v[0] + e[1], u[-1] + e[2], v[-1] + e[3]])
    return np.array(segs)


@pytest.mark.parametrize("pitch, dp, phi", [(0.0, 1.0, 0.0), (40.0, -0.7, 0.5), (79.0, 2.0, -1.0), (30.0, 0.0, 0.0)])
def test_camera_based_generator_agrees_with_the_draft_matrices(tilt, pitch, dp, phi):
    cfg = _config()
    ours = tilt.synthetic_crop_lines(pitch, dp, phi, seed=7)
    theirs = _draft_lines(pitch, dp, phi, 7, cfg)
    assert ours.shape == theirs.shape and len(ours) == 20
    np.testing.assert_allclose(ours, theirs, atol=1e-9)


@pytest.mark.parametrize("dp, phi", [(5.0, 8.0), (-3.0, 2.5), (0.0, 0.0), (1.0, -20.0), (-8.0, -5.0)])
def test_angles_are_the_exact_inverse_of_the_camera_tilt_factor(tilt, cam, dp, phi):
    """Noise free normals of a vertical seen through T = R_x(dp) R_z(phi): (dp, phi) come back to 1e-6 degrees.

    The vertical in the declared pitch 0 frame is V = T^T e_y; the old formula -atan2(V_z, V_y) gave 4.9e-2 deg of
    bias at (5, 8), so this test fails on it. Closing the loop: T applied to V is (0, 1, 0).
    """
    t = cam.rot_x(dp) @ cam.rot_z(phi)
    v_true = t.T @ np.array([0.0, 1.0, 0.0])
    rng = np.random.default_rng(3)
    w = rng.normal(size=(40, 3))
    n = np.cross(v_true, w)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    assert np.max(np.abs(n @ v_true)) < 1e-12
    v = tilt._fit_v(n, np.ones(len(n)))
    got_dp, got_phi = tilt._angles(v)
    assert got_dp == pytest.approx(dp, abs=1e-6) and got_phi == pytest.approx(phi, abs=1e-6)
    assert tilt._angles(-v) == pytest.approx((got_dp, got_phi), abs=1e-12)
    corrected = cam.rot_x(got_dp) @ cam.rot_z(got_phi) @ v
    np.testing.assert_allclose(corrected, [0.0, 1.0, 0.0], atol=1e-12)


def test_synthetic_self_check_passes(tilt):
    cfg = _config()
    assert tilt.self_check() <= cfg.TILT_SELF_CHECK_TOL_DEG


@pytest.mark.parametrize("heading", [0.0, 90.0, 215.0])
def test_round_trip_lines_rendered_with_camera_rotation(tilt, heading):
    """Lines projected with ``camera.rotation(h, p, roll=phi, pitch_offset=dp)`` give back (dp, phi)."""
    dp, phi = 0.9, -0.4
    crops = []
    for i, pitch in enumerate((0.0, 35.0)):
        segs = tilt.synthetic_crop_lines(pitch, dp, phi, seed=20 + i, heading_deg=heading)
        crops.append((segs, pitch, FOV, f"crop{i}", SIZE, heading))
    est = tilt.estimate_from_segments(crops, heading)
    assert est.verdict == "MEASURED" and est.heading_deg == heading
    assert est.pitch_offset_deg == pytest.approx(dp, abs=0.05)
    assert est.roll_deg == pytest.approx(phi, abs=0.05)
    assert est.n_inliers >= 8 and est.systematic_floor_deg == _config().TILT_SYSTEMATIC_FLOOR_DEG
    assert est.sigma_pitch_offset_deg > 0.0 and est.sigma_roll_deg > 0.0
    assert est.chi2_p_pitch_offset is not None and est.rule_pv2b_holds in (True, False)


def test_estimate_feeds_camera_rotation_directly(tilt, cam):
    """With (dp, phi) from the estimate, the vertical edge direction becomes vertical in the corrected frame."""
    dp, phi, heading, pitch = 1.2, 0.7, 40.0, 20.0
    segs = tilt.synthetic_crop_lines(pitch, dp, phi, seed=5, heading_deg=heading)
    est = tilt.estimate_from_segments([(segs, pitch, FOV, "c", SIZE, heading)], heading)
    assert est.verdict == "MEASURED"
    for s in segs[:5]:
        r1 = cam.pixel_to_ray(s[0], s[1], SIZE, FOV, heading, pitch, est.roll_deg, est.pitch_offset_deg)
        r2 = cam.pixel_to_ray(s[2], s[3], SIZE, FOV, heading, pitch, est.roll_deg, est.pitch_offset_deg)
        plane_normal = np.cross(r1, r2)
        plane_normal /= np.linalg.norm(plane_normal)
        assert abs(plane_normal[2]) < math.sin(math.radians(0.5))


def test_too_few_segments_is_not_measurable_not_an_exception(tilt):
    empty = tilt.estimate_from_segments([(np.zeros((0, 4)), 0.0, FOV, "empty", SIZE, 0.0)], 0.0)
    assert empty.verdict == "NOT_MEASURABLE" and empty.pitch_offset_deg is None and empty.n_inliers == 0
    assert empty.systematic_floor_deg == _config().TILT_SYSTEMATIC_FLOOR_DEG and empty.heading_deg == 0.0
    few = tilt.synthetic_crop_lines(0.0, 0.0, 0.0, seed=3)[:3]
    assert tilt.estimate_from_segments([(few, 0.0, FOV, "few", SIZE, 0.0)], 0.0).verdict == "NOT_MEASURABLE"
    none = tilt.estimate_from_segments([], 12.5)
    assert none.verdict == "NOT_MEASURABLE" and none.heading_deg == 12.5


def test_scattered_segments_are_not_measurable_below_the_inlier_gate(tilt):
    """8 near vertical segments with leans of 4 to 6 degrees pass the candidate filter (8 >= the gate) but
    only 3 are inliers of one vertical. That used to be MEASURED with sigmas of 10 degrees or more."""
    cfg = _config()
    rng = np.random.default_rng(1)
    segs = []
    for i in range(8):
        x = 60.0 + 70.0 * i
        lean = math.radians(rng.choice([-6.0, -4.0, 4.0, 6.0]) * rng.uniform(0.8, 1.0))
        segs.append([x, 150.0, x + 350.0 * math.tan(lean), 500.0])
    est = tilt.estimate_from_segments([(np.array(segs), 0.0, FOV, "scattered", SIZE, 0.0)], 0.0)
    assert est.n_candidates == 8 and 2 <= est.n_inliers < cfg.TILT_MIN_INLIERS
    assert est.verdict == "NOT_MEASURABLE" and est.pitch_offset_deg is None and est.sigma_roll_deg is None


def test_a_crop_of_another_heading_is_refused(tilt):
    """A tilt belongs to one heading; mixing headings used to drop one silently and return MEASURED."""
    segs = tilt.synthetic_crop_lines(0.0, 1.0, 0.5, seed=4, heading_deg=0.0)
    other = tilt.synthetic_crop_lines(0.0, 1.0, 0.5, seed=5, heading_deg=90.0)
    with pytest.raises(ValueError, match="heading"):
        tilt.estimate_from_segments([(segs, 0.0, FOV, "h0", SIZE, 0.0), (other, 0.0, FOV, "h90", SIZE, 90.0)], 0.0)
    with pytest.raises(ValueError, match="heading"):
        tilt.estimate_from_segments([(segs, 0.0, FOV, "h0", SIZE, 0.0)], 90.0)
    with pytest.raises(ValueError, match="heading"):
        tilt.estimate_from_segments([(segs, 0.0, FOV, "h0", SIZE, 0.0)], float("nan"))
    with pytest.raises(ValueError, match="heading"):
        tilt.estimate([(np.zeros((SIZE, SIZE), dtype=np.uint8), 0.0, FOV, "h90", 90.0)], 0.0)


def test_headings_are_compared_as_angles_within_the_tolerance(tilt):
    tol = _config().TILT_HEADING_TOL_DEG
    segs = tilt.synthetic_crop_lines(0.0, 1.0, 0.5, seed=4, heading_deg=0.0)
    for crop_heading, heading in ((360.0, 0.0), (-10.0, 350.0), (0.0, 0.5 * tol), (720.0 + 5.0, 5.0)):
        est = tilt.estimate_from_segments([(segs, 0.0, FOV, "c", SIZE, crop_heading)], heading)
        assert est.heading_deg == heading
    with pytest.raises(ValueError, match="heading"):
        tilt.estimate_from_segments([(segs, 0.0, FOV, "c", SIZE, 2.0 * tol)], 0.0)


def test_non_square_image_is_refused_by_estimate(tilt):
    """A 640 x 480 crop used to return a confident wrong tilt (principal point at the wrong row)."""
    wide = np.zeros((480, 640), dtype=np.uint8)
    with pytest.raises(ValueError, match="square"):
        tilt.estimate([(wide, 0.0, FOV, "wide", 0.0)], 0.0)
    with pytest.raises(ValueError, match="square"):
        tilt.estimate([(np.zeros((640, 480, 3), dtype=np.uint8), 0.0, FOV, "tall", 0.0)], 0.0)


def test_pitch_and_field_of_view_are_validated_by_estimate_from_segments(tilt):
    segs = tilt.synthetic_crop_lines(0.0, 1.0, 0.5, seed=4)
    with pytest.raises(ValueError):
        tilt.estimate_from_segments([(segs, 500.0, FOV, "c", SIZE, 0.0)], 0.0)
    with pytest.raises(ValueError):
        tilt.estimate_from_segments([(segs, 0.0, 500.0, "c", SIZE, 0.0)], 0.0)


def test_segments_shorter_than_the_minimum_are_dropped(tilt):
    cfg = _config()
    short = np.array([[100.0, 100.0, 100.0, 100.0 + cfg.TILT_MIN_LEN_PX - 1.0]] * 20)
    est = tilt.estimate_from_segments([(short, 0.0, FOV, "short", SIZE, 0.0)], 0.0)
    assert est.verdict == "NOT_MEASURABLE" and est.n_candidates == 0


def test_field_of_view_is_per_crop(tilt):
    """A crop at another field of view enters with its own focal length: its lines rendered at FOV 60 are recovered."""
    cfg = _config()
    assert cfg.TILT_SYNTH_FOV_DEG == FOV
    cam_mod = _load("camera")
    dp, phi, fov = 0.8, 0.3, 60.0
    rng = np.random.default_rng(9)
    segs = []
    for x in np.linspace(-1.5, 1.5, 22):
        ys = np.linspace(GROUND_Y_M, TOP_Y_M, N_SAMPLES)
        pts = np.stack([np.full_like(ys, x), np.full_like(ys, WALL_DISTANCE_M), -ys], axis=1)
        u, v, good = cam_mod.ray_to_pixel(pts, SIZE, fov, 0.0, 0.0, phi, dp)
        inside = good & (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
        if inside.sum() < 2:
            continue
        e = rng.normal(0.0, cfg.TILT_ENDPOINT_SIGMA_PX, 4)
        segs.append([u[inside][0] + e[0], v[inside][0] + e[1], u[inside][-1] + e[2], v[inside][-1] + e[3]])
    est = tilt.estimate_from_segments([(np.array(segs), 0.0, fov, "narrow", SIZE, 0.0)], 0.0)
    assert est.verdict == "MEASURED"
    assert est.pitch_offset_deg == pytest.approx(dp, abs=0.05) and est.roll_deg == pytest.approx(phi, abs=0.05)


def test_estimate_without_opencv_names_the_extra(tilt, monkeypatch):
    """OpenCV is imported lazily; when it is missing the error names the ``tilt`` extra."""
    import builtins
    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("blocked for the test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ImportError, match=r"\.\[tilt\]"):
        tilt.segments(np.zeros((SIZE, SIZE), dtype=np.uint8), 0.0, FOV)


# ------------------------------------------------------------------------------------ rendered image, OpenCV

def render_crop(cam, cv2, pitch, dp, phi):
    """A 640 x 640 light image with N_LINES dark anti aliased vertical wall lines at the injected tilt."""
    img = np.full((SIZE, SIZE), BACKGROUND, dtype=np.uint8)
    scale = 1 << SHIFT_BITS
    for x in np.linspace(-LINE_X_HALF_RANGE_M, LINE_X_HALF_RANGE_M, N_LINES):
        ys = np.linspace(GROUND_Y_M, TOP_Y_M, N_SAMPLES)
        pts = np.stack([np.full_like(ys, x), np.full_like(ys, WALL_DISTANCE_M), -ys], axis=1)
        u, v, good = cam.ray_to_pixel(pts, SIZE, FOV, 0.0, pitch, phi, dp)
        inside = good & (u >= 0) & (u <= SIZE) & (v >= 0) & (v <= SIZE)
        if inside.sum() < 2:
            continue
        p1 = np.round((np.array([u[inside][0], v[inside][0]]) - 0.5) * scale).astype(np.int64)
        p2 = np.round((np.array([u[inside][-1], v[inside][-1]]) - 0.5) * scale).astype(np.int64)
        cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), INK, 1, cv2.LINE_AA, SHIFT_BITS)
    return img


def rendered_errors(tilt, cam, case):
    """(error of the pitch offset, error of the roll, estimate) of the full path on rendered crops of one case."""
    cv2 = _import_cv2()
    dp, phi = case
    crops = [(render_crop(cam, cv2, p, dp, phi), p, FOV, f"p{p:g}", 0.0) for p in RENDER_PITCHES]
    est = tilt.estimate(crops, 0.0)
    assert est.heading_deg == 0.0
    assert est.verdict == "MEASURED", f"rendered case {case}: {est.verdict}, {est.n_candidates} candidates"
    return abs(est.pitch_offset_deg - dp), abs(est.roll_deg - phi), est


def _import_cv2():
    try:
        import cv2
    except Exception as exc:
        pytest.fail(f"cannot import cv2 (pip install .[tilt]): {type(exc).__name__}: {exc}", pytrace=False)
    return cv2


def check_rendered_case(tilt, cam, case):
    err_dp, err_phi, est = rendered_errors(tilt, cam, case)
    assert err_dp <= RENDER_TOL_DEG, f"case {case}: pitch offset error {err_dp:.3f} deg (estimate {est.pitch_offset_deg:.3f})"
    assert err_phi <= RENDER_TOL_DEG, f"case {case}: roll error {err_phi:.3f} deg (estimate {est.roll_deg:.3f})"


@pytest.mark.tilt
@pytest.mark.parametrize("case", RENDER_CASES)
def test_rendered_image_recovers_the_injected_tilt(tilt, cam, case):
    check_rendered_case(tilt, cam, case)


@pytest.mark.tilt
def test_roll_sign_mutant_fails_the_rendered_check(tilt, cam, monkeypatch):
    """Negating the roll inside the estimator must break the rendered check: "mutant FAILED as required"."""
    real_angles = tilt._angles
    monkeypatch.setattr(tilt, "_angles", lambda v: (lambda a: (a[0], -a[1]))(real_angles(v)))
    with pytest.raises(AssertionError, match="roll"):
        check_rendered_case(tilt, cam, RENDER_CASES[0])
    print("mutant FAILED as required")


@pytest.mark.tilt
def test_blank_image_is_not_measurable(tilt):
    blank = np.full((SIZE, SIZE, 3), BACKGROUND, dtype=np.uint8)
    est = tilt.estimate([(blank, 0.0, FOV, "blank", 0.0)], 0.0)
    assert est.verdict == "NOT_MEASURABLE" and est.n_candidates == 0
    assert tilt.segments(blank, 0.0, FOV).shape == (0, 4)


@pytest.mark.tilt
def test_segments_validates_the_pitch(tilt):
    """``segments`` says it validates the pose; a pitch beyond the Street View limit raises."""
    blank = np.full((SIZE, SIZE), BACKGROUND, dtype=np.uint8)
    with pytest.raises(ValueError):
        tilt.segments(blank, 500.0, FOV)
    with pytest.raises(ValueError):
        tilt.segments(blank, 0.0, 500.0)


@pytest.mark.tilt
@pytest.mark.parametrize("edge", [200, 300, 301, 417])
def test_detector_end_points_are_in_corner_coordinates(tilt, edge):
    """A step edge between index columns edge-1 and edge lies on the corner coordinate x = edge. Measured with
    OpenCV 4.13.0: exact at scale 1.0 and within 0.08 px at the default scale 0.8 (measured during the thesis work)."""
    img = np.full((SIZE, SIZE), BACKGROUND, dtype=np.uint8)
    img[:, edge:] = INK
    segs = tilt.segments(img, 0.0, FOV)
    assert len(segs) >= 1
    longest = segs[np.argmax(np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))]
    assert abs(0.5 * (longest[0] + longest[2]) - edge) < 0.1
