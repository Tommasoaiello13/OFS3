"""Tilt of a panorama (pitch offset and roll) measured from its own vertical edges (module 0).

What it does
  Every crop of one panorama is a pure rotation of the same camera, so a segment between the pixels p1 and p2 of a crop
  at declared pitch p spans, with the camera centre, a plane of normal n = r1 x r2, where r = R_x(p) K^-1 (x, y, 1)^T is
  the ray of a pixel in the declared pitch 0 frame (Hartley and Zisserman 2004, s.8.4.2, pure rotation). If the 3D line is
  vertical, the true vertical direction V lies in that plane: n . V = 0. Over many segments V is the unit vector that
  minimises sum w_i (n_i . V)^2, the eigenvector of the smallest eigenvalue of sum w_i n_i n_i^T; fitting a vanishing
  point to many detected image lines is the practice of Criminisi, Reid and Zisserman 2000, Single View Metrology, IJCV
  40(2), appendix A. A RANSAC pass (Fischler and Bolles 1981) selects the segments that really are vertical wall edges,
  a bootstrap (Efron 1979) gives the standard deviations. The result is the rotation to ADD to the declared pose, so
  that V becomes (0, 1, 0). The tilt
  factor of ``camera.rotation`` is T = R_x(dp) R_z(phi), the vertical in the declared pitch 0 frame is V = T^T (0, 1, 0)^T
  = (sin phi cos dp, cos phi cos dp, -sin dp), and with V a unit vector oriented so that V_y > 0 the exact inverse is:

      pitch offset  dp  = -asin(V_z)           (degrees)
      roll          phi =  atan2(V_x, V_y)     (degrees, about the optical axis)

  and ``camera.rotation(heading, pitch, roll_deg=phi, pitch_offset_deg=dp)`` consumes them directly (a test pins it).
  The tilt lives in the heading aligned frame of ``camera.py``: an estimate is valid for ONE heading. ``estimate`` takes
  that heading, refuses crops of another heading, and stores it in the result.
  The tilt is a MEASUREMENT of the panorama, never an assumption; it is not known to better than about 1 degree, which
  every estimate reports as ``systematic_floor_deg``.

Implementation notes
  (1) Rays come from ``camera.py``. (2) The end points of the detector are converted to the corner coordinates of the
  module convention: x_corner = x_lsd + 0.5 / s, s = ``TILT_LSD_SCALE``, and the detector is created as
  ``cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, s)``. (3) The field of view is per crop. (4) The chi-square
  survival function is computed from the standard library. (5) The public API takes the heading and refuses non square
  crops. (6) The synthetic lines of the self check are generated with ``camera.rotation``. (7) A tilt is MEASURED only
  when the robust fit keeps at least ``TILT_MIN_INLIERS`` inliers; testing the number of candidates alone gave a
  MEASURED tilt from 3 inliers with a sigma of 10 to 15 degrees. (8) The pitch offset is the exact inverse -asin(V_z) of
  the rotation ``camera.rotation`` consumes; the form -atan2(V_z, V_y) equals atan(tan dp / cos phi) and is biased by
  4.9e-2 degrees at (dp, phi) = (5, 8) degrees, so the self check compares with the injected pitch offset itself. The per crop values are
  not rounded before the chi-square. The random streams are fixed by the seeds in ``config``.
  Basis of (2): at scale 1 the detector returns index coordinates exactly and at scale s it is shifted by about
  -0.5 (1/s - 1) (measured); the default scale S = 0.8 is that of von Gioi, Jakubowicz, Morel and Randall (2012).

Convention. Corner coordinates throughout (see ``camera.py``). OpenCV is imported inside the functions that need it
(``segments``): ``pip install .[tilt]``. Numpy only otherwise. Results are rounded only for display, never here.
This module never imports ``record``.

References
  Hartley, R. and Zisserman, A. (2004), "Multiple View Geometry in Computer Vision", 2nd ed., Cambridge University Press.
  Criminisi, A., Reid, I. and Zisserman, A. (2000), "Single View Metrology", International Journal of Computer Vision
    40(2), 123-148.
  Fischler, M. A. and Bolles, R. C. (1981), "Random sample consensus: a paradigm for model fitting with applications to
    image analysis and automated cartography", Communications of the ACM 24(6), 381-395.
  Efron, B. (1979), "Bootstrap methods: another look at the jackknife", The Annals of Statistics 7(1), 1-26.
  von Gioi, R. G., Jakubowicz, J., Morel, J.-M. and Randall, G. (2012), "LSD: a Line Segment Detector", Image Processing
    On Line 2, 35-55.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .. import config
from . import camera


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("the tilt estimator needs OpenCV: pip install .[tilt] (opencv-python>=4.5.4)") from exc
    return cv2


# ---------------------------------------------------------------------------------------------------- chi-square

def _exp_sum(logs):
    """sum(exp(l) for l in logs) without underflow of the individual terms: shift by the largest logarithm."""
    if not logs:
        return 0.0
    top = max(logs)
    return math.exp(top) * math.fsum(math.exp(l - top) for l in logs)


def chi2_sf(x, k):
    """Survival function P(X > x) of a chi-square variable with k (integer, >= 1) degrees of freedom, exact.

    With u = x / 2: even k: exp(-u) sum_{i=0}^{k/2-1} u^i / i!; odd k: erfc(sqrt(u)) + exp(-u) sum_{i=1}^{(k-1)/2}
    u^(i-1/2) / Gamma(i + 1/2). These are the closed forms of the regularised upper incomplete gamma function Q(k/2, u)
    for integer and half integer shape; the tests check them against the tabulated 0.95 quantiles of the distribution.
    Every term is formed in log space, exp(-u + a log u - lgamma(a + 1)), so a large x or k gives a finite value and
    never an OverflowError. A non integer or non positive k raises ValueError.
    """
    try:
        k_float = float(k)
    except (TypeError, ValueError):
        k_float = float("nan")
    if not k_float.is_integer() or k_float < 1:
        raise ValueError(f"degrees of freedom must be a positive integer: {k!r}")
    k = int(k_float)
    x = float(x)
    if x <= 0.0:
        return 1.0
    if math.isinf(x):
        return 0.0
    u = x / 2.0
    lu = math.log(u)
    if k % 2 == 0:
        return min(1.0, _exp_sum([i * lu - math.lgamma(i + 1.0) - u for i in range(k // 2)]))
    return min(1.0, math.erfc(math.sqrt(u))
               + _exp_sum([(i - 0.5) * lu - math.lgamma(i + 0.5) - u for i in range(1, (k - 1) // 2 + 1)]))


# -------------------------------------------------------------------------------------------- rays and segments

def _rays(u, v, width_px, height_px, fov_deg, pitch_deg):
    """Rays in the declared pitch 0 frame of corner coordinate pixels (u, v) of a crop at ``pitch_deg``
    (R_x(p) K^-1 (u, v, 1)^T)."""
    kinv = np.linalg.inv(camera.intrinsics(width_px, height_px, fov_deg))
    pts = np.stack([u, v, np.ones_like(u)])
    return (camera.rot_x(pitch_deg) @ kinv @ pts).T


def segments(image, pitch_deg, fov_deg):
    """LSD segments of one crop as an (N, 4) array of corner coordinate end points (x1, y1, x2, y2), unfiltered.

    ``image``: uint8, BGR (H, W, 3) or grey (H, W). ``pitch_deg`` and ``fov_deg`` are validated here although the
    detector does not use them, so a bad pose fails at the same place as in ``estimate``.
    """
    cv2 = _cv2()
    camera.focal_px(image.shape[1], fov_deg)
    camera._check_pitch(pitch_deg)
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = config.TILT_LSD_SCALE
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, scale).detect(grey)[0]
    if lines is None:
        return np.zeros((0, 4))
    return lines.reshape(-1, 4).astype(np.float64) + config.HALF_PIXEL / scale


def _candidates(segs, width_px, height_px, fov_deg, pitch_deg):
    """Plane normals, lengths and canvas positions of the candidate vertical segments."""
    empty = (np.zeros((0, 3)), np.zeros(0), np.zeros(0))
    s = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
    length = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    keep = length >= config.TILT_MIN_LEN_PX
    s, length = s[keep], length[keep]
    if len(s) == 0:
        return empty
    r1 = _rays(s[:, 0], s[:, 1], width_px, height_px, fov_deg, pitch_deg)
    r2 = _rays(s[:, 2], s[:, 3], width_px, height_px, fov_deg, pitch_deg)
    n = np.cross(r1, r2)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    f = camera.focal_px(width_px, fov_deg)
    ok = (r1[:, 2] > config.TILT_RAY_Z_MIN) & (r2[:, 2] > config.TILT_RAY_Z_MIN)
    x1, y1 = f * r1[:, 0] / r1[:, 2], f * r1[:, 1] / r1[:, 2]
    x2, y2 = f * r2[:, 0] / r2[:, 2], f * r2[:, 1] / r2[:, 2]
    canvas_tilt = np.degrees(np.arctan2(np.abs(x2 - x1), np.abs(y2 - y1) + config.TILT_LEN_EPS))
    near_v = np.degrees(np.arcsin(np.clip(np.abs(n[:, 1]), 0, 1))) <= config.TILT_CAND_NORMAL_DEG
    cand = ok & near_v & (canvas_tilt <= config.TILT_CAND_CANVAS_DEG)
    return n[cand], length[cand], (0.5 * (x1 + x2))[cand]


# ------------------------------------------------------------------------------------------------- the estimator

def _fit_v(n, w):
    """Weighted least squares vertical direction: smallest eigenvector of sum w n n^T."""
    m = (n * w[:, None]).T @ n
    _, vec = np.linalg.eigh(m)
    v = vec[:, 0]
    return v if v[1] > 0 else -v


def _thresholds_deg(length):
    """Per segment RANSAC threshold: ``TILT_THR_SIGMA_MULT`` (3) sigma of the angle that end point noise gives a segment
    of this length, sqrt(2) sigma_px / L, never below ``TILT_MIN_THR_DEG``."""
    return np.maximum(config.TILT_MIN_THR_DEG,
                      config.TILT_THR_SIGMA_MULT * np.degrees(math.sqrt(2.0) * config.TILT_ENDPOINT_SIGMA_PX / length))


def _ransac_v(n, length, seed=None):
    seed = config.TILT_RANSAC_SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    thr = np.radians(_thresholds_deg(length))
    best = None
    for _ in range(config.TILT_RANSAC_ITERS):
        i, j = rng.choice(len(n), 2, replace=False)
        v = np.cross(n[i], n[j])
        nv = np.linalg.norm(v)
        if nv < config.TILT_PARALLEL_EPS:
            continue
        v /= nv
        inl = np.arcsin(np.clip(np.abs(n @ v), 0, 1)) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None:
        return None, None
    w = length ** 2
    v = _fit_v(n[best], w[best])
    inl = np.arcsin(np.clip(np.abs(n @ v), 0, 1)) < thr
    v = _fit_v(n[inl], w[inl])
    return v, inl


def _angles(v):
    """(pitch offset, roll) in degrees from the vertical direction V: the exact inverse of the tilt factor
    R_x(dp) R_z(phi) of ``camera.rotation``, V = (sin phi cos dp, cos phi cos dp, -sin dp), so dp = -asin(V_z) and
    phi = atan2(V_x, V_y) (the form -atan2(V_z, V_y) is biased, see implementation note (8))."""
    v = np.asarray(v, dtype=np.float64)
    v = v / np.linalg.norm(v)
    if v[1] < 0:
        v = -v
    return -math.degrees(math.asin(min(1.0, max(-1.0, v[2])))), math.degrees(math.atan2(v[0], v[1]))


def _bootstrap(n, w, seed=None):
    seed = config.TILT_BOOT_SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(config.TILT_BOOT):
        i = rng.integers(0, len(n), len(n))
        out.append(_angles(_fit_v(n[i], w[i])))
    a = np.array(out)
    return float(a[:, 0].std(ddof=1)), float(a[:, 1].std(ddof=1))


@dataclass
class TiltEstimate:
    """Result of ``estimate``. ``pitch_offset_deg`` and ``roll_deg`` feed ``camera.rotation`` directly.

    ``verdict`` is "MEASURED" or "NOT_MEASURABLE"; in the second case the angles and sigmas are None. ``n_inliers`` is
    the count the robust fit found, also when it is below the ``TILT_MIN_INLIERS`` gate; it stays 0 when the fit did
    not run (no crop, or fewer than ``TILT_MIN_INLIERS`` candidates), found no direction (every sampled pair parallel)
    or kept fewer than ``TILT_MIN_FIT_SEGMENTS`` segments. The values are unrounded. ``heading_deg`` is the
    heading the tilt is defined for: the tilt is valid for this heading only. ``systematic_floor_deg`` is always reported: whatever sigma says, the tilt is not known to better than this.
    """
    verdict: str
    pitch_offset_deg: float = None
    roll_deg: float = None
    sigma_pitch_offset_deg: float = None
    sigma_roll_deg: float = None
    n_candidates: int = 0
    n_inliers: int = 0
    per_crop: list = field(default_factory=list)
    per_crop_agree_2sigma: bool = None
    chi2_p_pitch_offset: float = None
    chi2_p_roll: float = None
    rule_pv2b_holds: bool = None
    systematic_floor_deg: float = config.TILT_SYSTEMATIC_FLOOR_DEG
    heading_deg: float = None


def _check_heading(heading_deg, crop_heading_deg, name):
    """ValueError unless the crop's heading equals the heading of the estimate (angular distance)."""
    if not (math.isfinite(heading_deg) and math.isfinite(crop_heading_deg)):
        raise ValueError(f"crop {name!r}: heading must be finite: {crop_heading_deg!r} (estimate {heading_deg!r})")
    if abs((crop_heading_deg - heading_deg + 180.0) % 360.0 - 180.0) > config.TILT_HEADING_TOL_DEG:
        raise ValueError(f"crop {name!r} has heading {crop_heading_deg!r}, the estimate is for heading {heading_deg!r}: "
                         "a tilt is defined in the frame of one heading, estimate each heading separately")


def estimate_from_segments(segments_per_crop, heading_deg):
    """Tilt from corner coordinate end points. ``segments_per_crop``: list of (segs (N, 4), pitch_deg, fov_deg, name,
    width_px, crop_heading_deg), square crops (the height is not carried, the crop is square by construction).
    ``heading_deg``: the heading the tilt is for; a crop whose heading differs from it raises ValueError. Never raises
    for a lack of segments: the verdict is NOT_MEASURABLE. A bad pitch or field of view raises."""
    heading_deg = float(heading_deg)
    per, alln, alll, crop_id = [], [], [], []
    for k, (segs, pitch, fov, name, width, crop_heading) in enumerate(segments_per_crop):
        _check_heading(heading_deg, float(crop_heading), name)
        camera._check_pitch(pitch)
        camera.focal_px(width, fov)
        n, length, _ = _candidates(segs, width, width, fov, pitch)
        per.append(dict(name=name, pitch_deg=pitch, fov_deg=fov, n_candidates=int(len(n))))
        alln.append(n)
        alll.append(length)
        crop_id.append(np.full(len(n), k))
    if not per:
        return TiltEstimate(verdict="NOT_MEASURABLE", heading_deg=heading_deg)
    n, length, cid = np.concatenate(alln), np.concatenate(alll), np.concatenate(crop_id)
    res = TiltEstimate(verdict="NOT_MEASURABLE", n_candidates=int(len(n)), per_crop=per, heading_deg=heading_deg)
    if len(n) < config.TILT_MIN_INLIERS:
        return res
    v, inl = _ransac_v(n, length)
    if v is None or inl.sum() < config.TILT_MIN_FIT_SEGMENTS:
        return res
    res.n_inliers = int(inl.sum())
    if res.n_inliers < config.TILT_MIN_INLIERS:  # implementation note (7)
        return res
    w = length ** 2
    dp, ph = _angles(v)
    sdp, sph = _bootstrap(n[inl], w[inl])
    res.n_inliers = int(inl.sum())
    res.pitch_offset_deg, res.roll_deg = dp, ph
    res.sigma_pitch_offset_deg, res.sigma_roll_deg = sdp, sph
    for k, c in enumerate(per):
        m = inl & (cid == k)
        c["n_inliers"] = int(m.sum())
        if m.sum() >= config.TILT_MIN_INLIERS:
            a, b = _angles(_fit_v(n[m], w[m]))
            sa, sb = _bootstrap(n[m], w[m], seed=config.TILT_BOOT_SEED + 1 + k)
            c.update(delta_p_deg=a, phi_deg=b, sigma_delta_p_deg=sa, sigma_phi_deg=sb)
    ok = [c for c in per if "delta_p_deg" in c]
    agree = True
    for i in range(len(ok)):
        for j in range(i + 1, len(ok)):
            for key in ("delta_p_deg", "phi_deg"):
                tol = config.TILT_AGREE_SIGMA_MULT * math.hypot(ok[i]["sigma_" + key], ok[j]["sigma_" + key])
                if abs(ok[i][key] - ok[j][key]) > tol:
                    agree = False
    res.per_crop_agree_2sigma = agree if len(ok) >= 2 else None
    if len(ok) >= 2:
        p = {}
        for key in ("delta_p_deg", "phi_deg"):
            x = np.array([c[key] for c in ok])
            wk = 1.0 / np.array([c["sigma_" + key] for c in ok]) ** 2
            c2 = float(np.sum((x - np.sum(wk * x) / np.sum(wk)) ** 2 * wk))
            p[key] = chi2_sf(c2, len(ok) - 1)
        res.chi2_p_pitch_offset, res.chi2_p_roll = p["delta_p_deg"], p["phi_deg"]
        res.rule_pv2b_holds = bool(min(p.values()) >= config.TILT_CHI2_P_MIN)
    res.verdict = "MEASURED"
    return res


def estimate(crops, heading_deg):
    """Tilt of one panorama at ONE heading: ``crops`` is a list of (image, pitch_deg, fov_deg, name, crop_heading_deg),
    uint8 BGR or grey. A non square image raises ValueError (Google documents only the horizontal field of view, so
    the vertical geometry of a non square crop is unknown, as in ``camera.intrinsics``);
    a crop whose heading differs from ``heading_deg`` raises ValueError. The result carries ``heading_deg``."""
    heading_deg = float(heading_deg)
    prepared = []
    for img, pitch, fov, name, crop_heading in crops:
        if img.shape[0] != img.shape[1]:
            raise ValueError(f"crop {name!r} is not square: {img.shape[1]}x{img.shape[0]} (width x height)")
        _check_heading(heading_deg, float(crop_heading), name)
        prepared.append((segments(img, pitch, fov), pitch, fov, name, img.shape[1], crop_heading))
    return estimate_from_segments(prepared, heading_deg)


# ------------------------------------------------------------------------------------------- synthetic self check

def synthetic_crop_lines(pitch_deg, pitch_offset_deg, roll_deg, seed, heading_deg=0.0):
    """End points (corner coordinates) of vertical wall lines as seen in a crop at declared ``pitch_deg`` of a
    panorama whose true tilt is (``pitch_offset_deg``, ``roll_deg``), generated with ``camera.rotation`` through
    ``camera.ray_to_pixel``.
    The wall stands at ``TILT_SYNTH_DISTANCE_M`` in front of the crop's heading, the ground at the camera height."""
    size, fov = config.TILT_SYNTH_SIZE_PX, config.TILT_SYNTH_FOV_DEG
    rng = np.random.default_rng(seed)
    h = math.radians(heading_deg)
    ahead = np.array([math.sin(h), math.cos(h), 0.0])
    right = np.array([math.cos(h), -math.sin(h), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    segs, tries = [], 0
    while len(segs) < config.TILT_SYNTH_N_LINES and tries < config.TILT_SYNTH_MAX_TRIES:
        tries += 1
        x = rng.uniform(-config.TILT_SYNTH_X_RANGE_M, config.TILT_SYNTH_X_RANGE_M)
        ys = np.linspace(config.CAMERA_HEIGHT_M, config.TILT_SYNTH_Y_TOP_M, config.TILT_SYNTH_N_SAMPLES)
        pts = (config.TILT_SYNTH_DISTANCE_M * ahead + x * right)[None, :] - ys[:, None] * up[None, :]
        u, v, good = camera.ray_to_pixel(pts, size, fov, heading_deg, pitch_deg, roll_deg, pitch_offset_deg)
        inside = good & (u >= 0) & (u < size) & (v >= 0) & (v < size)
        if inside.sum() < 2:
            continue
        u, v = u[inside], v[inside]
        if math.hypot(u[-1] - u[0], v[-1] - v[0]) < config.TILT_SYNTH_MIN_EXTENT_PX:
            continue
        e = rng.normal(0.0, config.TILT_ENDPOINT_SIGMA_PX, 4)
        segs.append([u[0] + e[0], v[0] + e[1], u[-1] + e[2], v[-1] + e[3]])
    return np.array(segs)


def self_check():
    """The synthetic check: three injected tilts, three pitches, tolerance ``TILT_SELF_CHECK_TOL_DEG``.
    Returns the worst error in degrees; raises AssertionError above the tolerance."""
    size, fov = config.TILT_SYNTH_SIZE_PX, config.TILT_SYNTH_FOV_DEG
    worst = 0.0
    for dp_true, ph_true in config.TILT_SYNTH_CASES_DEG:
        ns, ls = [], []
        for i, p in enumerate(config.TILT_SYNTH_PITCHES_DEG):
            s = synthetic_crop_lines(p, dp_true, ph_true, seed=config.TILT_SYNTH_SEED + i)
            if len(s) == 0:
                continue
            r1 = _rays(s[:, 0], s[:, 1], size, size, fov, p)
            r2 = _rays(s[:, 2], s[:, 3], size, size, fov, p)
            n = np.cross(r1, r2)
            ns.append(n / np.linalg.norm(n, axis=1, keepdims=True))
            ls.append(np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]))
        n, length = np.concatenate(ns), np.concatenate(ls)
        v, inl = _ransac_v(n, length)
        dp, ph = _angles(v)
        err = max(abs(dp - dp_true), abs(ph - ph_true))
        worst = max(worst, err)
        print(f"[tilt] self-check tilt ({dp_true:+.1f}, {ph_true:+.1f}) deg: recovered ({dp:+.3f}, {ph:+.3f}), "
              f"{int(inl.sum())}/{len(n)} inliers, error {err:.3f} deg")
    if worst > config.TILT_SELF_CHECK_TOL_DEG:
        raise AssertionError(f"tilt self check FAILED: worst error {worst:.3f} deg > {config.TILT_SELF_CHECK_TOL_DEG}")
    print(f"[tilt] self-check HELD: worst error {worst:.3f} deg <= {config.TILT_SELF_CHECK_TOL_DEG}")
    return worst
