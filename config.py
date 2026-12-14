"""Configuration of module 1a (Street View image download).

A value with a public source cites it in the comment on the same line or the line above; the values
without such a comment are design decisions of module 1a or were measured during the thesis work:
  * ``Google docs`` : Street View Static API pages (Request and Response, Image Metadata, Usage and
    Billing) and the Google Maps Platform Core Services Pricing List, all accessed 2026-10-24.
  * ``measured`` : measured on real frames; the measurement is named in the comment.
  * ``Ours`` : a choice of the authors, set on the data named in the comment.

Nothing here is a secret. The API key and the data directory are read from the environment (see
``acquisition/http.py``); no machine path appears in this file.

References
----------
Cheng, B., Misra, I., Schwing, A. G., Kirillov, A., Girdhar, R., "Masked-attention Mask Transformer for
    Universal Image Segmentation", CVPR 2022.
Cordts, M., Omran, M., Ramos, S., Rehfeld, T., Enzweiler, M., Benenson, R., Franke, U., Roth, S., Schiele, B.,
    "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.
Efron, B., "Bootstrap Methods: Another Look at the Jackknife", Annals of Statistics 7(1), 1979.
Efros, A. A., Freeman, W. T., "Image Quilting for Texture Synthesis and Transfer", SIGGRAPH 2001.
Fischler, M. A., Bolles, R. C., "Random Sample Consensus: A Paradigm for Model Fitting with Applications to
    Image Analysis and Automated Cartography", Communications of the ACM 24(6), 1981.
Lowe, D. G., "Distinctive Image Features from Scale-Invariant Keypoints", International Journal of Computer
    Vision 60(2), 2004.
Grompone von Gioi, R., Jakubowicz, J., Morel, J.-M., Randall, G., "LSD: a Line Segment Detector", Image Processing
    On Line 2, 2012.
Zeiler, M. D., Fergus, R., "Visualizing and Understanding Convolutional Networks", ECCV 2014.
Szeliski, R., "Computer Vision: Algorithms and Applications", Springer, 2010 (draft equation numbers).
Tan and Zhang 2026, UrbanVGGT, arXiv:2603.22531v2.
Lieu and Guhathakurta 2025, as cited by Tan and Zhang 2026 (closed access, not consulted).
NGA.STND.0036_1.0.0_WGS84, Department of Defense World Geodetic System 1984, 2014-07-08.
Microsoft Learn, "Naming Files, Paths, and Namespaces".
Google Maps Platform, Street View Static API documentation and Core Services Pricing List.
"""

# --- Environment variable names (values are never stored here) -------------------------------
ENV_API_KEY = "OFS3_GSV_API_KEY"
ENV_DATA_DIR = "OFS3_DATA_DIR"            # self-sufficient repository
ENV_FILE_NAME = ".env.local"                        # key never in source control
ENV_CACHE_DIR = "OFS3_CACHE_DIR"          # where downloaded model weights are kept (default $XDG_CACHE_HOME/ofs3, else ~/.cache/ofs3)

# --- Model weights (resolved and verified by weights.py; none is stored in the source tree) ----
# Sources, in order: the path named by the entry's environment variable, the package folder (development checkout), the
# cache directory, the Hugging Face Hub repository below, the GitHub release below. Every source is checked against the
# SHA-256 and the size of its entry. The three values in angle brackets are placeholders until the weights are published:
# a source that still holds a placeholder is reported as "not configured" with a [FALLBACK ALERT] and is never contacted.
WEIGHTS_HF_ENDPOINT = "https://huggingface.co"
WEIGHTS_HF_REPO_ID = "TommasoAiello13/ofs3-weights"  # Hugging Face Hub model repository holding the three weight files
WEIGHTS_HF_REVISION = "d98d45722f3a61e2c3e5b3ddbd393d5a57ade30b"  # a full commit hash, so a re-upload cannot change the file
WEIGHTS_RELEASE_BASE_URL = "<GITHUB_RELEASE_BASE_URL>"   # e.g. https://github.com/<owner>/<repository>/releases/download/<tag>
WEIGHTS = {
    # Initial view decision probe (view_class): standardiser and logistic regression as plain arrays, 768 features.
    "view_probe": dict(filename="keep_probe_dino_cat.npz", size=19688, env="OFS3_VIEW_PROBE",
                       sha256="89ea3dbf32d69342f9834e07513586945333f993c19825a2c2049cd15f235c7a"),
    # Three way view rule c1 (view_class): five fold models of the same form, three classes.
    "view_c1": dict(filename="view_rule_c1_folds.npz", size=155032, env="OFS3_VIEW_C1_MODEL",
                    sha256="ec05f217bf10df1047e30c2e91e738f4617906ae10098e8dead52ad6f7b1a518"),
    # Fine tuned Mask2Former checkpoint of the central building separator (separation); the variable is the one
    # separation.CHECKPOINT_ENV names.
    "separation_checkpoint": dict(filename="separation_best.pt", size=190032851, env="OFS3_SEPARATION_CHECKPOINT",
                                  sha256="ad00b921f779df26740bb698c821f04149b0d19acd25df51a06ee3128e5ee08c"),
}

# --- Endpoints (Google docs: Request and Response, Image Metadata) ---------------------------
IMAGE_URL = "https://maps.googleapis.com/maps/api/streetview"
METADATA_URL = "https://maps.googleapis.com/maps/api/streetview/metadata"
SOURCE = "outdoor"                                  # Google docs: no PhotoSpheres

# --- ACQUISITION: request defaults and limits ----------------------------------------------
ACQUISITION = {
    "pitch": 0,
    "fov": 90,                  # Google docs: default 90, maximum 120
    "size_str": "640x640",      # Google docs: up to 640 x 640 pixels
    "metadata_radius_m": 50,    # Google docs: default 50
    "request_timeout_s": 20,    # metadata requests
    "retry_total": 5,           # free metadata retries (paid frames: MAX_ATTEMPTS). 1+2+4+8+16 = 31 s of backoff.
                                # 3 retries (7 s) let Google UNKNOWN_ERROR stop 10 of 15 street runs on one day
                                # (runs started again at once failed again 5 times of 6; started again 60 s after a
                                # failure, 2 times of 2 the run went through)
    "retry_backoff_factor": 1,  # sleep before retry n (n >= 1) = factor * 2**(n-1) (acquisition/http.py backoff_seconds;
                                # unlike urllib3 2.x Retry, the first retry also waits)
    "retry_status_forcelist": (429, 500, 502, 503, 504),  # metadata requests only
    "max_workers": 10,          # parallel metadata / download workers
}

# --- Differences from an earlier implementation: timeouts, retries, cap, cost ---
IMAGE_TIMEOUT_S = 30        # 225 of 225 requests answered at 30 s in an earlier acquisition run; the earlier implementation used 20
MAX_ATTEMPTS = 3            # total paid attempts per frame, each one counted against the cap
PAID_RETRY_STATUS_MIN = 500  # paid retry on connection errors and 5xx only; 404 and 4xx never
RETURN_ERROR_CODE = True    # Google docs: error returned instead of the grey image
IMAGE_CAP = 600             # cap of an earlier acquisition run; a guard against a runaway job, not a budget
USD_PER_IMAGE = 0.007       # Pricing List: 7,00 USD per 1.000 above 10.000 free per month; list price upper bound
FETCH_WORKERS = ACQUISITION["max_workers"]     # same bound as max_workers (10); measured 25.6 s -> 7.7 s for 80 frames on mocked latency
METADATA_WORKERS = ACQUISITION["max_workers"]  # same bound; the free metadata calls run first
LEDGER_FILE = "spend_ledger.jsonl"  # append-only JSONL beside the images
LOCK_FILE = "fetch.lock"            # one fetch per data directory, exclusive lock file
MODULE_VERSION = "1a.0.0"

# --- View parameters ---------------------------------------------------------------------------
HEADING_REFERENCES = ("true_north", "grid", "unknown")  # Google docs: heading is from true north

# Purpose profiles (written from the inventory of the callers of module 1a). A profile lists views
# RELATIVE to what the caller supplies. ``pitch_deg`` is a literal list or None (the caller passes its own);
# ``heading_offsets_deg`` is a list or None (the caller passes them). The download never computes a heading
# or a pitch from geometry.
PROFILES = {
    # One view, defaults: pitch 0, FOV 90.
    "single_view_default": {
        "heading_offsets_deg": [0.0], "pitch_deg": [0], "fov_deg": 90, "size": "640x640",
        "source": "outdoor", "radius_m": 50,
    },
    # Facade view at FOV 90, pitches chosen by the caller (admission radius 30 m).
    "facade_fov90": {
        "heading_offsets_deg": [0.0], "pitch_deg": None, "fov_deg": 90, "size": "640x640",
        "source": "outdoor", "radius_m": 30,
    },
    # Narrow-field tiles (FOV 30, 640 px, overlap 0.25). Yaw offsets and pitch rows come from a coverage
    # computation that belongs to the caller.
    "facade_fov30_tiles": {
        "heading_offsets_deg": None, "pitch_deg": None, "fov_deg": 30, "size": "640x640",
        "source": "outdoor", "radius_m": 30,
    },
}

# --- Image-quality filters ---------------------------------------------------------------------
# Thresholds of the no-imagery placeholder, night and indoor/blank filters.
FILTERS = {
    "placeholder_mean_min": 220,
    "placeholder_mean_max": 230,
    "placeholder_std_max": 5,
    "night_mean_max": 50,               # brightness threshold
    "uniform_min_std": 10,
    "uniform_share_min": 0.90,
    "uniform_std_max": 5,
    # Recalibration. measured: the 24 real "no imagery" frames purchased for this study all read
    # mean 226.84, std 5.02, modal-colour share 0.9963 inside the mask (a std limit of 5 misses them by
    # 0.02 because the frame carries the line "Sorry, we have no imagery here." at the centre). The 1049
    # real frames that are not placeholders read a modal-colour share of at most 0.36; 0.90 (the value of
    # uniform_share_min) sits inside that gap.
    "placeholder_share_min": 0.90,
}

# --- Attribution zones ------------------------------------------------------------------------
# measured, two sources, margin 2 px:
#  (1) the 24 placeholder frames, whose background is one flat grey: every pixel that differs from it by 1 grey
#      level or more, centre text excluded: logo rows 616-639, cols 0-63; copyright box rows 624-639, cols 560-639
#      (the extent follows the JPEG 16 x 16 blocks of 4:2:0 chroma);
#  (2) the 177 content-identical pairs of frames from two successive months: changed pixels span rows 623-639, cols
#      559-608 (the box is shorter in the earlier month, its ringing reaches one pixel beyond source (1)).
# Keys are (width, height); a size that was not measured raises ValueError, it is never scaled. Rows and
# columns are half-open [start, stop). The right zone covers the widest box seen ("(c) 2026 Google").
ATTRIBUTION_ZONES = {
    (640, 640): {
        "logo": (614, 640, 0, 66),          # "Google" logo, bottom left
        "copyright": (621, 640, 557, 640),  # copyright box, bottom right
    },
}
# Descriptor support of a SIFT keypoint (Lowe 2004), in multiples of keypoint.size.
# measured by perturbation (150 keypoints of one frame, everything beyond the radius inverted):
# worst relative descriptor change 0.216 at 5.0, 0.099 at 5.3, 0.087 at 6.0 and at 8.0 (plateau): 6.0 is the knee.
SIFT_SUPPORT_FACTOR = 6.0

# --- Sidecar ----------------------------------------------------------------------------------
SIDECAR_SOURCE = "outdoor"

# --- Module 1b: local geometry and street direction (geometry/) ----------------------------------------------------
# Same convention as above: every value carries its source. The values below come from an earlier street
# direction estimator, whose gates and probe geometry are kept unchanged on purpose.
WGS84_A = 6378137.0                 # NGA.STND.0036_1.0.0_WGS84 (2014-07-08), Table 3.1, semi-major axis a, metres
WGS84_INV_F = 298.257223563         # same table, 1/f, flattening factor of the Earth (defining parameter)
PROBE_AZIMUTHS = 6                  # 60 degree granularity of the ring
PROBE_RADIUS_M = 13.0               # measured median spacing within one drive 11.7 m (range 8.8-20.5)
SNAP_RADIUS_M = 10                  # radius asked of the metadata endpoint at each probe point
MAX_FIT_RESIDUAL_M = 0.30           # wider-fit spread above this refuses the estimate
MAX_CHORD_LINE_DISAGREE_DEG = 8.0   # nearest pair against the whole drive
MIN_PANOS_FOR_CONFIDENCE = 3        # with two panoramas the chord has no self-check
DRY_RUN_LIMIT = 5                   # five positions in a row with zero panoramas stop a run
PROBE_WORKERS = 7                   # one thread per probe point (centre + PROBE_AZIMUTHS); metadata is free
# Two same-drive panoramas closer than this are the same place and their chord has no direction, so
# the estimate is NO_ESTIMATE. Origin of the value: the stored rows of the earlier estimator hold panorama positions to 0.01 m (two decimals).
# This is the ONE declared change from the earlier estimator, which fitted the chord of whatever pair was nearest, however
# short; taking the next nearest panorama instead would be a new method with no source, so it is not done.
COINCIDENT_PANORAMAS_M = 0.01

# --- Module 2: semantic segmentation (segmentation/) -------------------------------------------------------------------
# Same convention as above. The reference recipe is that of an earlier segmentation adapter
# (input height 1024, PIL input, width by aspect); its tuned chain and probability aggregation are reproduced as they ran.
SEG_MODEL_ID = "facebook/mask2former-swin-small-cityscapes-semantic"  # Mask2Former Swin-S, Cityscapes semantic (Cheng et al., "Masked-attention Mask Transformer for Universal Image Segmentation", CVPR 2022); the earlier implementations use the same checkpoint
SEG_REVISION = "91281d0492f2175fc409c66a231bc2ff9c4ebaf0"           # commit of that checkpoint on the Hugging Face Hub; pinned so a re-upload cannot change the labels
SEG_INPUT_HEIGHT = 1024     # default setting: input height in px; width follows the aspect (None passes no size, so the processor default applies)
SEG_SIZE_MULTIPLE = 32      # input width rounded to a multiple of 32 (Swin patch and window grid)
SEG_PROB_GRID = 384         # mask logits interpolated to 384 x 384 before aggregation
SEG_CHAIN = {               # our tuned values; tuned on Swin-S at the processor default 384 x 384, 50 hand-labelled images
    "t": 0.80,              # building probability threshold
    "k_open": 0,            # opening kernel, 0 = disabled
    "k_close": 9,           # closing kernel (elliptical)
    "min_area_ratio": 0.008,  # components below this fraction of the image area are dropped
}
SEG_MEASURED_WITH = {"torch": "2.12.1+cu126", "transformers": "5.8.1", "opencv": "4.13.0"}  # versions under which the zero-difference checks of the documentation were run

# --- Module 0: camera model, tilt, case record (geometry/camera.py, geometry/tilt.py, record/) -------------------------
# Same convention as above. The tilt values below were taken from an earlier vertical-line tilt estimator
# (the "earlier implementation" below). Design decisions of the module 0 specification.
CAMERA_HEIGHT_M = 2.5               # * possible alternative: 2.097 m, the Paris median above the wall foot (CAMERA_HEIGHT_PARIS_M, H_WALL_FOOT_EFFECTIVE_M), recorded, not used. ASSUMPTION: "a fixed prior" of Tan and Zhang 2026 (UrbanVGGT, arXiv:2603.22531v2, s.3.4), who cite Lieu and Guhathakurta 2025 (closed access, not read), so no primary source; Google publishes no mounting height. Used wherever a physical camera height is meant: the wall distance d = F h / row (run/frames.py wall_distance_m, from run/batch.py, run/case.py, run/buildings.py), the facade extent (orthophoto/extent.py), the storey rise (run/street.py), the tilt self check (geometry/tilt.py) and the registration depth ceiling (REGISTRATION_CEILING_H_M); no longer by the row band
CAMERA_HEIGHT_PARIS_M = {"median": 2.097, "min": 1.51, "max": 2.48, "half_iqr": 0.317}  # record of H_WALL_FOOT_EFFECTIVE_M below, name kept because the README names it (no module reads it); measured above the WALL FOOT, not the road
H_WALL_FOOT_EFFECTIVE_M = 2.097     # effective wall foot constant, Paris, calibrated on yb = F h / d against IGN distances, n = 7, range 1.51 to 2.48, half IQR 0.317; corroborated by 12 accepted feet, median 1.95; 2.097 is the in sample median of the seven feet, the leave one out applies to the distance error; supersedes an earlier value h = 1.860 (detector implied median, n = 5, in sample) on protocol only, the instrument match reason of that value stays an open question; a Paris constant, recorded only: no module reads it (the pipeline uses CAMERA_HEIGHT_M), no city rule is built on it; not a camera height, Google publishes none
H_WALL_FOOT_ESTIMATES_M = {"study_38": 1.691, "study_32_n10": 1.706, "detector_n5": 1.860, "accepted_feet_n12": 1.95, "f023_n7": 2.097}  # the five estimates on record, all below 2.5
H_RUN_MIN_FEET = 5                  # WITHDRAWN: no consumer, the city rule it served is not used; kept for the record
FOV_MIN_DEG = 0.0                   # open interval (0, 180) of the pinhole model: tan(FOV/2) must be finite and positive (Szeliski 2010 draft, eq 2.60)
FOV_MAX_DEG = 180.0                 # same; the Google cap of 120 degrees stays in the acquisition module (Google docs, Request and Response)
PITCH_LIMIT_DEG = 90.0              # Google docs, Street View Static API: pitch from -90 to 90
HALF_PIXEL = 0.5                    # corner coordinates = index coordinates + 0.5 (pixel centre at i + 0.5); Szeliski 2010 draft, eq 2.59 with the principal point at W/2
CAMERA_Z_MIN = 1e-9                 # a ray with camera z at or below this is behind the image plane and is masked

# Tilt of a panorama measured on vertical lines. Values copied from the earlier implementation.
TILT_MIN_LEN_PX = 25.0              # earlier implementation
TILT_CAND_NORMAL_DEG = 8.0          # earlier implementation: a segment whose plane normal is within this of the vertical is a candidate
TILT_CAND_CANVAS_DEG = 10.0         # earlier implementation: candidate window in the image
TILT_ENDPOINT_SIGMA_PX = 0.5        # earlier implementation: end point noise of a detected segment
TILT_MIN_THR_DEG = 0.25             # earlier implementation: floor of the RANSAC angular threshold
TILT_RANSAC_ITERS = 3000            # earlier implementation; RANSAC after Fischler and Bolles 1981
TILT_BOOT = 500                     # earlier implementation: bootstrap resamples (Efron 1979)
TILT_MIN_INLIERS = 8                # earlier implementation
TILT_RANSAC_SEED = 0                # earlier implementation (default seed)
TILT_BOOT_SEED = 1                  # earlier implementation (default seed): the bootstrap of crop k uses seed 2 + k
TILT_CHI2_P_MIN = 0.01              # earlier implementation: a chi-square survival probability below this rejects the agreement
TILT_LSD_SCALE = 0.8                # OpenCV createLineSegmentDetector default; von Gioi, Jakubowicz, Morel, Randall 2012, "LSD: a Line Segment Detector", default scale S = 0.8
TILT_SELF_CHECK_TOL_DEG = 0.05      # earlier implementation
TILT_SYSTEMATIC_FLOOR_DEG = 1.0     # the tilt is not known to better than about 1 degree
TILT_THR_SIGMA_MULT = 3.0           # earlier implementation: RANSAC threshold = 3 sigma of the angle that end point noise gives a segment of length L
TILT_AGREE_SIGMA_MULT = 2.0         # earlier implementation: two crops agree when their estimates differ by at most 2 combined sigmas
TILT_PARALLEL_EPS = 1e-9            # earlier implementation: a pair of plane normals with a cross product shorter than this is parallel and skipped
TILT_RAY_Z_MIN = 1e-6               # earlier implementation: an end point ray with z at or below this is behind the image plane
TILT_LEN_EPS = 1e-12                # earlier implementation: guard against a zero vertical extent in the canvas tilt angle
TILT_HEADING_TOL_DEG = 1e-6        # two crops belong to the same heading when they differ by less than this angular distance (float noise of a sidecar value, not a physical tolerance)
TILT_MIN_FIT_SEGMENTS = 2           # two plane normals are the least a cross product (the RANSAC hypothesis) and a standard deviation need; fewer inliers give NOT_MEASURABLE instead of a NaN
# Synthetic vertical wall lines of the self check (earlier implementation).
TILT_SYNTH_SIZE_PX = 640            # earlier implementation
TILT_SYNTH_FOV_DEG = 90.0           # earlier implementation
TILT_SYNTH_DISTANCE_M = 5.0         # earlier implementation: wall distance from the camera
TILT_SYNTH_N_LINES = 20             # earlier implementation
TILT_SYNTH_X_RANGE_M = 9.0          # earlier implementation: line positions along the wall, uniform in plus and minus this
TILT_SYNTH_Y_TOP_M = -40.0          # earlier implementation: top of the sampled vertical, y down, so 40 m above the camera
TILT_SYNTH_N_SAMPLES = 4000         # earlier implementation: samples along each vertical
TILT_SYNTH_MAX_TRIES = 5000         # earlier implementation
TILT_SYNTH_MIN_EXTENT_PX = 100.0    # earlier implementation: shortest visible extent kept
TILT_SYNTH_CASES_DEG = ((1.0, 0.0), (-0.7, 0.5), (2.0, -1.0))  # earlier implementation: (pitch offset, roll) injected
TILT_SYNTH_PITCHES_DEG = (0.0, 40.0, 79.0)                      # earlier implementation
TILT_SYNTH_SEED = 10                # earlier implementation: the crop i uses seed 10 + i

# Case record (record/).
RECORD_SCHEMA_VERSION = 1           # bumped whenever a module adds a field
MODULE0_VERSION = "0.0.0"
RECORD_WINDOWS_RESERVED_NAMES = frozenset({"CON", "PRN", "AUX", "NUL"}
                                          | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)})  # Microsoft Learn, "Naming Files, Paths, and Namespaces", reserved names: a device name, with or without an extension, cannot be a file name on Windows

# Truncation (truncation/): is the top of the central building inside the frame.
# Whole blob rule: the six thresholds of an earlier implementation, Mask2Former variant, selected by
# Bayesian optimisation (7 runs x 300 calls, best VALIDATION F1 0.9057, TRAIN 0.8902) on the 4-connected largest
# component of the tuned module 2 mask (SEG_CHAIN). Copied verbatim, nothing retuned.
TRUNCATION_WHOLE = {
    "tolerance_top_edge_pixels": 1,                         # the blob touches the top when its first row is <= this
    "central_band_start_ratio": 0.1471492472580307,         # bbox centre column must lie in [start, end] x width
    "central_band_end_ratio": 0.9082592211858718,
    "min_visible_height_ratio_A": 0.012359357842319271,     # scenario A: bbox height / image height
    "significant_width_ratio_A": 0.13747272213965384,       # scenario A: bbox width / image width
    "dominant_pixel_area_B": 0.29614144181819246,           # scenario B: blob area / image area
}
# Axis top reader: in the axis zone |c - c_x| <= half (the zone width of module 3, geometry/footline.HALF), each column
# votes with the dominant class of the band_px rows directly above its highest building row (the per column top state
# of the earlier implementation, band 40 px): sky = top visible, building = no vote,
# any other class = top hidden; a column whose building reaches within frame_top_tol_px of the cap row is cut. Shares
# over the zone columns. min_share 0.5 is the top reader share of the earlier implementation (a design value, not fitted; the earlier
# sky_frac is also 0.50); occluded_share 0.35 is the earlier obstacle_frac. Before the hidden share, the earlier
# frame touch gate: when at least frame_top_column_frac of the building columns are cut, the top is not
# in frame (version 3.2 of the truncation rule).
TRUNCATION_AXIS = {
    "min_share": 0.50,          # share of zone columns: below it in building -> no building at the axis; at or above
                                # it in "top visible" -> the top is in frame
    "band_px": 40,              # rows read above each column's highest building row (earlier SceneConfig.band_px)
    "occluded_share": 0.35,     # share of zone columns with the top hidden -> OCCLUDED (earlier obstacle_frac)
    "frame_top_tol_px": 3,      # a column top within this many rows of the cap row is cut (earlier frame_top_tol_px)
    "frame_top_column_frac": 0.30,  # share of BUILDING columns cut -> not in frame (earlier frame_top_column_frac)
}
# Whole width reader (version 3.3: a frozen width rule, one
# owner in truncation): per column of the separator's central building, the top is cut within frame_top_tol_px of the
# cap row (the same value as the axis reader); framed when a sky pixel lies in the sky_adjacent_px + 1 rows above it
# (the frozen rule's window). The separator mask top sits under the module 2 building edge: over 78,263 columns of the study crops whose building
# edge has sky above, the gap is 0-4 px for 71 %, 0-8 px for 83 %, then a flat tail; the knee is 8 px. A column with
# building right above its top is walked up: to the frame top = building to the top (an upper volume, not in frame),
# ending in sky within sky_adjacent_px = the stack above is framed. Runs to the top within side_edge_cols of a mask side
# are the taller neighbour and leave the count. Not in frame when at least cut_columns_min columns are cut or run to
# the top (one column: rule (a), any cut column of the target is truncation); framed when the framed
# share of the remaining columns is at least min_share (a top share fixed earlier).
TRUNCATION_WIDTH = {
    "frame_top_tol_px": TRUNCATION_AXIS["frame_top_tol_px"],  # one value for both readers (row 3 = cut)
    "sky_adjacent_px": 8,       # rows above the top searched for sky (knee of the 78,263 column gap measure)
    "side_edge_cols": 2,        # a run to the top within this many columns of a mask side is the neighbour
    "cut_columns_min": 1,       # cut or interior run-to-top columns that make the top not in frame
    "min_share": 0.50,          # framed share of the non neighbour mask columns -> the top is in frame
}
# How the reads give the verdict. "whole" = the earlier implementation exactly (zero diff measured on 859 masks);
# "axis" = the axis top reader alone; "both" = COMPLETE only when both see the top (OCCLUDED when the axis top is
# hidden); "width" = the whole width reader alone (3.3). The default is "width" since 3.4.0, so that the
# held out set validates the route the pipeline runs; "whole" stays reachable by name.
TRUNCATION_COMBINE = "width"
TRUNCATION_COMBINE_MODES = ("whole", "axis", "both", "width")
TRUNCATION_VERSION = "3.4.0"
# Pitch rule, candidate A (truncation/pitch_rule.py): ascending rungs in degrees for the 90 degree,
# 640 px crop. 35 and 40 are read on the 91 Paris facades of the design set, no external source. Refused as a selector, see below.
TRUNCATION_PITCH_LADDER = (0.0, 35.0, 40.0)
TRUNCATION_PITCH_RULE_VERSION = "0.3.0"
# Product default: every facade takes these pitches at FOV 90 and all of them reach the composer, and
# TRUNCATION_CLIMB_PITCHES adds to them while the verdict says TRUNCATED. Rule A above is a refused option: on the 60 held out facades of the check the fixed
# pitch 35 framed 56 of 60 against 48 of 60, and the rule gained 0 views over it (the thesis). Read on
# Paris only, by one annotator, not fixed in advance as a baseline; no evidence above 80 degrees of eaves elevation.
# Pitch 0 stays because the frame bottom at 35 is minus 10 degrees: the foot is out of frame on a narrow street.
TRUNCATION_PRODUCT_PITCHES = (0.0, 35.0)
# The pitch whose truncation verdict is carried beside the tiles as a flag, never a gate on a tile already taken.
TRUNCATION_FLAG_PITCH = 35.0
# Added in order, one at a time, while the verdict at the last pitch says TRUNCATED; no lower tile is ever dropped, so on the same
# views the climb cannot lose a wall the constant frames. Frame top 84.96 and 89.96 degrees at FOV 90. Designed for canyons taller
# than Paris and measured on Paris only: on the 60 held out facades it climbed on 4, all read framed at 35 already, gain 0, cost 5
# images (the thesis). No external source for the rungs, never tested in a second city.
TRUNCATION_CLIMB_PITCHES = (40.0, 45.0)
# The verdicts at the last pitch that make the run climb (design decision, the thesis).
# OCCLUDED climbs too: a crown above the
# building top hides whether the top is in frame, so the view can be TRUNCATED or COMPLETE behind it and the run cannot tell
# which; it takes the higher rungs rather than assume the top is framed. The verdict itself does not change (OCCLUDED stays
# OCCLUDED, the route gate and the 60 facade check are untouched). Counter evidence kept in view: 0 of 6
# OCCLUDED design facades reached COMPLETE at a higher rung (one optical centre), see TRUNCATION_PITCH_OCCLUDED_ACTION below;
# that measured the verdict, not the roof pixels the orthophoto gains. Cost bounded by TRUNCATION_CLIMB_PITCHES. Ours.
TRUNCATION_CLIMB_ON = ("TRUNCATED", "OCCLUDED")
# Fixed before any view of the check existed: raising on OCCLUDED is kept if at least k of the 6
# unknown OCCLUDED facades of the design set reach COMPLETE at a higher rung with the top in frame by eye; 0 or 1 flips the default to abstain. One facade is OCCLUDED at 35 and 40 already; a grey or missing view is not observed. ASSUMPTION: k is
# ours.
TRUNCATION_PITCH_OCCLUDED_FLIP_K = 2
# Read once: 0 of the 6 reached COMPLETE at 35 or 40 through the route, so the criterion flips the default.
TRUNCATION_PITCH_OCCLUDED_ACTION = "abstain"
# Skyline crop top (run/batch.py skyline_top, the thesis). Used only when the cornice
# rule finds no cornice (crop cornice == row 0 of the window): the roof line is read from the sky above it and the rows
# above the roof are trimmed from the orthophoto. Sky comes from the segmentation already in the composition (Cityscapes
# "sky" of the main station; Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016); the colour test only admits sky seen through a crown, i.e. inside
# pixels labelled "vegetation", and only above the wall top of the column. A pixel labelled anything else is never sky.
# All values are ours: tuned by eye on earlier mosaics and on one tuning case, then held out on a bench
# of 26 Paris cases (the tuning case cut at row 319 against 320 by eye; 3 cases abstain; on the 22 other cuts the
# roof row lies 0.09 to 6.72 m above the cornice crop, never below). No external source, Paris only.
SKYLINE_TOP = {
    "v_min": 225,           # colour sky: max(B, G, R) at or above this ...
    "s_max": 20,            # ... and max - min at or below this (white or grey sky)
    "blue_v": 240,          # or blue sky: B the largest channel, max at or above this ...
    "blue_br": 30,          # ... and B - R at or above this
    "wall_run_m": 0.5,      # wall top of a column: first run of this many metres labelled building in any station
    "persist_m": 1.0,       # a column is read only when sky lies in its top this many metres
    "body_m": 3.0,          # roof row: first non sky row whose next body_m metres hold less than sky_below of sky ...
    "sky_below": 0.05,
    "s_body": 30,           # ... and whose median saturation over them is below this (wall, not crown)
    "neigh_m": 0.5,         # flat roof filter: median |row difference| to the columns within neigh_m metres ...
    "flat_m": 0.25,         # ... below flat_m metres, else the column is dropped (chimneys, branches)
    "min_cols": 0.20,       # abstain unless this share of the window columns survives
    "q": 10,                # cut at this percentile of the kept roof rows (the highest roof parts) ...
    "margin_px": 40,        # ... minus this margin, so the cut stays in the sky above the roof
}

# View rejection diagnosis (design decision: print why view_class rejects a frame). Diagnosis only: it never
# changes a decision, a tile or a product. Bands as shares of the frame height from the top, read over the central
# third of the columns. Ours, unsourced.
VIEW_REJECT_BANDS = dict(upper=(0.0, 0.35), middle=(0.33, 0.67), lower=(0.65, 1.0))
# A band is named as the cause when greying it raises the KEEP probability by at least this much (occlusion
# sensitivity, Zeiler and Fergus, "Visualizing and Understanding Convolutional Networks", ECCV 2014). A grey band is
# itself out of the training distribution, so only large lifts are read. Ours, unsourced.
VIEW_REJECT_LIFT = 0.05
# Occluder classes listed in the printout when they cover at least this share of a band (central third). Ours, unsourced.
VIEW_REJECT_MIN_SHARE = 0.02
# Occlusion height rule (design decision: low occluders no limit, the ground floor may be covered; an occluder
# reaching the top counts; an occluder covering everything cannot be the main). Read on the pitch 0 frame, central
# third, bands VIEW_REJECT_BANDS: FULL when the upper and the middle band are both occluded over VIEW_OCCLUSION_FULL,
# TALL when the upper band alone is over VIEW_OCCLUSION_TALL, LOW otherwise. Both values ours, unsourced, fixed before
# the first read.
VIEW_OCCLUSION_FULL = 0.50
VIEW_OCCLUSION_TALL = 0.30
# Three way view rule c1 (the thesis): NOT_MAIN when P(DROP) >= VIEW_C1_T_DROP,
# else SECONDARY when P(HIDDEN) >= VIEW_C1_T_HID, else MAIN; then an occlusion class FULL means NOT_MAIN. Both thresholds
# chosen by a joint search on the out of fold probabilities of 340 labelled views under a total keep loss of 0.03 and
# a false drop of 0.02, then tested once on 450 new views (drop recall 19/42, keep loss 14/390, false drop 9/390).
# Ours, not sourced.
VIEW_C1_T_DROP = 0.5513470000000004
VIEW_C1_T_HID = 0.5289779999999997
# What the run does with the c1 action: "off" (not computed), "log" (written to decisions.jsonl, nothing else changes),
# "apply" (a main station judged NOT_MAIN ends its target with status VIEW_NOT_MAIN before the FOV 30 tiles; other
# stations and SECONDARY stay logged, since the rule was tested on main views only).
VIEW_RULES = ("off", "log", "apply")
VIEW_RULE_DEFAULT = "log"

# The rule that chooses the stations of a run. "principal": the central building of the main frame decides, a design
# decision (run/principal.py); "neighbours": the order of the release, two neighbours and one move each.
# The functions of run/batch.py default to "neighbours"; the command line passes this value (``--station-rule``).
# Default "neighbours": the rule of the thesis results, at up to 32 frames per building against 56. The principal rule
# has composed 6 bought Paris buildings (README); the two rules were not compared on the same ones.
STATION_RULE = "neighbours"
STATION_RULES = ("principal", "neighbours")

# Capture date of the imagery. A product whose oldest
# composed panorama was captured more than CAPTURE_STALE_YEARS before the run gets the limit
# ``capture_older_than_<N>y``: the facade may have changed since (the case that raised it: scaffolding seen in
# 2022 imagery of one Paris facade, absent in the author's own view of it). 3 years (ours):
# chosen so that it flags the 2022 imagery of the Paris bench at a 2026 run date and not imagery of the last
# three years. The Street View Static API metadata (free, no quota) returns ``date`` as YYYY-MM or only YYYY and offers
# no way to choose a capture date or list past ones:
# https://developers.google.com/maps/documentation/streetview/metadata (read 2026-11-17).
CAPTURE_STALE_YEARS = 3

# Orthophoto switches, each True by default after the bench (release rule: "standard" stays byte identical).
# On disk: PRINCIPAL_POINT_INDEX_CENTRE, OWNER_ISLANDS_MERGE, REGISTRATION_BANDED_RANSAC, SIDE_FROM_FOV30
# and SIDE_SCALE_REFIT are True. The four
# names of orthophoto/product.py COMPOSITION_SWITCHES are written into every run record. Read at call time as
# ``config.<NAME>``, so a run or a test can flip them; each is a correctness or sampling change, not a limit.
#
# True: the principal point is (W - 1) / 2 in index coordinates for BOTH the FOV 30 renders (canvas.k_mat) and the FOV 90
# station canvases (canvas.intrinsics, rectify, station_canvas: optical axis column uc = 319.5 - x_min and horizon row v0 =
# 319.5 - y_min, kept as floats). Cause: the FOV 30 switch alone moved only one of the two frames the registration and the
# product mix, so the FOV 30 against FOV 90 offset of the same panorama grew from (0.84, 1.51) to (1.06, 2.21) px and the bench
# alignment p50 was worse on 17 of 21 cases; with both at the index centre the offset was measured at (0.15, 0.60) px
# (ours, measured).
# True on disk after the bench of 26 cases, together with
# REGISTRATION_BANDED_RANSAC (the index centre only with the band test). Bench of
# 26 cases (25 composed, the case with the far plane included): wall alignment p50 against the base, all 24 cases with a value 17 better and 7 worse,
# median -0.35 px, sign test p 0.064; same plane per station 21 cases, 14 better 7 worse, p 0.19; fixed pose FOV 30 against FOV 90
# offset on 5 cases dx ~0.65 -> 0.14 px, dy ~1.1 -> 0.4 px (ours, measured). Not statistically
# significant at 5 %; residual dy above the horizon grows with elevation.
# The provenance is in every run record: ``composition["switches"]`` (orthophoto/product.py).
PRINCIPAL_POINT_INDEX_CENTRE = True
# True: a side station that owns FOV 30 tiles is drawn from them (one canvas.render at the registered pose) instead of
# from its two FOV 90 canvas tiles; registration, labels and instances stay on the FOV 90 canvas. The case must carry
# ``tiles30_side``; a station without FOV 30 tiles keeps the FOV 90 path with a [FALLBACK ALERT]. Cause: the left building
# of one Paris case was 100 % two FOV 90 tiles, 3.0 x 9.1 product px per source px on the roof cap, against 1.1 x 4.1 from
# the FOV 30 tiles of the same station.
# Drawn as a hybrid (warp.draw_neighbour): the plane is scored on FOV 90, then a FOV 30 pixel is used where
# its tiles cover and are clear of their watermark band, FOV 90 elsewhere. True on disk after the replay
# of six Paris cases:
# where the FOV 30 tiles cover it, the neighbour's share of the central facade went from smeared to crisp by eye.
SIDE_FROM_FOV30 = True
# True: an island of one owner (a part of its cells that is not its largest connected part) goes to the owner around it
# when it holds at most OWNER_ISLANDS_MAX_M2 square metres, the ring around it is held at least OWNER_ISLANDS_ENCLOSURE by
# that one owner, that owner is valid and clear (no occluder label) on every cell of the island. Cause: a 915 cell island of
# main inside the sky of the neighbour cut the roof cap of the left building as a white wedge
# (a defect seen on one Paris case). True on disk, same decision as PRINCIPAL_POINT_INDEX_CENTRE above (no collateral
# beyond its own default assert). Bench: 25 of 25 composed with the three promoted switches.
OWNER_ISLANDS_MERGE = True
# Both ours, unsourced: sized on the 1000 non largest owner parts of the 25 composed bench products and that case (0.25 m2 holds
# its 915 cell island, 978 cells at 62.55 px/m; at most 1.5 % of any case's cells are touched by the size and
# enclosure tests before the valid and clear tests).
OWNER_ISLANDS_MAX_M2 = 0.25
OWNER_ISLANDS_ENCLOSURE = 0.9
# Half width, in metres, of the band around a station seam where the seam may leave its column and follow the path of least
# difference between the two stations (orthophoto/owner.py min_error_seams; Efros, A. A. and Freeman, W. T., "Image
# Quilting for Texture Synthesis and Transfer", SIGGRAPH 2001, section 2.1, minimum error boundary cut). Why: a homography
# onto the wall plane is exact only ON the plane; a point d metres off it (reveal, cornice, set-back storey) is shifted by
# d tan(theta) in each station, and at a seam the two stations see it at opposite angles, so their images break by
# 2 d tan(theta). On the plane (a pier between window bays) d = 0 and the two stations agree; the cut lets the seam reach
# the nearest pier. Half a bay is the farthest it needs to go: 1.5 m is half the median bay of twelve Paris
# cases (2.95 m, autocorrelation of the column gradient). Ours, measured.
# No cell moves farther than this from the column where the most frontal station owns it.
SEAM_CUT_HALF_M = 1.5
# True: the guided RANSAC (register.register_guided -> register.ransac_abc) only scores hypotheses whose scale a and shift b
# lie inside the guided band the search already computed (register.guided_band, register.depth_band). Cause: on one
# bench case the guided box widens with |x| (register.py register_guided, scale tolerance), so pairs of a far plane (b 11.5 px,
# outside the band b 55.8 to 2056.1 px) fall inside it and tie with the wall (53 against 57 inliers); ransac_abc kept the
# largest consensus with no band test, plane_of then rejected the winner and the wall was never offered (wall passes 40 of 40
# RANSAC seeds with PRINCIPAL_POINT_INDEX_CENTRE off, 19 of 40 on; with the band test 10 of 10 on both, d 16.46 to 16.59 m).
# Numbers ours, measured on that case. It cures this class only (a plane outside the band).
# True on disk, only together with PRINCIPAL_POINT_INDEX_CENTRE.
# Bench of 26 cases: 25 of 25 composed (that case included, grade PB, wall p50 4.03 px on n 49); banded alone is byte equal to the base
# on 24 of 25 cases; the wall of that case is a race of the RANSAC seed (7 of 10 seeds at 18.4 m, 3 of 10 at 7.7 m).
REGISTRATION_BANDED_RANSAC = True
# Depth ceiling of the registration (run/case.py foot_ceiling, orthophoto/register.py R1c). When the wall foot
# lies BELOW the bottom row of the main pitch 0 FOV 90 frame, the wall is nearer than d_phys = F h / r_bottom (pinhole,
# d = f h / row, the camera height law of run/frames.py wall_distance_m), F = 320 px, r_bottom = 319.5 px below the
# horizon. h = CAMERA_HEIGHT_M (2.5 m, an assumption with no primary source, see its line): above every measured Paris
# effective height over the wall foot (H_WALL_FOOT_EFFECTIVE_M, n = 7, max 2.48 m; estimates 1.69 to 2.10 m).
# The tiles are not levelled, and 7 heights do not bound a new case, so the shipped ceiling is d_max = DEPTH_BOUND_K *
# d_phys (orthophoto/register.py, the factor the module already allows a depth read from the foot): 6.26 m. It rejects
# fits locked onto far planes (the measured case: 26.6 m), not the choice between near ones.
# It fires only when the footline refused with no_ground_contact, no central column has the building on ground, and,
# leaving out the columns whose bottom is a person or a vehicle (REGISTRATION_CEILING_SKIP), the building reaches the
# frame bottom in at least REGISTRATION_CEILING_SHARE of the columns left, which are themselves at least that share of
# the window (ours: a majority, twice). Measured on every case with records (12 frontal cases, 25
# validation caches): it fires on one case only; the largest share where it does not fire is 0.097.
REGISTRATION_CEILING_SHARE = 0.5
REGISTRATION_CEILING_H_M = CAMERA_HEIGHT_M
REGISTRATION_CEILING_SKIP = ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")
# Seconds the map server of a run (live_map/daemon.py) keeps serving after the run has ended and no HTTP request has come; a
# page run started from the map counts as a request. The server outlives the run so the page can still be read and the
# Run button used; this is how long an unused one stays. Chosen by the project (30 min).
LIVE_MAP_IDLE_STOP_S = 1800

# The three numbers the street command walks with, kept here so the map server can read them without
# importing run/street.py (which imports the pipeline, cv2 and the model code: about 725 MB more private memory per
# server). run/street.py and run/select.py read them under their old names (street.STEP_M, select.SNAP_M,
# select.WALK_FALLBACK_M), so every existing reference keeps working.
# Spacing of the network of points of run/street.py: half the median panorama spacing of the stored streets (about 10 m,
# the median named beside run/walk.py LATTICE_M), so no panorama of the pass falls between two points. Ours
STREET_STEP_M = 5.0
# Radius of each query of the walk of run/select.py, as in the dataset survey
STREET_SNAP_M = 4
# Second radius of a walk point, queried only when the STREET_SNAP_M answer is ZERO_RESULTS. Ours: measured on one
# Paris case, where radius 4 returned ZERO_RESULTS at a point 1.4 m from a car panorama and radius 10 returned it.
# A point that answers at STREET_SNAP_M keeps that answer, so a walk with no empty point is unchanged.
STREET_WALK_FALLBACK_M = 10
# True: after the registration, the scale of each direct side station is checked on the image and refitted when the
# image asks for it (warp.scale_refit). Cause: a guided fit with few inliers on one row block leaves the scale a free
# against the row shift c, because d_y = (a - a_true) Y + (c - c_true) is near zero on that block; on the studied case
# the side was 6.0 % short on both axes (d_x = -0.3 + 0.0601 X, d_y = +52.4 + 0.0604 Y px), which doubled a window
# and broke the string courses at the seam. The refit keeps the similarity of register (one scale, two shifts): no
# shear and no second scale, so a vertical stays vertical and a horizontal stays horizontal.
# Internal measurement on one stored case, not distributed. Ours.
SIDE_SCALE_REFIT = True
# The gate of the refit, every value ours. A side is refitted only when the displacement field against the main station
# holds at least REFIT_MIN_BLOCKS matched blocks spanning at least REFIT_MIN_SPAN_PX in X and in Y; the one scale fitted
# on both axes together differs from the registered one by REFIT_MIN_SCALE to REFIT_MAX_SCALE; and the field measured
# again on the redrawn side, on the blocks matched both times, shows that the redraw did what the fit predicted
# (warp.scale_refit: the median got shorter, at least REFIT_MIN_BLOCKS blocks were promised a gain above the resolution
# of the field and landed on their predicted residual, and neither axis grew by more than that resolution). Any test
# failed: the registered pose stays, the record says which test, and a [FALLBACK ALERT] names the side.
# REFIT_AXES_TOL is not a test: it only sets the recorded flag ``axes_differ`` (columns and rows fitted alone ask for
# scales further apart than this).
REFIT_MIN_BLOCKS = 30
REFIT_MIN_SPAN_PX = 300.0
REFIT_AXES_TOL = 0.015
REFIT_MIN_SCALE = 0.02
REFIT_MAX_SCALE = 0.15
