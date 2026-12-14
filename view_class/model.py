"""Initial view decision (``view_class``): is one Street View frame usable as it is (KEEP), from the image alone.

Method: a frozen self supervised image encoder and a linear probe, the evaluation protocol of the encoder's paper.

* Encoder: DINOv2 ViT-S/14 (``facebook/dinov2-small``, pinned revision), the image processor defaults of the model card
  (resize, centre crop 224, ImageNet normalisation). Oquab et al., "DINOv2: Learning Robust Visual Features without
  Supervision", TMLR 2024 (arXiv 2304.07193); code and weights Apache 2.0.
* Features: the CLS token after the final layer norm (384) followed by the mean of the patch tokens (384), 768 values,
  float32. The concatenation is the linear evaluation input of Oquab et al., appendix B.3.
* Probe: a standardised logistic regression (scikit-learn ``LogisticRegressionCV``, balanced classes, C chosen by a
  5-fold inner cross validation on average precision), fitted once on the training views only. The fitted parameters
  (standardiser mean and scale, coefficients, intercept) are stored as plain arrays in ``keep_probe_dino_cat.npz`` and
  evaluated here with numpy, so neither scikit-learn nor a pickle is needed at run time. The file is found and verified
  by ``weights.resolve`` (SHA-256); it is never refit here.
* Decision: KEEP when the probe probability is at least ``KEEP_THRESHOLD``, the lowest training cross validation
  threshold whose pooled precision is at least 0.95 (operating point chosen before any held out read).

Measured precision and recall, with their intervals, and every alternative compared are in the thesis.

What it never does: emit a three way action (RETRY for an occluded facade foot, MOVE for a view that needs another
camera position): it answers KEEP or not KEEP only, and a not KEEP view may be either. It never refits the probe,
never falls back to another checkpoint or another probe, reaches the network only through ``weights.resolve`` (to fetch
the verified probe or c1 file) and through the Hugging Face loader of the pinned encoder (first-use download), never
when ``offline=True``, and never reads or writes provenance (the caller stores ``ViewDecision`` beside its outputs).

The only module state is the cache of loaded encoders and probes (``_cache``), cleared by ``release``. torch,
transformers and PIL are imported inside the functions that need them, so importing the package needs none of them.

References
  Oquab, M. et al., "DINOv2: Learning Robust Visual Features without Supervision", Transactions on Machine Learning
  Research, 2024 (arXiv 2304.07193).
"""
import os
from dataclasses import dataclass

import numpy as np

from .. import config, weights

ENCODER_ID = "facebook/dinov2-small"
ENCODER_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"   # Hugging Face Hub commit; pinned so a re-upload cannot move the features
PROBE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artefacts", "keep_probe_dino_cat.npz")   # package folder lookup
PROBE_SHA256 = config.WEIGHTS["view_probe"]["sha256"]           # the parameters of the probe whose held out TEST read is reported in the thesis
KEEP_THRESHOLD = 0.789984                                        # training CV operating point at precision >= 0.95
FEATURE_DIM = 768                                                # 384 CLS + 384 mean patch
MEASURED_WITH = dict(scikit_learn="1.8.0", joblib="1.5.3", torch="2.12.1", transformers="5.8.1", numpy="2.2.6")

_cache = {}


@dataclass(frozen=True)
class ViewDecision:
    """One frame's answer and everything a provenance record needs."""
    keep: bool
    probability: float
    threshold: float
    encoder_id: str
    encoder_revision: str
    probe_sha256: str


class _Logistic:
    """A fitted ``StandardScaler`` followed by a logistic regression, evaluated with numpy. ``predict_proba`` follows the
    scikit-learn operation order: the input keeps its dtype (float32 probe features, float64 c1 features), the standardiser
    constants are cast to it, then the product with the float64 coefficients. Two classes use the logistic function of the
    single score, more use the softmax of the scores."""

    def __init__(self, mean, scale, coef, intercept, classes):
        self.mean, self.scale, self.coef, self.intercept = mean, scale, coef, intercept
        self.classes_ = np.asarray(classes)
        if coef.ndim != 2 or coef.shape[1] != FEATURE_DIM or mean.shape != (FEATURE_DIM,) or scale.shape != mean.shape:
            raise ValueError("expected %d features, got coef %s, mean %s" % (FEATURE_DIM, coef.shape, mean.shape))
        if (len(self.classes_) == 2 and coef.shape[0] != 1) or (len(self.classes_) > 2 and coef.shape[0] != len(self.classes_)):
            raise ValueError("%d classes with %d coefficient rows" % (len(self.classes_), coef.shape[0]))

    def predict_proba(self, features):
        x = np.asarray(features)
        x = x if x.dtype in (np.float32, np.float64) else x.astype(np.float64)
        x = (x - self.mean.astype(x.dtype)) / self.scale.astype(x.dtype)
        z = x @ self.coef.T + self.intercept
        if len(self.classes_) == 2:
            p1 = np.exp(-np.logaddexp(0.0, -z[:, 0]))
            return np.stack([1.0 - p1, p1], axis=1)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


def _read_npz(path, names):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in names}


def load_probe(path=None, expected_sha256=PROBE_SHA256, offline=False):
    """Load the fitted probe once. ``path=None``: the verified file from ``weights.resolve("view_probe")``. A given path
    must have ``expected_sha256`` or ``ValueError`` is raised (not the tested artefact). Returns an object with
    ``predict_proba``."""
    if path is None:
        path = weights.resolve("view_probe", package_file=PROBE_FILE, offline=offline)
    else:
        weights.verify(path, expected_sha256, "probe")
    key = ("probe", str(path), expected_sha256)
    if key in _cache:
        return _cache[key]
    a = _read_npz(path, ("mean", "scale", "coef", "intercept", "classes"))
    probe = _Logistic(a["mean"], a["scale"], a["coef"], a["intercept"], a["classes"])
    _cache[key] = probe
    return probe


def _set_offline():
    """Set the Hub offline flags for this process. They act only if ``transformers`` is not imported yet (they are read
    at import) and they stay set; the guard that always holds is ``local_files_only=True`` in ``load_encoder``."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def load_encoder(model_id=ENCODER_ID, revision=ENCODER_REVISION, device=None, offline=False):
    """Load the image processor and the encoder once per (model id, revision, device); return (processor, model, device).

    ``offline=True`` forbids any network access (a checkpoint missing from the local cache raises). ``device=None``
    picks cuda when available, else cpu.
    """
    if offline:
        _set_offline()
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.device(device)
    device = "cuda:0" if d.type == "cuda" and d.index is None else str(d)   # one cache entry per physical device
    key = ("encoder", model_id, revision, device)
    if key in _cache:
        return _cache[key]
    from transformers import AutoImageProcessor, AutoModel
    extra = {"local_files_only": True} if offline else {}
    if not offline:
        from ..acquisition import http
        http.install_hub_trust_store()   # the Hub download verifies TLS against the operating system store
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, **extra)
    model = AutoModel.from_pretrained(model_id, revision=revision, **extra).to(device).eval()
    _cache[key] = (processor, model, device)
    return _cache[key]


def release():
    """Drop every cached encoder and probe."""
    _cache.clear()


def features_from_hidden(last_hidden_state):
    """(b, 1 + patches, 384) array of the encoder's last hidden state -> (b, 768) float32: CLS first, then patch mean."""
    h = np.asarray(last_hidden_state, dtype=np.float32)
    if h.ndim != 3 or h.shape[1] < 2:
        raise ValueError("expected (batch, 1 + patches, width), got %s" % (h.shape,))
    return np.hstack([h[:, 0], h[:, 1:].mean(axis=1)]).astype(np.float32)


def embed(images, device=None, offline=False, batch=32):
    """PIL images (any size, converted to RGB) -> (n, 768) float32 features of the pinned encoder, ``batch`` at a time
    (32, the batch of the measured run)."""
    images = list(images)
    if not images:
        raise ValueError("no images to embed")
    import torch
    processor, model, device = load_encoder(device=device, offline=offline)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            chunk = [im.convert("RGB") for im in images[i:i + batch]]
            x = processor(images=chunk, return_tensors="pt")["pixel_values"].to(device)
            out.append(features_from_hidden(model(pixel_values=x).last_hidden_state.float().cpu().numpy()))
    return np.concatenate(out)


def probability(features, probe=None, offline=False):
    """(n, 768) features -> (n,) KEEP probability of the shipped probe. ``offline`` is passed to ``weights.resolve``."""
    f = np.asarray(features, dtype=np.float32)
    if f.ndim != 2 or f.shape[1] != FEATURE_DIM:
        raise ValueError("expected (n, %d) features, got %s" % (FEATURE_DIM, f.shape))
    probe = load_probe(offline=offline) if probe is None else probe
    return probe.predict_proba(f)[:, 1]


def decide_features(features, probe=None, offline=False):
    """(n, 768) features -> list of ``ViewDecision``."""
    p = probability(features, probe, offline)
    return [ViewDecision(bool(v >= KEEP_THRESHOLD), float(v), KEEP_THRESHOLD, ENCODER_ID, ENCODER_REVISION, PROBE_SHA256)
            for v in p]


def decide(images, device=None, offline=False):
    """PIL images -> list of ``ViewDecision``: KEEP when the probe probability is at least ``KEEP_THRESHOLD``."""
    return decide_features(embed(images, device=device, offline=offline), offline=offline)


# Three way view rule c1 (the thesis). The same 768 features as the probe; five
# standardised multinomial logistic regressions (balanced classes, one per outer fold of a grouped 5-fold cross
# validation on 866 labelled views), whose mean ``predict_proba`` over the classes DROP, HIDDEN, KEEP is thresholded.
# The parameters are fitted on Street View frames, stored as plain arrays (one stacked array per quantity, fold first) and
# found and verified by ``weights.resolve`` (SHA-256); they are never refit here.
C1_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artefacts", "view_rule_c1_folds.npz")   # package folder lookup
C1_SHA256 = config.WEIGHTS["view_c1"]["sha256"]
C1_CLASSES = ("DROP", "HIDDEN", "KEEP")


@dataclass(frozen=True)
class ViewAction:
    """One frame's c1 action (MAIN, SECONDARY or NOT_MAIN) with what a provenance record needs."""
    action: str
    p_drop: float
    p_hidden: float
    p_keep: float
    occlusion: str
    full_override: bool
    t_drop: float
    t_hid: float
    model_sha256: str


def load_c1(path=None, expected_sha256=C1_SHA256, offline=False):
    """Load the five fold c1 models once. ``path=None``: the verified file from ``weights.resolve("view_c1")``. A given
    path must have ``expected_sha256`` or ``ValueError`` is raised (not the tested artefact), and a model's classes must be
    ``C1_CLASSES`` in that order."""
    if path is None:
        path = weights.resolve("view_c1", package_file=C1_FILE, offline=offline)
    else:
        weights.verify(path, expected_sha256, "c1 model")
    key = ("c1", str(path), expected_sha256)
    if key in _cache:
        return _cache[key]
    a = _read_npz(path, ("mean", "scale", "coef", "intercept", "classes"))
    if tuple(str(c) for c in a["classes"]) != C1_CLASSES:
        raise ValueError("c1 model classes %s, expected %s" % (list(a["classes"]), C1_CLASSES))
    models = [_Logistic(a["mean"][i], a["scale"][i], a["coef"][i], a["intercept"][i], a["classes"])
              for i in range(len(a["mean"]))]
    _cache[key] = models
    return models


def c1_proba(features, models=None):
    """(n, 768) features -> (n, 3) mean ``predict_proba`` of the five fold models, columns ``C1_CLASSES``."""
    f = np.asarray(features, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] != FEATURE_DIM:
        raise ValueError("expected (n, %d) features, got %s" % (FEATURE_DIM, f.shape))
    models = load_c1() if models is None else models
    return np.mean([m.predict_proba(f) for m in models], axis=0)


def c1_decide(features, occlusion, t_drop=None, t_hid=None, models=None):
    """(n, 768) features and n occlusion classes (LOW, TALL, FULL) -> list of ``ViewAction``.

    NOT_MAIN when P(DROP) >= t_drop, else SECONDARY when P(HIDDEN) >= t_hid, else MAIN; then FULL means NOT_MAIN.
    Thresholds default to ``config.VIEW_C1_T_DROP`` and ``config.VIEW_C1_T_HID``."""
    from .. import config
    t_drop = config.VIEW_C1_T_DROP if t_drop is None else t_drop
    t_hid = config.VIEW_C1_T_HID if t_hid is None else t_hid
    occlusion = list(occlusion)
    p = c1_proba(features, models)
    if len(occlusion) != len(p):
        raise ValueError("%d occlusion classes for %d frames" % (len(occlusion), len(p)))
    out = []
    for (pd, ph, pk), occ in zip(p, occlusion):
        action = "NOT_MAIN" if pd >= t_drop else ("SECONDARY" if ph >= t_hid else "MAIN")
        full = occ == "FULL"
        out.append(ViewAction("NOT_MAIN" if full else action, float(pd), float(ph), float(pk), occ,
                              bool(full and action != "NOT_MAIN"), float(t_drop), float(t_hid), C1_SHA256))
    return out
