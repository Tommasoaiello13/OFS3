"""Central building separator (``separation``): from one Street View frame, the building instances and the central one.

Method: the building mask of module 2 is cut into building instances by a Mask2Former instance model fine tuned on our
façade labels; the instance in the middle of the frame is the answer, unless the instances leave the middle unexplained,
in which case the frame is not cut at all.

* Building mask: an argument. It is the mask of ``segmentation`` (module 2), the tuned chain on the building probability
  at the processor default, every component at or above the area floor kept; the caller computes it
  (``pipeline.building_mask``) and this module never imports ``segmentation``, so the two stay separate elements the
  pipeline calls in turn.
* Instances: Mask2Former with a Swin-Tiny backbone, the COCO instance configuration of the authors' release (the two
  base configuration files are shipped in ``artefacts/`` and checked by SHA-256), its weights replaced by our fine tuned
  checkpoint (``CHECKPOINT_SHA256``) with a strict load: every tensor of the network comes from the checkpoint, none from
  the COCO weights, which are never read. Inference on the frame at its own size, normalised with the shipped mean and
  standard deviation. Each query gets the score ``p(building) x mean sigmoid inside its binary mask`` (the mask is the
  bilinearly upsampled mask logit above 0); queries scoring at least ``KEEP_THRESHOLD`` with a non-empty binary mask
  are kept.
* Decode: the kept instances scoring at least ``DECODE_THRESHOLD`` are painted worst first, so a pixel claimed by two
  instances goes to the better one; label 1 is the best score.
* Silence rule: in the central band (image columns ``BAND``, the 32 columns around the middle of a 640 px frame), if the
  instances cover less than ``SILENCE_SHARE`` of the building mask pixels, the separator is silent and the answer is the
  whole building mask (no cut). An empty band is silent.
* Central instance: the instance owning most building mask pixels of the central band; a tie goes to the better score.

All four thresholds are our own choices, fixed on the design set before the held out read; the measured results are
given in the accompanying documentation.

Sources: Mask2Former (Cheng et al. 2022) is the instance model with its mask and class heads; the mask classification
formulation and the score follow Cheng, Schwing and Kirillov (2021); the backbone is the Swin Transformer (Liu et al.
2021); the base configuration's dataset is COCO (Lin et al. 2014). Base configuration: Hugging Face
``facebook/mask2former-swin-tiny-coco-instance`` at commit 22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6, whose model card declares ``license: other`` with no licence text;
the authors' code repository is MIT. The licence of the COCO weights the fine tuning started from is therefore not
stated, and commercial use of the checkpoint is not established.

What it never does: train or refit, read the COCO weights, fall back to another checkpoint, use the camera pitch, or
record provenance (the caller stores ``Separation.checkpoint_sha256`` beside its outputs). A checkpoint that is not the
tested file is refused; there is no default checkpoint path in the code: the argument or the environment variable
``CHECKPOINT_ENV`` name it, else ``weights.resolve`` looks in the cache directory and then downloads the registered file
from the Hugging Face Hub or the GitHub release (SHA-256 checked, every fallback printed as an alert; the network is
reached only there). Without CUDA it runs on the CPU and says so; on the CPU k is not guaranteed to match the
GPU on new frames (measured on stored frames).

The only module state is the cache of loaded models (``_cache``), cleared by ``release``. torch and transformers are
imported inside the functions that need them, so importing the package needs neither.

References
  Cheng, B., Misra, I., Schwing, A. G., Kirillov, A. and Girdhar, R. (2022), "Masked-attention Mask Transformer for
    Universal Image Segmentation", CVPR 2022 (arXiv 2112.01527).
  Cheng, B., Schwing, A. G. and Kirillov, A. (2021), "Per-Pixel Classification is Not All You Need for Semantic
    Segmentation", NeurIPS 2021 (arXiv 2107.06278).
  Liu, Z. et al. (2021), "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021
    (arXiv 2103.14030).
  Lin, T.-Y. et al. (2014), "Microsoft COCO: Common Objects in Context", ECCV 2014.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import config, weights

ARTEFACTS = Path(__file__).resolve().parent / "artefacts"
BASE_FILES = {"config.json": "86e17340334de554d19f0ed176ca97ada069b72a40dfc880db6d07043e9a56ec",          # authors' COCO instance configuration, Swin-T
              "preprocessor_config.json": "e2ee60db2b38023f11dbbf473cdcb5da600c9ed7ba8c2c2b7de99be59b52ae3b"}  # its image mean and standard deviation (SHA-256)
CHECKPOINT_ENV = "OFS3_SEPARATION_CHECKPOINT"
CHECKPOINT_SHA256 = config.WEIGHTS["separation_checkpoint"]["sha256"]   # the fine tuned weights whose design and held out reads are reported
# Legacy identity tag of the frame cache only (run/frames.py stores it in every cached frame). It is not an integrity check;
# keeping it leaves the cached frames of earlier runs valid. Integrity is CHECKPOINT_SHA256.
CHECKPOINT_MD5 = "2e44ea729b588fc608cb041b1cc3ccf9"
KEEP_THRESHOLD = 0.05      # lowest score kept as a raw instance
DECODE_THRESHOLD = 0.95    # score an instance needs to be painted in the label map
BAND = (304, 336)          # central band, image columns 304..335 of a 640 px frame
SILENCE_SHARE = 0.5        # silent when the instances cover less than this share of the band's building pixels
MEASURED_WITH = dict(torch="2.12.1+cu126", transformers="5.8.1", numpy="2.2.6")

_cache = {}


@dataclass(frozen=True, eq=False)
class Separation:
    """One frame's answer. ``central`` is the whole building mask when ``silent``, else the central instance."""
    building_mask: np.ndarray   # bool (H, W)
    scores: np.ndarray          # float32 (n,), raw instances kept at KEEP_THRESHOLD
    masks: np.ndarray           # bool (n, H, W)
    labels: np.ndarray          # int32 (H, W), 0 = none, 1 = best score, decoded at DECODE_THRESHOLD
    k: int
    silent: bool
    arm: str                    # "no cut" when silent, else "instance cut" (set in ``decide``)
    central: np.ndarray         # bool (H, W)
    central_label: int          # 0 when no instance reaches the band; when silent it still names the band's instance,
                                # while ``central`` is the whole mask (the whole-mask answer, kept for comparison)
    checkpoint_sha256: str = CHECKPOINT_SHA256


_sha256 = weights.sha256_of


def check_artefact(path, expected_sha256):
    got = _sha256(path)
    if got != expected_sha256:
        raise ValueError("%s has sha256 %s, expected %s: not the shipped artefact" % (path, got, expected_sha256))


def checkpoint_path(path=None, offline=False):
    """The checkpoint path: the argument, else the environment variable ``CHECKPOINT_ENV`` (returned as given, to be
    checked by ``check_checkpoint``), else the verified file from ``weights.resolve("separation_checkpoint")`` (cache,
    Hugging Face Hub, GitHub release; each fallback prints an alert). Raises ``weights.WeightsUnavailable`` (a
    ``ValueError`` naming ``CHECKPOINT_ENV``) when no source has it; ``offline`` forbids the network sources."""
    path = path or os.environ.get(CHECKPOINT_ENV)
    if path:
        return path
    return str(weights.resolve("separation_checkpoint", offline=offline))


def check_checkpoint(path, expected_sha256=CHECKPOINT_SHA256):
    got = _sha256(path)
    if got != expected_sha256:
        raise ValueError("checkpoint %s has sha256 %s, expected %s: not the tested checkpoint" % (path, got, expected_sha256))


def normalisation():
    """(mean, std) of the shipped preprocessor configuration, three values each."""
    p = ARTEFACTS / "preprocessor_config.json"
    check_artefact(str(p), BASE_FILES[p.name])
    with open(p, "r", encoding="utf-8") as fh:
        pp = json.load(fh)
    return np.asarray(pp["image_mean"], np.float32), np.asarray(pp["image_std"], np.float32)


def load(checkpoint=None, device=None):
    """Load the instance model once per (checkpoint, device), on ``device`` (``None``: cuda when available, else the cpu
    with a printed alert; a device given explicitly prints nothing here). The building mask must come from module 2 on
    the same device: on another device the masks change (``pipeline.load`` puts both on one device)."""
    path = checkpoint_path(checkpoint)
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            print("[FALLBACK ALERT] separation.load: CUDA not available, running on the CPU (on an earlier "
                  "separator k and silent matched the GPU on 80 frames, scores differed by up to 0.0039 and label maps "
                  "by up to 39 px; about 8 s per frame)", flush=True)
    d = torch.device(device)
    device = "cuda:0" if d.type == "cuda" and d.index is None else str(d)
    key = (os.path.abspath(path), device)
    if key in _cache:
        return _cache[key]
    for name, sha in BASE_FILES.items():
        check_artefact(str(ARTEFACTS / name), sha)
    check_checkpoint(path)
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

    cfg = Mask2FormerConfig.from_pretrained(str(ARTEFACTS), id2label={0: "building"}, label2id={"building": 0})
    net = Mask2FormerForUniversalSegmentation(cfg)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    mean, std = normalisation()
    _cache[key] = {"instances": net.to(device).eval(),
                   "mean": torch.from_numpy(mean).view(3, 1, 1), "std": torch.from_numpy(std).view(3, 1, 1),
                   "device": device}
    return _cache[key]


def release():
    """Drop every cached model."""
    _cache.clear()


def predict_instances(image_rgb, models):
    """Raw instances: (scores float32 (n,), masks bool (n, H, W)), every query scoring at least ``KEEP_THRESHOLD``
    whose binary mask is not empty."""
    import torch
    import torch.nn.functional as Fn
    rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    with torch.no_grad():
        img = (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0 - models["mean"]) / models["std"]
        out = models["instances"](pixel_values=img[None].to(models["device"]))
        cls = Fn.softmax(out.class_queries_logits[0].float(), dim=-1)[:, 0]
        ml = Fn.interpolate(out.masks_queries_logits.float(), size=img.shape[1:], mode="bilinear", align_corners=False)[0]
        binm = ml > 0
        mscore = (ml.sigmoid() * binm).flatten(1).sum(1) / (binm.flatten(1).sum(1) + 1e-6)
        score = cls * mscore
        keep = (score >= KEEP_THRESHOLD - 1e-9) & (binm.flatten(1).sum(1) > 0)
        return score[keep].cpu().numpy().astype(np.float32), binm[keep].cpu().numpy()


def label_map(scores, masks, shape, threshold=DECODE_THRESHOLD):
    """int32 label map (0 = none, 1 = best score) of the instances scoring at least ``threshold``; returns (map, k)."""
    scores = np.asarray(scores)
    k = int((scores >= threshold - 1e-9).sum())
    lab = np.zeros(shape, np.int32)
    order = np.argsort(-scores.astype(np.float64), kind="stable")[:k]
    for rank in range(k - 1, -1, -1):          # worst first, so the better instance owns a shared pixel
        lab[np.asarray(masks[order[rank]], bool)] = rank + 1
    return lab, k


def silent(labels, building):
    """True when the instances cover less than ``SILENCE_SHARE`` of the building pixels of the central band."""
    band = building[:, BAND[0]:BAND[1]]
    if not band.any():
        return True
    return float(((labels[:, BAND[0]:BAND[1]] > 0) & band).sum()) / float(band.sum()) < SILENCE_SHARE


def central_instance(labels, k, building):
    """Label (1..k) of the instance owning most building pixels of the central band; 0 when none reaches it."""
    if k == 0:
        return 0
    band = labels[:, BAND[0]:BAND[1]][building[:, BAND[0]:BAND[1]]]
    band = band[band > 0]
    if band.size == 0:
        return 0
    return int(np.argmax(np.bincount(band, minlength=k + 1)[1:]) + 1)


def decide(scores, masks, building):
    """The decision from raw instances and a bool building mask: a ``Separation``."""
    building = np.asarray(building, bool)
    lab, k = label_map(scores, masks, building.shape)
    sil = silent(lab, building)
    j = central_instance(lab, k, building)
    central = building.copy() if sil else (lab == j)
    return Separation(building, np.asarray(scores, np.float32), np.asarray(masks, bool), lab, k, sil,
                      "no cut" if sil else "instance cut", central, j)


def separate(image_rgb, building, models):
    """Run the separator on one HxWx3 uint8 RGB frame and its module 2 building mask (bool (H, W), computed on the same
    device); returns a ``Separation``."""
    rgb = np.asarray(image_rgb, np.uint8)
    bm = np.asarray(building, bool)
    if bm.shape != rgb.shape[:2]:
        raise ValueError("building mask shape %s does not match the frame %s" % (bm.shape, rgb.shape[:2]))
    if not bm.any():
        print("[FALLBACK ALERT] separation: the building mask is empty; the band is empty, so the frame is silent",
              flush=True)
    sc, mk = predict_instances(rgb, models)
    return decide(sc, mk, bm)
