"""Pipeline: the one place that calls the modules in turn. Each module stays a separate element and never loads another.

What it holds: ``run_frame`` (one frame through module 2, ``segmentation``, the building mask, then the central
building separator, ``separation``, the fine-tuned checkpoint with the silence rule); ``verdict_frame`` (the truncation
verdict of that answer); ``facade_views`` (the pitches of one facade with the truncation flag) and ``walk_pitch`` (the
refused pitch rule, kept for its tests); ``street_view_source`` (the views through module 1a); ``compose_case`` (the
facade orthophoto). The batch run (``run/``) uses ``load``, ``run_frame`` and ``compose_case`` from
here, but chooses its pitches itself and reads the verdict on the label map it already holds (``run/frames.py``): it
goes through neither ``facade_views`` nor ``verdict_frame``. Any new ordering or reaction to a module's answer is added
here, never inside the modules.

Rule kept from the separator's measurements: module 2 and the instance model run on ONE device. On another device the
building mask and the label map edges change (measured on stored frames), so ``load`` resolves the device once and
passes it to both.

torch and transformers are imported by the modules inside their loaders, so importing this file needs neither.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config, segmentation, separation, truncation


def resolve_device(device=None):
    """The device for every model of the run: ``device`` when given, else cuda when available, else the cpu. Any
    device that is not cuda prints the alert, whether chosen or fallen back to."""
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda"):
        return device
    print("[FALLBACK ALERT] pipeline: CUDA not available, every model runs on the CPU (about 8 s per frame; on new "
          "frames the separator's k is not guaranteed to match the GPU, the thesis)",
          flush=True)
    return device


def separation_checkpoint_path(explicit=None, env=None):
    """The separator checkpoint path: ``explicit``, else the environment variable ``separation.CHECKPOINT_ENV``, else
    the same key in ``.env.local`` or ``.env`` (working directory first, then the repository root): the lookup the
    API key and the data directory already use (``acquisition/http.py``), so a configured clone runs with no variable
    set in the shell. ``None`` when none holds one; the separator then refuses with its own message. The file is a
    local machine setting, never committed; the code keeps no default path, and the SHA-256 is checked at load."""
    import os
    env = os.environ if env is None else env
    value = explicit or env.get(separation.CHECKPOINT_ENV, "")
    if not value:
        from .acquisition import http
        for candidate in http._env_file_candidates():
            value = http.load_env_file(candidate).get(separation.CHECKPOINT_ENV, "")
            if value:
                break
    return value or None


#: Files of a Hub model that the loaders read: configuration, image processor, weights (safetensors).
HUB_MODEL_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def hub_models():
    """The (model id, pinned revision) of every Hugging Face Hub model a run loads: module 2 and the view encoder."""
    from .view_class import model as view_model
    return ((config.SEG_MODEL_ID, config.SEG_REVISION), (view_model.ENCODER_ID, view_model.ENCODER_REVISION))


def ensure_hub_models(models=None, files=HUB_MODEL_FILES):
    """Make sure each Hub model of the run is in the local Hugging Face cache at its pinned revision.

    The run loads the models with ``offline=True`` (no network once loading starts, the pinned revision only), which
    on a new machine would stop at the first missing file. This step runs before any offline load: a model already
    cached prints nothing; a missing file prints a ``[FALLBACK ALERT]`` and is downloaded once, at the pinned
    revision, through the operating system trust store (``acquisition.http.install_hub_trust_store``). Must run before
    ``HF_HUB_OFFLINE`` is set in the process, i.e. before the first offline load. Returns the list of downloaded
    (model id, file) pairs.
    """
    from huggingface_hub import hf_hub_download
    from .acquisition import http
    downloaded = []
    for model_id, revision in models or hub_models():
        for name in files:
            try:
                hf_hub_download(model_id, name, revision=revision, local_files_only=True)
                continue
            except Exception:   # any miss of the local cache is reported and repaired below, never dropped
                pass
            print("[FALLBACK ALERT] Hub model %s: %s not in the local Hugging Face cache, downloading revision %s"
                  % (model_id, name, revision), flush=True)
            http.install_hub_trust_store()
            hf_hub_download(model_id, name, revision=revision)
            downloaded.append((model_id, name))
    return downloaded


def load(separation_checkpoint=None, device=None):
    """Load module 2 and the separator on one device. ``separation_checkpoint``: path to the fine tuned
    separator weights, else ``separation.CHECKPOINT_ENV`` from the environment or ``.env.local`` (``separation_checkpoint_path``);
    the SHA-256 is checked by ``separation.load``. With no path at all the separator looks in the cache and then downloads the
    registered file (``weights.resolve``, every fallback printed as an alert)."""
    separation_checkpoint = separation.model.checkpoint_path(separation_checkpoint_path(separation_checkpoint))
    # Fail before module 2 occupies memory: the separator's checkpoint must exist and be the tested file.
    separation.model.check_checkpoint(separation_checkpoint)
    device = resolve_device(device)
    ensure_hub_models()   # first use on a new machine: the pinned models, before the offline loads below
    seg = segmentation.load(device=device, offline=True)
    sep = separation.load(checkpoint=separation_checkpoint, device=device)
    if str(seg.device) != sep["device"]:
        raise RuntimeError("module 2 on %s and the separator on %s: they must share one device" % (seg.device,
                                                                                                    sep["device"]))
    return {"segmentation": seg, "separation": sep, "device": sep["device"]}


def release():
    """Drop the cached models of every module the pipeline loaded."""
    separation.release()
    segmentation.release()


def building_mask(image_rgb, models):
    """Module 2 building mask, bool (H, W): the tuned chain on the building probability at the processor default
    (``input_height=None``), every component at or above the area floor. This is the mask the separator was measured on."""
    prob = segmentation.building_probability(image_rgb, models["segmentation"], input_height=None)
    return segmentation.building_mask_tuned(prob) > 0


def run_frame(image_rgb, models):
    """One HxWx3 uint8 RGB frame: module 2, then the separator. Returns the ``separation.Separation``."""
    return separation.separate(image_rgb, building_mask(image_rgb, models), models["separation"])


def verdict_frame(image_rgb, separated, models, cap_row=0):
    """The truncation verdict of one frame, on the answer of ``run_frame``: the width reader on the central building
    with the module 2 label map, the route of the route gate (``tests/test_route_gate.py``). ``cap_row``: the zenith
    row of a view above 45 degrees of pitch, 0 on every rung of ``config.TRUNCATION_PITCH_LADDER``."""
    label_map = segmentation.segment(image_rgb, models["segmentation"]).astype(np.int64)
    return truncation.verdict(label_map == segmentation.BUILDING, label_map=label_map,
                              axis_mask=np.asarray(separated.central, bool), cap_row=cap_row)


@dataclass(frozen=True)
class PitchWalk:
    """One walk of the pitch rule: the last ``truncation.PitchDecision``, the ``(pitch, verdict)`` history, the file of
    each view taken, and the file of the final pitch (None on an abstention)."""
    decision: truncation.PitchDecision
    history: tuple
    paths: dict
    final_path: str = None


def walk_pitch(take_view, models):
    """The pitch of one facade from one station. ``take_view(pitch)`` returns the path of the view at that pitch, or None
    when it cannot be supplied; ``truncation.next_step`` alone chooses the pitches, a view is read only when it asks."""
    from PIL import Image
    history, paths, step = [], {}, truncation.next_step()
    while step.next_pitch is not None:
        path = take_view(step.next_pitch)
        verdict = truncation.TILE_NOT_AVAILABLE
        if path is not None:
            paths[step.next_pitch] = path
            image_rgb = np.asarray(Image.open(path).convert("RGB"))
            verdict = verdict_frame(image_rgb, run_frame(image_rgb, models), models).verdict
        history.append((step.next_pitch, verdict))
        step = truncation.next_step(history)
    return PitchWalk(step, tuple(history), paths, paths.get(step.final_pitch))


@dataclass(frozen=True)
class FacadeViews:
    """The views of one facade from one station: ``tiles`` ``((path, pitch), ...)``, one entry of ``tiles`` of
    ``orthophoto.pipeline.compose_case``, ``flag``, the truncation verdict of the highest view read, and ``flag_pitch``, the
    pitch of that view. ``flag`` is ``truncation.TILE_NOT_AVAILABLE`` and ``flag_pitch`` ``None`` when the view at
    ``config.TRUNCATION_FLAG_PITCH`` is missing."""
    tiles: tuple
    flag: str
    flag_pitch: float = None


def facade_views(take_view, models):
    """The product default: every pitch of ``config.TRUNCATION_PRODUCT_PITCHES``, then each of
    ``config.TRUNCATION_CLIMB_PITCHES`` while the verdict at the last pitch says TRUNCATED. Additive: the flag removes no
    tile, a higher view joins the lower ones. ``walk_pitch`` is the refused option and is not called here. The climb here
    is triggered by TRUNCATED only; the batch run (``run/batch.py``) climbs on every verdict of
    ``config.TRUNCATION_CLIMB_ON`` (TRUNCATED and OCCLUDED)."""
    from PIL import Image

    def read(path):
        image_rgb = np.asarray(Image.open(path).convert("RGB"))
        return verdict_frame(image_rgb, run_frame(image_rgb, models), models).verdict

    tiles, flag, flag_pitch = [], truncation.TILE_NOT_AVAILABLE, None
    for pitch in config.TRUNCATION_PRODUCT_PITCHES:
        path = take_view(pitch)
        if path is None:
            continue
        tiles.append((path, pitch))
        if pitch == config.TRUNCATION_FLAG_PITCH:
            flag, flag_pitch = read(path), pitch
    for pitch in config.TRUNCATION_CLIMB_PITCHES:
        if flag != truncation.TRUNCATED:
            break
        path = take_view(pitch)
        if path is None:
            break
        tiles.append((path, pitch))
        flag, flag_pitch = read(path), pitch
    return FacadeViews(tuple(tiles), flag, flag_pitch)


def street_view_source(item, data_dir, *, session, api_key, cap, confirm):
    """``take_view`` of ``walk_pitch`` through module 1a: profile ``facade_fov90``, one frame at the pitch asked, bought
    only if not owned, under the ledger cap. ``item``: an input of ``streetview.expand`` without ``pitches_deg``. A frame
    withdrawn, without imagery, stale or failing the image filter gives None, never another frame."""
    from .acquisition import streetview

    def take(pitch):
        view = streetview.expand("facade_fov90", [dict(item, pitches_deg=[pitch])])[0]
        found = streetview.plan([view], data_dir, session=session, api_key=api_key)
        if found["n"]:
            streetview.fetch(found, session=session, data_dir=data_dir, cap=cap, api_key=api_key, confirm=confirm)
        key = streetview.content_key(view)
        side = streetview.sidecar_path(data_dir, key)
        if found["owned"] and not side.exists():
            return streetview.owned_index(data_dir)[key]["path"]
        if not side.exists() or view in found["replan"]:
            return None
        ok = json.loads(side.read_text(encoding="utf-8")).get("filter_verdict") == "ok"
        return str(Path(data_dir) / key) if ok and (Path(data_dir) / key).exists() else None
    return take


def compose_case(case, model=None, log=None):
    """The facade orthophoto of one case, ``orthophoto.pipeline.compose_case``. Imported here so that importing this file
    stays free of the composition's modules."""
    from .orthophoto.pipeline import compose_case as run
    return run(case, model, log)
