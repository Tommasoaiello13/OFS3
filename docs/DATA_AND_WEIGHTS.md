# Data, weights and wiring

## What the repository does not ship

- **Model weights.** They are outside the repository and their terms are their own, separate from any licence of this code;
  read them before use. The model cards and the training data licences are named in the sections below.
- **The separator checkpoint.** It is not in the repository: it is published on the Hugging Face Hub,
  `TommasoAiello13/ofs3-weights` at commit `d98d45722f3a61e2c3e5b3ddbd393d5a57ade30b`, CC BY-NC 4.0, research use
  only, and `weights.py` downloads it on first use. To use another file, point `OFS3_SEPARATION_CHECKPOINT` at it,
  in the environment or in `.env.local` (copy `.env.local.example`); a file whose SHA-256 differs is refused.
- **Street View frames**, and anything built from their pixels. No frame, tile or print is in this repository.
- **A choice of capture date.** The imagery is whatever Street View serves as default; the official API cannot choose a
  date or list past or newer captures, so newer imagery appears only by running the free survey again. Every product
  records the capture date of each station it uses (`run_record.json`, `capture`) and names the limits
  `capture_older_than_3y`, `capture_dates_mixed` or `capture_date_missing` (see the thesis).
- **The view decision probe** (`keep_probe_dino_cat.npz`) and its feature fixture
  (`tests/fixtures/view_class_train.npz`): they were fitted on Street View frames. The feature fixture is not distributed; the probe is published with the
  checkpoint on the Hugging Face Hub (above) under the same terms.
  The run looks for that file first (`run/batch.py`, `view_probe_ready`, through `weights.resolve`), before any frame is
  bought. Absent, it prints a `[FALLBACK ALERT]`, logs the view decision as skipped and goes on: the decision is logged
  only and drops no frame (see "Wiring limits"), so `--owned` and `--buy` complete without it. Present, its SHA-256 and
  size are checked against `config.WEIGHTS` at that moment, and a file that is not the tested one stops the run before
  the first purchase. The tests that need the probe skip.
- **The view rule c1 models** (`view_rule_c1_folds.npz`), for the same reason. The run checks them the same way
  (`run/batch.py`, `view_rule_ready`): absent, a `[FALLBACK ALERT]` and the rule is skipped; present, their SHA-256 is
  checked before the first purchase. With `--view-rule apply` and no models, no station is stopped: the
  alert is the only sign. On `--buy` both checks run before the first purchase, so their alerts are printed but are
  not copied into `run.json` (on `--owned` they are).

A real run needs a Street View Static API key, a data directory, the Hub models (downloaded at their pinned commits)
and the separator checkpoint; the view decision probe is optional. The tests need none of these.

Street View imagery is bound by the Google Maps Platform terms that apply to your account. The terms read for this
work forbid storing or rehosting the content outside the service and using it to train, test, validate or fine tune
models, and name no research exemption; read your own terms and the limits stated in the thesis
before any purchase.

## Wiring limits

What the run does today differs from what the module sections below promote, in these points:

- **The view decision probe is checked before any purchase.** `run/__main__.py` and `run_paid` ask `view_probe_ready`
  before the survey frames and before the product frames. How this changed is in [SINCE_THESIS.md](SINCE_THESIS.md).
- **Module 0 is not applied in the run.** The foot row is read on the raw pitch 0 frame (`run/frames.py:100-103`),
  which is not levelled, and the window frame applies the nominal pitch only (`orthophoto/extent.py:117-119`). The
  footline accuracy promoted on levelled tiles is therefore not claimed for the run.
- **The view decisions are logged only by default.** The KEEP probe of `view_class.decide` and the three way rule c1
  run on the same features of the pitch 0 frames and their answers are written to the run log (`run/batch.py`,
  `models_group`); no frame is dropped because of them unless `--view-rule apply` is given, and then only a main
  station judged NOT_MAIN stops its target. With `apply`, a side station judged NOT_MAIN and a SECONDARY main are
  still logged only: the rule was tested on main views alone. Without the probe or the c1 file the log says the
  decision was skipped.
- **A street, a locality or a municipality runs only with `--buy`.** With `--owned` the street sides found by the
  survey are dropped (`run/__main__.py`, the `--owned` branch passes the addresses only), since the survey reads one
  bought frame per station. Points go on the command line, or in a `.csv` or `.txt` file given with `--inputs` (see
  [USAGE.md](USAGE.md)); a polygon or a bounding box is not an input. What is chosen is saved too: the points, street sides
  and areas typed on the command line or chosen on the live map go to one per user file, `~/.ofs3/inputs.json`
  (`OFS3_INPUTS` names another), and `--inputs [FILE] [--pick ID|last]` runs one of them (`live_map/inputs.py`). The live
  map still writes `targets.csv` and prints the command.
- **`record/` is not called by the run.** Only its tests import it; the run writes its record through
  `orthophoto/product.py` and `run/decisions.py`.
- **Alerts are routed by thread.** An alert printed by a composition goes to that target's record; an alert printed
  by a step that serves the whole group (selection, frames, models) goes to `run.json`, since that step works on all
  the targets at once and its alert line does not always name one.

## Model weights

Three weight files are not in the git tree: the view decision probe (`keep_probe_dino_cat.npz`), the three way view rule
c1 (`view_rule_c1_folds.npz`) and the separator checkpoint (`separation_best.pt`). `weights.py` finds each one, in this order,
and checks its SHA-256 (and size) at every source; the names, sizes and hashes are the registry `config.WEIGHTS`.

1. A path you give: the environment variable of the weight (`OFS3_VIEW_PROBE`, `OFS3_VIEW_C1_MODEL`,
   `OFS3_SEPARATION_CHECKPOINT`, in the shell or in `.env.local` for the checkpoint) or the function argument.
   A file named this way that is missing or has another hash stops the run; it is never replaced by another file.
2. The package folder (`view_class/artefacts/`), for a development checkout that carries the files.
3. The cache directory (`OFS3_CACHE_DIR`, default `~/.cache/ofs3`).
4. The Hugging Face Hub repository and pinned revision named in `config.py` (`WEIGHTS_HF_REPO_ID`, `WEIGHTS_HF_REVISION`).
5. The GitHub release named in `config.py` (`WEIGHTS_RELEASE_BASE_URL`). In this release `config.py` holds a placeholder
   there, so this source answers "not configured".

To use a local copy, set the variable of the weight to its path. A download is written to a temporary file in the cache
folder and moved into place only if size and SHA-256 match, so a partial or wrong download never becomes a cache entry.

Output on stderr, never silent: `[weights] <name> from <source>` names the source that served the file. A line that starts
with `[FALLBACK ALERT] weights <name>:` means a source was not usable (absent, wrong hash, HTTP error, offline, or "not
configured" while `config.py` still holds a placeholder for it) and the next one is tried; the last line says "no further
source" and the run stops with the list of every source and its reason. Without the probe or the c1 file a run still
completes and prints `[FALLBACK ALERT] view decision probe not found` (or the c1 equivalent): the view decision is then logged
only. The probe and c1 files are plain numpy arrays loaded with `allow_pickle=False`: neither scikit-learn nor a pickle is
needed. Weight terms are their own, separate from the licence of this code.

## Network and TLS

The install steps are in the README, under [Try it](../README.md#try-it). Two facts about the install belong with the
data and the weights.

TLS is verified against the operating system certificate store (`truststore`, a base dependency) for the weights, the
Hugging Face Hub models and Street View, so a machine whose antivirus or proxy re-signs HTTPS needs no extra step. The
extra `tls` is kept as an alias for older install lines.

The environment sits beside the clone, not inside it: a run records a fingerprint of the code files under the
repository, and an environment inside it would change that fingerprint.

The optional extras, including `seg`, are described in [ENVIRONMENT.md](ENVIRONMENT.md).
