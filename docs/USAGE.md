# Using OF-S³

## Overview

This page is the guide to the commands and the modules. Install and first run are under
[Try it](../README.md#try-it) in the README.

Most buildings that must adapt to a warming climate already stand, and their renovation depends on what each facade
shows: windows, balconies, materials, relief. Building records seldom hold these data, and laser scanning or drone
photogrammetry survey one building at a time. Street-level imagery covers the streets of many cities, but its views are
oblique, cut off at the top and hidden by trees and vehicles.

OF-S³ turns those views into a **facade orthophoto**: a frontal image of the wall at a known scale. It needs the Street
View panoramas and their free metadata alone, with no footprint, point cloud or city model at run time (`run/select.py`,
`run/walk.py`); a text address goes through the French national geocoder, so a place outside France is given as `lat,lon`.

- **Several stations, one wall.** The views of several camera stations along the street are rectified onto the wall
  plane and fused, so a part hidden by a tree from one station is taken from another.
- **Masked, never invented.** What no station sees clear is hatched, not filled.
- **Every pixel states its provenance.** Four classes: measured, measured with a caveat, masked, seen by no station.
  Each facade receives a grade of the share the stations saw clear.
- **One command, from a place to orthophotos**, with the cost printed before any purchase and nothing bought without
  `--buy`.
- **Modules enter only under six written criteria**: one job, its own failing-then-passing test, a sourced header,
  its documentation, a comparison row and its wiring. Which modules have met them is stated in the thesis.

## How it works

| | module | what it does | method and source |
|---|---|---|---|
| | `geometry/street_direction` (1b) | street direction and facade heading from the positions of neighbouring panoramas | free metadata only |
| | `acquisition` (1a) | free survey, plan with its cost, purchase of the frames under a cap | Street View Static API, spend ledger |
| | `geometry/camera`, `geometry/tilt` (0) | one pinhole camera per crop; tilt of a panorama as a measurement (promoted, not yet applied in the run) | line segment detector, OpenCV |
| | `view_class` | keep or not keep a view, three way rule for the main station | DINOv2 ViT-S/14 features and a probe |
| | `segmentation` (2) | one of 19 Cityscapes classes per pixel: building, sky, vegetation, vehicles, people | Mask2Former Swin-S (Cheng et al., CVPR 2022) |
| | `separation` | the building at the camera axis among the building instances | Mask2Former fine tuned on Paris frames |
| | `geometry/footline` (3), `truncation` | the row where the wall meets the ground; which pitches a facade needs | label map of step 5 |
| | `orthophoto` | registration of the stations, warp to one window, owner of each cell, labels, gains, multi band blend, hatch, crop, grade | SIFT, homography to the wall plane, Brown and Lowe blending (IJCV 2007) |
| | `report`, `live_map` | a finished run read as pages and shown on a map, nothing bought, no model loaded | |

The modules are listed in the order of the chain; which of them the run applies today is in
[Wiring limits](DATA_AND_WEIGHTS.md#wiring-limits). The method of each module, its measurements and the
alternatives compared are in the thesis.

The numbers in brackets are module numbers. They are the ones used in the headings "Run module 1a", "Use module 1b",
"Use module 0", "Use module 2" and "Use module 3" below: 1b is the street direction, 1a the acquisition, 0 the camera,
the tilt and the record, 2 the segmentation and 3 the foot line.

## Run the pipeline

One command from a place to orthophotos, `python -m ofs3.run`; `python -m ofs3` is the same
entry point, described in the thesis. Install the `run` extra first.

    python -m ofs3 "12 rue Cler, Paris" --out OUT
    python -m ofs3 "48.8566,2.3522" --out OUT --owned frames_index.json
    python -m ofs3 "Rue Cler, Paris" --out OUT --buy --cap-frames 300 --data-dir DATA

With no other flag it reads the free metadata, prints the frames and the dollars the run would cost and buys nothing.
`--owned` composes from frames already bought; `--buy` buys through `acquisition`, never past `--cap-frames`.
Text input goes through the French national geocoder, so a place outside France needs `lat,lon`. Several inputs go in
one call, one after the other on the command line; a street, a locality or a municipality is surveyed as a circle of
`--radius-m` (150 m by default) and needs `--buy` (see "Wiring limits").

### View rule and station rule

`--view-rule` sets what the three way view rule c1 (the thesis) does:
`log` (default) writes its action for each station into `decisions.jsonl` and changes nothing else; `apply` also ends
a target whose main station it judges NOT_MAIN, with status `VIEW_NOT_MAIN`, before that target's FOV 30 tiles are
asked; `off` does not compute it.

`--station-rule` sets how the stations around each building are chosen.

- `neighbours` (default) takes the main station and one neighbouring panorama on each side, one move each.
- `principal` reads the main frame first: the building the separator calls central is the principal building, and the
  run moves along the street only towards the frame edges that building reaches, station after station, until it ends
  inside a frame (at most three stations beyond the first on each side, each searched from the one before; see
  `run/principal.py`). The survey prices it with up to 56 frames per building in place of 32, and the command it prints
  for the purchase carries `--station-rule principal` when that rule was asked for.

The street command (`python -m ofs3 street`) has no such flag and always uses `neighbours`.
With either rule, a target whose main frame has an empty building mask stops as `NO_BUILDING` (a panorama taken on a
river, a park), and one whose main frame could not be bought stops as `NO_LEVEL_FRAME`, before any other frame is
bought: both rules buy the main frame at pitch 0 alone first.

    python -m ofs3 "48.8566,2.3522" --out OUT --station-rule principal

### Alerts

Every `[FALLBACK ALERT]` line printed while a target is composed is written into that target's `run_record.json`
(`alerts`); the lines of the steps that serve the whole group go into `run.json`. How alerts are routed is in
[Wiring limits](DATA_AND_WEIGHTS.md#wiring-limits).

### Inputs from a file or a saved selection

Every input is saved. The points, street sides and areas typed on the command line, and every selection estimated or run
on the page, are added to one per user file, `~/.ofs3/inputs.json` (`OFS3_INPUTS` names another file). What an entry
holds and how the file is protected are in `live_map/README.md`, section «Saved inputs». From a terminal:

    python -m ofs3.run --inputs --owned INDEX --out OUT
    python -m ofs3.run --inputs saved.json --pick 3fa9c1d2b0 --out OUT --owned INDEX

`--inputs [FILE]` takes the file (the per user file when none is given) and `--pick ID|last` the entry (the most recently
used when none is given); the other options are the ones of the command. Points and names run as typed; a saved street
side runs as `ofs3.run street` (a street saved with both sides needs `--side left` or `--side right`, and `--owned-data`
or `--buy` as any street run); a saved area is refused without `--buy`, as the page refuses it (it starts with a paid survey of
the streets, the `area_terminal` text); with `--buy` and a cap it runs as typed.

A `.csv` or `.txt` file given to `--inputs` is a list of targets, run whole (`--pick` does not apply), and read by the
same reader as the map's «Load CSV» and text box (`live_map/server.py`, `parse_targets`):

    python -m ofs3.run --inputs points.csv --out OUT
    python -m ofs3.run --inputs points.txt --out OUT

A `.csv` gives one building per row: the columns named by a header row, `lat` and `lon` (or `latitude`, `longitude`,
`lng`, `long`) or else `target`, `address` or `addr`; with no such header, the first two columns when they are two
numbers, otherwise the first column. An address with commas is quoted, as CSV asks. A `.txt` gives one `lat,lon` or
address per line, commas kept. Rows that cannot be read are printed with their reason and skipped.

### Live map

A run that composes (`--owned`, `--owned-data` on a street run, or `--buy`) opens its live map by itself, in the folder `OUT_map`;
`--no-map` turns this off and `--map-film` adds the film of the frames. A finished run is read as pages and shown on a map
with nothing bought and no model loaded:

    python -m ofs3.report OUT
    ofs3-map --run OUT

`ofs3-map --run OUT` is the same as `python -m ofs3.live_map show --run OUT`. `ofs3-map --stop --run OUT` stops a map
server that a run left running. To watch a run while it works, on frames already owned, start it with
`python -m ofs3.live_map follow`. How the map is started, what it shows, the targets card, the buttons that run and buy
from the page and the error messages are in `live_map/README.md`.

## Run module 1a

Free metadata, plan and purchase of Street View Static API frames. Set `OFS3_GSV_API_KEY` and
`OFS3_DATA_DIR` in `.env.local`, `.env` or the environment (both files are ignored by git); images, sidecars and the spend ledger go under the data
directory, outside the repository.

    python -m ofs3.acquisition survey requests.json
    python -m ofs3.acquisition plan requests.json
    python -m ofs3.acquisition fetch requests.json --yes --cap 100
    python -m ofs3.acquisition import-owned manifest.json image_dir

`survey` and `plan` are free (metadata only). `fetch` buys nothing without `--yes` and refuses before any request if the
cap on paid attempts would be crossed. `import-owned` registers frames bought earlier from a manifest, without copying
them.

The request file of `survey`, `plan` and `fetch` is a JSON list of views, or an object with a `views` list. Each view
gives `pano_id`, `heading_deg`, `pitch_deg`, `fov_deg`, `size` (such as `640x640`) and `heading_reference`, which is
required and has no default (the fields of `acquisition.streetview.View`, read by `load_views` in
`acquisition/cli.py`). An object with `profile` and `inputs` is expanded by `streetview.expand`. The manifest of
`import-owned` is a JSON list, or an object with an `images` list. Each entry gives `pano_id`, `heading_deg`,
`pitch_deg`, `fov_deg`, `size`, the image file name in `saved` and optionally `date` (`DEFAULT_FIELD_MAP` in
`acquisition/owned.py`); an entry that lacks a field is skipped and counted, never filled in.

## Use module 1b

Street direction at a Street View camera from the positions of the neighbouring panoramas: free metadata only, no map
and no image. Standard library only. A library call, not a command:

    from ofs3.acquisition import http, metadata
    from ofs3.geometry import street_direction as sd

    session = http.make_session()                     # one session per thread: required for the parallel probe
    result = sd.estimate(lambda la, lo, r: metadata.lookup(la, lo, r, session), lat, lon)
    print(result.verdict, result.bearing_deg)         # MEASURED, UNCHECKED, REFUSED, NO_ESTIMATE or TRANSPORT_ERROR

Only MEASURED gives a heading by default. A failed lookup is never read as "no panorama": `heading_inputs` raises
`TransportFailure`, which carries the status. The full wiring with `by_pano` and its limits are in the
thesis. Read these limits before quoting any accuracy:
- the acceptance is self referential, because no published comparator exists;
- the verdict depends on the start point;
- corner buildings fall in the error tail;
- some cities have coverage gaps.

## Use module 0

One pinhole camera for every Street View crop, the tilt of a panorama as a measurement, and one record per building
per run. The camera and the record use numpy and the standard library; the tilt needs the `tilt` extra
(`pip install -e ".[tilt]"`: OpenCV, for the line segment detector).

    from ofs3.geometry import camera, tilt
    from ofs3 import record

    cam = camera.camera_from_sidecar(sidecar)          # sidecar dict written by module 1a; true north heading, square crop
    est = tilt.estimate(crops, heading_deg)            # crops: (image, pitch_deg, fov_deg, name, crop_heading_deg), ONE heading
    print(est.verdict, est.pitch_offset_deg, est.roll_deg)   # MEASURED or NOT_MEASURABLE
    R = camera.rotation(heading_deg, pitch_deg, est.roll_deg, est.pitch_offset_deg)

    run = record.new_run(data_dir, building_id)
    record.from_tilt(run, panorama_key, est)
    record.save(run)                                   # atomic; a rerun is a new run file, never an overwrite

A tilt is defined for the heading it was estimated at and is valid for that heading only. MEASURED needs at least 8
inliers; whatever its sigma, the tilt is not known to better than `systematic_floor_deg`. The conventions (corner pixel
coordinates, ENU frame, heading clockwise from true north) and the limits are in the thesis; the record fields and who owns each one are in `record/SCHEMA.md`.

## Use module 2

Semantic segmentation of a street-level image: one label per pixel, 19 Cityscapes classes (building, sky, vegetation,
car, pole and the others). Needs the `seg` extra (`pip install -e ".[seg]"`: torch, transformers, OpenCV).

    from ofs3 import segmentation as seg

    model = seg.load()                     # Mask2Former Swin small, Cityscapes, pinned commit; GPU when available
    labels = seg.segment(rgb, model)       # (H, W) int64 class ids, input height 1024
    mask = seg.building_mask(labels)       # (H, W) uint8, 1 = building

The first `load()` downloads the pinned checkpoint (about 0.5 GB) from the Hugging Face Hub into its local cache;
`load(offline=True)` never touches the network. The weights are not in this repository. They were trained on
Cityscapes and are distributed on the Hugging Face Hub under the `facebook` namespace, not by the dataset's authors
(Daimler AG, MPI Informatics, TU Darmstadt). The Cityscapes licence agreement permits distributing "derivative works
in as far as they are abstract representations of this dataset (such as models trained on it ...)" and states "you
may not use the dataset or any derivative work for commercial purposes". This package reads that text as covering
these weights and treats them as non-commercial: commercial use of module 2 needs other weights. Any licence on the
checkpoint's model card applies in addition. Why this model among the twelve configurations measured, and the
limits (one city and one class have ground truth), are in the thesis.

## Use module 3

The row where the wall meets the ground, on a levelled tile, from the label map of module 2. Needs numpy; OpenCV for
`level_tile` and the edge variant (`pip install -e ".[tilt]"`), and the `seg` extra only when `detect_from_image` runs the
network.

    from ofs3.geometry import camera, tilt, footline
    from ofs3 import segmentation as seg

    est = tilt.estimate(crops, heading_deg)                       # module 0, crops of ONE heading
    cam = dict(width_px=640, fov_deg=90.0, heading_deg=heading_deg, pitch_deg=0.0)
    lt = footline.level_tile(crop_pitch0_bgr, cam, est)           # refuses unless est.verdict == "MEASURED"
    if lt.ok:
        labels = seg.segment(lt.image[..., ::-1], seg.load(device="cpu", offline=True))   # RGB, (H, W) int64
        foot = footline.detect(labels, seg.CITYSCAPES_LABELS, fov_deg=lt.fov_deg, valid=lt.valid)   # default configuration
        if foot.ok:
            row = foot.row                                        # rows below the horizon, h = D * row / camera.focal_px(640, 90)

`valid=lt.valid` marks the black band of the levelled tile (pixels with no source) as the tile bottom; without it an edge of
the band can be read as a ground contact. The CPU recipe is the one checked against the study (labels equal on 74 of 74
tiles); labels from a GPU have not been compared with it. Use `foot.row` only when `foot.ok`; on a rejection (`no_ground_contact`, `too_few_inliers`, `axis_not_bracketed`,
`slope_out_of_bound`, `axis_off_line`, `axis_core_off_line`, `axis_unsupported`, or `LevelTile.rejection ==
"tilt_not_measured"`) the case has no foot row and the caller must not substitute the bottom of the image or of the
building mask. The target is the first surface labelled "building" at the axis (a design decision): a boundary wall labelled "building" is the target and a building set back behind it gets the wall's foot; the accepted feet were checked against a blind reference of the author (0.71 within 3 rows; a plinth labelled ground puts the foot on top of the plinth, accepted by the author). The limits are in the thesis.

## Use the central building separator

The building at the camera axis, as pixels, from one 640 x 640 frame of module 1a. Needs the `separation` extra
(`pip install -e ".[separation]"`: torch, transformers, OpenCV) and the fine tuned checkpoint, which is not in this
repository: it is downloaded from the Hugging Face Hub on first use, under CC BY-NC 4.0, or read from
`OFS3_SEPARATION_CHECKPOINT` ([DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md)).

    from ofs3 import pipeline

    models = pipeline.load()                          # module 2 and the separator on one device; SHA-256 checked
    out = pipeline.run_frame(rgb, models)                    # rgb: (640, 640, 3) uint8; module 2, then the separator
    print(out.arm, out.k, out.central_label)          # "instance cut", or "no cut" when the separator is silent; instances at 0.95; 0 when no instance reaches the band
    mask = out.central                                # (640, 640) bool, the whole building mask when silent

A checkpoint with another SHA-256 is refused. On the CPU it prints a fallback alert: about 8 s per frame, and the label map
edges move by up to 39 px (measured on an earlier, unpublished implementation of the separator). Paris only; the central instance's score sits close to
its threshold, so small image changes can drop it (the thesis).
