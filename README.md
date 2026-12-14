<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ofs3_lockup_dark.png">
    <img src="docs/assets/ofs3_lockup.png" alt="OF-S³" width="380">
  </picture>
</p>

<h2 align="center">Facade orthophotos from Street View panoramas.<br>Every pixel states whether it was seen.</h2>

<p align="center"><b>O</b>cclusion-aware <b>F</b>acade orthophotos by <b>S</b>egmentation, <b>S</b>eparation and <b>S</b>tation fusion</p>

<p align="center">
  <a href="LICENSE"><img alt="Licence: PolyForm Noncommercial 1.0.0" src="https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-7B2D3B"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-2B3238">
  <a href="CITATION.cff"><img alt="Cite" src="https://img.shields.io/badge/cite-CITATION.cff-935B1A"></a>
  <a href="https://doi.org/10.5281/zenodo.25190721"><img alt="DOI 10.5281/zenodo.25190721" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25190721-5C7184"></a>
  <a href="https://huggingface.co/TommasoAiello13/ofs3-weights"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/weights-Hugging%20Face-5C7184"></a>
</p>

- **Automatic.** Give a point, an address or a place: it finds the stations and composes the wall by itself.
- **Scalable.** Street imagery already online, no visit on site: 36 s and about 0.16 USD per building, from street to district to city.
- **Measurable.** Known scale: models can measure it for renovation data and Urban Building Energy Modelling (UBEM).
- **For** researchers in building energy and computer vision, energy modellers, and public bodies building renovation databases.

<p align="center">
  <a href="docs/assets/ofs3_graphical_abstract.png"><img src="docs/assets/ofs3_graphical_abstract.png" alt="OF-S³ graphical abstract: 1 find the stations from free panorama metadata; 2 read each view (classes, central building, view decision, truncated top and foot); 3 compose the wall (levelling, registration, composition, reliability grade); 4 record everything." width="100%"></a><br>
  <sub>The four steps, drawn from a real run (Street View frames cannot be redistributed). Full size: <a href="docs/assets/ofs3_graphical_abstract.pdf">PDF</a> · <a href="docs/assets/ofs3_graphical_abstract.png">PNG</a></sub>
</p>

<p align="center"><sub><i>Scalable, Automatic Methodology for Facade Orthophotos from Street-Level Imagery<br>
OF-S³, Computer Vision Pipeline for Building Renovation Data &amp; Urban Energy Modelling</i><br>
MSc Thesis in Building and Architectural Engineering · 2025/2026 · <b>Tommaso Aiello</b></sub></p>

## Why it matters

Europe warms twice as fast as the global average (EEA 2024), and the summer of 2026 brought an estimated
**50,391 excess heat deaths** in European cities (Barnes et al. 2026). About 85 % of European Union buildings were
built before 2001 and most will still stand in 2050, yet only about **1 %** of the stock gets an energy renovation each
year, 0.2 % a deep one (European Commission 2020): at that pace, the whole stock takes about a century. Speeding it up
needs data: the recast Energy Performance of Buildings Directive (EPBD, 2024) asks Member States to collect building
data in national databases, and renovation data and UBEM need **every facade**. Registers rarely describe it, and a survey on site or by laser works one building at a time.

Street View already holds **more than 280 billion** street images in more than 110 countries (Google 2026); in Paris,
as first case study, 99.6 % of 1,000 street points have one within 50 m. OF-S³ composes them with no footprint, point
cloud or city model at run time.

| 25 / 26 | 19 / 25 | 4 % | 2 / 2 | 0.16 USD |
|:---:|:---:|:---:|:---:|:---:|
| Paris addresses give an orthophoto | better than the main station alone, 6 equal, none worse | wall distance against a laser survey | random points in Milan composed, code unchanged | of images per facade, at list price |

## What you get

- **Several stations, one wall:** a part hidden by a tree from one station is taken from another.
- **Masked, never invented:** what no station sees clear is hatched, not filled.
- **Provenance per pixel:** measured, measured with a caveat, masked, or seen by no station; one grade per facade.
- **Cost first:** the run prints the frames and their price, and buys nothing without `--buy`.

## How it works

<p align="center"><a href="docs/assets/ofs3_module_map_full.png"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ofs3_module_map_dark.png">
  <img alt="OF-S3 module map: the run and acquisition, the models on each frame and where each answer goes, the case, the composition and the outputs" src="docs/assets/ofs3_module_map.png" width="100%">
</picture></a><br>
<sub>How the modules call each other, and where the answer of each model goes. Full size: <a href="docs/assets/ofs3_module_map_full.png">PNG</a></sub></p>

<details>
<summary><b>The four steps, the modules and the repository layout</b></summary>

The graphical abstract at the top of the README draws these four steps.

| step | what happens | modules |
|---|---|---|
| **1. Find the stations** | From an address, a point or a street, the free panorama metadata give the camera stations that face each building and the street direction. | `acquisition/`, `geometry/` |
| **2. Read each view** | Every frame is segmented into 19 classes (Mask2Former), the central building is separated from its neighbours, a probe on DINOv2 features and a three way rule judge each view and the main station (the run records their answer; with `--view-rule apply` a main station judged unfit ends its target), the wall foot and the truncation of the top are read. The wall distance is taken from the foot row with a camera height of 2.5 m\*. | `segmentation/`, `separation/`, `view_class/`, `truncation/` |
| **3. Compose the wall** | The stations are registered on the wall plane of the main station, each side station refined by a second, denser matching pass, and an outer station through the near one of its side; each cell takes the station that sees it clear, light is balanced across stations and blended; what nobody sees is hatched. | `orthophoto/` |
| **4. Record everything** | Each facade gets its orthophoto, a per-pixel provenance map, a grade, the capture date of every station, every fallback alert and the SHA-256 of its outputs; a report and a map read the run folder. | `record/`, `report/`, `live_map/` |

<sub>\* A fixed prior taken from the literature (Tan and Zhang 2026, UrbanVGGT, arXiv:2603.22531); Google publishes
no camera height. The height measured
above the wall foot on Paris frames, 2.097 m in the median, is recorded in `config.CAMERA_HEIGHT_PARIS_M`; the run
uses 2.5 m everywhere.</sub>

## Repository layout

| folder | role |
|---|---|
| `acquisition/` | free survey, plan, purchase of Street View frames under a cap, spend ledger |
| `geometry/` | street direction, pinhole camera, tilt, wall foot row |
| `view_class/` | judges each view, three way rule for the main station |
| `segmentation/` | 19 class label map, building masks |
| `separation/` | central building among the building instances |
| `truncation/` | is the top of the building inside the frame, which pitches a facade needs |
| `orthophoto/` | registration, warp, owner of each cell, labels, render, extent, grade, alignment |
| `run/` | the command: place in, one orthophoto per building out |
| `record/`, `report/`, `live_map/` | case record, pages and map of a finished run |
| `storeys/` | storey reader on the street frames, outside the orthophoto path |
| `relief/` | depth of a facade element from parallax, a development module outside the `pip` package |
| `tests/` | offline tests, no key and no weights needed |
| `docs/` | usage, data and weights, environment, licensing |

</details>

## Try it

You need Python 3.10+, git and a Google Street View Static API key (a Google Maps Platform project with billing:
[how to get the key](https://developers.google.com/maps/documentation/streetview/get-api-key), [prices: 10,000 frames free each month](https://developers.google.com/maps/billing-and-pricing/pricing)).
Never used a terminal? Open the full guide at the end of this section.

**1. Install** (Windows PowerShell; Linux and macOS in the full guide below), then open `.env.local` and fill in
`OFS3_GSV_API_KEY` with your key. Every command that composes needs it, frames you already own included, because the
free panorama metadata are read with the key:

```powershell
git clone https://github.com/TommasoAiello13/OFS3.git ofs3
cd ofs3
python -m venv ..\ofs3-venv
..\ofs3-venv\Scripts\python -m pip install -e ".[dev,run]"
Copy-Item .env.local.example .env.local
```

**2. Choose the buildings.** The pipeline runs whole from the terminal; the live map is only a visual help, to pick
buildings and to watch a run, and `--no-map` added to any command runs without it. Either on the live map, started by
the line below; `my_map` is a new folder of your
choice, where the map writes the runs and the frames it buys. The map opens in the browser at
http://ofs3.localhost:8765/ (or http://127.0.0.1:8765/): click **Add targets**, then paste points or addresses
(**Points**), load a CSV file, or click the two ends of a street side (**Street**) or a centre and a radius
(**Area**); **Estimate cost (free)** shows the price, and **Buy and run from the map** asks you to confirm the payment
before anything is bought:

```powershell
..\ofs3-venv\Scripts\python -m ofs3.live_map serve --out my_map
```

Or in the terminal: give one or more points (`lat,lon`, copied from Google Maps with a right click) or addresses with a
house number (addresses are read by the French national geocoder; elsewhere give `lat,lon`). This first step is free and buys nothing (the key must be set): it
prints the frames and the price each building can take at most, and the command to buy them.

```powershell
..\ofs3-venv\Scripts\python -m ofs3 "48.838921,2.350996" --out OUT
```

<details>
<summary><b>Every way to give the buildings: a street side, a grid of points, a list in a file, a place name, a saved selection, frames you already own</b></summary>

| what you have | command |
|---|---|
| one side of a street, between two points | `python -m ofs3 street --from "<lat,lon>" --to "<lat,lon>" --side left --out OUT` |
| points on a grid, every `STEP_M` metres within `RADIUS_M` metres of a centre; each point is one target, as a point typed by hand, so points closer than a building's width can give the same building twice; `grid_points` writes `grid.json`, and `ofs3.run` also saves the grid in `~/.ofs3/inputs.json` unless `--no-save` is added to that second command | `python -m ofs3.run.grid_points 48.838921,2.350996 300 100 grid.json`, then `python -m ofs3.run --inputs grid.json --out OUT` |
| a CSV file: one building per row, from the columns named `lat` and `lon` (or `latitude`, `longitude`), or `address`, or else the first column; or a text file with one `lat,lon` or address per line | `python -m ofs3.run --inputs points.csv --out OUT` (or `--inputs points.txt`) |
| a street, a locality or a municipality by name, surveyed as a circle of `--radius-m` (150 m by default); the survey buys one frame at each station, so without `--buy` it prints that price and stops | `python -m ofs3 "Rue Cler, Paris" --out OUT --buy --cap-frames 300 --data-dir DATA` |
| a selection you ran before: every point, street side and area is saved in `~/.ofs3/inputs.json` | `python -m ofs3.run --inputs --pick last --out OUT --owned INDEX` |
| frames already bought, composed with nothing bought; the key is still needed, because the free metadata are read with it | `python -m ofs3 "<lat,lon>" --out OUT --owned frames_index.json` |
| frames bought earlier, registered from a manifest without copying them | `python -m ofs3.acquisition import-owned manifest.json image_dir` |
| your own list of views: free metadata, priced plan, then the purchase under a cap | `python -m ofs3.acquisition survey requests.json`, then `plan`, then `fetch requests.json --yes --cap 100` |

In these commands `OUT` is a folder of your choice that the run writes, `DATA` is the folder of bought
frames and of the spend ledger, and `INDEX` (or `frames_index.json`) is the frames index of frames bought earlier.
Write each line with `..\ofs3-venv\Scripts\python` on Windows and `../ofs3-venv/bin/python` on Linux and macOS. Every
option and the request file format: [docs/USAGE.md](docs/USAGE.md).

</details>

**3. Compose, paid.** Run the command step 2 printed, about 0.15 to 0.22 USD for each building:

```powershell
..\ofs3-venv\Scripts\python -m ofs3 "48.838921,2.350996" --out OUT --buy --cap-frames 40 --data-dir $HOME\ofs3_data
```

**4. Analyse the run.** The live map opens by itself with every run that composes and fills while the run works: each
building appears with its orthophoto, its grade, the stations chosen and every decision taken. Each building gets in
`OUT` its orthophoto, its per-pixel provenance map and its grade; the report adds a sheet per facade, tables, figures,
an interactive map and the page `OUT\index.html`, and `ofs3-map` replays a finished run decision by decision:

```powershell
..\ofs3-venv\Scripts\python -m ofs3.report OUT
..\ofs3-venv\Scripts\ofs3-map --run OUT
```

**What a run writes.** One folder per building, named after the input (`48.838921,2.350996` gives
`OUT\48_838921_2_350996\`):

| file | what it holds |
|---|---|
| `orthophoto.png` | the facade at a known scale (`ppm`, pixels per metre, in the record); a cell masked in every station that sees it is hatched, a cell no station covers is hatched on the opposite diagonal, and wall shown from a station although no station sees it clear sits inside a dashed outline |
| `orthophoto_hatched.png` | the same image with the cells inside the dashed outline hatched as well, written when the facade has such cells |
| `product.npz` | the masks on one wall grid: `owner` (the station each cell comes from, in the order of `stations` in the record, -1 for none), `tier` (how the cell was chosen), `class_map` (provenance class R0 to R3), `valid` (what each station sees), `building`, `masked`, `uncertain`; `crop_rows` and `crop_cols` cut the image out of the grid, and `class_map_image` is the class map already cut; `ppm` is the scale |
| `run_record.json` | stations and their capture dates, grade, every fallback alert, the SHA-256 of each output |
| `decisions.jsonl` | every decision taken on each view and station, line by line |

The provenance classes of `class_map` are R1 measured, R2 measured with a caveat, R3 masked and R0 seen by no station;
the grade of the facade, set by the share of cells in R0 or R3, goes from PA (almost all seen) through PB (mostly seen)
and PC (partly seen) to PD (largely hidden). Read the masks in Python with `numpy.load("product.npz")`; the live map shows them as layers over the
orthophoto of each building, and `ofs3.report` draws them on the sheet of each facade.

<details>
<summary><b>Full guide: every system, GPU, settings, every command</b></summary>

Requires Python 3.10+, git and a Google Street View Static API key. Every command calls the interpreter of the
environment `ofs3-venv`, created beside the repository folder and not inside it (the run records a
fingerprint of the code files under the repository), so nothing has to be activated; `OUT` is the output
folder of the run. Run every command from inside the `ofs3` folder that step 1 creates.

<details>
<summary><b>New to Python or the terminal? Read this first.</b></summary>

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer (on Windows, tick "Add python.exe to PATH" in
   the installer) and [git](https://git-scm.com/downloads).
2. Get an API key ([Google's page](https://developers.google.com/maps/documentation/streetview/get-api-key)):
   - in the [Google Cloud console](https://console.cloud.google.com/) create a project and enable billing on it (a
     payment card is needed even for small use);
   - open the [Street View Static API](https://console.cloud.google.com/apis/library/street-view-image-backend.googleapis.com)
     page and click **Enable**;
   - go to **Google Maps Platform > Keys & Credentials**, click **Create credentials > API key**, keep only
     **Street View Static API** selected, and click **Create**; **Show key** displays it later;
   - restrict the key to that API, as Google recommends: the owner of the account pays for any use of the key.

   On Google's [pricing list](https://developers.google.com/maps/billing-and-pricing/pricing) (read in December 2026)
   the first 10,000 Street View frames of each month are free, then 7 USD for every 1,000 frames; the metadata
   requests are free without limit. The code counts a frame at 0.007 USD at most (`config.py`), and the free
   price of step 4 reads at most the metadata, at 0 USD.
3. Open a terminal: **PowerShell** from the Start menu on Windows, **Terminal** on macOS. Type `cd Documents` so the
   project lands in a folder you can write to (never `C:\Windows\System32`).
4. Paste the commands one line at a time and press Enter after each. `OUT` can be any folder name.

</details>

### 1. Install

Windows PowerShell:

```powershell
git clone https://github.com/TommasoAiello13/OFS3.git ofs3
cd ofs3
python -m venv ..\ofs3-venv
..\ofs3-venv\Scripts\python -m pip install -e ".[dev,run]"
Copy-Item .env.local.example .env.local
```

<details>
<summary>Linux and macOS</summary>

```bash
git clone https://github.com/TommasoAiello13/OFS3.git ofs3
cd ofs3
python3 -m venv ../ofs3-venv
../ofs3-venv/bin/python -m pip install -e ".[dev,run]"
cp .env.local.example .env.local
```

</details>

<details>
<summary>With an NVIDIA GPU</summary>

Add the CUDA build of torch (the default Windows wheel is CPU only; the products were measured on
the GPU):

```powershell
..\ofs3-venv\Scripts\python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
```

(Linux: the same line with `../ofs3-venv/bin/python`).

</details>

### 2. Check the install

No key, no weights, nothing downloaded, a few minutes. It ends with a line such as
`1795 passed, 23 skipped` (the counts change with the version); any `failed` means the install is incomplete:

```powershell
..\ofs3-venv\Scripts\python -m pytest -q
```

(Linux and macOS: `../ofs3-venv/bin/python -m pytest -q`.)

### 3. Fill in `.env.local`

The settings file the install copied (`notepad .env.local` on Windows). It stays on your
computer and is never committed.

| setting | what it is |
|---|---|
| `OFS3_GSV_API_KEY` | your API key |
| `OFS3_DATA_DIR` | the folder where bought frames and the spend ledger are kept, for example `C:\Users\<you>\ofs3_data` |
| `OFS3_CACHE_DIR` | where the weights are cached, default `~/.cache/ofs3`; optional |
| `OFS3_SEPARATION_CHECKPOINT` | leave empty, the separator is downloaded from the Hub |

The key is read from this file or from the environment and is never printed.

### 4. Price, free

Prints how many frames the run can take at most and what they cost, and buys nothing. A `lat,lon` point (copied from
Google Maps with a right click) is one building, priced as given; so is an address with a house number. A street or a
neighbourhood name is surveyed side by side, and the survey buys one frame at each station, so this step prints that
price too and the survey itself runs only with `--buy`:

```powershell
..\ofs3-venv\Scripts\python -m ofs3 "48.838921,2.350996" --out OUT
```

It ends with the command of step 5, already filled in with your point, folder and a frame cap:

```text
1 addresses, 0 street sides: 0 survey frames, 0.0 USD to find the buildings; then 21 to 32 frames for each building found; addresses alone 21 to 32 frames, 0.147 to 0.224 USD
nothing bought. To buy and compose (paid, at most 0.224 USD for the addresses):
  ..\ofs3-venv\Scripts\python -m ofs3 "48.838921,2.350996" --out OUT --buy --cap-frames 40 --data-dir C:\Users\<you>\ofs3_data
```

If the line ends with `FOLDER_FOR_BOUGHT_FRAMES`, `OFS3_DATA_DIR` is empty in `.env.local`: fill it in (step 3) or
replace that word with a folder of your choice.

### 5. Compose, paid

Paste the command step 4 printed. It buys the frames, never more than `--cap-frames` in the
ledger of the data folder (retries included; frames bought earlier in the same folder count too), and writes one
orthophoto per building into `OUT`. The first run downloads the three weights and the two Hugging Face Hub models
(about 0.55 GB) at pinned revisions and verifies them. Written by hand,
the same command is:

```powershell
..\ofs3-venv\Scripts\python -m ofs3 "48.838921,2.350996" --out OUT --buy --cap-frames 40 --data-dir $HOME\ofs3_data
```

### 6. Read the run

As pages, or on a map at http://ofs3.localhost:8765/ or http://127.0.0.1:8765/ (nothing bought, no model loaded):

```powershell
..\ofs3-venv\Scripts\python -m ofs3.report OUT
..\ofs3-venv\Scripts\ofs3-map --run OUT
```

On Linux and macOS steps 4 to 6 are the same lines with `../ofs3-venv/bin/python` and `../ofs3-venv/bin/ofs3-map`, and a data
folder such as `~/ofs3_data`. Frames bought earlier are composed with `--owned frames_index.json` in place of `--buy`; this
needs the API key too, because the free metadata are read with it.
To reproduce the published products to the last bit, add `-c constraints.txt` to the install line;
versions and models: [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

### Use a module as a library

Each module is also a library, for example the segmentation (extra `seg`):

```python
from ofs3 import segmentation as seg

model = seg.load()                 # Mask2Former Swin-S Cityscapes, pinned commit, GPU when available
labels = seg.segment(rgb, model)   # (H, W) class ids
mask = seg.building_mask(labels)   # (H, W) uint8, 1 = building
```

</details>

## Results and next developments

| what | where it stands |
|---|---|
| one building, from an address or a point | the path of the thesis results: on the 25 Paris facades composed, never graded below the main station alone, above it on 19 |
| a street or a neighbourhood | next release: the survey already prices every side, and `python -m ofs3 street` composes one side as a single strip |
| wider station chains (`--station-rule principal`) | up to three stations per side beyond the first, run on 6 Paris buildings bought in December 2026 |

### One plane today, a plane for each part next

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/limit_two_planes_dark.png">
    <img src="docs/assets/limit_two_planes.png" alt="Section of a street: the street camera sees the wall plane past three balconies; the band of wall above each balcony slab is not seen and is flagged on the facade, and each balcony is drawn on its own plane. Proportions are schematic, not to scale." width="38%">
  </picture>
</p>

- **The choice**: **one plane** per building, so **whole streets** come from images alone.
- **Next step**: a **second plane** for each part that stands out, such as a balcony: drawn at **its own depth**.
- **Under way**: **depth from two stations**: on synthetic facades with deep balconies it already **beats one plane**;
  real streets are next.

<details>
<summary><b>The station rules and what comes next</b></summary>

`--station-rule` chooses how the stations around a building are taken:

| rule | stations | frames per building |
|---|---|---|
| `neighbours` | the default and the rule of the thesis results, takes one neighbouring panorama on each side; when the building reaches the outer edge of a side frame, that station stays and the next panorama outward joins the side as an outer station | up to 32 |
| `principal` | lets the central building of the main frame decide towards which side the run moves and how far (up to three stations beyond the first on each side) | up to 56 |

The orthophoto is the base for the next developments, among others:

- **the next release**: each part of the facade drawn at its own depth, instead of on the one plane of the main
  station, a geometric check that holds the wall of every outer station on the facade plane, and the street mode validated;
- **open image sources** beside Google Street View, the source of this release: street level imagery such as
  Mapillary and Panoramax;
- **streets and neighbourhoods** composed in one run, with the heights of every building;
- **measurements on the orthophoto**: window to wall ratio, hidden windows predicted from the modularity of the
  facade, and the relief of balconies and bays (`relief/` is the first module);
- **the building in its context**: hours of sun on each facade and renovation rules;
- **richer facades**: arcades and covered passages, volumes standing off the wall such as stair towers, and the side
  stations drawn from their close frames, as the main station already is.

A run of the `principal` rule uses up to about 11 GB of memory and page file together; give the page file room for it
on a machine with less memory. The method, its mathematics, the validation and the comparison with related work are
in the thesis, coming soon on POLITesi; what this release adds to it is in
[docs/SINCE_THESIS.md](docs/SINCE_THESIS.md).

</details>

> [!IMPORTANT]
> No Street View image is in this repository. Street View content stays under your own Google Maps Platform terms,
> which limit storing it and using it to train or validate models. Whoever shows or shares an image the code writes
> adds "Imagery © Google Street View" next to it. Details: [docs/DATA_AND_WEIGHTS.md](docs/DATA_AND_WEIGHTS.md).

## Learn more

The method of OF-S³ is treated in depth in the thesis: its mathematics, the experiments behind each choice, the
validation and the references; what this release adds since is in [Since the thesis](docs/SINCE_THESIS.md). The
documents below cover what you need to run and reuse this release.

- **[Usage](docs/USAGE.md)**: the pipeline command, its options and inputs, and each module as a library
- **[Live map](live_map/README.md)**: the map that follows a run, its page, saved inputs and errors
- **[Data and weights](docs/DATA_AND_WEIGHTS.md)**: weights on the Hugging Face Hub, what is not shipped, Street View
  terms, what the run does not apply yet
- **[Environment](docs/ENVIRONMENT.md)**: pinned versions and models, to reproduce the published products
- **[Since the thesis](docs/SINCE_THESIS.md)**: what this release adds to the method of the thesis, with its measures
- **[Record schema](record/SCHEMA.md)**: the fields of the per building record written by the `record/` module
- **The thesis** (coming soon on POLITesi): the method in detail (Chapter 3), the mathematical formulation of the
  composition (Chapter 4), the experiments that chose each module (Chapter 5), the orthophoto with its results and
  validation (Chapter 6), first uses on the orthophoto (Chapter 7), and the full references

## Licence and credits

Code: [PolyForm Noncommercial 1.0.0](LICENSE); commercial use needs a separate written licence from the author.
Weights ([Hugging Face Hub](https://huggingface.co/TommasoAiello13/ofs3-weights), CC BY-NC 4.0), datasets and Street
View content keep their own terms ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [docs/LICENSING.md](docs/LICENSING.md)).
Contributions: [CONTRIBUTING.md](CONTRIBUTING.md). Security: [SECURITY.md](SECURITY.md).

OFS3 runs on [Mask2Former](https://github.com/facebookresearch/Mask2Former) (Cheng et al., CVPR 2022) with a Swin
backbone (Liu et al., ICCV 2021) trained on [Cityscapes](https://www.cityscapes-dataset.com) (Cordts et al., CVPR 2016)
and COCO (Lin et al., ECCV 2014), on [DINOv2](https://github.com/facebookresearch/dinov2) (Oquab et al., TMLR 2024),
on Hugging Face `transformers` and on OpenCV. The geometry follows Hartley and Zisserman, *Multiple View Geometry in
Computer Vision*; the blending follows Brown and Lowe (IJCV 2007). The full list of references is in the thesis.

## How to cite

The software is archived on Zenodo: [10.5281/zenodo.25190721](https://doi.org/10.5281/zenodo.25190721) always
resolves to the latest version; version 0.1.0 is [10.5281/zenodo.25190722](https://doi.org/10.5281/zenodo.25190722).

```bibtex
@software{aiello_ofs3_software,
  author    = {Aiello, Tommaso},
  title     = {{OF-S\textsuperscript{3}}: occlusion-aware facade orthophotos from street-level imagery by
               segmentation, separation and station fusion},
  year      = {2026},
  version   = {0.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25190722},
  url       = {https://doi.org/10.5281/zenodo.25190722}
}
```

The thesis that describes the method:

```bibtex
@mastersthesis{aiello_ofs3_thesis,
  author = {Aiello, Tommaso},
  title  = {Scalable, Automatic Methodology for Facade Orthophotos from Street-Level Imagery:
            {OF-S\textsuperscript{3}}, Computer Vision Pipeline for Building Renovation Data \& Urban Energy Modelling},
  type   = {Master's thesis, Master of Science in Building and Architectural Engineering},
  year   = {2026}
}
```

<p align="center"><b>Street imagery alone gives each facade as an orthophoto.</b></p>
