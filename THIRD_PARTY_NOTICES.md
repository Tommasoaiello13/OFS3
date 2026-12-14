# Third-party notices

The licence in `LICENSE` (PolyForm Noncommercial License 1.0.0) covers the source code of this repository written by its
author. It does not cover, and grants no rights in, the items listed below. Each keeps its own terms, which apply in
addition to `LICENSE` and are set by their owners, not by this repository. The quotations below were read on 2026-11-18;
terms change, so read the current text at each link before use.

## 1. Model weights downloaded at run time

No third-party model weight is stored in this repository. The package downloads each one from the Hugging Face Hub, at
a pinned revision, into the user's own cache.

### 1.1 Module 2 segmentation: `facebook/mask2former-swin-small-cityscapes-semantic`

- Pinned revision: `91281d0492f2175fc409c66a231bc2ff9c4ebaf0`.
- Model card: <https://huggingface.co/facebook/mask2former-swin-small-cityscapes-semantic>. Its metadata states
  `license: other` and gives no licence text. The card states that the model was "first released in" the
  Mask2Former repository.
- Mask2Former Model Zoo, <https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md>: "All models available
  for download through this document are licensed under the Creative Commons Attribution-NonCommercial 4.0
  International License" (<https://creativecommons.org/licenses/by-nc/4.0/>). No text found states in so many words that
  the Hub copy is distributed under the same licence; this repository treats it as if it were.
- Training data: the Cityscapes dataset, whose terms (quoted in section 3 below) state "That you may not use the dataset or any
  derivative work for commercial purposes".
- **Commercial use: not permitted.** Commercial use of module 2 needs other weights.

### 1.2 Separator base model: `facebook/mask2former-swin-tiny-coco-instance`

- Pinned revision: `22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6`.
- Model card: <https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance>, metadata `license: other`, no
  licence text. Same Model Zoo statement as in 1.1 (CC BY-NC 4.0).
- Training data: COCO. Its terms were not reviewed for this notice: <https://cocodataset.org/>.
- **Configuration files redistributed in this repository:** `separation/artefacts/config.json` and
  `separation/artefacts/preprocessor_config.json` are copied from this model's release at the pinned revision. They are
  not covered by `LICENSE` and keep the terms of the model they come from.
- **Commercial use: treated as not permitted.** The Model Zoo licence (CC BY-NC 4.0) is non-commercial; as in 1.1, no
  text found states in so many words that the Hub copy is distributed under it.

### 1.3 View decision encoder: `facebook/dinov2-small`

- Model card: <https://huggingface.co/facebook/dinov2-small>, metadata `license: apache-2.0`.
- Upstream repository, <https://github.com/facebookresearch/dinov2>: "DINOv2 code and model weights are released under
  the Apache License 2.0" (<https://www.apache.org/licenses/LICENSE-2.0>).
- Commercial use: permitted under the Apache License 2.0, subject to its conditions.

## 2. Weights fitted by the author

The view decision probe (`keep_probe_dino_cat`), the three-way view rule c1 (`view_rule_c1_folds`) and the separator
checkpoint (`separation_best.pt`) were fitted or fine-tuned by the author on Street View images. They are not part of
the source code and `LICENSE` does not cover them. They are published on the Hugging Face Hub
(`TommasoAiello13/ofs3-weights`) under the Creative Commons Attribution-NonCommercial 4.0 International licence.
The separator checkpoint is a fine-tune of the model in 1.2 and remains subject to its terms as well. No
commercial licence to these weights is available: they were fitted on Street View images, whose terms are
described in section 4. The code locates
these files and checks their hashes (see "Model weights" in `docs/DATA_AND_WEIGHTS.md`).

## 3. Datasets

### Cityscapes

Terms: <https://www.cityscapes-dataset.com/license/>. Quoted:

> "This dataset is made freely available to academic and non-academic entities for non-commercial purposes such as
> academic research, teaching, scientific publications, or personal experimentation."

> "It is permissible to distribute derivative works in as far as they are abstract representations of this dataset
> (such as models trained on it or additional annotations that do not directly include any of our data) and do not
> allow to recover the dataset or something similar in character. That you may not use the dataset or any derivative
> work for commercial purposes as, for example, licensing or selling the data, or using the data with a purpose to
> procure a commercial gain."

This repository contains no Cityscapes data. It uses the Cityscapes label set as the class names of module 2.

## 4. Google Street View content

- **This repository contains no Street View image**, tile, panorama, print or anything built from their pixels. The
  graphical abstract is a schematic drawing on the geometry and the masks of one run, with no Street View pixel.
- Module 1a calls the Google Street View Static API with **your own Google Maps Platform API key**. Every request you
  make, every image you obtain and anything you derive from it is governed by your own agreement with Google and by
  the Google Maps Platform terms that apply to your account (<https://cloud.google.com/maps-platform/terms>), not by
  `LICENSE`. Those terms were not re-read for this notice. Read them, and the limits stated in
  the thesis, before any request.
- You are responsible for your key, its billing and its use. Never commit it: keep it in `.env.local`, which is ignored
  by git.

## 5. Services and assets loaded by the live map and the web report

The live map and the web report use the following at run time. None of them is copied into this
repository; each is fetched by the browser of the user who opens the page, and its terms bind that user.

- Leaflet 1.9.4, from the cdnjs CDN.
- MapLibre GL 5.24.1 and @maplibre/maplibre-gl-leaflet 0.1.4, from the jsDelivr CDN (live map only).
- OpenFreeMap vector tiles, "positron" style (live map street layer): terms at <https://openfreemap.org/tos/>;
  attribution "OpenFreeMap © OpenMapTiles Data from OpenStreetMap", as the service publishes it.
- OpenStreetMap data and the tiles of OpenStreetMap France ("© OpenStreetMap contributors"):
  <https://www.openstreetmap.org/copyright>.
- Esri World Imagery (optional aerial layer of both pages), item licensed under the Esri Master License
  Agreement. The pages show the attribution Esri requires: "Powered by Esri" and "Source: Esri, Vantor, Earthstar
  Geographics, and the GIS User Community". Esri's summary of terms (<https://www.esri.com/content/dam/arcgisonline/docs/tou_summary.pdf>,
  read 2026-12-14) states: "Use with Esri software and comply with its terms of use. If you do not have Esri software,
  you must purchase an ArcGIS Online subscription." It also forbids systematic harvesting or redistribution of basemap
  tiles and the commercial use of ArcGIS Living Atlas content, which includes this layer. The tiles are only displayed by
  the browser, never stored or redistributed by this software. A user who is not covered by those terms should keep the
  street layer and not switch to the aerial one.
- The French national geocoding service.

## 6. Python dependencies

The packages listed in `pyproject.toml` are installed separately by the user and keep their own licences. None of their
code is copied into this repository.
