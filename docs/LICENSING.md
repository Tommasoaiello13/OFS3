# Licence and citation

## Licence

Copyright (c) 2026 Tommaso Aiello.

The source code in this repository is licensed under the **PolyForm Noncommercial License 1.0.0**. The full text is in
`LICENSE` and at <https://polyformproject.org/licenses/noncommercial/1.0.0>. In the licence's own words, "Any
noncommercial purpose is a permitted purpose", and "Use by any charitable organization, educational institution, public
research organization, public safety or health organization, environmental protection organization, or government
institution is use for a permitted purpose regardless of the source of funding or obligations resulting from the
funding." Read `LICENSE` for the complete terms; this summary does not replace them.

The code is publicly released under a noncommercial licence.

**Commercial use.** Any use outside the terms of `LICENSE`, including commercial use, needs a separate written licence
from the author. To ask for one, open an issue in this repository titled "Commercial licence enquiry", without any
confidential detail, or contact the author through the GitHub profile linked from this repository.

**What the licence does not cover.** `LICENSE` covers this code only. Model weights, the configuration files in
`separation/artefacts/` (copied from an upstream model release), the weights fitted by the author, datasets, Street View content and the services the live map
loads keep their own terms, listed in `THIRD_PARTY_NOTICES.md`. In short:

- **Model weights** are not in this repository. The module 2 segmentation weights are non-commercial (Cityscapes terms
  and the Mask2Former Model Zoo licence, CC BY-NC 4.0); the view encoder `facebook/dinov2-small` is under the Apache
  License 2.0. The weights fitted by the author are published on the Hugging Face Hub under CC BY-NC 4.0; no
  commercial licence to them is available (see `THIRD_PARTY_NOTICES.md`, section 2).
- **Street View.** This repository ships no Street View image. Module 1a calls the Google Street View Static API with
  your own API key; every request and every image you obtain is governed by your own agreement with Google and the
  Google Maps Platform terms, not by `LICENSE`.

**Contributions** are accepted under the Contributor License Agreement in `CLA.md`; see `CONTRIBUTING.md`. Every
contribution is also licensed to the public under the PolyForm Noncommercial License 1.0.0, like the rest of the code.

**Security.** Report vulnerabilities privately, as described in `SECURITY.md`, never in a public issue.

## How to cite

If you use this code, or results produced with it, in a publication, please cite the thesis in which it was developed.
This is a request from the author, not a condition of `LICENSE`.

> Aiello, T. (2026). *Scalable, Automatic Methodology for Facade Orthophotos from Street-Level
> Imagery: OF-S³, Computer Vision Pipeline for Building Renovation Data & Urban Energy Modelling* [Master's thesis,
> Politecnico di Milano, School of Architecture Urban Planning Construction Engineering, Master of Science in Building
> and Architectural Engineering].

BibTeX:

```bibtex
@mastersthesis{aiello_ofs3_thesis,
  author = {Aiello, Tommaso},
  title  = {Scalable, Automatic Methodology for Facade Orthophotos from Street-Level Imagery:
            {OF-S\textsuperscript{3}}, Computer Vision Pipeline for Building Renovation Data \& Urban Energy Modelling},
  school = {Politecnico di Milano, School of Architecture Urban Planning Construction Engineering},
  type   = {Master's thesis, Master of Science in Building and Architectural Engineering},
  year   = {2026}
}
```

Machine-readable citation metadata is in `CITATION.cff`.
