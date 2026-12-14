# Tested environment

| component | bound in `pyproject.toml` | version of the documented checks |
|---|---|---|
| Python | >= 3.10 | 3.13 |
| numpy | any | 2.2.6 |
| requests, Pillow | any | |
| torch | >= 2.12, < 2.13 (extras `seg`, `view`, `separation`, `run`) | 2.12.1+cu126 |
| transformers | >= 5.8, < 5.9 (same extras) | 5.8.1 |
| opencv-python-headless | >= 4.13, < 4.14 (extras `seg`, `separation`, `orthophoto`, `run`) | 4.13.0 |
| opencv-python | >= 4.5.4 (extra `tilt`, line segment detector) | |
| matplotlib | >= 3.10, < 3.11 (extra `run`) | |
| psutil | any (extra `run`) | |
| torchvision | >= 0.27, < 0.28 (extras `seg`, `view`, `separation`, `run`) | 0.27.1+cu126 |
| truststore | any (base dependency; extra `tls` kept as an alias) | 0.10.4 |
| pytest, scikit-image | any (extra `dev`) | |

The last column is `config.SEG_MEASURED_WITH` and `separation.model.MEASURED_WITH`.

Optional extra `seg` (`pip install -e ".[seg]"`) runs module 2 alone. Without `run` the package and module 1a import, but `python -m ofs3.run` and part of the tests do not.

To reproduce the products to the last bit, `constraints.txt` lists the exact versions of a fresh install that did
(`pip install -e ".[dev,run]" -c constraints.txt`). It is optional: the ranges above stay the requirement. Without
it, a clean clone measured on 2026-11-26 gave identical images and one float of `product.npz` differing in its last
bit (numpy 2.5.4 and scipy 1.18.1 against 2.2.6 and 1.17.1).

| model | source | licence |
|---|---|---|
| segmentation | `facebook/mask2former-swin-small-cityscapes-semantic`, pinned commit | noncommercial (Cityscapes terms, CC BY-NC 4.0) |
| view encoder | `facebook/dinov2-small`, pinned commit | Apache License 2.0 |
| central building separator | fine tuned from `facebook/mask2former-swin-tiny-coco-instance` | CC BY-NC 4.0, checkpoint on the Hugging Face Hub (`TommasoAiello13/ofs3-weights`) |
| view probe and rule c1 | fitted by the author | CC BY-NC 4.0, on the Hugging Face Hub (`TommasoAiello13/ofs3-weights`) |
