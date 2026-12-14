"""GPU parity of the pipeline route (module 2, then the separator) against stored results of the graded configuration.

Usage::

    python -m ofs3.separation.parity --design DESIGN_JSON --frames FRAMES_DIR --masks MASKS_DIR \
        --preds PREDS_NPZ --checkpoint BEST_PT [--out RESULT_JSON]

Every location is an argument: the design frames, their stored building masks and the stored predictions of the fine tuned
model are not part of this repository. Per frame three equalities:

1. the building mask of ``pipeline.building_mask`` equals the stored mask PNG read at >= 128 (0/255 PNG), bit for bit;
2. the raw instances equal the stored predictions: same count, the same masks after the same score ordering;
3. k, silent and the central label equal the graded row of the design file.

``DESIGN_JSON`` is a list of rows ``{"stem", "k", "silent", "central_label"}``; ``FRAMES_DIR/<stem>.jpg`` the frame;
``MASKS_DIR/<stem>.png`` the stored mask; ``PREDS_NPZ`` holds ``stem_i``, ``scores_i``, ``shape_i`` and ``masks_i``
(row wise packed bits) for each frame i. Design frames only; run it alone on the GPU. Exit status 0 when every frame is
equal on all three counts.
"""
import argparse
import json
import sys
import time

import numpy as np

MASK_ON = 128   # the stored building mask PNG is 0/255, read as >= 128


def load_preds(path):
    """{stem: (scores (n,), masks bool (n, H, W))} from the packed predictions file."""
    out = {}
    with np.load(path) as z:
        n = len([k for k in z.files if k.startswith("stem_")])
        for i in range(n):
            stem = str(z["stem_%d" % i])
            sc = z["scores_%d" % i]
            h, w = (int(v) for v in z["shape_%d" % i])
            if len(sc):
                mk = np.unpackbits(z["masks_%d" % i], axis=1)[:, :h * w].astype(bool).reshape(len(sc), h, w)
            else:
                mk = np.zeros((0, h, w), bool)
            out[stem] = (sc, mk)
    return out


def compare(res, row, stored_mask, stored_scores, stored_masks):
    """One frame's record: the three equalities and the score deviation (None when the instances differ)."""
    ro = np.argsort(-np.asarray(stored_scores, np.float64), kind="stable")
    no = np.argsort(-res.scores.astype(np.float64), kind="stable")
    same = bool(len(ro) == len(no) and all(np.array_equal(res.masks[no[j]], np.asarray(stored_masks[ro[j]], bool))
                                           for j in range(len(no))))
    dev = float(np.abs(res.scores[no] - np.asarray(stored_scores, np.float32)[ro]).max()) if len(no) and same else None
    rec = {"stem": row["stem"], "mask_px_diff": int((res.building_mask != stored_mask).sum()),
           "instances_identical": same, "score_max_abs_dev": dev, "k": res.k, "k_ref": row["k"],
           "silent": res.silent, "silent_ref": bool(row["silent"]), "central_label": res.central_label,
           "central_label_ref": row["central_label"], "arm": res.arm}
    rec["all_equal"] = bool(rec["mask_px_diff"] == 0 and same and res.k == row["k"]
                            and res.silent == bool(row["silent"]) and res.central_label == row["central_label"])
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("design", "frames", "masks", "preds", "checkpoint"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--out", default=None, help="write the per frame records to this JSON file")
    a = ap.parse_args(argv)
    from PIL import Image

    from .. import pipeline
    with open(a.design, "r", encoding="utf-8") as fh:
        rows = json.load(fh)
    preds = load_preds(a.preds)
    models = pipeline.load(separation_checkpoint=a.checkpoint)
    print("device", models["device"], flush=True)
    out, t0 = [], time.time()
    for row in rows:
        stem = row["stem"]
        rgb = np.array(Image.open("%s/%s.jpg" % (a.frames, stem)).convert("RGB"))
        bm = np.array(Image.open("%s/%s.png" % (a.masks, stem))) >= MASK_ON
        t1 = time.time()
        res = pipeline.run_frame(rgb, models)
        rec = compare(res, row, bm, *preds[stem])
        rec["seconds"] = round(time.time() - t1, 4)
        out.append(rec)
        if not rec["all_equal"]:
            print("DIFF", rec, flush=True)
    n = sum(r["all_equal"] for r in out)
    sec = np.asarray([r["seconds"] for r in out[1:]])   # the first frame carries the CUDA warm up
    print("frames %d all equal %d mask px diff total %d seconds %.1f" % (
        len(out), n, sum(r["mask_px_diff"] for r in out), time.time() - t0), flush=True)
    if len(sec):
        print("seconds per frame after the first: median %.3f p90 %.3f max %.3f; first %.3f" % (
            np.median(sec), np.percentile(sec, 90), sec.max(), out[0]["seconds"]), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"device": models["device"], "frames": len(out), "all_equal": n, "rows": out}, fh, indent=1)
    return 0 if n == len(out) else 1


if __name__ == "__main__":
    sys.exit(main())
