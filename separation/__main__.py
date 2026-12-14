"""Entry point: ``python -m ofs3.separation`` runs the offline self check of the central building separator.

Without arguments: the SHA-256 of the two shipped base configuration files and the decision pieces on synthetic arrays (no
weights). With ``--with-weights``: also loads the checkpoint named by the environment variable, else the verified file
``weights.resolve`` finds (cache, then a download, each fallback printed as an alert), and separates one
synthetic grey frame with an all building mask (module 2 is not needed), printing k, the arm, the device and the
checkpoint SHA-256."""
import sys

import numpy as np

from . import model as M


def main(argv):
    ok = True
    for name, sha in M.BASE_FILES.items():
        got = M._sha256(str(M.ARTEFACTS / name))
        print("%s sha256 %s (%s)" % (name, got, "ok" if got == sha else "DIFFERS, not the shipped artefact"))
        ok &= got == sha
    on = np.zeros((8, 640), bool)
    on[:, 300:340] = True
    lab = np.zeros((8, 640), np.int32)
    lab[:, 300:316] = 1
    lab[:, 316:340] = 2
    masks = np.stack([lab == 1, lab == 2])
    d = M.decide(np.array([0.99, 0.97], np.float32), masks, on)
    good = d.k == 2 and not d.silent and d.central_label == 2 and d.arm == "instance cut"
    s = M.decide(np.array([0.9], np.float32), masks[:1], on)
    good &= s.k == 0 and s.silent and s.arm == "no cut" and np.array_equal(s.central, on)
    print("decision pieces on synthetic arrays: %s" % ("ok" if good else "WRONG"))
    ok &= good
    if "--with-weights" in argv:
        models = M.load()
        r = M.separate(np.full((640, 640, 3), 128, np.uint8), np.ones((640, 640), bool), models)
        print("synthetic grey frame: k %d arm %s device %s checkpoint sha256 %s" % (r.k, r.arm, models["device"],
                                                                                   r.checkpoint_sha256))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
