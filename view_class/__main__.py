"""Entry point: ``python -m ofs3.view_class`` runs the offline self check of the initial view decision.

Without arguments: the probe artefact SHA-256 (found offline by ``weights.resolve``) and the feature assembly on a synthetic hidden state (no weights). With
``--with-weights``: also loads the pinned encoder from the local cache only and decides one synthetic grey image,
printing the probability, the decision, the device and the revision."""
import sys

import numpy as np

from . import model as M
from .. import weights


def main(argv):
    path = weights.resolve("view_probe", package_file=M.PROBE_FILE, offline=True)
    got = weights.sha256_of(path)
    print("probe sha256 %s (%s)" % (got, "ok" if got == M.PROBE_SHA256 else "DIFFERS, not the tested artefact"))
    h = np.arange(2 * 3 * 384, dtype=np.float32).reshape(2, 3, 384)
    f = M.features_from_hidden(h)
    ok = f.shape == (2, M.FEATURE_DIM) and np.array_equal(f[:, :384], h[:, 0])
    print("feature assembly CLS then mean: %s" % ("ok" if ok else "WRONG"))
    if "--with-weights" in argv:
        from PIL import Image
        d = M.decide([Image.new("RGB", (640, 640), (128, 128, 128))], offline=True)[0]
        _, _, device = M.load_encoder(offline=True)
        print("synthetic grey frame: probability %.6f keep %s threshold %s device %s revision %s"
              % (d.probability, d.keep, d.threshold, device, d.encoder_revision))
    return 0 if got == M.PROBE_SHA256 and ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
