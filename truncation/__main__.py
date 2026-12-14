"""Entry point: ``python -m ofs3.truncation`` runs the offline self check of the truncation verdict.

Synthetic 64 x 64 masks only, no model, no image: a blob cut by the frame top, a blob with sky above, an empty mask,
a blob with a tree crown (25 rows, more than half the 40 row band) above its top and sky above the crown, the
same scene read by the default mode, a blob cut by the frame top on half of the axis columns (frame touch gate),
a separated building cut at one end column only (whole width read: truncated, the axis read sees its middle framed)
and a taller neighbour rising to the frame top along one side of the separated mask (not truncation). Exit 0 when
every case gives the expected verdict."""
import sys
import time

import numpy as np

from . import rule as R
from ..segmentation.labels import BUILDING


def _scene(top_row, above, crown_rows=0):
    """64 x 64 view: a building filling columns 8 to 55 from ``top_row`` down, sky over it, and ``crown_rows`` rows of
    class ``above`` directly over the building top."""
    lab = np.full((64, 64), R.SKY, dtype=np.int64)
    lab[top_row:, 8:56] = BUILDING
    lab[max(0, top_row - crown_rows):top_row, 8:56] = above
    return (lab == BUILDING).astype(np.uint8), lab


def main(argv):
    t0 = time.perf_counter()
    cases = []
    blob, lab = _scene(0, R.SKY)
    cases.append(("cut by the frame top", R.verdict(blob, lab, combine="both").verdict, R.TRUNCATED))
    blob, lab = _scene(20, R.SKY)
    cases.append(("sky above the top", R.verdict(blob, lab, combine="both").verdict, R.COMPLETE))
    cases.append(("empty mask", R.verdict(np.zeros((64, 64), np.uint8), np.full((64, 64), R.SKY), combine="both").verdict,
                  R.NO_FACADE))
    blob, lab = _scene(30, R.VEGETATION, crown_rows=25)
    cases.append(("crown, sky above it", R.verdict(blob, lab, combine="axis").verdict, R.OCCLUDED))
    cases.append(("same, whole mode", R.verdict(blob, lab, combine="whole").verdict, R.COMPLETE))
    blob, lab = _scene(30, R.SKY)
    lab[:30, 8:32] = BUILDING
    blob = (lab == BUILDING).astype(np.uint8)
    cases.append(("half the axis cut", R.verdict(blob, lab, combine="axis").verdict, R.TRUNCATED))
    blob, lab = _scene(20, R.SKY)
    lab[:20, 55] = BUILDING
    blob = (lab == BUILDING).astype(np.uint8)
    cases.append(("one end column cut", R.verdict(blob, lab, axis_mask=blob, combine="width").verdict, R.TRUNCATED))
    cases.append(("same, axis read", R.verdict(blob, lab, axis_mask=blob, combine="axis").verdict, R.COMPLETE))
    blob, lab = _scene(20, R.SKY)
    lab[:20, 8:14] = BUILDING
    cases.append(("neighbour at a side", R.verdict(blob, lab, axis_mask=blob, combine="width").verdict, R.COMPLETE))
    ok = True
    for name, got, want in cases:
        print("%-22s %-10s %s" % (name, got, "ok" if got == want else "WRONG, expected " + want))
        ok &= got == want
    print("version %s, %.3f s" % (R.config.TRUNCATION_VERSION, time.perf_counter() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
