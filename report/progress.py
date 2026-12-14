"""Progress of a run: the estimate of the time left and ``progress.json``.

``estimate(done_seconds, total)`` takes the seconds of the cases done; the time left is their mean times the cases still
to do. The basis is named, "fewer than three cases" below three (ours, unsourced: the number under which a mean is shown
as weak), "mean of the cases done" from three on.
"""
import json
import os
from pathlib import Path

WEAK_BELOW = 3


def estimate(done_seconds, total):
    """``dict(done, total, mean_s, left_s, basis)``; ``mean_s`` and ``left_s`` are ``None`` when no case is done."""
    done = len(done_seconds)
    mean_s = sum(done_seconds) / done if done else None
    left_s = None if mean_s is None else mean_s * (total - done)
    basis = "fewer than three cases" if done < WEAK_BELOW else "mean of the cases done"
    return dict(done=done, total=total, mean_s=mean_s, left_s=left_s, basis=basis)


def write(run_dir, est):
    """Write ``progress.json`` through a temporary file renamed over it, so a reader never sees half a file."""
    target = Path(run_dir) / "progress.json"
    tmp = target.with_name("progress.json.tmp")
    tmp.write_text(json.dumps(est, indent=1), encoding="utf-8")
    os.replace(tmp, target)
