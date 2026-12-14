"""Central building separator: the building instances of one Street View frame and the central one, or no cut.

No code runs at import, and importing the package loads neither torch nor transformers; install the ``separation``
extra to run it. The building mask is an argument computed by module 2 (``segmentation``);
``pipeline.run_frame`` calls the two in turn. ``python -m ofs3.separation`` runs the offline self check."""
from .model import (BAND, CHECKPOINT_ENV, CHECKPOINT_MD5, CHECKPOINT_SHA256, DECODE_THRESHOLD, KEEP_THRESHOLD, SILENCE_SHARE, Separation,
                    central_instance, decide, label_map, load, predict_instances, release, separate, silent)

__all__ = ["load", "release", "separate", "decide", "predict_instances", "label_map", "silent",
           "central_instance", "Separation", "CHECKPOINT_ENV", "CHECKPOINT_MD5", "CHECKPOINT_SHA256", "KEEP_THRESHOLD", "DECODE_THRESHOLD",
           "BAND", "SILENCE_SHARE"]
