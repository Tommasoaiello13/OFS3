"""Initial view decision: KEEP or not KEEP for one Street View frame, from a frozen DINOv2 encoder and a linear probe.

No code runs at import, and importing the package loads neither torch nor transformers; install
the ``view`` extra to run it. ``python -m ofs3.view_class`` runs the offline self check."""
from .model import (ENCODER_ID, ENCODER_REVISION, FEATURE_DIM, KEEP_THRESHOLD, PROBE_SHA256, ViewDecision, decide,
                    decide_features, embed, features_from_hidden, load_encoder, load_probe, probability, release)

__all__ = ["decide", "decide_features", "embed", "features_from_hidden", "probability", "load_encoder", "load_probe",
           "release", "ViewDecision", "ENCODER_ID", "ENCODER_REVISION", "PROBE_SHA256", "KEEP_THRESHOLD", "FEATURE_DIM"]
