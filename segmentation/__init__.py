"""Semantic segmentation (module 2): one checkpoint loader, the label map, the building probability and the masks.

No code runs at import, and importing the package loads neither torch, transformers nor OpenCV; install the ``seg``
extra to run the model. ``python -m ofs3.segmentation`` runs the offline self check."""
from .labels import BUILDING, CITYSCAPES_LABELS
from .model import building_probability, free_commit_mb, load, release, segment
from .postprocess import apply_chain, building_mask, building_mask_tuned, largest_component

__all__ = ["load", "release", "segment", "building_probability", "building_mask", "apply_chain", "largest_component",
           "building_mask_tuned", "CITYSCAPES_LABELS", "BUILDING", "free_commit_mb"]
