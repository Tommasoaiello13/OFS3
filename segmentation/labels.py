"""Cityscapes semantic classes in the order of the checkpoint's output channels.

The 19 evaluation classes are the Cityscapes trainIds 0-18 (Cordts et al., "The Cityscapes Dataset for Semantic Urban
Scene Understanding", CVPR 2016). The loader checks the checkpoint's own label names against this tuple, so an index
used elsewhere (``BUILDING``) can never silently point at another class.

References
  Cordts, M. et al. (2016), "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.
"""

CITYSCAPES_LABELS = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
)

BUILDING = 2  # trainId of "building"
assert CITYSCAPES_LABELS[BUILDING] == "building"
