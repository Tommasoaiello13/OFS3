"""The skyline top of the run (``run/batch.py`` skyline_top, trim_top): when the cornice rule finds no cornice, the rows
above the roof line are trimmed. Synthetic arrays only, no model, nothing bought (the thesis)."""
import numpy as np
import pytest

from ofs3 import config
from ofs3.orthophoto import extent
from ofs3.run import batch

VEG = extent.CITYSCAPES_LABELS.index("vegetation")
PPM = 20.0
H, W = 400, 200
ROOF = 150


def scene(top_class=extent.SKY, top_colour=(235, 200, 160), wall_colour=(150, 150, 150), cornice=0):
    """Rows above ROOF: ``top_class`` with ``top_colour`` (BGR); rows from ROOF down: building with ``wall_colour``."""
    mosaic = np.zeros((H, W, 3), np.uint8)
    mosaic[:ROOF] = top_colour
    mosaic[ROOF:] = wall_colour
    labels = np.full((2, H, W), extent.BUILDING, np.int16)
    labels[:, :ROOF] = top_class
    valid = np.ones((2, H, W), bool)
    image = mosaic.copy()
    return dict(status="OK", crop=dict(cornice=cornice, rows=(0, H), cols=(0, W), image=image), image=image,
                image_hatched=image.copy(), mosaic=mosaic, labels=labels, valid=valid, ppm=PPM)


def test_labelled_sky_above_a_flat_roof_cuts_above_the_roof():
    out = batch.skyline_top(scene())
    assert out["top"] == ROOF - config.SKYLINE_TOP["margin_px"]
    assert out["kept"] == W


def test_sky_seen_through_a_crown_counts_above_the_wall():
    out = batch.skyline_top(scene(top_class=VEG, top_colour=(245, 245, 245)))
    assert out["top"] == ROOF - config.SKYLINE_TOP["margin_px"]


def test_a_crown_that_is_not_sky_coloured_abstains():
    out = batch.skyline_top(scene(top_class=VEG, top_colour=(40, 120, 60)))
    assert out["top"] is None


def test_a_pale_wall_is_never_sky():
    r = scene(top_class=extent.BUILDING, top_colour=(245, 245, 245), wall_colour=(245, 245, 245))
    assert batch.skyline_top(r)["top"] is None


def test_pale_stone_behind_leaves_below_the_wall_top_is_not_sky():
    r = scene()
    r["labels"][:, 250:300] = VEG
    r["mosaic"][250:300] = (245, 245, 245)
    assert batch.skyline_top(r)["top"] == ROOF - config.SKYLINE_TOP["margin_px"]


@pytest.mark.parametrize("case", ["cornice found", "not composed", "no image"])
def test_not_applied(case):
    r = scene(cornice=12 if case == "cornice found" else 0)
    if case == "not composed":
        r["status"] = "NO_NEIGHBOUR"
    if case == "no image":
        r["image"] = None
    assert batch.skyline_top(r) is None


def test_trim_moves_the_crop_rows_and_cuts_both_images():
    r = scene()
    out = batch.trim_top(r, 110)
    assert out["crop"]["rows"] == (110, H)
    assert out["image"].shape[0] == H - 110 and out["image_hatched"].shape[0] == H - 110
    assert out["crop"]["image"].shape[0] == H - 110
    assert out["crop"]["cornice"] == 0 and out["labels"] is r["labels"]
    assert out["crop"]["skyline_top"] == 110 and "skyline_top" not in r["crop"]


@pytest.mark.parametrize("top", [0, -5, H])
def test_trim_never_adds_rows_nor_empties_the_image(top):
    r = scene()
    assert batch.trim_top(r, top) is r
