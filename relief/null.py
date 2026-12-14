"""The test a box value must survive before it may be called a reading of an element: the same statistic on boxes nothing names.

What this module refuses to claim:
- Passing this null does not show an element was read. It is a necessary condition. On the development wall
  facade a median with no band passed it in a zone the laser reference calls flat, and then failed on the second station.
- It gives no element value of its own. Its wall strip and its statistics fell on the open wall (measured), and they are here so that the failure can be repeated, not to be used as a reader.
- The strip offsets are open wall choices, not physics. The strip stands on whatever is above the box.

Each box's wall is the median of kept cells in a strip above it (pooled over the strips when ``read`` takes several
boxes), so the test measures relief against a local wall and not
absolute depth. A band truncated median returns a value inside its band on any cells; that is the failure this exists to show.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NullParams:
    """Constants of the open wall test. All are our own choices, none is sourced, tol_m is provisional."""
    gap_low: float = 0.13       # strip bottom above the box top, m
    gap_high: float = 1.15      # strip top above the box top, m
    wide: tuple = (0.05, 1.5)   # relief band of the WIDE statistic, m, exclusive
    tol_m: float = 0.10         # a free box matches within this of the element's own value
    step_s: float = 0.5         # sliding step along the wall, m
    step_z: float = 0.25        # sliding step in height, m
    height_m: float = 0.90      # height of a sliding box, m
    clear_m: float = 0.25       # NCC half height: a free box stays this far from anything named
    max_share: float = 0.25     # at or over this share of free boxes matching, the value does not separate
    min_boxes: int = 30         # under this the wall cannot answer
    min_cells: int = 500        # kept cells for a box or a strip to count


@dataclass(frozen=True)
class CellMap:
    """A depth map on the facade: row 0 at z_top, column 0 at s_left."""
    dep: np.ndarray
    keep: np.ndarray
    s_left: float
    z_top: float
    cell_m: float = 0.01

    def cells(self, box):
        """Kept depths inside box (s0, s1, z0, z1). A box wholly off the map has none."""
        s0, s1, z0, z1 = box
        h, w = self.dep.shape
        c0 = max(int(round((s0 - self.s_left) / self.cell_m)), 0)
        c1 = min(int(round((s1 - self.s_left) / self.cell_m)) + 1, w)
        r0 = max(int(round((self.z_top - z1) / self.cell_m)), 0)
        r1 = min(int(round((self.z_top - z0) / self.cell_m)) + 1, h)
        if r1 <= r0 or c1 <= c0:             # a negative end would wrap and read the whole column
            return np.zeros(0, dtype=self.dep.dtype)
        return self.dep[r0:r1, c0:c1][self.keep[r0:r1, c0:c1]]


def strip(box, params=NullParams()):
    """The wall strip above a box: same s range, offsets from its top."""
    return (box[0], box[1], box[3] + params.gap_low, box[3] + params.gap_high)


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def clear_of(box, named, pad):
    p = (box[0] - pad, box[1] + pad, box[2] - pad, box[3] + pad)
    return not any(overlaps(p, n) for n in named)


def read(cmap, boxes, params=NullParams()):
    """WIDE and SIGNED relief of pooled boxes against their strips; None when a floor is not met.

    WIDE is the median relief inside params.wide. SIGNED is the median over all kept cells. band_floor says whether WIDE
    stands on min_cells inside its band."""
    front = np.concatenate([cmap.cells(b) for b in boxes])
    wall = np.concatenate([cmap.cells(strip(b, params)) for b in boxes])
    if len(front) < params.min_cells or len(wall) < params.min_cells:
        return None
    wd = float(np.median(wall))
    rel = wd - front
    kept = rel[(rel > params.wide[0]) & (rel < params.wide[1])]
    return dict(wall=round(wd, 3), wide=round(float(np.median(kept)), 3) if len(kept) else None, signed=round(float(np.median(rel)), 3),
                n=len(front), n_wall=len(wall), n_band=len(kept), band_floor=len(kept) >= params.min_cells)


def slide(cmap, value, width, region, named, statistic="wide", params=NullParams()):
    """Slide a box of an element's width over region (s0, s1, z0, z1), off everything named, and count matches of its value.

    answer: "too few" under min_boxes, "does not separate" at or over max_share, else "not refuted", which is no proof."""
    vals = []
    for s in np.arange(region[0], region[1] - width + 1e-9, params.step_s):
        for z in np.arange(region[2], region[3] - params.height_m + 1e-9, params.step_z):
            b = (float(s), float(s + width), float(z), float(z + params.height_m))
            if not clear_of(b, named, params.clear_m):
                continue
            r = read(cmap, [b], params)
            if r is not None and r[statistic] is not None:
                vals.append(r[statistic])
    within = sum(abs(v - value) <= params.tol_m for v in vals)
    if len(vals) < params.min_boxes:
        answer = "too few"
    else:
        answer = "does not separate" if within / len(vals) >= params.max_share else "not refuted"
    return dict(boxes=len(vals), within=within, share=round(within / len(vals), 4) if vals else None, answer=answer,
                median=round(float(np.median(vals)), 3) if vals else None)
