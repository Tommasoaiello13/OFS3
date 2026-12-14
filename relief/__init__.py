"""Depth of a facade element from horizontal parallax, GIVEN A NAMED BOX. It does not find the element.

What this package refuses to claim:
- It does not detect elements. A person, or a caller with its own validated detector, names the window. No detector of
  balconies or windows has passed a test in this project.
- It does not read horizontal elements. Slabs, fascias, sills and cornices carry no vertical texture and return no value.
- It does not read recesses, nor an element seen from fewer than two stations with horizontal baseline.
- It does not give a depth from one image.
- Its validation status is what the accompanying documentation states, for the elements listed there, and nothing wider.

Input: Street View tiles of a main station and side stations, and their metadata. No OpenStreetMap, no registry.
"""
from .parallax import Params, Sweep, Tile, element_value

__all__ = ["Params", "Sweep", "Tile", "element_value"]
