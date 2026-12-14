# Since the thesis

The thesis, coming soon on POLITesi, gives the method of OF-S³, its mathematics, its validation
and its references. This page lists what the code of this release does beyond it, so that a reader of both knows which
parts are new and why each was added. Every number below was measured with this code on stored Paris cases, and
every change named here is on by default.

**Giving the buildings.** The thesis places targets one at a time, as an address or a point on the live map. The
release keeps that entry and adds three more, because a survey of a district is not typed point by point: one side of a
street between two points, composed as one strip (`python -m ofs3 street`); a grid of points every `STEP_M` metres
around a centre (`ofs3.run.grid_points`); and a memory of every selection made, kept in `~/.ofs3/inputs.json`, so that a
selection run once can be run again by name (`--inputs --pick last`). The live map reads the same memory and starts a
run from the page, after the price is shown and confirmed.

**Checking the probe before buying.** Before this release the frames were bought first and the run stopped after, at the view
decision, when the probe was missing; now `run/__main__.py` and `run_paid` ask `view_probe_ready` before the survey frames
and before the product frames.

**Registering the side stations.** The guided search of the registration now scores only the scale and shift that fall
inside the band of wall distances it has already computed. A far plane, such as the wall across a courtyard, can
collect as many matches as the facade inside the wider search box, and the band removes it before it is ever chosen:
on one stored case, the facade is found by 10 of 10 random seeds against 19 of 40 before.

After a side is registered, its points are matched again inside a box that follows the fitted pose, and the fit is repeated;
on 72 sides this denser pass gave more matches on all 72.

Last, the scale of each side station is checked on the image itself and
fitted again when the field of displacements against the main station asks for it. The refit keeps one scale and two
shifts, so verticals stay vertical; one stored case had a side drawn 6.0 % short on both axes, which doubled a
window at the seam, and that is the error this check finds and refits.

**Sampling the frames.** Each frame is now sampled about the centre of its pixel grid, at (W − 1) / 2, in the narrow
30° frames and in the 90° canvases alike, so that the two views of one panorama fall on the same pixels: their offset
went from (0.84, 1.51) to (0.15, 0.60) pixels. A side station that owns 30° frames is drawn from them, and from its 90°
canvas only where they do not reach. On the roof of a neighbouring building this took the stretch of one source pixel
from 3.0 × 9.1 product pixels down to 1.1 × 4.1, so the neighbour's share of the facade is as sharp as the main one.

**Composing the wall.** A small island of one station inside the area of another, at most 0.25 m² and enclosed for at
least nine tenths by that other station, now goes to the station around it, which removes isolated wedges of a second
view from a roof or a sky. A seam between two stations may leave its column by up to 1.5 m and follow the path of least
difference between them (Efros and Freeman, 2001), so that it reaches the nearest pier, where both stations agree
because the pier lies on the wall plane; 1.5 m is half the median bay of twelve Paris facades. A wall shown from its nearest
station although no station sees it clear, behind a tree or a pole, is drawn inside a dashed outline in
`orthophoto.png` and hatched in `orthophoto_hatched.png`; masked cells and cells no station covers are hatched in both, so the reader of the orthophoto knows which pixels to trust. With all of these on, 25 of
the 25 stored bench cases that compose a facade compose it.
