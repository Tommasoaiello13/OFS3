"""Where frames come from. ``Owned`` reads frames already bought; ``Paid`` goes through ``acquisition`` and is the only
path to a purchase. No function here buys without a ceiling in frames given by the caller.

An owned frame is ``{pano_id, heading_deg, pitch_deg, fov_deg, path, yaw_deg, heading_ref_deg}``; FOV 30 frames carry the yaw
and the heading they were laid out from. A panorama is ``{pano_id, lat, lon, date}``.
"""
import json
from collections import defaultdict
from pathlib import Path

from .. import config
from ..acquisition import streetview
from ..geometry.geodesy import angle_diff

SAME_HEADING_DEG = 1.0      # owned frames of one composition share a heading to this tolerance. Ours, unsourced


class Owned:
    def __init__(self, panoramas, frames):
        self.panoramas = list({p["pano_id"]: p for p in panoramas}.values())
        self._90, self._30 = defaultdict(list), defaultdict(list)
        for f in frames:
            (self._90 if f["fov_deg"] == 90 else self._30)[f["pano_id"]].append(f)

    @classmethod
    def from_index(cls, path):
        """The index the replay reads: ``{name: {stations, frames}}``. Any other key of a record is not read."""
        index = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([p for r in index.values() for p in r["stations"]], [f for r in index.values() for f in r["frames"]])

    def has(self, pano_id):
        return pano_id in self._90

    def heading_of(self, pano_id):
        """The capture headings owned for a panorama: first those with FOV 30 tiles laid out from them, then most frames
        first, then the lower heading (a tie never depends on the order the sidecars were read). The owned index keeps
        every FOV 90 heading bought, so a panorama bought again from another street or side must still lead with the
        heading its FOV 30 grid belongs to."""
        count = defaultdict(int)
        for f in self._90.get(pano_id, ()):
            count[f["heading_deg"]] += 1
        return sorted(count, key=lambda h: (not self.tiles30(pano_id, h), -count[h], h))

    def tiles90(self, pano_id, heading):
        """``[(path, pitch), ...]`` of a panorama at ``heading``, lowest pitch first. One frame per pitch: when a
        panorama is owned at two headings within ``SAME_HEADING_DEG`` (a neighbour bought once for each main it
        served, 343.09 and 343.68 degrees on rue de Trudaine), the frame nearest to ``heading`` is taken."""
        best = {}
        for f in self._90.get(pano_id, ()):
            d = angle_diff(f["heading_deg"], heading)
            p = float(f["pitch_deg"])
            if d <= SAME_HEADING_DEG and (p not in best or d < best[p][0]):
                best[p] = (d, f["path"])
        return sorted(((path, p) for p, (_, path) in best.items()), key=lambda x: x[1])

    def tiles30(self, pano_id, heading):
        """``[frame, ...]`` of FOV 30 tiles laid out from ``heading``."""
        return [f for f in self._30.get(pano_id, ()) if f["heading_ref_deg"] is not None
                and angle_diff(f["heading_ref_deg"], heading) <= SAME_HEADING_DEG]

    def tiles30_any(self, pano_id, heading):
        """Every owned FOV 30 tile of a panorama, whatever heading its grid was laid out from, with its yaw taken again
        from ``heading`` (``heading_ref_deg = heading``). For a side station (``config.SIDE_FROM_FOV30``): its grid is
        aimed at the part of the central facade it draws, not at the composition's heading, and the canvas only needs each
        tile's absolute heading, which ``heading + yaw`` keeps."""
        return [dict(f, yaw_deg=round((f["heading_deg"] - heading + 180.0) % 360.0 - 180.0, 2), heading_ref_deg=heading)
                for f in self._30.get(pano_id, ())]


def views90(pano, heading, pitches):
    item = dict(pano_id=pano["pano_id"], base_heading_deg=heading, heading_reference="true_north", lat=pano["lat"],
                lon=pano["lon"], pitches_deg=list(pitches))
    return streetview.expand("facade_fov90", [item])


def views30(pano, heading, tiles):
    """One input per grid row: columns differ between rows, and ``expand`` multiplies offsets by pitches."""
    rows = defaultdict(list)
    for t in tiles:
        rows[t["pitch_deg"]].append(t["yaw_deg"])
    items = [dict(pano_id=pano["pano_id"], base_heading_deg=heading, heading_reference="true_north", lat=pano["lat"],
                  lon=pano["lon"], pitches_deg=[p], heading_offsets_deg=y) for p, y in rows.items()]
    return streetview.expand("facade_fov30_tiles", items)


def estimate(views, data_dir, session, api_key):
    """The acquisition plan of ``views``: ``n`` frames to buy and ``usd``. Free metadata only, nothing bought."""
    return streetview.plan(views, data_dir, session=session, api_key=api_key)


class Paid:
    """Purchases of one run under ``cap_frames``, the ledger ceiling of ``data_dir``."""

    def __init__(self, data_dir, session, api_key, cap_frames):
        self.data_dir, self.session, self.api_key, self.cap = Path(data_dir), session, api_key, int(cap_frames)
        self.bought = 0

    def buy(self, views):
        """Buy the frames of one group together. Returns ``{view: path}`` of the frames usable."""
        found = estimate(views, self.data_dir, self.session, self.api_key)
        print(f"group: {found['n']} frames to buy, {found['usd']:.3f} USD, ceiling {self.cap} frames", flush=True)
        if found["n"]:
            streetview.fetch(found, session=self.session, data_dir=self.data_dir, cap=self.cap, api_key=self.api_key,
                             confirm=True)
            self.bought += found["n"]
        return {v: p for v, p in ((v, self._path(v)) for v in views) if p}

    def _path(self, view):
        key = streetview.content_key(view)
        side = streetview.sidecar_path(self.data_dir, key)
        if not side.exists():
            record = streetview.owned_index(self.data_dir).get(key)
            return record["path"] if record else None
        ok = json.loads(side.read_text(encoding="utf-8")).get("filter_verdict") == "ok"
        path = self.data_dir / key
        return str(path) if ok and path.exists() else None


FRAMES_PER_TARGET = (21, 32)    # low: 3 stations at 2 pitches and 15 tiles; high: 4 pitches and 20 tiles. Stored grids: 13 to 21
FRAMES_PER_TARGET_PRINCIPAL = (21, 56)  # the principal building rule. Low: the low count above, not a minimum; high: 9 stations
                                        # (main, two neighbours, a chain of principal.CHAIN_MAX = 3 beyond each) at 4 pitches and
                                        # 20 tiles, the most it asks for (40 with one station beyond, before the chain was added)


def budget(n_targets, survey_frames=0, per_target=FRAMES_PER_TARGET):
    """Frames and USD of a run, low and high, printed before any purchase. A street or a zone costs ``survey_frames`` to find
    its buildings; what each building then costs is ``per_target``, their number is known only after the survey."""
    lo, hi = (n_targets * k for k in per_target)
    return dict(targets=n_targets, frames_low=lo, frames_high=hi, usd_low=round(lo * config.USD_PER_IMAGE, 3),
                usd_high=round(hi * config.USD_PER_IMAGE, 3), survey_frames=survey_frames, per_target=per_target,
                usd_survey=round(survey_frames * config.USD_PER_IMAGE, 3))
