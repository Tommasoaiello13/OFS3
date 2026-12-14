"""The input of ``compose_case`` from the stations and frames of one target. Refuses with a reason, never with a gap."""
import cv2
import numpy as np

from .. import config
from ..geometry import footline
from ..orthophoto import canvas
from ..segmentation.labels import CITYSCAPES_LABELS
from .frames import wall_distance_m


class Refused(ValueError):
    """The case cannot be built; the message says why and names the panorama."""


def tiles30_of(frames):
    """The tile dicts of the composition from FOV 30 frames: yaw, pitch, BGR image, rotation, file path, reference heading."""
    out = []
    for f in frames:
        img = cv2.imread(f["path"], cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f["path"])
        out.append(dict(yaw=f["yaw_deg"], pitch=f["pitch_deg"], img=img, R=canvas.tile_rotation(f["yaw_deg"], f["pitch_deg"]),
                        name=f["path"], heading_ref=f["heading_ref_deg"]))
    return out


def foot_distance(name, tiles, reader):
    """``(d_foot_m, source)`` for the depth bound of ``orthophoto.register``: the wall distance ``f h / foot_row``
    (``frames.wall_distance_m``) of the main pitch 0 frame, else the median over the neighbours' pitch 0 frames with a
    [FALLBACK ALERT], else ``(None, "none")`` and the bound is off. The lowest building row is not used: it read 2.5 m
    and 145 m on stored cases (ours, measured)."""
    feet = {}
    for role, views in tiles.items():
        for path, pitch in views or []:
            if float(pitch) == 0.0:
                feet[role] = wall_distance_m(reader.read(path, 0.0).foot_row, config.CAMERA_HEIGHT_M)
    main = feet.get("main", float("nan"))
    nb = [d for r, d in feet.items() if r != "main" and d == d]
    if main == main:
        return main, "main foot"
    if nb:
        d = float(np.median(nb))
        print(f"[FALLBACK ALERT] {name}: main foot not read, d_foot {d:.2f} m from median of neighbour feet", flush=True)
        return d, "median of neighbour feet"
    print(f"[FALLBACK ALERT] {name}: no foot read on any station, depth bound off", flush=True)
    return None, "none"


def foot_ceiling(name, tiles, reader):
    """``(d_max_m, record)`` for the depth ceiling of ``orthophoto.register``: an upper bound on the wall distance
    when the wall foot lies below the bottom row of the main pitch 0 FOV 90 frame.

    It fires when the footline refused that frame with ``no_ground_contact``, no column of its central window has the
    building on ground (``footline.column_feet`` accepted), and, leaving out the columns whose bottom is a person or a
    vehicle (``config.REGISTRATION_CEILING_SKIP``), the building reaches the frame bottom (reason -1) in at least
    ``config.REGISTRATION_CEILING_SHARE`` of the columns left, themselves at least that share of the window. The foot
    row is then beyond ``r_bottom``, so ``d < d_phys = f h / r_bottom`` (``frames.wall_distance_m``) with
    ``h = config.REGISTRATION_CEILING_H_M``; the ceiling handed on is ``register.DEPTH_BOUND_K * d_phys`` (config.py).
    Returns ``(None, record)`` when it does not fire, ``(None, None)`` without a main pitch 0 frame. Ours."""
    from ..orthophoto import register
    for path, pitch in tiles.get("main") or []:
        if float(pitch) != 0.0:
            continue
        lab = reader.read(path, 0.0).labels
        ids = [[i for i, n in enumerate(CITYSCAPES_LABELS) if n in names]
               for names in (footline.BUILDING, footline.GROUND, config.REGISTRATION_CEILING_SKIP)]
        c_y, c_x, _ = footline.geometry(*lab.shape)
        _, _, accepted, reason = footline.column_feet(lab, ids[0], ids[1], c_y, c_x)
        rejection = footline.detect(lab, CITYSCAPES_LABELS).rejection
        kept = ~np.isin(reason, ids[2])
        share = float((reason[kept] == -1).mean()) if kept.any() else 0.0
        rec = dict(share_to_bottom=round(share, 3), columns_kept=int(kept.sum()), columns=int(reason.size),
                   columns_on_ground=int(accepted.sum()), footline=rejection)
        if (rejection == footline.NO_GROUND_CONTACT and int(accepted.sum()) == 0
                and kept.sum() >= config.REGISTRATION_CEILING_SHARE * reason.size
                and share >= config.REGISTRATION_CEILING_SHARE):
            r_bottom = (lab.shape[0] - 1) - c_y
            d_phys = wall_distance_m(r_bottom, config.REGISTRATION_CEILING_H_M)
            d_max = register.DEPTH_BOUND_K * d_phys
            print(f"[FALLBACK ALERT] {name}: wall foot below the lowest main frame (building to the bottom in {share:.0%} "
                  f"of {int(kept.sum())} central columns, none on ground): wall nearer than d_phys {d_phys:.2f} m = f h / "
                  f"{r_bottom:.1f} px with h {config.REGISTRATION_CEILING_H_M} m (config.REGISTRATION_CEILING_H_M = "
                  f"config.CAMERA_HEIGHT_M, an assumption); registration depth ceiling d_max {d_max:.2f} m = "
                  f"DEPTH_BOUND_K {register.DEPTH_BOUND_K} x d_phys", flush=True)
            return d_max, dict(rec, d_max_m=round(d_max, 3), d_phys_m=round(d_phys, 3), r_bottom_px=r_bottom,
                               h_m=config.REGISTRATION_CEILING_H_M, K=register.DEPTH_BOUND_K)
        return None, rec
    return None, None


def build(name, stations, tiles, heading, frames30, reader, frames30_side=None):
    """``stations`` ``{role: panorama}``, ``tiles`` ``{role: [(path, pitch), ...]}`` at the capture ``heading``;
    ``frames30_side`` ``{pano_id: [FOV 30 frame, ...]}`` of the neighbours, read only when ``config.SIDE_FROM_FOV30`` is on;
    each role takes the frames of the panorama it holds now."""
    tiles = {r: v for r, v in tiles.items() if v}
    if "main" not in tiles:
        raise Refused(f"main station {stations['main']['pano_id']}: no frame")
    if not any(pitch == 0.0 for _, pitch in tiles["main"]):
        raise Refused(f"main station {stations['main']['pano_id']}: no frame at pitch 0, the wall foot cannot be read")
    if len(tiles) < 2:
        raise Refused(f"main station {stations['main']['pano_id']}: no neighbour with frames")
    if not frames30:
        raise Refused(f"main station {stations['main']['pano_id']}: no FOV 30 tiles")
    tiles30 = tiles30_of(frames30)
    side30 = {}
    if config.SIDE_FROM_FOV30:
        for r in tiles:
            f = (frames30_side or {}).get(stations[r]["pano_id"]) if r != "main" else None
            if f:
                side30[r] = tiles30_of(f)
    d_foot_m, d_foot_source = foot_distance(name, tiles, reader)
    d_max_m, d_max_record = foot_ceiling(name, tiles, reader)
    return dict(name=name, d_foot_m=d_foot_m, d_foot_source=d_foot_source, d_max_m=d_max_m, d_max_record=d_max_record, tiles=tiles, heading=heading, tiles30=tiles30, heading_ref30=tiles30[0]["heading_ref"],
                stations={r: dict(lat=stations[r]["lat"], lon=stations[r]["lon"]) for r in tiles},
                tile_instances=lambda role, path, pitch: reader.read(path, pitch).instances,
                main_tile_labels=[(reader.read(p, q).labels, float(q)) for p, q in tiles["main"]],
                label_names=CITYSCAPES_LABELS, tiles30_side=side30)
