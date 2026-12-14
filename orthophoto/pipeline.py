"""The facade orthophoto of one case: the order of the modules, nothing else.

Each stage is a module of this package, imported below. The composition is the planar one, and
``tests/test_orthophoto_compose_case.py`` holds the order of the stages.

Order: extent gives the band, warp registers (``canvas``, ``register``) and warps, labels reads the windows, render prepares
the main window and the gains, warp draws each neighbour plane by plane with the separator's instances, owner composes, render
finishes, align and grade measure. ``labels`` runs before ``owner`` because the owner reads the labels.

``compose_case`` calls ``owner.compose_drawn`` by name. ``owner.compose_arrays`` defaults to rule swap and stops at rule keep:
neither is the product.

Heading: ``compose_case`` takes the heading the case gives it and passes it through unchanged; nothing here computes it.
On the 26 validation facades it is the registry value. For a run from images only, ``run/select.py`` (``heading_of``,
called by ``select.choose``) derives it with ``geometry.street_direction.heading_inputs`` from the street estimate and
the target.
"""
import numpy as np
from ofs3 import config  # orthophoto switches, read at call time
from ofs3.orthophoto import align, extent, grade, labels as labels_module, owner, render, warp


def grade_registration(sides, names):
    """The registration record ``grade.station_quality`` reads, from the record of ``register.register_station``: a side
    that passed the plane rule is a wall, with its inliers. Our mapping: the classes ``grade`` reads do not exist in ``register``, so they are derived here."""
    out = {}
    for n in names:
        if n != "main":
            s = sides.get(n) or {}
            used = s.get("used")
            cls = "WALL chained" if used == "chained" else "WALL" if used else "NONE"
            out[n] = dict(cls=cls, inliers=s[used]["inliers"] if used else 0)
    return out


def _main_labels(case, arrays, model, log):
    """The labels of the windows and of the FOV 90 main window: the stored ones when the case carries them, else the segmentation model."""
    lab, lab0 = case.get("labels"), case.get("labels0_fov90")
    if lab is None:
        lab = labels_module.labels_of(arrays["warped"], model, log=log)
    if lab0 is None:
        lab0 = labels_module.labels_of([arrays["warped90_main"]], model, log=log)[0]
    return np.array(lab), lab0


def _side30(case, role):
    """``dict(tiles, heading_ref)`` of the FOV 30 tiles ``case["tiles30_side"][role]`` when ``config.SIDE_FROM_FOV30`` is on and the
    station owns some, else ``None`` (the FOV 90 path). With the switch on and no tiles: a [FALLBACK ALERT], once per station.
    ``run/batch.py`` fills it from the FOV 30 frames of each neighbour panorama already owned (``batch.side30_of``)."""
    if not config.SIDE_FROM_FOV30:
        return None
    tiles = (case.get("tiles30_side") or {}).get(role)
    if not tiles:
        print("[FALLBACK ALERT] pipeline side station %s: SIDE_FROM_FOV30 is on but the case carries no FOV 30 tiles for it, "
              "drawn from its FOV 90 canvas" % role, flush=True)
        return None
    return dict(tiles=tiles, heading_ref=tiles[0]["heading_ref"])


def _scale_refit(case, arrays, lab, log):
    """The scale of every direct side station checked on the image (``warp.scale_refit``): ``(record, poses)``, ``poses``
    holding the sides whose refit passed the gate. Each side is drawn as the composition draws it: from its FOV 30 tiles
    when ``config.SIDE_FROM_FOV30`` is on and the case carries them, else from its FOV 90 canvas. The blocks are read
    where main is labelled building. A chained station is registered to its parent, not to main, and is not refitted;
    the parent of a chained station is not refitted either (the child would stay on the old scale); a case with stored
    labels cannot follow a moved window and is skipped whole."""
    names, win, heading = list(arrays["names"]), tuple(int(v) for v in arrays["window"]), case["heading"]
    rec, poses = {}, {}
    if case.get("labels") is not None:
        return dict(skipped="the case carries stored labels"), poses
    mask = np.asarray(lab)[0] == owner.BUILD
    for role in names[1:]:
        if role not in warp.register.NEIGHBOURS:
            continue
        if role in (case.get("chained") or {}).values():
            # A chained station is registered to this side's registered pose (register.register_chained): moving the
            # parent alone would leave the child on the old scale.
            rec[role] = dict(applied=False, reason="parent of a chained station")
            continue
        t30 = (case.get("tiles30_side") or {}).get(role) if config.SIDE_FROM_FOV30 else None
        if t30:
            def render_side(p, t=t30):
                return warp.warp_with_flags30(t, t[0]["heading_ref"], heading, p, win)[:2]
        else:
            def render_side(p, r=role):
                return warp.warp_station(case["tiles"][r], heading, p, win)
        new, rec[role] = warp.scale_refit(render_side, arrays["poses"][role], arrays["warped"][0], win, mask, log)
        rec[role]["side_source"] = "fov30" if t30 else "fov90"
        log("scale refit %s: %s" % (role, rec[role]))
        if "scale" in rec[role] and not rec[role]["applied"]:
            print("[FALLBACK ALERT] pipeline.scale_refit: %s asked a scale change of %+.3f and stays as registered: %s"
                  % (role, rec[role]["scale"], rec[role]["reason"]), flush=True)
        if rec[role]["applied"]:
            poses[role] = new
    return rec, poses


def compose_case(case, model=None, log=None):
    """The composition of one case, from the tiles to the graded image.

    ``case``: a dict with ``name``; ``tiles`` ``{role: [(path, pitch_deg), ...]}`` (FOV 90); ``heading``; ``stations``
    ``{role: {"lat", "lon"}}``; ``tiles30``, ``heading_ref30`` (FOV 30 main); ``tile_instances(role, path, pitch)`` the
    separator's ids of one tile. The wall band is ``row_band``, ``(top, foot)``, when the case carries it (the bench),
    else it comes from the images: ``main_tile_labels`` ``[(labels, pitch), ...]`` and ``label_names`` go to
    ``extent.row_band_from_tiles``, ``camera_h`` when known. ``labels`` and ``labels0_fov90``: stored labels, else ``model``
    (``labels.labels_of``, which loads the default segmentation model on ``None``). ``gap_m``: the crop gap, ``extent.GAP_M`` when absent.
    ``forced_planes``: the selector's rungs, ``dict(p_px, sides={role: dict(rung, ds_m, b_ref)})``
    (``storeys.plane_check.forced_planes_of``); when present and not empty they go to ``warp.stage`` as ``forced`` and the
    stations are composed on the forced poses; absent, nothing changes. Optional keys also read: ``chained``
    ``{role: parent}``, ``d_foot_m`` and ``d_max_m`` (register's depth bound and ceiling), ``d_max_record`` (why the ceiling
    fired or not, copied into the record),
    ``tiles30_side`` (``_side30``).

    Returns ``dict(status, record, names, window, ppm, owner, tier, mosaic, masked, moved_rule7, rejected, owner_keep, labels, valid,
    image, crop, alignment, grade, instances, shown_keep, foot_source, uncertain, image_hatched, seam)``; with no neighbour
    kept, ``dict(status, record)`` only.
    ``tier`` is the tier map ``grade.record`` reads; ``foot_source`` says how the foot row was found, ``None`` with a given band."""
    log = log or (lambda m: None)
    tiles, heading = case["tiles"], case["heading"]
    tiles30, ref30 = case["tiles30"], case["heading_ref30"]
    band = case.get("row_band")
    if band is None:
        band = extent.row_band_from_tiles(case["main_tile_labels"], case["label_names"], h=case.get("camera_h"))
    extra = dict(chained=case["chained"]) if case.get("chained") else {}
    if case.get("d_foot_m"):        # depth bound of register (run.case.foot_distance); absent = no bound
        extra["d_foot_m"] = case["d_foot_m"]
    if case.get("d_max_m"):         # depth ceiling of register (run.case.foot_ceiling); absent = no ceiling
        extra["d_max_m"] = case["d_max_m"]
    if case.get("forced_planes"):   # rungs chosen by storeys.plane_check (forced_planes_of); absent = the run's own planes
        extra["forced"] = case["forced_planes"]
    refit, pose_refit = {}, None
    while True:
        if pose_refit:
            extra["pose_refit"] = pose_refit
        rec, arrays = warp.stage(tiles, heading, case["stations"], band, tiles30=tiles30, heading_ref30=ref30, log=log, **extra)
        if case.get("d_max_record") is not None:   # why the depth ceiling fired or not (run.case.foot_ceiling)
            rec["depth_ceiling_trigger"] = case["d_max_record"]
        if arrays is None:
            return dict(status=rec["status"], record=rec)
        names = list(arrays["names"])
        x0, x1, y0, y1 = (int(v) for v in arrays["window"])
        win = (x0, x1, y0, y1)
        ppm = float(arrays["ppm"])
        lab, lab0 = _main_labels(case, arrays, model, log)
        if pose_refit is not None or not config.SIDE_SCALE_REFIT:
            break
        refit, pose_refit = _scale_refit(case, arrays, lab, log)
        if not pose_refit:
            break                              # no side passed the gate: the registered poses stay
        arrays = lab = lab0 = None             # an accepted refit moves a foot: the stage runs again on the new poses
    if config.SIDE_SCALE_REFIT:
        rec["scale_refit"] = refit

    wm90, wm30 = render.watermark_masks(tiles, heading, tiles30, ref30, arrays, log)
    valid_old = np.stack([b for _, b in arrays["warped"]])
    prep = render.prepare(*arrays["warped"][0], wm30, *arrays["warped90_main"], wm90, [a for a, _ in arrays["warped"]],
                          valid_old, lab, lab0)
    lab2 = prep["labels"]
    g = render.gains(prep["imgs"], prep["valid_new"], exclude=owner.masks(lab2, prep["valid_new"])[0])["g"]
    gm = owner.gray(render.apply_gains(prep["imgs"][:1], g[:1])[0])
    main_clear = prep["valid_new"][0] & ~np.isin(lab2[0], owner.OCC_IDS)

    sides = rec["registration"]["sides"]
    planes = [float(sides[r][sides[r]["used"]]["d_main_m"]) for r in names[1:]]
    for k, r in enumerate(names[1:]):
        if r in (pose_refit or {}):
            # The depth of a refitted side follows its new b, by register's own relation (register.plane_of):
            # d_n = F ds / b, d_main = d_n + fwd, with ds and fwd of the panorama metadata.
            planes[k] = float(warp.F * sides[r]["ds_m"] / pose_refit[r]["b"] + sides[r]["fwd_m"])
            rec["scale_refit"][r]["d_main_m_after"] = planes[k]
    raw, oks, wms, drawn = [prep["imgs"][0]], [prep["valid"][0]], [prep["wm"][0]], [lab2[0]]
    zdraw, ddraw, inst_rec, side_source = {}, {}, {}, {}
    for k, role in enumerate(names[1:], start=1):
        comp, uc, v0, irec = warp.station_instances(tiles[role], heading, lambda p, pitch, r=role: case["tile_instances"](r, p, pitch))
        side30 = _side30(case, role)
        side_source[role] = dict(source="fov90")
        f, frec = warp.draw_neighbour(tiles[role], heading, arrays["poses"][role], planes[k - 1], planes, lab2[k], (comp, uc, v0),
                                      lambda im, gk=g[k]: render.apply_gains([im], [gk])[0], render.canvas_watermark_flags,
                                      gm, main_clear, win, side30=side30)
        if side30:
            side_source[role] = dict(source="fov30", fov30_share_per_plane=[round(v, 3) for v in side30.get("share", [])])
        raw.append(f["img"])
        oks.append(f["ok"])
        wms.append(f["wm"])
        drawn.append(f["labels"])
        zdraw[k], ddraw[k] = f["z"], f["defined"]
        inst_rec[role] = dict(instances=irec, own_plane=frec["own_plane"], left_cells=frec["left_cells"],
                              plane_drawn_counts=frec["plane_drawn_counts"])
    wm = np.stack(wms)
    drawn = np.stack(drawn)
    valid_new, void = render.watermark_void(render.suppress_watermark(np.stack(oks), wm)[0], wm)
    imgs_g = render.apply_gains(raw, g)
    margins = render.PRODUCT_MARGINS
    band_rows = (int(round(float(arrays["ye"]) - y0)), int(round(float(arrays["yb"]) - y0)))
    seam_rec = dict(rule="geometric")     # seams at the midpoints of adjacent feet, the only seam rule
    islands = dict(max_cells=int(config.OWNER_ISLANDS_MAX_M2 * ppm ** 2), enclosure=config.OWNER_ISLANDS_ENCLOSURE) \
        if config.OWNER_ISLANDS_MERGE else None
    # Minimum error seam cut inside +- config.SEAM_CUT_HALF_M (half a facade bay): the seam reaches the nearest pier.
    seam_cut = dict(ppm=ppm, half_m=config.SEAM_CUT_HALF_M)
    res = owner.compose_drawn(drawn, valid_new, arrays["feet"], x0, y0, names, imgs_g, margins, zdraw, ddraw,
                              mask_classes=render.PRODUCT_MASK_CLASSES, islands=islands, seam_cut=seam_cut)
    if "min_error" in res:
        seam_rec = dict(seam_rec, min_error=res["min_error"])
        log("min error seams: %s" % (res["min_error"],))
    if islands is not None or config.SIDE_FROM_FOV30:
        # product.py writes ``seam`` verbatim into the run record, so the records of the two switches ride in it,
        # present only while a switch is on
        seam_rec = dict(seam_rec, **({"owner_islands": res["islands"]} if islands is not None else {}),
                        **({"side_source": side_source} if config.SIDE_FROM_FOV30 else {}))

    fin = render.finish(imgs_g, valid_new, drawn, res["shown"], res["masked"], owner.masks(drawn, valid_new)[0], void, band_rows,
                        ppm, gap_m=case.get("gap_m"), valid_columns=valid_old, uncertain=res["uncertain"])

    al = align.alignment(align.to_gray(imgs_g), valid_new, band_rows, ppm, labels=drawn)
    key = "m%d" % max(margins)
    foot_source = getattr(band, "record", {}).get("foot_source")
    cols = fin["crop"].get("facade_cols")
    facade = None if cols is None else dict(extent_cols=cols, extent_m=[round((x0 + c) / ppm, 2) for c in cols])
    grade_rec, _, _ = grade.record(
        dict(px_per_m=ppm, band_rows_px=(float(arrays["ye"]), float(arrays["yb"])), registration=grade_registration(sides, names),
             feet_m={n: float(f) / ppm for n, f in zip(names, arrays["feet"])}, d_img_m=float(arrays["d_img_m"])),
        dict(names=names, x0=x0, y0=y0, labels=drawn, valid=valid_new, owner_drawn=res["owner"], tier_oa=res["tier"]),
        case["name"], owner.OCC_IDS, facade=facade, owner_key="owner_drawn", alignment=al, foot_source=foot_source)
    return dict(status="OK", record=rec, names=names, window=win, ppm=ppm, owner=res["owner"], tier=res["tier"],
                foot_source=foot_source, mosaic=res["mosaic"], masked=res["masked"],
                moved_rule7=res["moved_rule7"], rejected=res["rejected"], owner_keep=res["keep"]["oa"][key][1], shown_keep=res["keep"]["shown"][key], labels=drawn,
                valid=valid_new, image=fin["crop"]["image"], crop=fin["crop"], alignment=al, grade=grade_rec, instances=inst_rec,
                uncertain=res["uncertain"], image_hatched=fin["crop_hatched"], seam=seam_rec)
