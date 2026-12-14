"""Figures of a run folder in the house style of the thesis: one sheet per case and three run figures.

* ``case_sheet(case_dir)`` writes ``<case>/sheet.png``: the orthophoto unaltered and the class map side by side on the
  same metric axes (x from the main station's axis, z above the foot, ticks every 5 m), the facade columns as two thin
  accent lines labelled "facade limits", the class legend under them; then a plan of the stations and the wall with the
  registered distance, a scale bar, a north arrow and a two item key; under all, the key numbers and the limits in words
  in two columns. ``sheet_text(case_dir)`` returns the strings the sheet draws in its text blocks, in order; the sheet
  draws exactly those.
* ``run_overview``, ``run_map`` and ``grade_chart`` write ``figures/overview.png``, ``figures/map.png`` and
  ``figures/grades.png``.

Rules of the words: a size is written ``width 15.0 m`` and ``height 20.0 m``; an unknown
height is ``height not measured``; when the scale disagrees with the foot distance both sizes are ``not reliable``;
when the scale is not cross checked each size is followed by ``(scale not cross checked)``.

House style: matplotlib with the Agg backend, serif Times New Roman when installed (else the default serif and one
``[FALLBACK ALERT] report.figures: Times New Roman not found`` line), text #222222, axes #8a8a8a at 0.6 pt, grid
#d9d9d9 at 0.4 pt behind the data, one accent #7a1f2b, white background, 300 dpi, every figure 160 mm wide with its
height cut to the content, smallest text 7 pt. Ours, unsourced: the grey levels of the class map and of the grid, the
sizes and gaps of the panels, the 5 m tick step.
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from PIL import Image
from pathlib import Path

from . import facade, readers
from .geo import LocalPlane

TEXT, AXIS, ACCENT = "#222222", "#8a8a8a", "#7a1f2b"
GRID, GRID_LW = "#d9d9d9", 0.4                                     # light grid behind the data, ours
VEIL_ALPHA = 0.35                                                  # white veil outside the facade limits, ours
NOT_GRADED = "outside the facade limits: not graded"
WIDTH_MM = 160
WIDTH_IN = WIDTH_MM / 25.4
DPI = 300
TICK_M = 5.0
CLASS_COLOURS = ["#ffffff", "#d9d9d9", "#a6a6a6", ACCENT]     # R0 to R3, ours
LIMIT_WORDS = {
    "foot_from_formula": "foot row computed from the distance, not seen",
    "cornice_at_canvas_top": "building reaches the canvas top, its top not seen",
    "capture_date_missing": "capture date of the imagery unknown",
    "capture_dates_mixed": "stations captured on different dates",
}


def limit_words(name):
    """Plain words of a limit name. ``capture_older_than_<N>y`` carries its own N (the report imports nothing of the
    pipeline, so the threshold is read from the name the product wrote, not from ``config``)."""
    if name.startswith("capture_older_than_") and name.endswith("y") and name[19:-1].isdigit():
        return "imagery captured more than %s years before the run" % name[19:-1]
    return LIMIT_WORDS.get(name, name.replace("_", " "))
_STYLE_DONE = []


def _style():
    if _STYLE_DONE:
        return
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        family = ["Times New Roman"]
    except ValueError:
        print("[FALLBACK ALERT] report.figures: Times New Roman not found")
        family = ["serif"]
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": family + ["DejaVu Serif"], "font.size": 7,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "grid.color": AXIS, "grid.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False})
    _STYLE_DONE.append(True)


def _fmt(x, nd=1):
    return ("%%.%df" % nd) % x


def _sizes(f):
    scale, size = f["scale"], f["size_m"]
    if scale is None or size is None:
        return ["width not measured", "height not measured"]
    if scale["status"] == "disagrees":
        return ["width not reliable", "height not reliable"]
    tail = " (scale not cross checked)" if scale["status"] == "not cross checked" else ""
    width = "width not measured" if size["width_m"] is None else "width %s m%s" % (_fmt(size["width_m"]), tail)
    height = "height not measured" if size["height_m"] is None else "height %s m%s" % (_fmt(size["height_m"]), tail)
    return [width, height]


def _scale_line(scale):
    if scale is None:
        return "scale not known: the case is not composed"
    px = _fmt(scale["px_per_m"])
    if scale["status"] == "disagrees":
        return "scale %s px/m, disagrees with the foot distance (ratio %s)" % (px, _fmt(scale["ratio_registered_over_foot"]))
    return "scale %s px/m, %s" % (px, scale["status"])


def sheet_text(case_dir):
    """The strings the sheet of a case draws in its text blocks, in order (key numbers, then limits)."""
    f = facade.facade_record(readers.load_case(case_dir))
    st = f["stations"] or []
    g = f["grade"]
    out = ["%s, %s" % (f["case"], f["label"] or "no label"), "status %s" % f["status"],
           "grade %s, untrusted share %s" % (g["grade"] or "none", "none" if g["untrusted"] is None else _fmt(g["untrusted"], 3)),
           "stations %d composed of %d" % (sum(1 for s in st if s["composed"]), len(st))]
    out += _sizes(f)
    out.append(_scale_line(f["scale"]))
    if f["scale"] is not None and f["scale"]["note"]:
        out.append(f["scale"]["note"])
    if f["world_note"]:
        out.append(f["world_note"])
    if f["image"] is None:
        out.append("limits: not reached, the case was not composed")
    else:
        out.append("limits:" if f["limits"] else "limits: none")
    out += ["  " + limit_words(name) for name in f["limits"]]
    return out


def _save(fig, out):
    """Save at the full print width ``WIDTH_MM``, the height cut to the drawn content (no empty band above or below)."""
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    pad = 0.04
    box = Bbox([[0.0, tb.y0 - pad], [fig.get_figwidth(), tb.y1 + pad]])        # may reach past the canvas: kept
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches=box)
    plt.close(fig)
    return out


def _extent(f, w, h):
    """Image extent in metres: x from the main station's axis, z above the foot row."""
    ppm, fr, rows = f["scale"]["px_per_m"], f["image_frame"], f["rows"]
    x_left = fr["x_px_of_col0"] / ppm
    z_top = rows["foot_row"] / ppm
    return [x_left, x_left + w / ppm, z_top - h / ppm, z_top]


def _z_label(f):
    """The z axis words; in the accent colour when the foot is computed or the top not seen."""
    computed = "foot_from_formula" in f["limits"]
    unseen = not f["rows"]["top_found"]
    label = "z above the computed foot [m]" if computed else "z above the foot [m]"
    if unseen:
        label += ", top not seen"
    return label, (ACCENT if (computed or unseen) else TEXT)


def _metric_axes(ax, f, ylabel=True):
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(TICK_M))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(TICK_M))
    ax.set_xlabel("x from the main station's axis [m]")
    if ylabel:
        label, colour = _z_label(f)
        ax.set_ylabel(label, color=colour)
    else:
        ax.tick_params(labelleft=False)


def _limits(ax, f, ext):
    """The facade columns as two accent lines, and a white veil at ``VEIL_ALPHA`` outside them: cells there are not
    graded (the grade counts the band cells between the facade columns only, orthophoto/grade.py ``record``)."""
    ppm = f["scale"]["px_per_m"]
    xs = [ext[0] + (c + 0.5) / ppm for c in f["facade_cols"]]
    ax.axvspan(ext[0], xs[0], color="white", alpha=VEIL_ALPHA, lw=0, zorder=2)
    ax.axvspan(xs[1], ext[1], color="white", alpha=VEIL_ALPHA, lw=0, zorder=2)
    for x in xs:
        ax.axvline(x, color=ACCENT, lw=0.6, zorder=3)
    return xs


def _orthophoto_panel(ax, case_dir, f):
    im = np.asarray(Image.open(Path(case_dir) / f["image"]["file"]).convert("RGB"))
    h, w = im.shape[:2]
    ext = _extent(f, w, h)
    ax.imshow(im, extent=ext, interpolation="nearest")
    if f["facade_cols"]:
        xs = _limits(ax, f, ext)
        ax.text(xs[0] + 0.3, ext[3] - 0.3, "facade limits", color=ACCENT, ha="left", va="top", zorder=4,
                bbox=dict(facecolor="white", alpha=0.85, lw=0, pad=1.0))
    _metric_axes(ax, f)
    ax.set_title("orthophoto", loc="left")
    return ext


def _class_panel(ax, case_dir, f, ext):
    with np.load(Path(case_dir) / f["arrays"]["file"], allow_pickle=False) as z:
        cm = z[f["arrays"]["class_map"]]
    ax.imshow(cm, cmap=ListedColormap(CLASS_COLOURS), vmin=-0.5, vmax=3.5, interpolation="nearest", extent=ext)
    if f["facade_cols"]:
        _limits(ax, f, ext)
    _metric_axes(ax, f, ylabel=False)
    ax.set_title("class map", loc="left")
    present = sorted(int(v) for v in np.unique(cm))
    return [Patch(facecolor=CLASS_COLOURS[v], edgecolor=AXIS, linewidth=0.4, label=f["arrays"]["legend"][str(v)])
            for v in present if str(v) in f["arrays"]["legend"]]


def _plan_panel(ax, f, box_in):
    ax.set_title("plan, metres from the main station", loc="left")
    st = [s for s in (f["stations"] or []) if s["lat"] is not None and s["lon"] is not None]
    w = f["world"]
    if not st:
        ax.text(0.5, 0.5, "station positions\nnot recorded", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    mains = [s for s in st if s["role"] == "main"]
    # A case not composed has no facade line (world is null) but its stations.json still places the stations: draw
    # them around the main station, or the first station when the main has no position.
    origin = w["station_main"] if w is not None else [(mains or st)[0]["lat"], (mains or st)[0]["lon"]]
    plane = LocalPlane(*origin)
    pts = []
    for s in st:
        e, n = plane.to_en(s["lat"], s["lon"])
        pts.append((e, n))
        ax.plot([e], [n], "o", ms=3, mec=TEXT, mfc=TEXT if s["composed"] else "white", mew=0.6, zorder=3)
        ax.annotate(s["role"], (e, n), textcoords="offset points", xytext=(0, -5), ha="center", va="top")
    if w is not None:
        (le, ln), (re_, rn) = plane.to_en(*w["left"]), plane.to_en(*w["right"])
        pts += [(le, ln), (re_, rn)]
        ax.plot([le, re_], [ln, rn], color=ACCENT, lw=1.2)
        h = math.radians(w["heading_deg"])
        nv = (math.sin(h), math.cos(h))
    d_reg = (f["scale"] or {}).get("d_registered_m")
    if w is not None and d_reg is not None:
        angle = math.degrees(math.atan2(rn - ln, re_ - le))
        angle = angle - 180.0 if angle > 90.5 else (angle + 180.0 if angle < -89.5 else angle)   # read upward
        ax.annotate("d %s m registered" % _fmt(d_reg), ((le + re_) / 2, (ln + rn) / 2), textcoords="offset points",
                    xytext=(8 * nv[0], 8 * nv[1]), ha="center", va="center", rotation=angle,
                    rotation_mode="anchor", color=ACCENT)
    es, ns = [p[0] for p in pts], [p[1] for p in pts]
    span = max(max(es) - min(es), max(ns) - min(ns), 10.0)
    pad = 0.3 * span
    x0, x1 = min(es) - pad, max(es) + pad
    y0, y1 = min(ns) - pad - 0.35 * span, max(ns) + pad          # a band below the names for the scale bar
    bw, bh = box_in
    if (y1 - y0) / (x1 - x0) < bh / bw:                          # widen the short side so one metre is one length
        grow = (bh / bw * (x1 - x0) - (y1 - y0)) / 2
        y0, y1 = y0 - grow, y1 + grow
    else:
        grow = (bw / bh * (y1 - y0) - (x1 - x0)) / 2
        x0, x1 = x0 - grow, x1 + grow
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    bar = 10.0 if span > 25 else 5.0
    bx, by = x0 + 0.06 * (x1 - x0), y0 + 0.08 * (y1 - y0)
    ax.plot([bx, bx + bar], [by, by], color=TEXT, lw=0.8)
    ax.text(bx + bar / 2, by + 0.02 * (y1 - y0), "%d m" % bar, ha="center", va="bottom")
    ax.annotate("N", xy=(0.93, 0.95), xycoords="axes fraction", xytext=(0.93, 0.74), textcoords="axes fraction",
                ha="center", va="top", arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=0.6))
    ax.set_xticks([]); ax.set_yticks([])
    key = [Line2D([], [], ls="", marker="o", ms=3, mec=TEXT, mfc=TEXT, mew=0.6, label="composed"),
           Line2D([], [], ls="", marker="o", ms=3, mec=TEXT, mfc="white", mew=0.6, label="left out")]
    ax.legend(handles=key, loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=2, handletextpad=0.3,
              columnspacing=1.0, borderaxespad=0.0)


def _accent_line(line):
    return any(w in line for w in ("not reliable", "not measured", "disagrees", "not cross checked", "not seen",
                                   "computed from the distance", "not recorded"))


def case_sheet(case_dir):
    """Draw ``<case>/sheet.png`` and return its path: the orthophoto and the class map side by side on the same
    metric axes, the plan beside them, the key numbers and the limits in two columns below."""
    _style()
    case_dir = Path(case_dir)
    f = facade.facade_record(readers.load_case(case_dir))
    text = sheet_text(case_dir)
    W = WIDTH_IN
    ml, g1, g2, mr = 0.45, 0.24, 0.40, 0.08                     # margins and gaps in inches, ours
    p = 1.72                                                    # width of the image panels in inches, ours
    if f["image"] is not None:
        with Image.open(case_dir / f["image"]["file"]) as im:
            ratio = im.size[1] / im.size[0]
        p = min(p, 3.0 / ratio)
    else:
        ratio = 1.0
    hi = p * ratio
    pp = W - ml - 2 * p - g1 - g2 - mr
    split = next((k for k, s in enumerate(text) if s.startswith("scale") or s.startswith("scale not")), len(text))
    n_text = max(split, len(text) - split)
    legend_h = 0.45
    text_h = n_text * 10.5 / 72.0
    top_m, xlab = 0.22, 0.40
    H = top_m + hi + xlab + legend_h + text_h + 0.1
    fig = plt.figure(figsize=(W, H))

    def box(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    y_panel = H - top_m - hi
    ax_img = box(ml, y_panel, p, hi)
    ax_cls = box(ml + p + g1, y_panel, p, hi)
    ax_plan = box(ml + 2 * p + g1 + g2, y_panel + 0.15 * hi, pp, 0.85 * hi)
    if f["image"] is not None:
        ext = _orthophoto_panel(ax_img, case_dir, f)
        handles = _class_panel(ax_cls, case_dir, f, ext)
        ax_cls.sharex(ax_img)
        ax_cls.sharey(ax_img)
        ax_img.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -xlab / hi), ncol=len(handles),
                      handlelength=1.0, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.0)
        if f["facade_cols"]:
            fig.text(ml / W, (y_panel - xlab - 0.20) / H, NOT_GRADED, va="top", ha="left")
    else:
        for ax in (ax_img, ax_cls):
            ax.text(0.5, 0.5, "not composed", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    _plan_panel(ax_plan, f, (pp, 0.85 * hi))
    y_text = y_panel - xlab - legend_h
    for col, (x, lines) in enumerate(((0.05, text[:split]), (ml + p + g1 + 0.3, text[split:]))):
        for k, line in enumerate(lines):
            fig.text(x / W, (y_text - k * 10.5 / 72.0) / H, line, va="top", ha="left",
                     color=ACCENT if _accent_line(line) else TEXT)
    return _save(fig, case_dir / "sheet.png")


def _records(run_dir):
    out = []
    for d in readers.case_dirs(run_dir):
        try:
            out.append((d, facade.facade_record(readers.load_case(d))))
        except Exception:
            continue
    return out


def run_overview(run_dir):
    """Thumbnails of every readable case with its name, grade and number of limits (a case not composed is marked "not
    composed"): ``figures/overview.png``."""
    _style()
    recs = _records(run_dir)
    n = max(1, len(recs))
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH_IN, WIDTH_IN * 0.45 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (d, f) in zip(axes.flat, recs):
        if f["image"] is not None:
            ax.imshow(np.asarray(Image.open(d / f["image"]["file"]).convert("RGB")))
        else:
            ax.text(0.5, 0.5, "not composed", ha="center", va="center", transform=ax.transAxes)
        n_lim = len(f["limits"])
        ax.set_title("%s, grade %s" % (f["case"], f["grade"]["grade"] or "none"), loc="left", pad=12)
        if n_lim:
            ax.text(0.0, 1.0, "%d limit%s" % (n_lim, "" if n_lim == 1 else "s"), transform=ax.transAxes,
                    ha="left", va="bottom", color=ACCENT)
    return _save(fig, Path(run_dir) / "figures" / "overview.png")


def run_map(run_dir):
    """Every wall and station in the east north plane of the first main station, no basemap: ``figures/map.png``."""
    _style()
    recs = [(d, f) for d, f in _records(run_dir) if f["world"] is not None]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * 0.6))
    if not recs:
        ax.text(0.5, 0.5, "no case with recorded station positions", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        plane = LocalPlane(*recs[0][1]["world"]["station_main"])
        for _, f in recs:
            w = f["world"]
            (le, ln), (re_, rn) = plane.to_en(*w["left"]), plane.to_en(*w["right"])
            ax.plot([le, re_], [ln, rn], color=ACCENT, lw=1.2, zorder=2)
            for s in f["stations"] or []:
                if s["lat"] is None:
                    continue
                e, n = plane.to_en(s["lat"], s["lon"])
                ax.plot([e], [n], "o", ms=3, mec=TEXT, mfc=TEXT if s["composed"] else "white", mew=0.6, zorder=3)
            me, mn = plane.to_en(*w["station_main"])
            h = math.radians(w["heading_deg"])
            ax.annotate(f["case"], (me, mn), textcoords="offset points",
                        xytext=(-9 * math.sin(h), -9 * math.cos(h)), ha="center", va="center")   # behind the station
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_axisbelow(True)
        ax.grid(True, color=GRID, lw=GRID_LW)
        ax.set_xlabel("east [m]")
        ax.set_ylabel("north [m]")
        ax.margins(0.15)
        key = [Line2D([], [], ls="", marker="o", ms=3, mec=TEXT, mfc=TEXT, mew=0.6, label="composed"),
               Line2D([], [], ls="", marker="o", ms=3, mec=TEXT, mfc="white", mew=0.6, label="left out"),
               Line2D([], [], color=ACCENT, lw=1.2, label="facade")]
        ax.legend(handles=key, loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=3, borderaxespad=0.0)
    return _save(fig, Path(run_dir) / "figures" / "map.png")


def grade_chart(run_dir):
    """Horizontal bars of the untrusted share per case, the grade letter at the bar end: ``figures/grades.png``."""
    _style()
    recs = [f for _, f in _records(run_dir) if f["grade"]["untrusted"] is not None]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, max(1.2, 0.3 * len(recs) + 0.8)))
    names = [f["case"] for f in recs]
    vals = [float(f["grade"]["untrusted"]) for f in recs]
    ax.set_axisbelow(True)
    ax.barh(range(len(recs)), vals, color=ACCENT, height=0.5, zorder=2)
    for k, f in enumerate(recs):
        ax.text(vals[k], k, "  " + (f["grade"]["grade"] or ""), va="center", ha="left")
    ax.set_yticks(range(len(recs)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, max([0.4] + [v * 1.2 for v in vals]))
    ax.set_xlabel("untrusted share u = R0 + R3 [-]")
    ax.grid(True, axis="x", color=GRID, lw=GRID_LW)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, Path(run_dir) / "figures" / "grades.png")
