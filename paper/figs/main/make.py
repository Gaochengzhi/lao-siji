#!/usr/bin/env python3
"""Fig. 1 of the IV paper (ported from the technical report's figure, unchanged drawing): (a) system, (b) route memory, (c) two-stage post-training. Drawn at the report's 5.5 in text width, never rescaled.
Inputs: data/ only: screenshots and route.json (from the final policy's clips and driver logs) and mix_release.json (the release recipe's
distinct samples and rows per batch, from this repository; panel (c) and the sample count of panel (a)).
Run: python paper/figs/main/make.py   -> main.pdf / main.png (+ main.svg, main_editable.svg, main_data.csv, main_route.csv, gitignored) beside this file.
Needs Ghostscript (gs) on PATH: the PDF is rewritten with every glyph as a path."""
import html, json, re, subprocess, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import plot_style as ps

ASSETS, W, H, B = HERE / "data", 5.5, 4.12, .3     # B: the bottom of the panels, the canvas starts there
FS, FSS = 6.5, 5.7
INK, MID, WIRE = "#000000", "#000000", "#6E6E6E"
FROZEN = dict(fc="#F4EEDA", ec="#D2C59E")                 # shipped frozen heads: pale sand
ENC_FROZEN = dict(fc="#ECEEF0", ec="#BDC3C7")             # frozen vision encoder: muted slate grey (low-key, non-competing)
TRAIN = dict(fc="#E4EEF6", ec="#9DBAD2")
DATA = dict(fc="#E8F2EB", ec="#A9C9B4")
ROSE = dict(fc="#F9ECEA", ec="#E2B9B4")
SIM = dict(fc="#FBFBFA", ec="#C8C8C4")                    # simulator, scenes, training data: not a module, untinted
OFF = dict(fc="#FBFBFA", ec="#E2E2DF")
PANEL = dict(fc="white", ec="#C8C8C4")
STATE_MOD = dict(fc="#EFEBF5", ec="#C8BDDC")              # ego state input module: soft muted lavender
BLUE, GREEN = "#4F86AE", "#6FA287"
PAIT, YEL, NVG = "#000000", "#FFD21F", "#76B900"
MSG, MEM = "#B0357A", "#2F78AE"
# Colour plan (2026-11-11, user): one low-saturation tint per meaning, the same in panels (a), (c) and in Fig. 2. Blue = what is post-trained
# and, in (c), the human-log samples (human solid, retention hollow = the same frames with the inputs off, perturbed pale); green = the map
# teacher's self-correction target (Fig. 2: recovery target); rose = the body-extent loss on target-free samples (Fig. 2: clearance margin).
# The human samples are the one solid mid tint, so the visual weight stays on the blue; every other cell is pale or hollow.
HUMAN, SELF, FREE = "#8FB3D1", "#CFE5D6", "#F5D3D0"         # variant B (user, 2026-11-11): the two closed-loop kinds as pale as the pale blue
LAYERS = [("nuPlan human", HUMAN, "none", None), ("nuPlan retention", "white", HUMAN, None), ("nuPlan perturbed", "#D5E3EF", "none", None),
          ("PAI-AV self-correction", SELF, "none", None), ("nuPlan + PAI-AV target-free", FREE, "none", None)]   # (name, fill, edge, hatch)


def release_mix(m):
    """(distinct samples, stage-1 rows per batch, stage-2 rows per batch), in LAYERS order, from mix_release.json.
    Rows per batch as lao-siji laosiji/train/store.py Draws: yaw-rate rows always; relabeled rows max(min, per_part x parts) from step 0;
    hinge rows from hinge_from, split evenly over the hinge parts; the rest are normal rows, anchor_share of them retention (expected count)."""
    d, r = m["distinct_samples"], m["recipe"]
    pool = [d["human"], d["retention"], d["perturbed"], sum(d["self_correction"].values()),
            sum(d["target_free_nuplan"].values()) + sum(d["target_free_pai"].values())]
    rel = max(r["relabeled_rows_min"], r["relabeled_rows_per_part"] * r["relabeled_parts"])
    hinge = r["hinge_rows"] / r["hinge_parts"]
    stages = []
    for h in (0, hinge):
        normal = r["batch"] - r["yaw_rate_rows"] - rel - h * r["hinge_parts"]
        stages.append([normal * (1 - r["anchor_share"]), normal * r["anchor_share"], r["yaw_rate_rows"], rel, h * r["hinge_parts"]])
    return pool, stages[0], stages[1]


def box(ax, x0, y0, x1, y1, txt="", st=OFF, fs=FS, c=INK, lw=.5, z=2, **kw):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=.025", fc=st["fc"], ec=st["ec"], lw=lw, zorder=z))
    if txt:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, txt, ha="center", va="center", fontsize=fs, color=c, zorder=z + 1, linespacing=1.02, **kw)


def line(ax, pts, c=WIRE, lw=.55, ls="-", z=4, head=True):
    """Polyline with an arrow head on the last segment."""
    pts = np.asarray(pts, float)
    if len(pts) > 2 or not head:
        e = -1 if head else None
        ax.plot(pts[:e, 0], pts[:e, 1], color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    if head:
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>,head_length=2.4,head_width=1.05", mutation_scale=1, color=c, lw=lw, ls=ls,
                                     shrinkA=0, shrinkB=0, zorder=z))


def image(ax, name, x0, y0, x1, y1, crop):
    """Screenshot `name` cropped to crop = (left, top, right, bottom) px, stretched to nothing: the crop must match the slot's aspect."""
    a = ax.inset_axes([x0, y0, x1 - x0, y1 - y0], transform=ax.transData)
    a.set_xticks([]), a.set_yticks([]), a.grid(False)
    for s in a.spines.values():
        s.set_linewidth(.4), s.set_color("#9A9A9A"), s.set_visible(True)
    l, t, r, b = crop
    a.imshow(np.asarray(Image.open(ASSETS / name).convert("RGB")), aspect="auto")
    a.set_xlim(l, r), a.set_ylim(b, t)
    return a


def crop_for(w, h, aspect, cy, cx=None):
    """Largest crop of a w x h frame with this width / height, centred at (cx, cy), inside the frame."""
    ch = min(h, w / aspect)
    cw = ch * aspect
    cx = w / 2 if cx is None else cx
    l, t = np.clip(cx - cw / 2, 0, w - cw), np.clip(cy - ch / 2, 0, h - ch)
    return l, t, l + cw, t + ch


def cube(ax, x, y, w, h, dx, dy, nx, ny, nz, fc, ec="#8FA9BF", lw=.3, z=4):
    """A sharp-cornered grid cuboid: the front face w x h, depth (dx, dy) to the upper right."""
    tint = matplotlib.colors.to_rgb(fc)
    top, side = [min(1, c * 1.04) for c in tint], [c * .93 for c in tint]
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)], fc=top, ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], fc=side, ec=ec, lw=lw, zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))
    for i in range(1, nx):
        u = x + w * i / nx
        ax.plot([u, u], [y, y + h], color=ec, lw=lw * .8, zorder=z + 1)
        ax.plot([u, u + dx], [y + h, y + h + dy], color=ec, lw=lw * .8, zorder=z + 1)
    for j in range(1, ny):
        v = y + h * j / ny
        ax.plot([x, x + w], [v, v], color=ec, lw=lw * .8, zorder=z + 1)
        ax.plot([x + w, x + w + dx], [v, v + dy], color=ec, lw=lw * .8, zorder=z + 1)
    for k in range(1, nz):
        f = k / nz
        ax.plot([x + f * dx, x + w + f * dx], [y + h + f * dy] * 2, color=ec, lw=lw * .8, zorder=z + 1)
        ax.plot([x + w + f * dx] * 2, [y + f * dy, y + h + f * dy], color=ec, lw=lw * .8, zorder=z + 1)


def cells(ax, x, y, nx, ny, s, g, fc, ec="#8FA9BF", z=5):
    """A small block of square cells, lower left at (x, y)."""
    for i in range(nx):
        for j in range(ny):
            ax.add_patch(Rectangle((x + i * (s + g), y + j * (s + g)), s, s, fc=fc, ec=ec, lw=.25, zorder=z))


def adapter(ax):
    box(ax, .9, 2.22, 2.02, 2.86, st=dict(fc="#F3F7FB", ec=TRAIN["ec"]), z=1)
    ax.text(.95, 2.835, "Adapter", fontsize=FS, va="top", fontweight="bold", color=INK, zorder=3)
    box(ax, 1.14, 2.3, 1.7, 2.56, "Transformer\ndecoder \u00d72", TRAIN, fs=FS, z=3)
    cells(ax, 1.14, 2.6, 8, 1, .05, .02, "#FBE7C6", ec="#C9A15B")
    ax.text(1.42, 2.665, "32 queries", fontsize=5.5, ha="center", va="bottom", color=INK, zorder=4)
    line(ax, [(1.7, 2.43), (1.88, 2.43), (1.88, 3.13 + .185 - .045)], c=BLUE, lw=.8)


def foam(r, n=60):
    """Bent cell walls of a random foam, clipped to the unit square: a list of polylines."""
    from scipy.spatial import Voronoi
    V = Voronoi(r.random((n * 9, 2)) * 3 - 1)
    out = []
    for a_, b_ in V.ridge_vertices:
        if a_ < 0 or b_ < 0:
            continue
        q0, q1 = V.vertices[a_], V.vertices[b_]
        if np.hypot(*(q1 - q0)) > .6:
            continue
        t = np.linspace(0, 1, 7)[:, None]
        Q = q0 + t * (q1 - q0) + (np.sin(t * np.pi) * r.normal(0, .16)) * np.array([-(q1 - q0)[1], (q1 - q0)[0]])
        Q[~((Q >= 0).all(1) & (Q <= 1).all(1))] = np.nan
        if np.isfinite(Q).any():
            out.append(Q)
    return out


def sponge(ax, x, y, s, dx=.075, dy=.055):
    """A sponge-like cube: pale edges, solid grey foam on its three visible faces."""
    r = np.random.default_rng(11)
    faces = ((np.array([x, y]), np.array([s, 0]), np.array([0, s]), "#FAF9FA", 34),
             (np.array([x, y + s]), np.array([s, 0]), np.array([dx, dy]), "#FFFFFF", 22),
             (np.array([x + s, y]), np.array([dx, dy]), np.array([0, s]), "#F0EEF1", 22))
    for o, u, v, fc, n in faces:
        ax.add_patch(Polygon([o, o + u, o + u + v, o + v], fc=fc, ec="#D2D0D3", lw=.3, zorder=4))
        for Q in foam(r, n):
            P_ = o + Q[:, :1] * u + Q[:, 1:] * v
            ax.plot(*P_.T, color="#6E6E6E", lw=.28, zorder=5, solid_capstyle="round")


def system(ax, acc, lead, trj, n_samples):
    y1, y2 = 3.13, 3.5                                       # main row of the policy
    ym = (y1 + y2) / 2
    ax.text(0, H - .012, "(a) Policy, serving and post-training", fontsize=7, va="top", fontweight="bold", color=INK)
    # ---- openpilot
    box(ax, .84, 2.99, 3.44, 3.76, st=PANEL, lw=.6, z=1)
    ax.text(.9, 3.72, "openpilot Cinque (production L2 model)", fontsize=FS, va="top", fontweight="bold", zorder=3, color=INK)
    ax.add_patch(Polygon([(.9, y2 + .03), (1.4, ym + .11), (1.4, ym - .11), (.9, y1 - .03)], fc=ENC_FROZEN["fc"], ec=ENC_FROZEN["ec"], lw=.5, zorder=2))
    ax.text(1.12, ym, "Vision\nencoder", fontsize=FS, ha="center", va="center", color=INK, zorder=3, linespacing=1.02)
    ax.text(1.14, y1 - .04, "frozen", fontsize=FSS, ha="center", va="top", color=INK, style="italic")
    cube(ax, 1.5, y1 + .07, .17, .19, .06, .05, 6, 6, 4, "#F0F2F4")
    ax.text(1.58, y1 - .04, r"$32{\times}512$ tokens", fontsize=FSS, ha="center", va="top", color=INK)
    ax.add_patch(plt.Circle((1.88, ym), .045, fc="white", ec=BLUE, lw=.6, zorder=5))
    ax.text(1.88, ym - .004, "+", fontsize=6.5, ha="center", va="center", color=BLUE, zorder=6)
    box(ax, 2.01, y1, 2.63, y2, "Temporal\nTransformer", TRAIN)
    # heads split (2026-11-10): only the plan head is post-trained; the other heads (lead, ...) stay at the shipped weights
    # (laosiji/model/policy.py: temporal summarizer + plan head 16.21 M trained, other heads 12.48 M frozen)
    yp, yo = (3.325 + y2) / 2, (y1 + 3.305) / 2                # centres of the plan head and the other heads
    box(ax, 2.74, 3.325, 3.36, y2, "Plan head", TRAIN)
    box(ax, 2.74, y1, 3.36, 3.305, "Other heads", FROZEN)
    ax.text(2.67, y1 - .04, "post-trained: transformer, plan head", fontsize=FSS, ha="center", va="top", color=INK, style="italic")
    line(ax, [(1.4, ym), (1.5, ym)]), line(ax, [(1.73, ym), (1.835, ym)]), line(ax, [(1.925, ym), (2.01, ym)])
    line(ax, [(2.63, ym), (2.685, ym)], head=False), line(ax, [(2.685, yo), (2.685, yp)], head=False)
    line(ax, [(2.685, yp), (2.74, yp)]), line(ax, [(2.685, yo), (2.74, yo)])
    adapter(ax)
    # ---- inputs
    for i, n in enumerate((2, 4, 6, 8)):                     # real frames 0.2 s apart, the newest in front
        d = (3 - i) * .022
        image(ax, f"cam_n{n}.png", .02 + d, y1 + .04 + d, .62 + d, y1 + .44 + d, (120, 88, 810, 548))
    ax.text(.38, y1 + .53, "Front camera", fontsize=FS, ha="center", va="bottom", color=INK)
    ax.text(.32, y1 + .025, "8 frames, 5 Hz", fontsize=FSS, ha="center", va="top", color=MID)
    line(ax, [(.69, ym), (.9, ym)])
    box(ax, .02, 2.47, .74, 2.71, "Ego state", STATE_MOD)
    box(ax, .02, 2.18, .74, 2.44, "Route\nmemory", TRAIN, fontweight="bold")
    line(ax, [(.74, 2.59), (.98, 2.59), (.98, 2.5), (1.14, 2.5)]), line(ax, [(.74, 2.31), (.98, 2.31), (.98, 2.38), (1.14, 2.38)])
    # ---- serving: two screenshots, the numbers underneath
    x0, x1 = 3.62, 4.64
    ax.text((x0 + x1) / 2, 3.74, "Serving layer", fontsize=FS, va="bottom", ha="center", fontweight="bold", color=INK)
    y3, y4, ya, yb = 3.3, 3.73, 2.74, 3.17
    asp = (x1 - x0) / (y4 - y3)
    ct = crop_for(854, 560, asp, 430, 520)
    a = image(ax, "traj.png", x0, y3, x1, y4, ct)
    cv, pt = np.array(trj["curve"]), np.array(trj["pts"])
    cv, pt = cv[cv[:, 1] < 518], pt[pt[:, 1] < 518]          # starts at the bonnet, does not run over the car
    a.plot(*cv.T, color=YEL, lw=.45, solid_capstyle="round", zorder=5)
    a.plot(*pt.T, "o", color=YEL, ms=1.25, mew=0, zorder=6)
    a.set_xlim(ct[0], ct[2]), a.set_ylim(ct[3], ct[1])
    a = image(ax, "npc.png", x0, ya, x1, yb, crop_for(854, 560, asp, 440, 460))
    a.add_patch(Polygon([(322, 530), (378, 487), (456, 487), (518, 530)], fc=NVG, alpha=.32, ec="none"))
    a.plot([322, 378], [530, 487], color=NVG, lw=.7), a.plot([518, 456], [530, 487], color=NVG, lw=.7)
    a.add_patch(Rectangle((378, 408), 78, 79, fc="none", ec=NVG, lw=.9))
    a.text(528, 505, f"{lead['d']:.1f} m", fontsize=FSS, color="white", va="center", ha="left", fontweight="bold")
    ax.text((x0 + x1) / 2, y3 - .012, f"Turn: curve limit {acc['traj']['v_curve']:.1f} m/s", fontsize=FSS, ha="center", va="top", color=INK)
    ax.text((x0 + x1) / 2, ya - .012, f"Follow: lead limit {acc['npc']['v_lead']:.1f} m/s", fontsize=FSS, ha="center", va="top", color=INK)
    ax.text((x0 + x1) / 2, ya - .105, r"$v=\min(v_{\mathrm{set}},\,v_{\mathrm{curve}},\,v_{\mathrm{lead}})$", fontsize=FSS, ha="center", va="top", color=MID)
    line(ax, [(3.36, yp), (3.5, yp), (3.5, 3.5), (x0, 3.5)])
    ax.text(3.53, 3.515, "plan", fontsize=FSS, ha="center", va="bottom", color=INK)
    line(ax, [(3.36, yo), (3.5, yo), (3.5, 2.95), (x0, 2.95)])
    ax.text(3.53, 2.935, "lead", fontsize=FSS, ha="center", va="top", color=INK)
    # ---- simulator
    box(ax, 4.78, 2.84, 5.48, 3.32, st=SIM)
    logo = ax.inset_axes([4.83, 3.16, .6, .11], transform=ax.transData)
    logo.imshow(np.asarray(Image.open(ASSETS / "nvidia.png").convert("RGBA")), aspect="auto"), logo.axis("off")
    ax.text(5.13, 3.07, "AlpaSim", fontsize=FS, ha="center", va="center", fontweight="bold", color=INK, zorder=4)
    ax.text(5.13, 2.94, "NuRec closed loop", fontsize=FSS, ha="center", va="center", color=INK, zorder=4)
    line(ax, [(x1, 3.5), (4.71, 3.5), (4.71, 2.95), (x1, 2.95)], head=False)
    line(ax, [(4.71, 3.08), (4.78, 3.08)])
    line(ax, [(5.13, 3.32), (5.13, 3.98), (.38, 3.98), (.38, 3.78)], c="#8F8F8F", lw=.5)
    ax.text(2.8, 3.995, "rendered frame, ego state, route", fontsize=FSS, ha="center", va="bottom", color=INK, zorder=5)
    # ---- post-training loop
    G = dict(c="#7F8C97", lw=.6, ls=(0, (3, 1.5)))            # the post-training loop: neutral, the two supervision boxes carry the hues
    box(ax, 4.74, 2.08, 5.48, 2.48, st=SIM)
    sponge(ax, 4.79, 2.19, .15)
    ax.text(5.25, 2.28, "719 PAI-AV,\n1,031 nuPlan\nscenes", fontsize=FSS, ha="center", va="center", color=INK, zorder=4, linespacing=1.02)
    # two supervision forms of the policy's own states, tinted as their samples in panel (c): a map-teacher target, or no target (body extent only)
    ys, yf = 2.385, 2.175                                    # centres of the two half-height boxes
    box(ax, 3.78, 2.29, 4.64, 2.48, "Map teacher:\nself-correction target", DATA, fs=FSS)
    box(ax, 3.78, 2.08, 4.64, 2.27, "No target:\nbody-extent loss", ROSE, fs=FSS)
    box(ax, 2.88, 2.08, 3.68, 2.48, f"Training data\n{n_samples / 1000:.0f}k samples", SIM, fontweight="bold")
    line(ax, [(5.13, 2.84), (5.13, 2.48)], **G)
    line(ax, [(4.74, 2.28), (4.69, 2.28)], head=False, **G), line(ax, [(4.69, yf), (4.69, ys)], head=False, **G)
    line(ax, [(4.69, ys), (4.64, ys)], **G), line(ax, [(4.69, yf), (4.64, yf)], **G)
    line(ax, [(3.78, ys), (3.73, ys)], head=False, **G), line(ax, [(3.78, yf), (3.73, yf)], head=False, **G)
    line(ax, [(3.73, yf), (3.73, ys)], head=False, **G), line(ax, [(3.73, 2.28), (3.68, 2.28)], **G)
    line(ax, [(2.88, 2.32), (2.02, 2.32)], **G), line(ax, [(2.5, 2.32), (2.5, 3.02)], **G)   # update reaches the adapter and the policy layers
    ax.text(2.69, 2.34, "update", fontsize=5.2, ha="center", va="bottom", color=INK)         # on the shared stem: one update, both branches
    zoom(ax, (.02, .74), 2.18, (.02, 2.5), 1.92, TRAIN["fc"])             # (b), (c) are zoomed out of their boxes
    zoom(ax, (2.88, 3.68), 2.08, (2.62, 5.48), 1.92, TRAIN["fc"])


def zoom(ax, top, y0, bot, y1, col):
    """Two lines opening from a box's bottom edge to a panel's top edge; the fill fades from the box's colour to white."""
    g = np.ones((64, 1, 4))
    g[..., :3] = matplotlib.colors.to_rgb(col)
    g[..., 3] = np.linspace(1, 0, 64)[:, None]
    im = ax.imshow(g, extent=(min(top[0], bot[0]), max(top[1], bot[1]), y1, y0), aspect="auto", interpolation="bilinear", zorder=0)
    im.set_clip_path(Polygon([(top[0], y0), (top[1], y0), (bot[1], y1), (bot[0], y1)], transform=ax.transData))
    ax.set_xlim(0, W), ax.set_ylim(B, H)
    for t, b in zip(top, bot):
        ax.plot([t, b], [y0, y1], color="#A9B4BE", lw=.45, zorder=1)


def route_panel(ax, r):
    ax.add_patch(Rectangle((.02, B + .02), 2.48, 1.9 - B, fc=PANEL["fc"], ec=PANEL["ec"], lw=.5, zorder=1))
    ax.text(.07, 1.885, "(b) Route memory", fontsize=7, va="top", fontweight="bold", color=INK, zorder=4)
    k = r["slices"][1]
    x0, x1, y0, y1 = .06, 2.46, B + .05, 1.76
    Sx = (x1 - x0) / 80                                      # in / m
    a = ax.inset_axes([x0, y0, x1 - x0, y1 - y0], transform=ax.transData, zorder=3)
    a.set_xlim(-8, 72), a.set_ylim(-13.5, -13.5 + (y1 - y0) / Sx), a.axis("off")
    P = lambda Q: np.c_[-np.asarray(Q, float)[:, 1], np.asarray(Q, float)[:, 0]]      # noqa: E731  (x forward, y left -> plot x right, plot y forward)
    mem, msg = P(k["mem"]), P(k["msg"])
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(mem, axis=0).T))]
    fade = np.clip((arc[-1] - arc) / (arc[-1] * .62), 0, 1)                        # 1 near the ego, 0 at the far end
    for i in range(len(mem) - 1):                            # the road dissolves with distance: nothing here is a given line
        for w, al in ((1.5, .25), (1.2, .4), (1, .7)):
            a.plot(*mem[i:i + 2].T, color="#E7E7E5", lw=7 * Sx * 72 * w * (1 + .5 * (1 - fade[i])), alpha=al * fade[i] ** 1.4, solid_capstyle="butt", zorder=1)
    im = np.asarray(Image.open(ASSETS / f"bev_{k['k']}.png").convert("RGBA")).astype(float) / 255
    f = np.ones(560)
    f[:75] = 0
    f[75:135] = np.linspace(0, 1, 60)
    f[480:530] = np.linspace(1, 0, 50)
    f[530:] = 0
    g = np.ones(560)
    g[390:530] = np.linspace(1, 0, 140)
    g[530:] = 0
    im[..., 3] = np.outer(f, g)                              # the 40 m screenshot fades into the route ribbon
    a.imshow(im, extent=(-20, 20, -12, 28), aspect="auto", zorder=2)
    a.set_xlim(-8, 72), a.set_ylim(-13.5, 33.5)
    # the route as heard: the current message's points, then older points every ~4 m, carried to now
    C = P(np.array(k["chain"])[:, :2])
    C = C[np.argsort(np.hypot(*C.T))]
    s_c = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))] + np.hypot(*C[0])
    s0 = np.hypot(*msg[0]) + 0
    s_m = np.interp(np.argmin(np.hypot(*(C - msg[0]).T)), np.arange(len(C)), s_c)  # arc of the current message's first point
    near = [C[np.argmin(np.abs(s_c - (s_m - 4.2 * (i + 1))))] for i in range(int((s_m - s_c[0]) / 4.2))]
    arc_n = [s_m - 4.2 * (i + 1) for i in range(len(near))]
    seq = np.r_[msg[::-1], np.array(near)]                   # far to near
    t = np.arange(len(seq)) / (len(seq) - 1)
    rng = np.random.default_rng(3)
    tang = np.gradient(seq, axis=0)
    tang = tang / np.hypot(*tang.T)[:, None]
    for q, u_, t_ in zip(seq, tang, t):                      # every point a blue ring and a red dot; red fades, blue drifts a little off the line
        n_ = np.array([-u_[1], u_[0]])
        dev = max(0, (t_ - .2) / .8)
        off = rng.normal(0, .85 * dev) * n_ + rng.normal(0, .6 * dev) * u_
        a.plot(*(q + off), "o", mfc="none", mec=MEM, mew=.55, ms=3.1, alpha=1 - .45 * t_, zorder=6)
        a.plot(*q, "o", color=MSG, ms=1.9, mew=0, alpha=1 - .93 * t_, zorder=7)
    # the plan from the front of the car on
    PL = P(np.array(k["plan_bev"]))
    d0 = (PL[:, 1] > 3.9).argmax()
    f0 = (3.9 - PL[d0 - 1, 1]) / (PL[d0, 1] - PL[d0 - 1, 1]) if d0 else 0
    start = PL[max(d0 - 1, 0)] + f0 * (PL[d0] - PL[max(d0 - 1, 0)])
    a.plot(*np.r_[[start], PL[d0:]].T, color=YEL, lw=.45, solid_capstyle="round", zorder=8)
    a.plot(*PL[d0:].T, "o", color=YEL, ms=1.15, mew=0, zorder=9)
    # the frame around the newest points, and its label
    F = msg[-4:]
    T_ = (F[-1] - F[0]) / np.hypot(*(F[-1] - F[0]))
    N_ = np.array([-T_[1], T_[0]])
    c0, c1 = F[0] - 2.3 * T_, F[-1] + 1.5 * T_
    a.add_patch(Polygon([c0 + 2 * N_, c1 + 2 * N_, c1 - 2 * N_, c0 - 2 * N_], fc="none", ec=MSG, lw=.5, zorder=8, clip_on=False))
    a.text(47, 31.2, "Route message: 42\u201380 m ahead", fontsize=FSS, ha="right", va="center", color=INK, zorder=9)
    # route_drop = 0.25 of the release recipe (lao-siji configs/recipe.toml; laosiji/train/store.py): the route input is zeroed
    # on a quarter of the training rows (all but the hinge rows), so a missing memory stays in distribution
    a.text(47, 28.7, "Dropped in 25% of training samples", fontsize=FSS, ha="right", va="center", color=INK, zorder=9)
    a.add_patch(FancyArrowPatch((47.8, 31.2), tuple(c0 + 2 * N_ + .3 * (c1 - c0)), arrowstyle="-|>,head_length=2.4,head_width=1.05", mutation_scale=1, color=MSG, lw=.5, shrinkA=0, shrinkB=0, zorder=9))
    a.text(26, 3.5, "Memory: points received up to 4.6 s ago,\ncarried by ego motion. They drop out\n6 m behind the car.", fontsize=FSS, ha="left", va="center", color=INK, linespacing=1.08, zorder=9)
    a.plot([26.5, 17.5], [9.3, 12], color=MEM, lw=.4, zorder=8)


def data_panel(ax, m):
    ax.add_patch(Rectangle((2.62, B + .02), 2.86, 1.9 - B, fc=PANEL["fc"], ec=PANEL["ec"], lw=.5, zorder=1))
    ax.text(2.67, 1.885, "(c) Two-stage post-training", fontsize=7, va="top", fontweight="bold", color=INK, zorder=4)
    pool, b1, b2 = release_mix(m)

    def cells(v):
        """Largest-remainder rounding of shares to 128 cells."""
        q = np.asarray(v, float) / sum(v) * 128
        n = np.floor(q).astype(int)
        n[np.argsort(n - q)[:128 - n.sum()]] += 1
        return n

    with open(HERE / "main_data.csv", "w") as f:
        f.write("class,distinct_samples,batch_steps_0_10k,batch_steps_10k_19500\n")
        f.writelines(f"{n.rstrip('*')},{a_ or ''},{b_:.2f},{c_:.2f}\n" for (n, *_), a_, b_, c_ in zip(LAYERS, pool, b1, b2))
    p, cs = .048, .041
    H_ = [("All data", f"{sum(pool) / 1000:.0f}k distinct samples", pool), ("Stage 1: Adaptation", "steps 0\u201310k, per batch", b1), ("Stage 2: Refinement", "steps 10k\u201319.5k, per batch", b2)]
    for i, (ttl, sub, v) in enumerate(H_):
        x0, y0 = 2.68 + i * .97, 1.53
        ax.text(x0, y0 + .135, ttl, fontsize=FS, va="center", color=INK, fontweight="bold", zorder=4)
        ax.text(x0, y0 + .05, sub, fontsize=5.2, va="center", color=INK, zorder=4)
        j = 0
        for n, (_, col, ec, ht) in zip(cells(v), LAYERS):
            for _ in range(n):
                g = .006 if ec != "none" else 0                # a hollow cell is drawn inside its slot so the outline does not thicken it
                ax.add_patch(FancyBboxPatch((x0 + j % 16 * p + g, y0 - (j // 16 + 1) * p + (p - cs) + g), cs - 2 * g, cs - 2 * g, boxstyle="round,pad=0,rounding_size=.005", fc=col, ec=ec, lw=.45, hatch=ht, zorder=3))
                j += 1
    # every class in every column, a three-line table
    cx, rule = (3.98, 4.7, 5.42), (2.68, 5.42)
    y, dy = 1.055, .094
    for x, t in zip(cx, ("All data", "Stage 1", "Stage 2")):
        ax.text(x, y, t, fontsize=5.5, ha="right", va="center", color=INK, fontweight="bold", zorder=4)
    ax.plot(rule, [y - .05] * 2, color=PANEL["ec"], lw=.5, zorder=4)
    tot = [sum(pool), sum(b1), sum(b2)]
    ax.plot(rule, [y - .07 - dy * 3] * 2, color=PANEL["ec"], lw=.35, zorder=4)   # human logs above, the policy's own closed-loop states below
    for i, ((n, col, ec, ht), a_, b_, c_) in enumerate(zip(LAYERS, pool, b1, b2)):
        yy = y - .07 - dy * (i + .5)
        g = .006 if ec != "none" else 0
        ax.add_patch(FancyBboxPatch((2.7 + g, yy - .027 + g), .054 - 2 * g, .054 - 2 * g, boxstyle="round,pad=0,rounding_size=.006", fc=col, ec=ec, lw=.45, hatch=ht, zorder=3))
        ax.text(2.79, yy, n, fontsize=5.5, va="center", color=INK, zorder=4)
        for x, v_, t_ in zip(cx, (a_, b_, c_), tot):
            ax.text(x, yy, "reuses human" if (i == 1 and v_ == 0) else f"{v_ / t_:.1%}", fontsize=5.2 if (i == 1 and v_ == 0) else 5.5, ha="right", va="center", color=INK, zorder=4)
    yy = y - .07 - dy * (len(LAYERS) + .5)
    ax.text(2.79, yy, "Closed-loop total", fontsize=5.5, va="center", color=INK, fontweight="bold", zorder=4)
    for x, v_ in zip(cx, (pool, b1, b2)):
        print(f"closed-loop total {sum(v_[3:]) / sum(v_):.1%}; " + ", ".join(f"{n} {a_ / sum(v_):.1%}" for (n, *_), a_ in zip(LAYERS, v_)))
        ax.text(x, yy, f"{sum(v_[3:]) / sum(v_):.1%}", fontsize=5.5, ha="right", va="center", color=INK, fontweight="bold", zorder=4)


def outline_pdf(p):
    """Ghostscript rewrites the PDF with every glyph as a path, so editors that cannot read the embedded subset fonts (Sketch) show the same page."""
    t = p.with_suffix(".tmp.pdf")
    subprocess.run(["gs", "-q", "-o", str(t), "-sDEVICE=pdfwrite", "-dNoOutputFonts", "-dCompatibilityLevel=1.6", str(p)], check=True)
    t.replace(p)


def editable_svg(p):
    """Matplotlib's live-text SVG -> presentation attributes on every text run and left-aligned x positions, the subset of SVG text that editors import
    faithfully: no CSS, no text-anchor, no transforms on text. Needs the STIXGeneral font, which macOS ships."""
    def attrs(st):
        d = dict(x.split(":", 1) for x in st.split(";") if ":" in x)
        d = {k.strip(): v.strip() for k, v in d.items()}
        out = f'font-family="STIXGeneral" font-size="{float(d["font-size"].rstrip("px")):g}"'
        out += "".join(f' {k}="{d[k]}"' for k in ("font-weight", "font-style", "fill") if k in d)
        return out, d

    def run(m):
        tag, txt = m.group(1), m.group(2)
        a_, d = attrs(re.search(r'style="([^"]*)"', tag).group(1))
        t_ = re.search(r'translate\(([-\d.]+) ([-\d.]+)\)', tag)
        x, y = map(float, t_.groups()) if t_ else (float(re.search(r'\bx="([-\d.]+)"', tag).group(1)), float(re.search(r'\by="([-\d.]+)"', tag).group(1)))
        w = TextPath((0, 0), html.unescape(txt), size=float(d["font-size"].rstrip("px")), prop=FontProperties(family="STIXGeneral", weight=d.get("font-weight", "normal"), style=d.get("font-style", "normal"))).get_extents().width
        x -= {"middle": w / 2, "end": w}.get(d.get("text-anchor", "start"), 0)
        return f'<text x="{x:.3f}" y="{y:.3f}" {a_}>{txt}</text>'

    t = re.sub(r'<text ([^>]*)>([^<]*)</text>', run, p.read_text())
    t = re.sub(r'<tspan ([^>]*?) style="([^"]*)">', lambda m: f'<tspan {m.group(1)} {attrs(m.group(2))[0]}>', t)
    p.write_text(t)


def main():
    ps.apply()
    r = json.loads((ASSETS / "route.json").read_text())
    fig = plt.figure(figsize=(W, H - B))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(B, H), ax.axis("off")
    mix = json.loads((ASSETS / "mix_release.json").read_text())
    system(ax, r["acc"], r["lead"], r["traj_px"], sum(release_mix(mix)[0])), route_panel(ax, r), data_panel(ax, mix)
    ps.save(fig, HERE / "main")
    outline_pdf(HERE / "main.pdf")
    plt.rcParams["svg.fonttype"] = "path"                    # text as outlines: looks the same in any editor
    fig.savefig(HERE / "main.svg", bbox_inches=None)
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(HERE / "main_editable.svg", bbox_inches=None)
    editable_svg(HERE / "main_editable.svg")
    k = r["slices"][1]
    with open(HERE / "main_route.csv", "w") as f:
        f.write("slot_offset_m,x_forward_m,y_left_m,received_s\n")
        f.writelines(f"{o},{p[0]},{p[1]},{t if t is not None else ''}\n" for o, p, t in zip(k["offs"], k["mem"], k["recv"]))


if __name__ == "__main__":
    main()
