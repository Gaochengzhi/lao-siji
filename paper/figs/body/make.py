#!/usr/bin/env python3
"""Fig. 2 of the IV paper (ported from the technical report's figure, unchanged drawing): passive schema, DAgger self-correction, body-extent clearance. Each column shows a camera frame above a metric view of the same state.
Drawn at the report's 5.5 in text width, never rescaled. Inputs: data/ only.
Geometry and numbers are stored values; only the agent box height (body_v1.H_BOX) and the arrow length scale are illustrative. Panel (a)'s overlay uses the scene's own CAM_F0 calibration on the rig ground plane.
Run: python paper/figs/body/make.py   -> body.pdf / body.png beside this file."""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from contourpy import contour_generator
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, PathPatch, Polygon
from matplotlib.path import Path as MPath
import numpy as np
from PIL import Image
from pyquaternion import Quaternion

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common")]
import body_v1 as V                                                              # same glyphs, colours and ground-plane helpers as the first version
import body_geom as G

A = HERE / "data"
W, GAP, TOP, CAM_H, BEV_H, LEG = 5.5, .06, .25, .86, .82, .24
CW = (W - 2 * GAP) / 3
H = TOP + CAM_H + .03 + BEV_H + LEG
FS, FSS, FH, FN = 6.5, 5.3, 4.6, 6.
YEL, RED, GRN, AMBER, DRED, DGRN, OFFROAD, EDGE, EGO = V.YEL, V.RED, V.GRN, V.AMBER, V.DRED, V.DGRN, V.OFFROAD, V.EDGE, V.EGO
PANELS = dict(a=("(a) Passive schema", "DiffusionDrive in closed loop, left turn"), b=("(a) Self-correction target", None), c=("(b) Body-extent clearance", "on-policy state, no target"))   # (a) not drawn since 2026-11-10; (b), (c) relettered
NOTE, ROUTE, CURVED = "#FF4A3D", "#E4EEF6", .35                                # CURVED: heading change (rad) above which a lane is left out of panel (b)
TURN_LANES, ONCOMING = ("76138143", "76138145", "76138146"), ("21285860", "21285861", "21285862")   # panel (b): the junction's three left-turn connectors stay; the oncoming straight lanes go


def frame(ax):
    for s in ax.spines.values():
        s.set_linewidth(.4), s.set_color("#9A9A9A"), s.set_visible(True)


def scale(ax, x0, x1, y):
    """10 m bar along the x axis of a metric view."""
    ax.plot([x0, x1], [y, y], c="black", lw=.6, solid_capstyle="butt", zorder=12)
    ax.text((x0 + x1) / 2, y + (ax.get_ylim()[1] - ax.get_ylim()[0]) * .012, "10 m", fontsize=FH, ha="center", va="bottom", zorder=12, bbox=dict(boxstyle="square,pad=.05", fc="white", ec="none", alpha=.8))


def poly_path(ext, hol, tf):
    """Road polygons with holes -> one compound path in the view frame."""
    V_, C = [], []
    for r in list(ext) + [h for h in hol if len(h)]:
        q = tf(np.asarray(r, float))
        V_.append(q), C.append(np.r_[MPath.MOVETO, np.full(len(q) - 2, MPath.LINETO), MPath.CLOSEPOLY])
    return MPath(np.vstack(V_), np.concatenate(C))


def rig(a, X):
    """World points -> the rig frame of pose a."""
    c, s = np.cos(a[2]), np.sin(a[2])
    d = np.asarray(X, float)[..., :2] - a[:2]
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]


def camera_a(ax, z, f):
    k, cal = f["cam_k"], f["cal"]
    t, Rc, (fx, fy), (cx, cy) = np.array(cal["t"]), Quaternion(cal["q"]).rotation_matrix, cal["f"], cal["c"]

    def uv(X):
        d = (np.c_[X, np.zeros(len(X))] - t) @ Rc
        return np.c_[fx * d[:, 0] / d[:, 2] + cx, fy * d[:, 1] / d[:, 2] + cy]

    an, pl = z["anchor"], z["poses"]
    ax.imshow(np.asarray(Image.open(A / "cam_a.jpg")), interpolation="lanczos", zorder=0)
    win = 480 * CAM_H / CW
    ax.set_xlim(0, 480), ax.set_ylim(270, 270 - win), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    d = V.dense(pl[k])
    L, R = [np.c_[d[:, 0] - np.sin(d[:, 2]) * q, d[:, 1] + np.cos(d[:, 2]) * q] for q in (G.HALF, -G.HALF)]                                           # the planned ego boxes swept along the rear axle
    m = d[:, 0] > t[0] + 2.2
    ax.add_patch(Polygon(uv(np.r_[L[m], R[m][::-1]]), closed=True, fc=YEL, ec="none", alpha=.3, zorder=4))
    for X, c, ls, lw in ((rig(an[k], z["log"]), "white", (0, (2.2, 1.4)), .8), (d[:, :2], YEL, "-", .9), (rig(an[k], z["ctrl"]), "#5AB4F0", "-", 1.1)):
        X = X[(X[:, 0] > t[0] + 2.2) & (X[:, 0] < 70)]
        ax.plot(*uv(X).T, c=c, ls=ls, lw=lw, zorder=7, path_effects=V.halo(1.5), solid_capstyle="round")
    V.chip(ax, 473, 270 - win + 7, f"{z['t0'][k] / 1e6:.1f} s: {z['off'][k]:.1f} m off the demonstrated path", c=NOTE, ha="right", fs=FN, fontweight="bold")
    for s in ax.spines.values():
        s.set_linewidth(.4), s.set_color("#444444"), s.set_visible(True)


def bev_a(bev, z):
    an, pl, kz = z["anchor"], z["poses"], int(z["kz"])
    th = np.pi / 2 - float(np.median(an[:4, 2]))
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    org = an[kz, :2] * .55 + an[0, :2] * .45
    tf = lambda X: (np.asarray(X, float).reshape(-1, 2) - org) @ Rm.T  # noqa: E731
    bev.set_facecolor(OFFROAD)
    span_y = 17.
    span_x = span_y * CW / BEV_H
    cx, cy = 9.6, .2
    bev.set_aspect("equal"), bev.set_xlim(cx - span_x, cx + span_x), bev.set_ylim(cy - span_y, cy + span_y), bev.set_xticks([]), bev.set_yticks([]), bev.grid(False)
    bev.add_patch(PathPatch(poly_path(z["ext"], z["hol"], tf), fc="white", ec=EDGE, lw=.45, zorder=1))
    bev.plot(*tf(z["log"]).T, ls=(0, (2, 1.4)), c="#555555", lw=.6, zorder=3)
    for k in range(2, kz + 1):
        c, s = np.cos(an[k, 2]), np.sin(an[k, 2])
        q = np.r_[[[0., 0.]], pl[k, :, :2]]
        w = tf(np.c_[an[k, 0] + c * q[:, 0] - s * q[:, 1], an[k, 1] + s * q[:, 0] + c * q[:, 1]])
        key = k in (5, 8, 11, 14)
        bev.plot(*w.T, c=AMBER if key else YEL, lw=.6 if key else .4, alpha=1 if key else .9, zorder=5 if key else 4, solid_capstyle="round")
    bev.plot(*tf(z["ctrl"][:int(z["t0"][kz] / 1e5) + 1]).T, c=EGO, lw=1., zorder=6, solid_capstyle="round")
    bev.plot(*tf(an[1:kz + 1, :2]).T, "o", c="white", mec=EGO, mew=.35, ms=1.3, zorder=7)
    for k, fc, ec, a_ in ((0, EGO, "#1E4F75", 1), (kz, RED, DRED, .55)):
        bev.add_patch(Polygon(tf(G.footprint(an[k])[:, :2]), closed=True, fc=fc, ec=ec, lw=.35, alpha=a_, zorder=8))
    scale(bev, cx - span_x + 1, cx - span_x + 11, cy - span_y + 1.4)
    frame(bev)


def curves_a(ax, z):
    """The message of panel (a): the car follows each plan's first step, and the error it hands to the next decision still grows."""
    kz = int(z["kz"])
    t, off, e = z["t0"][:kz + 1] / 1e6, z["off"][:kz + 1], z["e05"][:kz + 1]
    ax.plot(t, off, c=DRED, lw=1., zorder=4, solid_capstyle="round")
    ax.plot(t[:-1], e[:-1], c=AMBER, lw=1., zorder=4, solid_capstyle="round")
    ax.axvline(t[-1], c=DRED, lw=.4, ls=(0, (1.5, 1.2)), zorder=2)
    ax.set_xlim(0, 7.3), ax.set_ylim(0, 3.45), ax.set_xticks([0, 2, 4, 6]), ax.set_yticks([0, 1, 2, 3])
    ax.tick_params(labelsize=FH, length=1.5, width=.3, pad=1), ax.grid(False)
    ax.set_xlabel("time (s)", fontsize=FH, labelpad=.5), ax.set_ylabel("error (m)", fontsize=FH, labelpad=.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(.35)
    ax.text(.2, 3.42, "off the\ndemonstrated\npath", fontsize=FH, color=DRED, va="top", linespacing=1.)
    ax.text(.2, 1.62, "off its own\nplan at 0.5 s", fontsize=FH, color="#8A6B00", va="top", linespacing=1.)
    ax.text(6.05, 3.42, f"{off[-1]:.1f}", fontsize=FH, color=DRED, ha="center", va="top")
    ax.text(6.3, .34, f"≤ {np.nanmax(e[:-1]):.2f}", fontsize=FH, color="#8A6B00", ha="right", va="bottom")
    ax.text(t[-1] - .06, .12, "off road", fontsize=FH - .3, color=DRED, ha="right", va="bottom", rotation=90)


def view(f):
    """Map rig (x, y) to axes coordinates: forward to the right with left up when the panel is laid out horizontally, else the first version's forward-up view."""
    return (lambda X: np.asarray(X)[..., :2]) if f.get("rot") else (lambda X: np.asarray(X)[..., 1::-1])


def camera(ax, f, z, t):
    win = f.get("win", 340)
    crop_h = win * CAM_H / CW
    im = np.asarray(Image.open(A / f"cam_{t}.png"))
    ax.imshow(im, interpolation="lanczos", zorder=0)
    l, top = f["crop"], f.get("bot", 256) - crop_h
    ax.set_xlim(l, l + win), ax.set_ylim(top + crop_h, top), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    cam, plane, pl = z["cam_t"], np.array(f["plane"]), z["plan"]
    bad = bad_poses(t, f)
    sdf, X, Y = V.road(f, z)
    for ln in contour_generator(Y, X, sdf).lines(0.) if t == "c" or f.get("edges") else []:
        ln = ln[ln[:, 1] < 60]
        if len(ln) > 1:
            uv, dep = G.project(V.ground(plane, ln[:, ::-1]), cam)
            uv[dep < 3] = np.nan
            ax.plot(uv[:, 0], uv[:, 1], c="white", lw=.4, ls=(0, (3, 1.5)), zorder=3, path_effects=V.halo(.8))
    d = V.dense(pl)
    front = np.array([[G.FRONT, G.HALF], [G.FRONT, -G.HALF]])
    L, R = [np.c_[d[:, 0] + np.cos(d[:, 2]) * c[0] - np.sin(d[:, 2]) * c[1], d[:, 1] + np.sin(d[:, 2]) * c[0] + np.cos(d[:, 2]) * c[1]] for c in front]
    if t == "b":                                                                 # a tight turn: the swept body and the plan line read better than tiles, as in panel (a)
        Lb, Rb = [np.c_[d[:, 0] - np.sin(d[:, 2]) * q, d[:, 1] + np.cos(d[:, 2]) * q] for q in (G.HALF, -G.HALF)]
        V.tube(ax, V.ground(plane, np.r_[Lb, Rb[::-1]]), cam, YEL, .3)
        uv, dep = G.project(V.ground(plane, d[:, :2]), cam)
        ax.plot(uv[dep > 2.2, 0], uv[dep > 2.2, 1], c=YEL, lw=.9, zorder=7, path_effects=V.halo(1.5))
    else:
        V.tube(ax, V.ground(plane, np.r_[L, R[::-1]]), cam, YEL, .2)
    for i, pose in enumerate(pl if t != "b" else []):
        c = RED if bad[i] else YEL
        P = G.clip_near(V.ground(plane, G.footprint(pose)[:, :2]), cam, 2.2)
        if P is None:
            continue
        uv, _ = G.project(P, cam)
        if bad[i]:
            ax.add_patch(Polygon(uv, closed=True, fc=RED, ec="none", alpha=.14, zorder=5))
            ax.add_patch(Polygon(uv, closed=True, fc="none", ec=(1, .23, .19, .7), lw=.4, zorder=6))
            continue
        ax.add_patch(Polygon(uv, closed=True, fc="none", ec=c, lw=.4, zorder=6, path_effects=V.halo(.9)))
    if t == "b":
        uv, dep = G.project(V.ground(plane, np.r_[[[0., 0.]], z["fut"][:, :2]]), cam)
        m = dep > 2.2
        ax.plot(uv[m, 0], uv[m, 1], "-", c=GRN, lw=.8, zorder=8, path_effects=V.halo(1.3))
        ax.plot(uv[m, 0], uv[m, 1], "o", c=GRN, ms=1.3, mec="black", mew=.2, zorder=8)
    B, O = z["box"], z["box_ok"]
    who = f.get("who", -1)
    for i in np.flatnonzero(O[0]):
        b = B[0, i]
        if not (3 < b[0] < 45 and abs(b[1]) < 16 and (b[3] > 2 or i == who)):
            continue
        V.wire(ax, b, plane, cam, RED if i == who else V.CYA, .6 if i == who else .35)
    V.chip(ax, l + win - 5 * win / 340, top + 5 * win / 340, f["cam_note"], c=NOTE, ha="right", fs=FN, fontweight="bold")
    for s in ax.spines.values():
        s.set_linewidth(.4), s.set_color("#444444"), s.set_visible(True)


def bad_poses(t, f):
    """Poses inside the margin: those that receive a clearance gradient."""
    if t == "b":
        return np.zeros(8, bool)
    n = np.hypot(*np.array(f["grad"]))
    return n > .1 * n.max()


def bev(ax, f, z, t):
    v = view(f)
    ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    a0, a1, b0 = f["x0"], f["x1"], f["y0"]                                       # forward window, lateral centre
    span = (a1 - a0) * BEV_H / CW / 2 if f.get("rot") else (a1 - a0) * CW / BEV_H / 2
    if f.get("rot"):
        ax.set_xlim(a0, a1), ax.set_ylim(b0 - span, b0 + span)
    else:
        ax.set_xlim(b0 + span, b0 - span), ax.set_ylim(a0, a1)
    sdf, X, Y = V.road(f, z)
    g = dict(zip("xy", (X, Y)))
    args = (X, Y, sdf.T) if f.get("rot") else (Y, X, sdf)
    ax.contourf(*args, levels=[-1e3, 0, 1e3], colors=[OFFROAD, "white"], zorder=0)
    ax.contour(*args, levels=[0], colors=EDGE, linewidths=.45, zorder=1)
    if t == "c":
        ax.contour(*args, levels=[V.MARGIN], colors=DRED, linewidths=.3, linestyles=[(0, (1.5, 1.2))], zorder=1)
    if t == "b":                                                                 # the scene's real lanes and edges (scripts/box_b_map.py): the raster alone leaves a wide junction blank
        M = np.load(A / "b_map.npz", allow_pickle=True)
        for l in M["lanes"]:
            hc = np.unwrap(np.arctan2(*np.diff(l["c"], axis=0).T[::-1]))
            if (np.ptp(hc) > CURVED and l["id"] not in TURN_LANES) or l["id"] in ONCOMING or l["l"] is None or l["r"] is None:
                continue
            ax.add_patch(Polygon(v(np.r_[l["l"], l["r"][::-1]]), closed=True, fc=ROUTE, ec="none", zorder=1))
            for e in ("l", "r"):
                ax.plot(*v(l[e]).T, c="#B4B4B4", lw=.22, zorder=2, solid_capstyle="butt")
        for e in M["edges"]:
            ax.plot(*v(e).T, c=EDGE, lw=.45, zorder=2)
    B, O = z["box"], z["box_ok"]
    who = f.get("who", -1)
    T = f.get("box_t", 0)                                                        # panel (b) shows the actors at 4 s, where the target ends: one car crosses the path well before the plan arrives
    for i in np.flatnonzero(O[T]):
        if i != who:
            ax.add_patch(Polygon(v(G.box_corners(B[T, i])), closed=True, fc=V.ACT, ec="#5E7E9C", lw=.25, zorder=3))
    pl, lf = z["plan"], z["log_fut"]
    ax.plot(*v(np.load(A / "b_map.npz")["log"] if t == "b" else np.r_[[[0., 0.]], lf[:, :2]]).T, ls=(0, (2, 1.4)), c="#555555", lw=.55, zorder=4)
    bad = bad_poses(t, f)
    for i, pose in enumerate(pl):
        c = v(G.footprint(pose))
        fc, ec = (RED, DRED) if bad[i] else (YEL, AMBER)
        ax.add_patch(Polygon(c, closed=True, fc=fc, ec="none", alpha=.26, zorder=5))
        ax.add_patch(Polygon(c, closed=True, fc="none", ec=ec, lw=.4, zorder=6))
    ax.add_patch(Polygon(v(G.footprint((0, 0, 0))), closed=True, fc=EGO, ec="#1E4F75", lw=.3, zorder=7))
    if t == "b":
        fu = v(np.r_[[[0., 0.]], z["fut"][:, :2]])
        ax.plot(*fu.T, "-", c=DGRN, lw=.8, zorder=8)
        ax.plot(*fu[1:].T, "o", c=GRN, ms=1.6, mec=DGRN, mew=.25, zorder=8)
        p = v(pl)
        for i in f.get("arrows", range(2, 8)):
            ax.add_patch(FancyArrowPatch(p[i], fu[i + 1], arrowstyle="-|>,head_length=1.7,head_width=.8", mutation_scale=1, color=DGRN, lw=.4, shrinkA=0, shrinkB=0, zorder=9))
    if who >= 0:
        ax.add_patch(Polygon(v(G.box_corners(B[0, who])), closed=True, fc="#F4A9A3", ec=DRED, lw=.4, zorder=6))
        ax.add_patch(Circle(v(B[0, who][:2]), 2.1, fc="none", ec=DRED, lw=.6, zorder=10))
    if t == "c":
        gr = np.array(f["grad"])
        m = np.hypot(*gr).max()
        for i in np.flatnonzero(np.hypot(*gr) > .1 * m):
            p, d = pl[i], -gr[:, i] / m * 3.6
            ctr = np.array([p[0] + np.cos(p[2]) * 1.46, p[1] + np.sin(p[2]) * 1.46])
            ax.add_patch(FancyArrowPatch(v(ctr), v(ctr + d), arrowstyle="-|>,head_length=1.7,head_width=.8", mutation_scale=1, color=DRED, lw=.45, shrinkA=0, shrinkB=0, zorder=9))
    x0, x1 = ax.get_xlim()
    s = np.sign(x1 - x0)
    if f.get("rot"):
        ax.text(x0 + .6, ax.get_ylim()[1] - .6, "travel →", fontsize=FH, ha="left", va="top", zorder=12)
    y = ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * .06
    scale(ax, *((x1 - s * 11.5, x1 - s * 1.5) if t == "b" else (x0 + s * 1.5, x0 + s * 11.5)), y)
    frame(ax)


LAYOUTS = ("row",)   # 2026-11-10 (user): panel (a) dropped; (b), (c) side by side in one IEEE column. "stack" (one above the other) was shown and not taken
LEG2 = .5                    # legend band of the one-column layouts: 3 columns, 4 rows


def legend(fig, h):
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=FSS, frameon=False, bbox_to_anchor=(.5, -.004), columnspacing=1.0, handlelength=1.5, handleheight=.7, handletextpad=.45, labelspacing=.3, borderpad=0)


def main(layout):
    """Panels (b) and (c) at the panel size of the report's three-column figure (CW wide), in one column of width 2 CW + GAP."""
    F = json.load(open(A / "bc_facts.json"))
    W2 = 2 * CW + GAP
    if layout == "row":                                                          # (b) | (c), each camera above its map view
        H2 = TOP + CAM_H + .03 + BEV_H + LEG2
        cells = {t: (n * (CW + GAP), H2 - TOP - CAM_H, n * (CW + GAP), LEG2, H2 - .012) for n, t in enumerate("bc")}
    else:                                                                        # (b) above (c), each camera beside its map view
        BLK = TOP + max(CAM_H, BEV_H) + .08
        H2 = 2 * BLK - .1 + LEG2
        cells = {t: (0, H2 - n * BLK - TOP - CAM_H, CW + GAP, H2 - n * BLK - TOP - BEV_H, H2 - n * BLK - .012) for n, t in enumerate("bc")}
    fig = plt.figure(figsize=(W2, H2))
    for t, (cx, cy, bx, by, ty) in cells.items():
        ttl, sub = PANELS[t]
        x = cx
        fig.text(x / W2, ty / H2, ttl, fontsize=FS, fontweight="bold", va="top")
        fig.text(x / W2, (ty - .113) / H2, sub or F[t]["sub"], fontsize=FSS, va="top")
        cam = fig.add_axes([cx / W2, cy / H2, CW / W2, CAM_H / H2])
        z = np.load(A / f"geo_{t}.npz", allow_pickle=True)
        if "cam_note" in F[t]:                                                   # US spelling in the paper; data/ keeps "kerb"
            F[t]["cam_note"] = F[t]["cam_note"].replace("kerb", "curb")
        camera(cam, F[t], z, t)
        bev(fig.add_axes([bx / W2, by / H2, CW / W2, BEV_H / H2]), F[t], z, t)
    h = [Patch(fc=EGO, ec="#1E4F75", lw=.3, label="ego"), Line2D([], [], c=AMBER, lw=.6, label="plan at one decision"), Patch(fc=(1, .82, .12, .35), ec=AMBER, lw=.4, label="planned ego boxes, 0.5–4 s"), Patch(fc=(1, .23, .19, .3), ec=DRED, lw=.4, label="inside clearance margin"),
         Line2D([], [], ls=(0, (2, 1.4)), c="#555555", lw=.55, label="demonstrated path"), Line2D([], [], c=DGRN, lw=.8, marker="o", ms=1.4, mfc=GRN, mec=DGRN, mew=.25, label="recovery target"),
         Patch(fc=ROUTE, ec="none", label="map lanes"), Patch(fc=OFFROAD, ec=EDGE, lw=.3, label="off road"), Patch(fc=V.ACT, ec="#5E7E9C", lw=.25, label="actor"), Line2D([], [], c=DRED, lw=.45, marker=">", ms=1.8, markevery=[1], label=r"$-\nabla\mathcal{L}_{\mathrm{body}}$")]
    legend(fig, h)
    out = "body" if layout == "row" else "body_stack"
    fig.savefig(HERE / f"{out}.pdf", bbox_inches=None)
    fig.savefig(HERE / f"{out}.png", dpi=300, bbox_inches=None)


if __name__ == "__main__":
    for lay in LAYOUTS:
        main(lay)
