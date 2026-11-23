"""Glyphs, colours and ground-plane helpers of the body figure: the drawing helpers of the first-version figure
(experiments/alpasim/report/fig_body/fig_body.py), kept verbatim minus its main() and its own inputs; make.py imports them as V."""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from contourpy import contour_generator
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle
import matplotlib.patheffects as pe
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "common"), str(HERE)]
import body_geom as G
import plot_style as ps

ps.apply()
A = HERE / "data"
W, GAP, TOP, CAM_H, BEV_H, LEG = 5.5, .05, .25, .68, 1.2, .24
CW = (W - 3 * GAP) / 4
H = TOP + CAM_H + .03 + BEV_H + LEG
FS, FSS, FH = 6.5, 5.3, 4.5
INK, YEL, RED, GRN, CYA = "#000000", "#FFD21F", "#FF3B30", "#76B900", "#7FE3FF"
AMBER, DRED, DGRN = "#B98F00", "#D5271C", "#4E8A00"
HUM, DHUM = "#E8E8E8", "#6B6B6B"                                                     # neutral: green stays reserved for the teacher target
OFFROAD, EDGE, EGO, ACT = "#E7E7E3", "#6E6E6E", "#2F78AE", "#9DBBD4"
MARGIN, H_BOX = .3, 1.6                                                          # road / agent hinge margin (m); box height of the camera wireframes (m, not stored)
POSE = np.arange(5, 41, 5)
INTERP = np.linspace(0, 1, 6)


# crop: left edge of a WIN wide window of the wide frame, flush with its bottom row
WIN = 360
CROP_H = WIN * CAM_H / CW
TILES = dict(
    a=dict(crop=70, ttl="(a) Human log", sub="reference, zero hinge", key="log_fut", y0=0, x1=36),
    b=dict(crop=130, ttl="(b) Relabeled: target + hinges", sub=None, key="plan", y0=0, x1=36),
    c=dict(crop=152, ttl="(c) Hinge-only: road edge", sub=None, key="plan", y0=0, x1=36),
    d=dict(crop=76, ttl="(d) Hinge-only: other agent", sub=None, key="plan", y0=0, x1=36))


def dense(pl):
    """8 plan poses -> the trainer's 0.1 s interpolation from the origin (lib/drivable_hinge.interp_matrix) (41, 3)."""
    P = np.r_[[[0., 0., 0.]], pl]
    return np.vstack([P[i] + np.outer(INTERP[:-1], P[i + 1] - P[i]) for i in range(8)] + [P[-1:]])


def ground(plane, X):
    """(n, 2+) rig-frame points -> (n, 3) on the row's fitted road plane."""
    X = np.asarray(X, float)
    return np.c_[X[:, :2], plane[0] + plane[1] * X[:, 0] + plane[2] * X[:, 1]]


def halo(lw=.8):
    return [pe.withStroke(linewidth=lw, foreground="black", alpha=.75)]


def chip(ax, x, y, s, c="white", ha="left", va="top", fs=FH, **kw):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=20, linespacing=1.05, bbox=dict(boxstyle="square,pad=.16", fc="black", ec="none", alpha=.62), **kw)


def tube(ax, pts, cam, fc, alpha):
    """Filled ground polygon on the camera, clipped to the near plane."""
    P = G.clip_near(pts, cam, 2.2)
    if P is None:
        return
    uv, _ = G.project(P, cam)
    ax.add_patch(Polygon(uv, closed=True, fc=fc, ec="none", alpha=alpha, zorder=4))


def wire(ax, b, plane, cam, c, lw=.45):
    """Actor footprint (stored) with an H_BOX tall wireframe on the camera."""
    z0 = ground(plane, [b[:2]])[0, 2]
    lo, hi = G.box_corners(b, z0), G.box_corners(b, z0, H_BOX)
    if (lo[:, 0] - cam[0] < 2.5).any():
        return None
    ul, _ = G.project(lo, cam)
    uh, _ = G.project(hi, cam)
    for u in (ul, uh):
        ax.plot(*np.r_[u, u[:1]].T, c=c, lw=lw, zorder=7, solid_joinstyle="miter")
    for p, q in zip(ul, uh):
        ax.plot(*np.c_[p, q], c=c, lw=lw, zorder=7)
    return uh


def camera(ax, t, cfg, f, z):
    im = np.asarray(Image.open(A / f"cam_{t}.png"))
    ax.imshow(im, interpolation="lanczos", zorder=0)
    l, top = cfg["crop"], 256 - CROP_H
    ax.set_xlim(l, l + WIN), ax.set_ylim(256, top), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    cam, plane, pl = z["cam_t"], np.array(f["plane"]), z[cfg["key"]]
    bad = bad_poses(t, f)
    sdf, X, Y = road(f, z)
    for ln in contour_generator(Y, X, sdf).lines(0.):
        ln = ln[ln[:, 1] < 60]
        if len(ln) > 1:
            uv, dep = G.project(ground(plane, ln[:, ::-1]), cam)
            uv[dep < 3] = np.nan
            ax.plot(uv[:, 0], uv[:, 1], c="white", lw=.4, ls=(0, (3, 1.5)), zorder=3, path_effects=halo(.8))
    d = dense(pl)
    front = np.array([[G.FRONT, G.HALF], [G.FRONT, -G.HALF]])
    L, R = [np.c_[q[:, 0] + np.cos(q[:, 2]) * c[0] - np.sin(q[:, 2]) * c[1], q[:, 1] + np.sin(q[:, 2]) * c[0] + np.cos(q[:, 2]) * c[1]] for q in [d] for c in front]
    col = HUM if t == "a" else YEL
    tube(ax, ground(plane, np.r_[L, R[::-1]]), cam, col, .2)
    for i, pose in enumerate(pl):
        c = RED if bad[i] else col
        P = G.clip_near(ground(plane, G.footprint(pose)[:, :2]), cam, 2.2)
        if P is None:
            continue
        uv, _ = G.project(P, cam)
        if bad[i]:
            ax.add_patch(Polygon(uv, closed=True, fc=RED, ec="none", alpha=.32, zorder=5))
        ax.add_patch(Polygon(uv, closed=True, fc="none", ec=c, lw=.55 if bad[i] else .4, zorder=6, path_effects=halo(.9)))
    if t == "b":
        uv, dep = G.project(ground(plane, np.r_[[[0., 0.]], z["fut"][:, :2]]), cam)
        m = dep > 2.2
        ax.plot(uv[m, 0], uv[m, 1], "-", c=GRN, lw=.8, zorder=8, path_effects=halo(1.3))
        ax.plot(uv[m, 0], uv[m, 1], "o", c=GRN, ms=1.3, mec="black", mew=.2, zorder=8)
    B, O = z["box"], z["box_ok"]
    hit = int(f["agent_pose_who"][int(np.argmin(f["agent_pose_gap"]))]) if t == "d" else -1
    for i in np.flatnonzero(O[0]):
        b = B[0, i]
        if not (5 < b[0] < 40 and abs(b[1]) < 16 and b[3] > 2):
            continue
        uh = wire(ax, b, plane, cam, RED if i == hit else CYA, .6 if i == hit else .35)
        if i == hit and uh is not None:
            chip(ax, uh[:, 0].max() + 6, uh[:, 1].min() - 2, f"vehicle  {np.hypot(*b[:2]):.1f} m", ha="left", va="center")
    chip(ax, l + 5, top + 5, f"{f['v0']:.1f} m/s")
    i = worst(t, f)
    if i is not None:
        val = f["agent_pose_gap"][i] if t == "d" else f["road_pose_margin"][i]
        chip(ax, l + WIN - 5, top + 5, f"{'gap' if t == 'd' else 'margin'} {val:+.2f} m at {(i + 1) * .5:.1f} s".replace("-", "\u2212"), c="#FFB0AA", ha="right")
    else:
        chip(ax, l + WIN - 5, top + 5, f"min margin {min(f['road_pose_margin']):+.2f} m", c="#D8F5A2", ha="right")
    for s in ax.spines.values():
        s.set_linewidth(.4), s.set_color("#444444"), s.set_visible(True)


def road(f, z):
    """The row's hinge raster -> (sdf, x centres, y centres), rig frame."""
    gx0, gy0, cx, cy = f["geom"]
    sdf = np.nan_to_num(z["sdf"].astype(float), nan=-20., posinf=20., neginf=-20.)
    return sdf, gx0 + cx * (np.arange(sdf.shape[0]) + .5), gy0 + cy * (np.arange(sdf.shape[1]) + .5)


def bad_poses(t, f):
    if t == "a":
        return np.zeros(8, bool)
    if t == "d":
        return np.array(f["agent_pose_gap"]) < MARGIN
    return np.array(f["road_pose_margin"]) < MARGIN


def worst(t, f):
    if t == "a":
        return None
    return int(np.argmin(f["agent_pose_gap"] if t == "d" else f["road_pose_margin"]))


def bev(ax, t, cfg, f, z):
    ax.set_aspect("equal")
    x1, y0 = cfg["x1"], cfg["y0"]
    span = (x1 + 6) * CW / BEV_H / 2
    ax.set_xlim(y0 + span, y0 - span), ax.set_ylim(-6, x1), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    sdf, X, Y = road(f, z)
    ax.contourf(Y, X, sdf, levels=[-1e3, 0, 1e3], colors=[OFFROAD, "white"], zorder=0)
    ax.contour(Y, X, sdf, levels=[0], colors=EDGE, linewidths=.45, zorder=1)
    B, O = z["box"], z["box_ok"]
    hit = int(f["agent_pose_who"][int(np.argmin(f["agent_pose_gap"]))]) if t == "d" else -1
    for i in np.flatnonzero(O[0]):
        b = B[0, i]
        if i != hit:
            ax.add_patch(Polygon(G.box_corners(b)[:, 1::-1], closed=True, fc=ACT, ec="#5E7E9C", lw=.25, zorder=3))
    pl = z[cfg["key"]]
    if t != "a":
        lf = z["log_fut"]
        ax.plot(np.r_[0, lf[:, 1]], np.r_[0, lf[:, 0]], ls=(0, (2, 1.4)), c="#555555", lw=.55, zorder=4)
    bad = bad_poses(t, f)
    for i, pose in enumerate(pl):
        c = G.footprint(pose)[:, 1::-1]
        fc, ec = (RED, DRED) if bad[i] else (DHUM, DHUM) if t == "a" else (YEL, AMBER)
        ax.add_patch(Polygon(c, closed=True, fc=fc, ec="none", alpha=.26, zorder=5))
        ax.add_patch(Polygon(c, closed=True, fc="none", ec=ec, lw=.4, zorder=6))
    ax.add_patch(Polygon(G.footprint((0, 0, 0))[:, 1::-1], closed=True, fc=EGO, ec="#1E4F75", lw=.3, zorder=7))
    if t == "b":
        ax.plot(np.r_[0, z["fut"][:, 1]], np.r_[0, z["fut"][:, 0]], "-", c=DGRN, lw=.8, zorder=8)
        ax.plot(z["fut"][:, 1], z["fut"][:, 0], "o", c=GRN, ms=1.4, mec=DGRN, mew=.25, zorder=8)
    if hit >= 0:
        j = int(np.argmin(f["agent_pose_gap"]))
        for tt, c in ((0, "#F4A9A3"), (j + 1, RED)):
            ax.add_patch(Polygon(G.box_corners(B[tt, hit])[:, 1::-1], closed=True, fc=c if tt == 0 else "none", ec=DRED, lw=.4, zorder=6, ls="-" if tt == 0 else (0, (2, 1))))
        ax.plot(B[[0, j + 1], hit, 1], B[[0, j + 1], hit, 0], c=DRED, lw=.35, ls=":", zorder=6)
        ax.text(B[j + 1, hit, 1] - 3, B[j + 1, hit, 0] + 1.5, f"its box\nat {(j + 1) * .5:.1f} s", fontsize=FH, color=DRED, ha="left", va="center", zorder=10, linespacing=1)
        ax.text(B[0, hit, 1] + 3, B[0, hit, 0], "box now", fontsize=FH, color=DRED, ha="right", va="center", zorder=10)
    gr = np.array(f["grad_agent"] if t == "d" else f["grad_road"])
    if t != "a" and np.abs(gr).max() > 0:
        m = np.hypot(*gr).max()
        for i in np.flatnonzero(np.hypot(*gr) > .1 * m):
            p, d = pl[i], -gr[:, i] / m * 7.
            ctr = (p[0] + np.cos(p[2]) * 1.46, p[1] + np.sin(p[2]) * 1.46)
            ax.add_patch(FancyArrowPatch((ctr[1], ctr[0]), (ctr[1] + d[1], ctr[0] + d[0]), arrowstyle="-|>,head_length=1.7,head_width=.8", mutation_scale=1, color=DRED, lw=.45, shrinkA=0, shrinkB=0, zorder=9))
    for s in ax.spines.values():
        s.set_linewidth(.4), s.set_color("#9A9A9A"), s.set_visible(True)
    ax.plot([y0 + span - 1.5, y0 + span - 11.5], [-4.3, -4.3], c="black", lw=.6, solid_capstyle="butt", zorder=10)
    ax.text(y0 + span - 6.5, -3.9, "10 m", fontsize=FH, ha="center", va="bottom", zorder=10, color=INK, bbox=dict(boxstyle="square,pad=.05", fc="white", ec="none", alpha=.8))
