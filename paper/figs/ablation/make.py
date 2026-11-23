#!/usr/bin/env python3
"""Ablation figure of the IV paper (double column, figure*): (a) the training chain of the release, built up from the shipped weights;
(b) one change to the final policy; (c) supervision variants on earlier checkpoints of the recipe. Reads data/ only.

    paper/.venv/bin/python paper/figs/ablation/make.py   -> data/stats.csv (stdout too), ablation.pdf / ablation.png

data/per_scene.csv (stored exam reads) carries panels (a) and (b); data/dev_pairs.csv (paired differences from development reads of earlier checkpoints) carries panel (c).

Statistics of (a) and (b), as the pre-registered ablation reads: mean score over the 433 exam scenes; a three-seed
row is per scene the mean over its seeds (zero counts: mean count per seed); differences are paired by scene, 95 % percentile interval from
a scene bootstrap, 10 000 draws, a fresh numpy default_rng(0) per interval. Panel (a): the release's first full build, each stage against
the stage above. Panel (b): each arm against the final policy of the same seed(s) of the second build, whose pools and checkpoints the arms
reuse (N0, the raw plan handed to the controller, is seed 0 of that final policy, read in the serving ablation, paired with r0); rows
grouped by their verdict. Resolution of a comparison (record R32): 0.020 with three seeds, 0.034 with one; inside it an arm is "not resolved" (grey band,
open bar). Panel (c): differences and intervals as stored in data/dev_pairs.csv (other checkpoints, exams and serving layers than the
release, so no resolution band); a bar is filled when its interval excludes zero.

Geometry: the figure is drawn at the paper's text width (IEEEtran: 43 pc = 516 pt). The score axis of (a) and the difference axes of (b)
and (c) use the same units per inch, so bar lengths compare across the three panels.
"""
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import plot_style as PS  # noqa: E402

N_BOOT = 10_000
RES = {1: 0.034, 3: 0.020}
P = pd.read_csv(HERE / "data/per_scene.csv")
W = P.pivot_table(index="scene", columns="read", values="score")
assert len(W) == 433 and not W.isna().any().any(), "every read must score the 433 exam scenes"

# zero classes of the release scorer (lao-siji docs/eval.md) -> the four classes drawn
CLASS = {"AF-front": "front", "offroad": "offroad", "route-turn": "route", "overshoot": "route", "side": "other", "zero-other": "other"}
CLS = ["front", "offroad", "route", "other"]
CLS_LABEL = {"front": "front collision", "offroad": "off-road", "route": "route exit", "other": "other"}
CLS_COLOR = {"front": PS.PALETTE["vermillion"], "offroad": PS.PALETTE["orange"], "route": PS.PALETTE["blue"], "other": "#999999"}

# (a) id -> (reads, label); each row against the row above
CHAIN = [("t0", ["t0"], "Offline post-training (human logs)"),
         ("t1", ["t1"], "+ Target-free, nuPlan round"),
         ("t2", ["t2"], "+ Self-correction, PAI-AV round 1"),
         ("t3", ["t3"], "+ Self-correction, PAI-AV round 2"),
         ("t4", ["t4"], "+ Target-free, PAI-AV round 3"),
         ("final", ["f0", "f1", "f2"], "+ Self-correction, round 4 (final)")]
# (b) arm -> (seeds, label), in the row order of data/stats.csv (the order of the first, single-column version of the figure, N0 appended)
ARMS = [("T3", 3, "w/o self-correction samples"),
        ("T1", 3, "w/o target-free samples"),
        ("T2", 3, "w/o clearance loss on target-free"),
        ("T6", 1, "w/o perturbed samples"),
        ("T5", 1, "w/o retention samples"),
        ("T4", 1, "w/o head distillation on target-free"),
        ("T7", 1, "target-free samples from step 0"),
        ("R1", 1, "w/o route memory"),
        ("S1", 3, "serving: w/o challenge rules"),
        ("S2", 3, "serving: no lead limit"),
        ("S3", 3, "serving: plan speed"),
        ("N0", 1, "serving: raw plan")]
# reads of an arm: <arm>-s<k> (ablation reads), except N0, read in the serving ablation (paired with r0, as its read-out)
ARM_READS = {"N0": ["N0-final"]}
# (b) as drawn: group header -> arms, grouped by the computed verdict (asserted below)
B_LAYOUT = [("Removal costs", ["T3", "T6", "R1", "S2", "S3", "N0"]),
            ("Not resolved", ["T1", "T2", "T4", "T7", "T5", "S1"])]
B_VERDICT = {"Removal costs": "costs", "Not resolved": "not resolved"}


def boot(d):
    idx = np.random.default_rng(0).integers(0, len(d), (N_BOOT, len(d)))
    b = d[idx].mean(1)
    return d.mean(), np.quantile(b, .025), np.quantile(b, .975)


def zeros(reads):
    """Mean count per read of the zero-score scenes, by drawn class, and of the at-fault ones."""
    z = P[P.read.isin(reads) & (P.zero == 1)]
    unknown = set(z.failure) - set(CLASS)
    assert not unknown, f"unmapped zero classes {unknown}"
    c = z.failure.map(CLASS).value_counts()
    return {k: c.get(k, 0) / len(reads) for k in CLS} | {"af": z.af.sum() / len(reads)}


rows = []
prev = None
for rid, reads, label in CHAIN:
    s = W[reads].mean(axis=1)
    r = dict(panel="a", id=rid, label=label, seeds=len(reads), score=s.mean(), **zeros(reads))
    if prev is not None:
        r["d"], r["lo"], r["hi"] = boot((s - prev).to_numpy())
    rows.append(r)
    prev = s
ref = W[["r0", "r1", "r2"]].mean(axis=1)
rows.append(dict(panel="b", id="ref", label="Final policy", seeds=3, score=ref.mean(), d=0.0, **zeros(["r0", "r1", "r2"])))
for arm, k, label in ARMS:
    reads = ARM_READS.get(arm, [f"{arm}-s{i}" for i in range(k)])
    base = [f"r{i}" for i in range(k)]
    d, lo, hi = boot((W[reads].mean(axis=1) - W[base].mean(axis=1)).to_numpy())
    res = RES[k]
    verdict = "costs" if d <= -res and hi < 0 else "gains" if d >= res and lo > 0 else "not resolved"
    rows.append(dict(panel="b", id=arm, label=label, seeds=k, score=W[reads].mean(axis=1).mean(), d=d, lo=lo, hi=hi, res=res,
                     verdict=verdict, **zeros(reads)))
R = pd.DataFrame(rows)
R["zeros"] = R[CLS].sum(axis=1)
R.to_csv(HERE / "data/stats.csv", index=False, float_format="%.4f")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(R.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep=""))
S = R.set_index("id")
for g, arms in B_LAYOUT:
    for a in arms:
        assert S.loc[a, "verdict"] == B_VERDICT[g], f"{a}: verdict {S.loc[a, 'verdict']!r}, drawn under {g!r}"
assert sorted(a for _, arms in B_LAYOUT for a in arms) == sorted(a for a, _, _ in ARMS), "every arm drawn once"
DEV = pd.read_csv(HERE / "data/dev_pairs.csv")

# ---------------------------------------------------------------- figure
PS.apply()
FS, FSS = 6.6, 6.1
INK, MUTED, LIGHT, BAND = "#222222", "#777777", "#D9D9D9", "#EDEDED"
# a resolved difference: mid grey (the earlier #4D4D4D read as black); not-resolved bars stay open
ACC, ACC_DARK, ACC_LIGHT, ACC_BAND, AXIS0 = "#8C8C8C", "#4A4A4A", "#DEDEDE", "#EFEFEF", "#9A9A9A"
MINUS = "−"
FIG_W = 516 / 72.27                             # IEEEtran \textwidth, 43 pc
U = 0.262                                       # score units per inch on every score / difference axis
BAR = 0.080                                     # bar thickness (in), the same in the three panels
# left half: labels | score or difference axis | zero causes (a) or at-fault zeros (c)
XL_LAB, XL_AX, WL_AX, XL_Z = 0.02, 1.41, 1.38, 2.86
# right half
XR_LAB, XR_AX, WR_AX, XR_Z = 3.68, 5.14, 1.25, 6.44
W_Z, ZMAX = 0.50, 110                           # zero-cause bars: 110 scenes on 0.5 in, the same in (a) and (b)
ROW_L = 0.122                                   # row pitch of the left half (in)
TOP, MID, AXIS, LEG, GAP_B = 0.165, 0.275, 0.235, 0.20, 0.055
NA = len(CHAIN)
C_LINES = []                                    # (kind, payload) of panel (c): group headers and rows
for g, grp in DEV.groupby("group", sort=False):
    C_LINES.append(("head", g))
    C_LINES += [("row", r) for _, r in grp.iterrows()]
NC = len(C_LINES)
H = TOP + NA * ROW_L + MID + NC * ROW_L + AXIS
B_LINES = [("ref", None)]
for g, arms in B_LAYOUT:
    B_LINES.append(("head", g))
    B_LINES += [("row", a) for a in arms]
NB = len(B_LINES)
ROW_R = (H - TOP - AXIS - LEG - GAP_B * len(B_LAYOUT)) / NB   # the right half ends level with the left one
fig = plt.figure(figsize=(FIG_W, H))


def axes(x, w, y_top, height, xlim, axis=True):
    """An axes at (x, y_top) inches from the figure's top left; its y data are inches from its own top, increasing downward."""
    ax = fig.add_axes([x / FIG_W, 1 - (y_top + height) / H, w / FIG_W, height / H])
    ax.set_xlim(*xlim)
    ax.set_ylim(height, 0)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=FSS, pad=1.5, length=2)
    if not axis:                                # every value is printed at its bar: no axis
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])
    return ax


def text(x, y, s, **kw):
    fig.text(x / FIG_W, 1 - y / H, s, **({"ha": "left", "va": "center", "fontsize": FS, "color": INK} | kw))


def heads(y, x_lab, x_ax_right, x_z, title, mid, right):
    text(x_lab, y, title, fontweight="bold", va="bottom")
    text(x_ax_right, y, mid, ha="right", va="bottom")
    text(x_z, y, right, va="bottom")


def stacked(ax, y, r):
    left = 0.0
    for c in CLS:
        ax.barh(y, r[c], left=left, height=BAR, color=CLS_COLOR[c], edgecolor="white", linewidth=.4)
        left += r[c]
    n = f"{left:.0f}" if abs(left - round(left)) < 1e-9 else f"{left:.1f}"
    ax.text(left + 2.5, y, n, ha="left", va="center", fontsize=FSS, color=INK)


def diff_row(ax, y, d, lo, hi, solid, band=None, pitch=ROW_L, stored4=False):
    """One difference row: optional resolution band, bar from zero, interval, value in the number column at the axis' right edge."""
    if band is not None:
        ax.add_patch(Rectangle((-band, y - pitch / 2), 2 * band, pitch, facecolor=ACC_BAND, edgecolor="none", zorder=0))
    ax.barh(y, d, height=BAR, color=ACC if solid else "white", edgecolor=ACC if solid else "#A8A8A8", linewidth=.5, zorder=2)
    ax.plot([lo, hi], [y, y], color=ACC_DARK if solid else "#A8A8A8", linewidth=.7, zorder=4, solid_capstyle="butt")
    # stored4: the value is a stored four-decimal number, rounded half up as in the text (the recorded -0.0065 prints -0.007)
    s3 = f"{Decimal(f'{d:.4f}').quantize(Decimal('0.001'), rounding=ROUND_HALF_UP):+}" if stored4 else f"{d:+.3f}"
    ax.text(ax.get_xlim()[1] - .003, y, s3.replace("-", MINUS), ha="right", va="center", fontsize=FSS,
            color=ACC_DARK if solid else MUTED, fontweight="bold" if solid else None)


def diff_ticks(ax, major, minor):
    ax.set_xticks(major)
    ax.set_xticklabels([("0" if t == 0 else f"{t:+.1f}".replace("-", MINUS)) for t in major])
    ax.set_xticks(minor, minor=True)
    ax.tick_params(axis="x", which="minor", length=1.5, width=.4)


# ------------------------------------------------ (a) build-up: light bar up to the previous stage, dark segment for the step
ya = TOP
heads(ya - .035, XL_LAB, XL_AX + WL_AX, XL_Z, "(a) Build-up from the shipped weights (first build)", "Score", "Zero-score scenes")
XA0 = 0.66
axa = axes(XL_AX, WL_AX, ya, NA * ROW_L, (XA0, XA0 + WL_AX * U), axis=False)
aza = axes(XL_Z, W_Z, ya, NA * ROW_L, (0, ZMAX), axis=False)
prev = None
for i, (rid, _, lab) in enumerate(CHAIN):
    r, y = S.loc[rid], (i + .5) * ROW_L
    text(XL_LAB, ya + y, lab, fontweight="bold" if rid == "final" else None)
    if prev is None:
        axa.barh(y, r.score - XA0, left=XA0, height=BAR, color=ACC_LIGHT)
    else:
        lo, hi = min(prev, r.score), max(prev, r.score)
        axa.barh(y, lo - XA0, left=XA0, height=BAR, color=ACC_LIGHT)
        axa.barh(y, hi - lo, left=lo, height=BAR, color=ACC if r.score >= prev else "white", edgecolor=ACC, linewidth=.5,
                 hatch=None if r.score >= prev else "////")
    axa.text(max(r.score, prev or 0) + .006, y, f"{r.score:.3f}", ha="left", va="center", fontsize=FSS, color=INK,
             fontweight="bold" if rid == "final" else None)
    stacked(aza, y, r)
    prev = r.score

# ------------------------------------------------ (c) supervision variants on earlier checkpoints
yc = TOP + NA * ROW_L + MID
heads(yc - .035, XL_LAB, XL_AX + WL_AX, XL_Z, "(c) Supervision variants on earlier checkpoints", r"$\Delta$ score", "At-fault zeros")
XC0 = -0.132
axc = axes(XL_AX, WL_AX, yc, NC * ROW_L, (XC0, XC0 + WL_AX * U))
axc.axvline(0, color=AXIS0, linewidth=.6, zorder=3)
for i, (kind, v) in enumerate(C_LINES):
    y = (i + .5) * ROW_L
    if kind == "head":
        text(XL_LAB, yc + y, v, fontstyle="italic", color=MUTED)
        continue
    marks = ("\\dagger" if v.seeds == 1 else "") + ("\\ddagger" if v.exam == 431 else "") + ("\\S" if v.scorer == "old" else "")
    text(XL_LAB, yc + y, "  " + v.label + (f"$^{{{marks}}}$" if marks else ""))
    diff_row(axc, y, v.d, v.lo, v.hi, solid=bool(v.lo > 0 or v.hi < 0), stored4=True)
    if not np.isnan(v.af_arm):
        text(XL_Z, yc + y, f"{v.af_arm:g} / {v.af_ctrl:g}", fontsize=FSS)
diff_ticks(axc, [-0.1, 0, 0.1], [-0.05, 0.05, 0.15])

# ------------------------------------------------ (b) one change to the final policy
yb = TOP
heads(yb - .035, XR_LAB, XR_AX + WR_AX, XR_Z, "(b) One change to the final policy (second build)", r"$\Delta$ score", "Zero-score scenes")
HB = NB * ROW_R + GAP_B * len(B_LAYOUT)
XB0 = -0.195
axb = axes(XR_AX, WR_AX, yb, HB, (XB0, XB0 + WR_AX * U))
bzb = axes(XR_Z, W_Z, yb, HB, (0, ZMAX))
axb.axvline(0, color=AXIS0, linewidth=.6, zorder=3)
seeds = {a: k for a, k, _ in ARMS}
y = 0.0
for kind, v in B_LINES:
    if kind == "head":
        y += GAP_B
    ym = y + ROW_R / 2
    if kind == "ref":
        r = S.loc["ref"]
        text(XR_LAB, yb + ym, f"Final policy ({r.score:.3f})", fontweight="bold")
        stacked(bzb, ym, r)
    elif kind == "head":
        text(XR_LAB, yb + ym, v, fontstyle="italic", color=MUTED)
    else:
        r = S.loc[v]
        text(XR_LAB, yb + ym, "  " + r.label + ("$^{\\dagger}$" if seeds[v] == 1 else ""))
        diff_row(axb, ym, r.d, r.lo, r.hi, solid=r.verdict != "not resolved", band=r.res, pitch=ROW_R)
        stacked(bzb, ym, r)
    y += ROW_R
diff_ticks(axb, [-0.1, 0], [-0.15, -0.05])
bzb.set_xticks([0, 50, 100])

fig.legend(handles=[Patch(facecolor=CLS_COLOR[c], label=CLS_LABEL[c]) for c in CLS], loc="lower right", bbox_to_anchor=(1.0, 0.0),
           ncol=4, fontsize=FSS, handlelength=.9, handleheight=.7, columnspacing=.9, handletextpad=.35, borderaxespad=.15, frameon=False)
print(PS.save(fig, HERE / "ablation"))
