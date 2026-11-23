#!/usr/bin/env python3
"""Capability figure of the IV paper (Sec. IV-C, one column): where the closed-loop training chain closed the gap of its start and where it
did not, by what the exam scene asks of the driver. Reads data/ only.

    paper/.venv/bin/python paper/figs/capability/make.py
        -> data/stats.csv, data/front.csv, data/quoted.csv, data/hugsim_stats.csv, data/odyssey_stats.csv (all printed too),
           capability.pdf / .png (candidate 1), front.pdf / .png (candidate 2)

Start = offline post-training on human logs of the second build under the full serving layer (F-t0, one read);
final = the final policy of the same build, seeds 0-2 (per scene the mean over seeds; zero counts and rates: mean per seed). The first
build (start t0, final f0..f2) is the check: columns *_1st of data/stats.csv and data/front.csv, column "first" of data/quoted.csv. Differences are
paired by scene, 95 % percentile interval from a scene bootstrap, 10 000 draws, a fresh numpy default_rng(0) per interval (as
figs/ablation/make.py).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import plot_style as PS  # noqa: E402

N_BOOT = 10_000
S = pd.read_csv(HERE / "data/scenes.csv").set_index("scene")
assert len(S) == 433
F3, R3 = ["f0", "f1", "f2"], ["r0", "r1", "r2"]

CLASS = {"AF-front": "front", "offroad": "offroad", "route-turn": "route", "overshoot": "route", "side": "other", "zero-other": "other"}
CLS = ["front", "offroad", "route", "other"]
CLS_LABEL = {"front": "front collision", "offroad": "off-road", "route": "route exit", "other": "other"}
CLS_COLOR = {"front": PS.PALETTE["vermillion"], "offroad": PS.PALETTE["orange"], "route": PS.PALETTE["blue"], "other": "#999999"}

STRATA = {"turn_left": "Left turn or U-turn", "turn_right": "Right turn", "lane_change": "Lane change",
          "launch_line": "Start at a stop line", "launch_queue": "Start behind a queue", "stop": "Stop and hold",
          "highway": "Highway cruising", "cruise": "Urban lane following"}
OVERLAP = {"crossing": "Crossing traffic", "cut_in": "Cut-in ahead", "pedestrian": "Pedestrians near the path"}
SMALL_N = 30


def boot(d):
    idx = np.random.default_rng(0).integers(0, len(d), (N_BOOT, len(d)))
    b = d[idx].mean(1)
    return d.mean(), np.quantile(b, .025), np.quantile(b, .975)


def mean_of(reads, what="score"):
    return S[[f"{what}_{r}" for r in reads]].mean(axis=1)


def zeros(ix, reads):
    """Mean count per read of zero-score scenes in ix, by drawn class."""
    c = pd.concat([S.loc[ix, f"cls_{r}"][S.loc[ix, f"zero_{r}"] == 1] for r in reads])
    assert not set(c) - set(CLASS), set(c) - set(CLASS)
    v = c.map(CLASS).value_counts()
    return {k: v.get(k, 0) / len(reads) for k in CLS}


def partial(ix, reads):
    """Mean per read of the score lost in scenes of ix that did not score zero (1 - score summed over them)."""
    return sum((1 - S.loc[ix, f"score_{r}"])[S.loc[ix, f"zero_{r}"] == 0].sum() for r in reads) / len(reads)


START, FIN = "F-t0", R3                     # drawn: second build
START_1ST, FIN_1ST = "t0", F3               # check columns (*_1st): first build


def stats():
    t0, fin, t1, f1 = S[f"score_{START}"], mean_of(FIN), S[f"score_{START_1ST}"], mean_of(FIN_1ST)
    z0, zf, z01, zf1 = S[f"zero_{START}"], mean_of(FIN, "zero"), S[f"zero_{START_1ST}"], mean_of(FIN_1ST, "zero")
    groups = [(k, "stratum", S.index[S.stratum == k]) for k in STRATA] + [("all", "all", S.index)]
    groups += [(k, "overlap", S.index[S[k]]) for k in OVERLAP]
    rows = []
    for k, kind, ix in groups:
        d, lo, hi = boot((fin[ix] - t0[ix]).to_numpy())
        d1, lo1, hi1 = boot((f1[ix] - t1[ix]).to_numpy())
        dz, lz, hz = boot((zf[ix] - z0[ix]).to_numpy())
        rows.append(dict(key=k, kind=kind, label=STRATA.get(k) or OVERLAP.get(k) or "All exam scenes", n=len(ix),
                         start=t0[ix].mean(), final=fin[ix].mean(), d=d, lo=lo, hi=hi, resolved=bool(lo > 0 or hi < 0),
                         start_1st=t1[ix].mean(), final_1st=f1[ix].mean(), d_1st=d1, lo_1st=lo1, hi_1st=hi1,
                         resolved_1st=bool(lo1 > 0 or hi1 < 0),
                         zrate_start=z0[ix].mean(), zrate_final=zf[ix].mean(), dz=dz, lo_z=lz, hi_z=hz,
                         zrate_start_1st=z01[ix].mean(), zrate_final_1st=zf1[ix].mean(),
                         lost_final=(1 - fin[ix]).sum(), lost_final_1st=(1 - f1[ix]).sum(),
                         **{f"z0_{c}": v for c, v in zeros(ix, [START]).items()},
                         **{f"zf_{c}": v for c, v in zeros(ix, FIN).items()},
                         **{f"z0_{c}_1st": v for c, v in zeros(ix, [START_1ST]).items()},
                         **{f"zf_{c}_1st": v for c, v in zeros(ix, FIN_1ST).items()},
                         p0_partial=partial(ix, [START]), pf_partial=partial(ix, FIN),
                         p0_partial_1st=partial(ix, [START_1ST]), pf_partial_1st=partial(ix, FIN_1ST)))
    R = pd.DataFrame(rows)
    st = R.kind == "stratum"
    R["lost_share"] = R.lost_final / R.loc[st, "lost_final"].sum()
    R["lost_share_1st"] = R.lost_final_1st / R.loc[st, "lost_final_1st"].sum()
    R.to_csv(HERE / "data/stats.csv", index=False, float_format="%.4f")
    return R


def front():
    """At-fault front collisions per stratum: start and final (mean per seed) of the second build, drawn, and of the first build (check);
    the contacted actor of the second build's final (the only final reads with rollouts kept; data/front_partners.csv)."""
    P = pd.read_csv(HERE / "data/front_partners.csv")
    P["stratum"] = P.scene.map(S.stratum)
    rows = []
    for k in list(STRATA) + ["all"]:
        ix = S.index if k == "all" else S.index[S.stratum == k]
        p = P[P.scene.isin(ix)]
        r = dict(key=k, n=len(ix), start=int((S.loc[ix, f"cls_{START}"] == "AF-front").sum()),
                 final=sum((S.loc[ix, f"cls_{x}"] == "AF-front").sum() for x in FIN) / 3,
                 start_1st=int((S.loc[ix, f"cls_{START_1ST}"] == "AF-front").sum()),
                 final_1st=sum((S.loc[ix, f"cls_{x}"] == "AF-front").sum() for x in FIN_1ST) / 3)
        assert abs(len(p) / 3 - r["final"]) < 1e-9, f"{k}: partner table and final reads disagree"
        for m in ("crossing", "oncoming", "same-way", "static"):
            r[f"hit_{m}"] = (p.partner_motion == m).sum() / 3
        for a in ("automobile", "bus", "person", "rider"):
            r[f"hit_{a}"] = (p.partner == a).sum() / 3
        rows.append(r)
    Fr = pd.DataFrame(rows)
    Fr.to_csv(HERE / "data/front.csv", index=False, float_format="%.3f")
    return Fr, P


def quoted(R, Fr, P):
    """The numbers Sec. IV-C quotes, for the drawn build (second) and the check (first): data/quoted.csv (item, second, first)."""
    out = []

    def put(item, f):
        out.append(dict(item=item, second=f(START, FIN, ""), first=f(START_1ST, FIN_1ST, "_1st")))

    Ri = R.set_index("key")
    for k in ("turn_left", "turn_right", "lane_change", "launch_line", "crossing", "all"):
        put(f"{k}: gain [95 % CI]", lambda s, f, x, k=k: f"{Ri.loc[k, 'd' + x]:+.3f} [{Ri.loc[k, 'lo' + x]:+.3f}, {Ri.loc[k, 'hi' + x]:+.3f}]")
        put(f"{k}: start -> final", lambda s, f, x, k=k: f"{Ri.loc[k, 'start' + x]:.3f} -> {Ri.loc[k, 'final' + x]:.3f}")
    for k in ("cruise", "highway", "stop"):
        put(f"{k}: final", lambda s, f, x, k=k: f"{Ri.loc[k, 'final' + x]:.3f}")
    st = R[R.kind == "stratum"]
    put("lowest stratum at the end", lambda s, f, x: f"{st.loc[st['final' + x].idxmin(), 'key']} {st['final' + x].min():.3f}")
    put("largest gain", lambda s, f, x: ", ".join(st.sort_values("d" + x, ascending=False).key.head(2)))
    turn = S.index[S.stratum.isin(["turn_left", "turn_right"])]
    route, off = ["route-turn", "overshoot"], ["offroad"]

    def per_seed(s, f, cls, ix=turn):
        return f"{int(S.loc[ix, f'cls_{s}'].isin(cls).sum())} -> " + " / ".join(str(int(S.loc[ix, f'cls_{r}'].isin(cls).sum())) for r in f)

    put(f"turns ({len(turn)}): route-exit zeros start -> final per seed", lambda s, f, x: per_seed(s, f, route))
    put(f"turns ({len(turn)}): off-road zeros start -> final per seed", lambda s, f, x: per_seed(s, f, off))

    def fixed(s, f, x):
        left = S.loc[turn, f"cls_{s}"].isin(route + off)
        allpos = pd.concat([S.loc[turn, f"score_{r}"] > 0 for r in f], axis=1).all(axis=1)
        return f"{int((left & allpos).sum())} of {int(left.sum())}"

    put("turns: start leaves route or road, final > 0 in all seeds", fixed)
    put("turns: share of the final lost score", lambda s, f, x: f"{(1 - mean_of(f)[turn]).sum() / (1 - mean_of(f)).sum():.3f}")
    put("final zeros per seed, turns / all",
        lambda s, f, x: " / ".join(str(int(S.loc[turn, f"zero_{r}"].sum())) for r in f) + " ; "
        + " / ".join(str(int(S[f"zero_{r}"].sum())) for r in f))
    put("at-fault front, start -> final per seed (all scenes)", lambda s, f, x: per_seed(s, f, ["AF-front"], S.index))

    def turnover(s, f, x):
        a0 = S[f"cls_{s}"] == "AF-front"
        eps = pd.concat([S.loc[S[f"cls_{r}"] == "AF-front", [f"cls_{s}", f"score_{s}"]] for r in f])
        return (f"{len(eps)} final episodes: start front {int((eps[f'cls_{s}'] == 'AF-front').sum())}, start route or road "
                f"{int(eps[f'cls_{s}'].isin(route + off).sum())}, start full score {int((eps[f'score_{s}'] == 1).sum())}; "
                f"{int(a0.sum()) * len(f)} start episodes (x seeds), full score at the end "
                f"{int(sum((S.loc[a0, f'score_{r}'] == 1).sum() for r in f))}")

    put("front-collision turnover", turnover)
    P2 = P.assign(stratum=P.scene.map(S.stratum))
    lt, rt, ls = P2[P2.stratum == "turn_left"], P2[P2.stratum == "turn_right"], P2[P2.stratum.isin(["launch_line", "stop"])]
    lag = P2.lag_event.dropna()
    partners = (f"{len(P2)} episodes; left crossing or oncoming {int(lt.partner_motion.isin(['crossing', 'oncoming']).sum())} of {len(lt)}; "
                f"start at a line and stop crossing {int((ls.partner_motion == 'crossing').sum())} of {len(ls)}; right standing "
                f"{int((rt.partner_motion == 'static').sum())} of {len(rt)}; ahead of the human {int((lag < 0).sum())} of {len(lag)}, "
                f"median {-lag.median():.1f} s ahead")
    out.append(dict(item="front partners (second build final only)", second=partners, first=""))
    Q = pd.DataFrame(out)
    Q.to_csv(HERE / "data/quoted.csv", index=False)
    return Q


def hugsim():
    H = pd.read_csv(HERE / "data/hugsim.csv")
    crash = set(H[(H.model == "ours") & (H.end == "crash")].scenario)
    o = H[(H.model == "ours") & ~H.scenario.isin(crash)]
    full = o.groupby("scenario").seed.nunique()
    o = o[o.scenario.isin(full.index[full == 3])]
    num = ["hdscore", "rc", "nc", "dac", "ttc"]
    om = o.groupby("scenario").agg(dict(dataset="first", tier="first", route_class="first", **{c: "mean" for c in num})).reset_index()
    tables = {"ours": om, "wa_jepa": H[H.model == "wa_jepa"], "garage": H[H.model == "garage"]}
    W = pd.Series({"easy": 80, "medium": 157, "hard": 96, "extreme": 103})
    rows = []
    for m, df in tables.items():
        t = df.groupby(["tier", "dataset"])[num].mean().groupby(level=0).mean()
        rows.append(dict(model=m, cut="overall", value="all", n=len(df), **(t.mul(W, axis=0).sum() / W.sum()).to_dict()))
        for col in ("dataset", "route_class"):
            for v, g in df.groupby(col):
                rows.append(dict(model=m, cut=col, value=v, n=len(g), **g[num].mean().to_dict()))
        ends = H[H.model == m] if m != "ours" else o
        for v, g in ends.groupby("dataset"):
            vc = g.end.value_counts(normalize=True)
            rows.append(dict(model=m, cut="end_share", value=v, n=len(g), **{f"end_{e}": vc.get(e, 0.0) for e in
                                                                              ("complete", "fg_collision", "bg_collision", "off_route", "max_steps")}))
        vc = ends.end.value_counts(normalize=True)
        rows.append(dict(model=m, cut="end_share", value="all", n=len(ends), **{f"end_{e}": vc.get(e, 0.0) for e in
                                                                             ("complete", "fg_collision", "bg_collision", "off_route", "max_steps")}))
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "data/hugsim_stats.csv", index=False, float_format="%.4f")
    return R, len(crash)


def odyssey():
    O = pd.read_csv(HERE / "data/odyssey.csv")
    comp = ["RouteDS", "RC", "P_SD", "P_col", "P_off", "P_TL", "P_PLC", "collision_count", "tl_violation_count"]
    W = O.pivot(index="scene", columns="model", values=comp)
    rows = []
    for c in comp:
        r = dict(component=c, **{m: W[c][m].mean() for m in ("ours", "garage", "wa_jepa")})
        for m in ("garage", "wa_jepa"):
            r[f"d_{m}"], r[f"lo_{m}"], r[f"hi_{m}"] = boot((W[c]["ours"] - W[c][m]).to_numpy())
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "data/odyssey_stats.csv", index=False, float_format="%.4f")
    return R


# ---------------------------------------------------------------- figures
PS.apply()
FS, FSS = 6.6, 6.0
INK, MUTED, LIGHT = "#222222", "#777777", "#CFCFCF"
FIG_W = 3.49


def fig_capability(R):
    """Candidate 1: score lost per capability (scene equivalents, sum of 1 - score), start (faded, upper bar) against the final policy
    (solid, lower bar, mean per seed), split by what ended the zero-score scenes plus the score lost in scenes that did not score zero.
    Right: the gain in mean score, bold when its paired 95 % interval excludes zero. All 433 scenes printed as the last line."""
    st = R[R.kind == "stratum"].copy()
    ov = R[R.kind == "overlap"].copy()
    al = R[R.kind == "all"].iloc[0]
    for b in (st, ov):
        b["lf"] = sum(b["zf_" + c] for c in CLS) + b.pf_partial
    st, ov = st.sort_values("lf", ascending=False), ov.sort_values("lf", ascending=False)
    blocks = [(None, st), ("Interaction present (overlaps the rows above)", ov)]
    ROW, TOP, GAP, BOT = 0.215, 0.20, 0.17, 0.60
    nrows = sum(len(b) for _, b in blocks)
    H = TOP + nrows * ROW + GAP + BOT
    fig = plt.figure(figsize=(FIG_W, H))
    X_LAB, X_B, W_B, X_D = 0.02, 1.36, 1.68, 3.32
    XMAX = 26
    seg = CLS + ["partial"]
    col = dict(CLS_COLOR, partial="#DDDDDD")

    def yfig(y):
        return 1 - y / H

    for x, t, ha in [(X_LAB, "Scene asks for (n)", "left"), (X_B + W_B / 2, "Score lost (scenes)", "center"),
                     (X_D, r"$\Delta$ score", "center")]:
        fig.text(x / FIG_W, yfig(TOP * .5), t, ha=ha, va="center", fontsize=FS, color=INK)
    y = TOP
    axes = []
    for bi, (head, b) in enumerate(blocks):
        if bi > 0:
            y += GAP
            fig.text(X_LAB / FIG_W, yfig(y - GAP * .4), head, ha="left", va="center", fontsize=FSS, color=MUTED, style="italic")
        n = len(b)
        ax = fig.add_axes([X_B / FIG_W, yfig(y + n * ROW), W_B / FIG_W, n * ROW / H])
        ax.set_xlim(0, XMAX)
        ax.set_ylim(n - .5, -.5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=FSS, pad=1.5, length=2)
        ax.grid(axis="y", visible=False)
        for xv in (5, 10, 15, 20, 25):
            ax.axvline(xv, color="#BBBBBB", lw=.4, alpha=.5, zorder=0)
        if bi < len(blocks) - 1:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", length=0, labelbottom=False)
        axes.append(ax)
        for i, (_, r) in enumerate(b.iterrows()):
            mark = r"$^\dagger$" if r.n < SMALL_N else ""
            fig.text(X_LAB / FIG_W, yfig(y + (i + .5) * ROW), f"{r.label} ({r.n}){mark}", ha="left", va="center", fontsize=FS, color=INK)
            for off, pre, pp, alpha in ((-.2, "z0_", "p0_", .38), (.2, "zf_", "pf_", 1.0)):
                left = 0.0
                for c in seg:
                    v = r[pp + c] if c == "partial" else r[pre + c]
                    if v > 0 and c == "partial":
                        ax.barh(i + off, v, left=left, height=.36, color="white", hatch="//////", edgecolor="#AAAAAA", alpha=alpha,
                                linewidth=.3)
                    elif v > 0:
                        ax.barh(i + off, v, left=left, height=.36, color=col[c], alpha=alpha, edgecolor="white", linewidth=.3)
                    left += v
                ax.text(left + .9, i + off, f"{left:.1f}" if alpha == 1 else f"{left:.0f}", ha="left", va="center", fontsize=5.2,
                        color=MUTED if alpha < 1 else INK)
            fig.text(X_D / FIG_W, yfig(y + (i + .5) * ROW), f"{r.d:+.2f}", ha="center", va="center", fontsize=FSS,
                     color=INK if r.resolved else MUTED, weight="bold" if r.resolved else "normal")
        y += n * ROW
    axes[-1].set_xticks([0, 5, 10, 15, 20, 25])
    l0 = sum(al["z0_" + c] for c in CLS) + al.p0_partial
    lf = sum(al["zf_" + c] for c in CLS) + al.pf_partial
    yl = y + 0.25
    fig.text(X_LAB / FIG_W, yfig(yl), f"All exam scenes ({al.n}): lost {l0:.0f} \u2192 {lf:.1f}, of which zero-score "
             f"{sum(al['z0_' + c] for c in CLS):.0f} \u2192 {sum(al['zf_' + c] for c in CLS):.1f}", ha="left", va="center",
             fontsize=FSS, color=INK)
    fig.text(X_D / FIG_W, yfig(yl), f"{al.d:+.2f}", ha="center", va="center", fontsize=FSS, color=INK, weight="bold")
    yl = H - 0.15
    fig.text(X_LAB / FIG_W, yfig(yl), "Upper bar faded: offline post-training; lower bar solid: final policy (per seed)", ha="left",
             va="center", fontsize=5.6, color=MUTED)
    yl = H - 0.05
    x = X_LAB
    for c, w in zip(seg, (.70, .50, .55, .38, .8)):
        kw = dict(facecolor="white", hatch="//////", edgecolor="#AAAAAA", linewidth=.3) if c == "partial" else dict(color=col[c])
        fig.patches.append(plt.Rectangle((x / FIG_W, 1 - (yl + .035) / H), .07 / FIG_W, .07 / H, transform=fig.transFigure, **kw))
        fig.text((x + .09) / FIG_W, yfig(yl), CLS_LABEL.get(c, "partial score"), ha="left", va="center", fontsize=5.6, color=INK)
        x += w
    PS.save(fig, HERE / "capability")
    plt.close(fig)


def fig_front(Fr):
    """Candidate 2: where the at-fault front collisions sit, second build. Bars: final policy (mean per seed) by the motion of the vehicle
    or person hit; open marker: the start (one read); filled marker: the final policy (mean per seed, the bar's end)."""
    f = Fr[Fr.key != "all"].copy()
    f["lab"] = f.key.map(STRATA) + " (" + f.n.astype(str) + ")"
    f = f.sort_values("final", ascending=True)
    MOT = [("crossing", "hit: crossing", PS.PALETTE["blue"]), ("oncoming", "oncoming", PS.PALETTE["sky_blue"]),
           ("same-way", "same direction", PS.PALETTE["orange"]), ("static", "standing", "#555555")]
    fig, ax = plt.subplots(figsize=(FIG_W, 2.25))
    fig.subplots_adjust(left=.36, right=.97, top=.98, bottom=.33)
    yy = np.arange(len(f))
    left = np.zeros(len(f))
    for m, lab, col in MOT:
        v = f[f"hit_{m}"].to_numpy()
        ax.barh(yy, v, left=left, height=.58, color=col, edgecolor="white", linewidth=.4, label=lab)
        left += v
    ax.plot(f.start, yy, "o", ms=3.8, mfc="white", mec=INK, mew=.8, label="Offline post-training", zorder=5)
    ax.plot(f.final, yy, "D", ms=2.8, mfc=INK, mec="white", mew=.3, label="Final policy", zorder=6)
    ax.set_yticks(yy, f.lab, fontsize=FS)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("At-fault front collisions (scenes per seed)", fontsize=FS)
    ax.tick_params(axis="x", labelsize=FSS)
    ax.legend(loc="upper center", bbox_to_anchor=(.30, -.27), ncol=3, fontsize=5.6, handlelength=1.2, columnspacing=.8,
              handletextpad=.4, frameon=False)
    PS.save(fig, HERE / "front")
    plt.close(fig)


if __name__ == "__main__":
    R = stats()
    Fr, P = front()
    Q = quoted(R, Fr, P)
    Hs, ncrash = hugsim()
    Os = odyssey()
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        print(R.drop(columns=[c for c in R if c.startswith(("z0_", "zf_"))]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(R[["key"] + [c for c in R if c.startswith(("z0_", "zf_"))]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(Fr.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(Q.to_string(index=False))
        print(pd.crosstab(P.stratum, P.partner_motion, margins=True))
        print(f"HUGSIM: ours drops {ncrash} scenario(s) with a crashed episode")
        print(Hs.to_string(index=False, float_format=lambda v: f"{v:.3f}", na_rep=""))
        print(Os.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    fig_capability(R)
    fig_front(Fr)
