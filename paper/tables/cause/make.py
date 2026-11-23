#!/usr/bin/env python3
"""Failure-cause table of the IV paper (single column): zero-score scenes of every model on the 433-scene AlpaSim exam, split into
lateral (leaving the road, leaving the route), longitudinal (at-fault front collision) and other; every cell is a whole number of scenes with its share of the row's zeros in percent (user, 2026-11-14: absolute
and relative, no decimals; three-seed means are rounded). Reads data/cause.csv only; writes cause.tex. The argument it carries (user, 2026-11-14): before closed-loop training lateral failures dominate, which is why the
closed-loop supervision is lateral only.

    paper/.venv/bin/python paper/tables/cause/make.py

Classes as in figs/ablation (lao-siji docs/eval.md): lateral = offroad + route exit (route-turn + overshoot); longitudinal = AF-front;
other = side + zero-other. Sources per row: data/cause.csv column `source`.
"""
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "data/cause.csv")
D["lateral"] = D.offroad + D.route
assert ((D.lateral + D.front + D.other - D.zeros).abs() < 0.11).all(), "classes must add up to the zeros"   # 0.1: rounded seed means


def whole(v):
    return str(Decimal(repr(float(v))).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def cell(v, zeros):
    """count as a whole number (three-seed means rounded) and its share of the row's zeros in percent, from the unrounded values"""
    return rf"{whole(v)}\,{{\scriptsize({whole(100 * v / zeros)}\%)}}"


L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
     r"Model & Lateral & Longitudinal & Other & Zeros \\", r"\midrule",
     r"\multicolumn{5}{@{}l}{\emph{Not trained in closed loop}} \\"]
for g, head in (("zs", None), ("cl", r"\multicolumn{5}{@{}l}{\emph{Post-trained in closed loop}} \\")):
    if head:
        L += [r"\midrule", head]
    for _, r in D[D.group == g].iterrows():
        L.append(" & ".join([r.label] + [cell(v, r.zeros) for v in (r.lateral, r.front, r.other)] + [whole(r.zeros)]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
(HERE / "cause.tex").write_text("\n".join(L) + "\n")
print("\n".join(L))
print((D.lateral / D.front).round(2).tolist())
