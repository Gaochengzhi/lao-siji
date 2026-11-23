#!/usr/bin/env python3
"""Main comparison table of the IV paper (double column): every model on the three closed-loop boards and NAVSIM, with the main
sub-scores. Reads data/main.csv only; writes main.tex. Best value of a column bold, second best boxed (user, 2026-11-13: an underline is hard to see);
the shipped openpilot row is not ranked (the starting point of our row; its NC / TTC are high because it rarely moves on).

    paper/.venv/bin/python paper/tables/main/make.py

Sources of data/main.csv: AlpaSim PAI 433 reads of each model;
HUGSIM P436 the model pages' scenario tables under the benchmark's aggregation rule (lawanle/hugsim/repro.py); Odyssey nr
Odyssey board sheets; NAVSIM navtest reads. Our policy:
release final, mean of three seeds on every board.
"""
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "data/main.csv")
# column -> (header, decimals, higher is better). ody_sdc and the Str. / Turn columns (pai_str, pai_turn, hug_turn, ody_str, ody_turn; in
# the table for a few hours on 2026-11-14) stay in data/main.csv but are not printed: SDC was never used in the text and the reviews
# found it undefined; the lateral argument is made by tables/cause on failure causes instead (user, 2026-11-14).
COLS = {"pai_score": (r"Score\,$\uparrow$", 3, True), "pai_zeros": (r"Zeros\,$\downarrow$", 0, False), "pai_af": (r"At-fault\,$\downarrow$", 0, False),
        "hug_nc": (r"NC\,$\uparrow$", 3, True), "hug_dac": (r"DAC\,$\uparrow$", 3, True), "hug_ttc": (r"TTC\,$\uparrow$", 3, True),
        "hug_rc": (r"Rc\,$\uparrow$", 3, True), "hug_hd": (r"HD-Score\,$\uparrow$", 3, True),
        "ody_routeds": (r"RouteDS\,$\uparrow$", 1, True),
        "nav_pdms": (r"PDMS\,$\uparrow$", 1, True), "nav_epdms": (r"EPDMS\,$\uparrow$", 1, True)}
GROUPS = [("AlpaSim PAI-AV", 3), ("HUGSIM", 5), ("Odyssey", 1), ("NAVSIM", 2)]


def cell(c, v, rank):
    if pd.isna(v):
        return "--"
    nd = COLS[c][1]
    if not nd and abs(v - round(v)) > 1e-9:                                # three-seed means of counts keep one decimal
        nd = 1
    s = str(Decimal(repr(v)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))  # 88.55 -> 88.6, not the float's 88.5
    return rf"\textbf{{{s}}}" if rank == 0 else rf"\fbox{{{s}}}" if rank == 1 else s


rank = {}
for c, (_, nd, up) in COLS.items():
    v = D.loc[D.model != "openpilot", c].dropna().round(nd if nd else 1)   # the shipped model is the starting point, not ranked
    order = sorted(v.unique(), reverse=up)
    rank[c] = {i: (0 if x == order[0] else 1 if len(order) > 1 and x == order[1] else 2) for i, x in v.items()}

L = [r"\begin{tabular}{@{}l" + "".join(" " + "r" * n for _, n in GROUPS) + r"@{}}", r"\toprule",
     " & ".join(["Model"] + [rf"\multicolumn{{{n}}}{{c}}{{{g}}}" for g, n in GROUPS]) + r" \\"]
a = 2
cm = []
for _, n in GROUPS:
    cm.append(rf"\cmidrule(lr){{{a}-{a + n - 1}}}")
    a += n
L += ["".join(cm), " & ".join([""] + [h for h, _, _ in COLS.values()]) + r" \\", r"\midrule"]
for i, r in D.iterrows():
    if r.model in ("garage",):
        L.append(r"\midrule")
    L.append(" & ".join([r.label] + [cell(c, r[c], rank[c].get(i, 2)) for c in COLS]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
(HERE / "main.tex").write_text("\n".join(L) + "\n")
print("\n".join(L))
