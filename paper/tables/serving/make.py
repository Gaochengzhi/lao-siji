#!/usr/bin/env python3
"""Serving-layer table of the IV paper (single column, two blocks; user, 2026-11-14: no empty cells): (a) raw plan against the full
serving layer on the three checkpoints of our chain, (b) Lao Siji against py123d_garage under the same serving. 433-scene exam, one read
per cell, our rows seed 0 of the second build. Reads data/chain.csv and data/pair.csv only; writes serving.tex.

    paper/.venv/bin/python paper/tables/serving/make.py

Sources: the serving-ablation reads, the ablation reads, the shipped-openpilot read and the PAI reads of each model.
"""
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
A = pd.read_csv(HERE / "data/chain.csv")
B = pd.read_csv(HERE / "data/pair.csv")


def f3(v):
    return str(Decimal(repr(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def sg(v):
    return ("+" if v >= 0 else "-") + f3(abs(v))


def diff(r):
    return rf"${sg(r.d)}$\,{{\scriptsize$[{sg(r.lo)}, {sg(r.hi)}]$}}"       # interval in small type: room for the stage names


L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
     r"(a) Policy & Raw plan & Full layer & Full $-$ raw \\", r"\midrule"]
for _, r in A.iterrows():
    L.append(" & ".join([r.label, f3(r.raw), f3(r.full), diff(r)]) + r" \\")
L += [r"\midrule", r"(b) Serving & Lao Siji & py123d\_garage & Difference \\", r"\midrule"]
for _, r in B.iterrows():
    g = "n/a" if pd.isna(r.garage) else f3(r.garage) + (r"$^{\circ}$" if r.note == "client" else "")
    L.append(" & ".join([r.label, f3(r.ours), g, "--" if pd.isna(r.d) else diff(r)]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
(HERE / "serving.tex").write_text("\n".join(L) + "\n")
print("\n".join(L))
