#!/usr/bin/env python3
"""Compare two scored reads scene by scene: python scripts/eval/compare.py a.csv b.csv

Mean of a - b over the scenes both scored with a bootstrap 95 % CI over scenes, and the zeros both ways.
"""
import sys

import numpy as np
import pandas as pd

A, B = (pd.read_csv(f).set_index("scene") for f in sys.argv[1:3])
both = A.index.intersection(B.index)
a, b = A.loc[both], B.loc[both]
d = (a.score - b.score).to_numpy()
means = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
lo, hi = np.quantile(means, [0.025, 0.975])
print(f"{len(both)} common scenes ({len(A)} in a, {len(B)} in b)")
print(f"mean a {a.score.mean():.4f}, b {b.score.mean():.4f}, a - b {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
print(f"zeros a {a.zero.sum()}, b {b.zero.sum()}; a only {int(((a.zero == 1) & (b.zero == 0)).sum())}, b only {int(((b.zero == 1) & (a.zero == 0)).sum())}")
print(f"at-fault zeros a {a.at_fault.sum()}, b {b.at_fault.sum()}")
