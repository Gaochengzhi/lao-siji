# Paper source

LaTeX source of "Lao Siji: Adapting openpilot to Closed-Loop End-to-End Driving in Neural Reconstruction",
[arXiv:2611.19922](https://arxiv.org/abs/2611.19922), submitted to IEEE IV 2027. The challenge technical report that
came before it is in [../report](../report).

## Build

```bash
make            # main.pdf in this folder; needs tectonic (XeTeX, tested with 0.17)
make venv       # once: .venv from requirements-frozen.txt (uv, Python 3.11)
make figs       # redraw every figure from its data/
make tables     # rewrite every table from its data/
```

`main.tex` has `\anonymousfalse` (the version with authors, as on arXiv); `\anonymoustrue` gives the double-blind
submission. The title footnote takes its two Chinese glyphs from `fonts/` (Noto Serif SC, GB2312 subset, SIL Open Font
Licence in `fonts/OFL.txt`).

## Layout

| path | what |
|:--|:--|
| `main.tex`, `sections/*.tex`, `references.bib` | the text |
| `IEEEtran.cls`, `IEEEtran.bst` | IEEE conference template V1.8b (CTAN) |
| `figs/<name>/`, `tables/<name>/` | one folder per figure or table: `make.py` reads only `data/` and writes its output beside itself |
| `figs/common/plot_style.py` | shared figure style |

The output PDFs and `.tex` tables are committed so the paper builds without Python. The `data/` folders hold the
per-scene scores and figure inputs as read from the stored closed-loop runs; the runs themselves (rollouts, logs,
checkpoints) are not shipped.
