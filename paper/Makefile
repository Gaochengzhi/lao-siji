# Build the paper: `make` in this folder.
#   Engine: tectonic (XeTeX, tested with 0.17); it runs BibTeX itself and fetches its LaTeX packages on first use.
#   Fonts: TeX Gyre (fetched by tectonic) and Noto Serif SC from fonts/ for the two Chinese glyphs of the title footnote.
#   Output: main.pdf in this folder, logs main.log / main.blg beside it.
TECTONIC ?= tectonic
# Figures / tables: a local venv (.venv, gitignored) built from requirements-frozen.txt by `make venv` (uv, Python 3.11).
PY ?= .venv/bin/python

.PHONY: pdf figs tables venv clean
pdf: main.pdf

main.pdf: main.tex references.bib IEEEtran.cls IEEEtran.bst $(wildcard sections/*.tex) \
		$(wildcard figs/*/*.pdf) $(wildcard tables/*/*.tex) fonts/NotoSerifSC-Regular-GB2312.otf
	@command -v $(TECTONIC) >/dev/null || { echo "tectonic not found: brew install tectonic (the only engine for this paper)"; exit 1; }
	$(TECTONIC) -X compile --keep-logs main.tex
	@! grep -E "LaTeX Warning: (Reference|Citation).*undefined" main.log || { echo "undefined references or citations, see main.log"; exit 1; }

venv:
	uv venv -p 3.11 .venv && uv pip install -p .venv/bin/python -r requirements-frozen.txt

# Regenerate every figure / table from its committed data/ (make.py reads only its own data/).
figs:
	@test -x $(PY) || { echo "no $(PY): run make venv first"; exit 1; }
	for d in figs/*/; do if [ -f $$d/make.py ]; then PYTHONDONTWRITEBYTECODE=1 $(PY) $$d/make.py >/dev/null || exit 1; fi; done
tables:
	@test -x $(PY) || { echo "no $(PY): run make venv first"; exit 1; }
	for d in tables/*/; do if [ -f $$d/make.py ]; then PYTHONDONTWRITEBYTECODE=1 $(PY) $$d/make.py >/dev/null || exit 1; fi; done

clean:
	rm -f main.pdf main.log main.blg main.bbl main.aux main.out
