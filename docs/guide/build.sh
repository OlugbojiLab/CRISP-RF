#!/bin/bash
# Build docs/CRISP-RF_user_guide.pdf. Needs the crisprf package and a full TeX Live
# (XeLaTeX, tcolorbox, TeX Gyre fonts). Set XELATEX or PYTHON to use another program.
# The figures are redrawn only with: bash docs/guide/build.sh figures
set -euo pipefail
cd "$(dirname "$0")"
XELATEX=${XELATEX:-xelatex}
PYTHON=${PYTHON:-python}
if [ "${1:-}" = figures ]; then "$PYTHON" make_figures.py; "$PYTHON" make_data_figures.py; fi
"$PYTHON" make_tables.py
for _ in 1 2 3; do
  "$XELATEX" -interaction=nonstopmode -halt-on-error crisprf_guide.tex > build.log || { tail -30 build.log; exit 1; }
done
mv crisprf_guide.pdf ../CRISP-RF_user_guide.pdf
grep -E 'Overfull|undefined|Missing character' build.log || true
rm -f crisprf_guide.aux crisprf_guide.log crisprf_guide.out crisprf_guide.toc build.log
