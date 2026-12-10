#!/bin/sh
# Compile main.tex and report the page count against the 6-page cap.
set -e
cd "$(dirname "$0")"
pdflatex -synctex=1 -interaction=nonstopmode -halt-on-error main.tex >/dev/null
bibtex main >/dev/null
pdflatex -synctex=1 -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -synctex=1 -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pages=$(grep -a "Output written" main.log | sed -E 's/.*\(([0-9]+) page.*/\1/')
warn=$(grep -cE "Citation .* undefined|Reference .* undefined" main.log || true)
echo "main.pdf: $pages page(s) (limit 6), undefined refs/cites: $warn"
[ "$pages" -le 6 ] || { echo "OVER PAGE LIMIT"; exit 1; }
