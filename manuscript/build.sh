#!/bin/bash
# Compile one manuscript document with latexmk (pdflatex + bibtex).
#
# Usage:   manuscript/build.sh [main|supplementary]     (default main; runs from any directory)
#          Also run by `make manuscript` and pipeline phase 11.
# Reads:   manuscript/<doc>.tex, refs.bib, figures/, tables/, joc_prep/.
# Writes:  manuscript/<doc>.pdf, <doc>.build.log and the LaTeX auxiliary files.
#          Prints OK with the PDF size and warning count, or FAILED with the
#          first errors and exit status 1.
set -euo pipefail
cd "$(dirname "$0")"
DOC=${1:-main}
if latexmk -pdf -interaction=nonstopmode -halt-on-error "$DOC.tex" > "$DOC.build.log" 2>&1; then
  echo "OK $DOC.pdf $(stat -c%s "$DOC.pdf") bytes, $(grep -c Warning "$DOC.log" || true) warnings"
else
  echo "FAILED $DOC (see manuscript/$DOC.build.log)"
  grep -n '^!' "$DOC.log" | head -20 || true
  exit 1
fi
