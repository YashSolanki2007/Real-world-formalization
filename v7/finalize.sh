#!/usr/bin/env bash
set -euo pipefail
out="${1:-results/active_blueprint_manipulation_v7}"
export PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export V52_BUILD="$PWD/$out/.runtime"
export MPLCONFIGDIR="$PWD/$out/.runtime/mpl"
mkdir -p "$out/.runtime"
python3 -B -m v7.evaluate --out "$out" --split test --label full --cases 24 --capture --no-references
python3 -B -m v7.diagnose --out "$out"
python3 -B -m v7.causal --out "$out" --resume
python3 -B -m v7.report --out "$out"
pandoc "$out/REPORT.md" --standalone -V maxwidth=73em --metadata pagetitle="V7 Environmental and procedural formalization" -o "$out/REPORT.html"
python3 -B -m v6.archive "$out" --v7
python3 -B -m v7.verify --out "$out"
