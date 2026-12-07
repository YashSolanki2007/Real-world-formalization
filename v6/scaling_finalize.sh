#!/usr/bin/env bash
set -euo pipefail
out="${1:-results/active_blueprint_manipulation_v6_1_scaling}"
export PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/$out/.runtime/mpl"
export V52_BUILD="$PWD/$out/.runtime"
mkdir -p "$out/.runtime"

python3 -B -m v6.evaluate --out "$out" --split test --label full --cases 24 --no-references --capture
if compgen -G "$out/continuation/checkpoints/*.pt" > /dev/null; then
    python3 -B -m v6.evaluate --out "$out/continuation" --split test --label full --cases 24 --no-references
fi
python3 -B -m v6.scaling --out "$out"
pandoc "$out/REPORT.md" --standalone -V maxwidth=68em --metadata pagetitle="V6.1 Targeted capacity scaling" -o "$out/REPORT.html"
python3 -B -m v6.archive "$out" --scaling
python3 -B -m v6.verify "$out" --scaling
