#!/usr/bin/env bash
set -euo pipefail
b="${1:-results/active_blueprint_manipulation_v6}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD"
export MPLCONFIGDIR="$b/.runtime/mpl"
export V52_BUILD="$PWD/$b/.runtime"
python3 -B -m v6.report "$b"
python3 -B -m v6.media "$b"
python3 -B -m v6.report "$b" --skip-plots
pandoc "$b/REPORT.md" --standalone -V maxwidth=66em --metadata pagetitle="V6 tabletop manipulation" -o "$b/REPORT.html"
python3 -B -m v6.archive "$b"
python3 -B -m v6.report "$b" --skip-plots
pandoc "$b/REPORT.md" --standalone -V maxwidth=66em --metadata pagetitle="V6 tabletop manipulation" -o "$b/REPORT.html"
python3 -B -m v6.verify "$b"
