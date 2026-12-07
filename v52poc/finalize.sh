#!/usr/bin/env bash
set -euo pipefail
result="${1:-results/active_blueprint_execution_v5_2_poc}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD"
export MPLCONFIGDIR="$result/.runtime/mpl"
python3 -B -m v52poc.report "$result"
python3 -B -m v52poc.media "$result"
python3 -B -m v52poc.archive "$result"
python3 -B -m v52poc.report "$result" --skip-plots
pandoc "$result/REPORT.md" --standalone -V maxwidth=67em --metadata pagetitle="V5.2 proof of concept" -o "$result/REPORT.html"
