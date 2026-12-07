#!/usr/bin/env bash
set -euo pipefail
out="${1:-results/executable_procedural_blueprints_v8}"
export PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export V52_BUILD="$PWD/$out/.runtime"
export MPLCONFIGDIR="$PWD/$out/.runtime/mpl"
mkdir -p "$out/.runtime" "$out/interpreter_source"
cp v8/interpreter.py v8/language.py v8/model.py v8/classical.py v8/qwen.py "$out/interpreter_source/"
python3 -B -m v8.evaluate --out "$out"
python3 -B -m v8.report --out "$out"
pandoc "$out/REPORT.md" --standalone -V maxwidth=74em --metadata pagetitle="V8 Executable procedural blueprints" -o "$out/REPORT.html"
python3 -B -m v6.archive "$out" --v8
python3 -B -m v8.verify --out "$out"
