#!/usr/bin/env bash
set -euo pipefail
result="${1:-results/semantic_learning_v5_1}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD"
export MPLCONFIGDIR="$result/.runtime/matplotlib"
export OMP_NUM_THREADS=2
cp "$result/manifests/dataset-controls.json" "$result/dataset_manifest.json"
cp "$result/manifests/split-controls.json" "$result/split_audit.json"
python3 -B -m v51.diagnostics "$result"
python3 -B -m v51.bridge "$result" --labels BDEHRUW
python3 -B -m v51.report "$result"
if [[ ! -s "$result/wandb/verified.json" ]]; then
    python3 -B -m v51.archive "$result"
fi
python3 -B -m v51.report "$result" --skip-plots
pandoc "$result/REPORT.md" --standalone -V maxwidth=64em \
    --metadata pagetitle="V5.1 compositional formal-language semantics" -o "$result/REPORT.html"
python3 -B -m v51.verify "$result"
