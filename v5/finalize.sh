#!/usr/bin/env bash
set -euo pipefail
result="${1:-results/semantic_blueprint_v5}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$result/.runtime:$PWD"
export MPLCONFIGDIR="$result/.runtime/matplotlib"
export OMP_NUM_THREADS=2
python3 -B - "$result" <<'PY'
from pathlib import Path
import json
import sys
out=Path(sys.argv[1])
ids={(r["architecture"],r["seed"]) for p in (out/"runs").glob("?-s*.json")
     for r in [json.loads(p.read_text())["config"]]}
required={(a,s) for a in "ABCDEF" for s in (1741,2647,3571)}
if ids!=required: raise SystemExit("Missing completed fits: "+str(sorted(required-ids)))
PY
python3 -B -u -m v5.diagnostics "$result"
python3 -B -u -m v5.latency "$result"
python3 -B -u -m v5.report "$result"
if [[ ! -s "$result/wandb/verified.json" ]]; then
    python3 -B -u -m v5.archive "$result"
fi
python3 -B -u -m v5.verify "$result"
python3 -B -u -m v5.report "$result" --no-plots --no-videos
if command -v pandoc >/dev/null; then
    pandoc "$result/REPORT.md" --standalone --metadata pagetitle="V5 semantic blueprint execution" -o "$result/REPORT.html"
fi
