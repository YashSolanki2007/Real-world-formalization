#!/usr/bin/env bash
set -euo pipefail
out="${1:-results/semantic_learning_v5_1}"
step_plan="$(
    python3 -B - "$out" <<'PY'
import json
from pathlib import Path
import sys

out=Path(sys.argv[1])
models="ABDEHR"
target=82
limits={}
baseline={}
for model in models:
    run=json.loads((out/f"runs/{model}-small-hybrid-s1741.json").read_text())
    baseline[model]=run["train_seconds"]
    limits[model]=round(target*run["config"]["steps"]/run["train_seconds"]/10)*10
config={"target_optimizer_seconds":target,"pilot_H200_seconds":baseline,"updates":limits,
        "method":"same node for six re-fits, a cosine schedule over each preset update budget"}
(out/"configs/matched_compute_protocol.json").write_text(json.dumps(config,indent=2)+"\n")
print(",".join(f"{model}:{n}" for model,n in limits.items()))
PY
)"
bash v51/hyak.sh "$out/matched-compute" matched-compute v51.train \
    --label matched-compute --stage compute --seeds 1741 --models A,B,D,E,H,R \
    --step-plan "$step_plan" --examples 1000000 --batch 192 --heldout-per-split 468 \
    --edit-count 234 --gate-every 750
