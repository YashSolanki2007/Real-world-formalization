#!/usr/bin/env bash
set -euo pipefail
b="${1:-results/semantic_learning_v5_1}"
until [[ -s "$b/completion-controls.json" ]]; do sleep 15; done
export PYTHONDONTWRITEBYTECODE=1
core=(--stage core --seeds 1741 --examples 1000000 --steps 9000 --batch 192
      --heldout-per-split 468 --edit-count 234 --gate-every 750)
if python3 -B - "$b" <<'PY'
from pathlib import Path
import json
import sys
from v51.report import benchmark
b=Path(sys.argv[1])
low=benchmark(json.loads((b/"pilot/runs/E-small-hybrid-s1741.json").read_text()),"structural")
core=benchmark(json.loads((b/"runs/E-small-hybrid-s1741.json").read_text()),"structural")
chosen={"architecture":"E","screen_structural":low,"full_small_structural":core,
        "run_10M":core>low}
(b/"configs/capacity_selection.json").write_text(json.dumps(chosen,indent=2)+"\n")
print(chosen)
raise SystemExit(0 if chosen["run_10M"] else 1)
PY
then
    if [[ ! -s "$b/completion-capacity10.json" ]]; then
        bash v51/hyak.sh "$b" capacity10 v51.train --label capacity10 --models E --size 10m "${core[@]}" > "$b/hyak-capacity10.log" 2>&1
    fi
    if python3 -B - "$b" <<'PY'
from pathlib import Path
import json
import sys
from v51.report import benchmark
b=Path(sys.argv[1])
p=b/"configs/capacity_selection.json"
choice=json.loads(p.read_text())
small=json.loads((b/"runs/E-small-hybrid-s1741.json").read_text())
large=json.loads((b/"runs/E-10m-hybrid-s1741.json").read_text())
ds=benchmark(large,"structural")-benchmark(small,"structural")
dc=benchmark(large,"composition")-benchmark(small,"composition")
choice.update(delta_structural=ds,delta_composition=dc,run_50M=(ds>=.02 or dc>=.08))
p.write_text(json.dumps(choice,indent=2)+"\n")
print(choice)
raise SystemExit(0 if choice["run_50M"] else 1)
PY
    then
        if [[ ! -s "$b/completion-capacity50.json" ]]; then
            bash v51/hyak.sh "$b" capacity50 v51.train --label capacity50 --models E --size 50m "${core[@]}" > "$b/hyak-capacity50.log" 2>&1
        fi
    fi
fi
if [[ ! -s "$b/completion-numerics.json" ]]; then
    bash v51/hyak.sh "$b" numerics v51.train --label numerics --models B:token,B:continuous,B:sign,B:normalized "${core[@]}" > "$b/hyak-numerics.log" 2>&1
fi
if [[ ! -s "$b/completion-structure-local.json" ]]; then
    bash v51/hyak.sh "$b" structure-local v51.train --label structure-local --models T,W "${core[@]}" > "$b/hyak-structure-local.log" 2>&1
fi
printf 'Supplemental comparisons finished.\n'
