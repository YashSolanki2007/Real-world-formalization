#!/usr/bin/env bash
set -euo pipefail
out="${1:-results/executable_procedural_blueprints_v8}"
python3 -B - "$out" <<'PY'
import json
from pathlib import Path
import sys
root=Path(sys.argv[1]); audit=json.loads((root/'training_annotation_audit.json').read_text())
verified=json.loads((root/'program_verification.json').read_text()); assert audit['counts']['transitions']==536848
assert verified['motor_parameters']==497030 and not audit['training_target_changed']
data={'parameter_count':497030,'width':132,'seeds':[1741,2647,3571],'optimizer_updates':10000,'batch':384,
      'training_trajectories':5162,'training_transitions':536848,'motor_maximum_gpu_minutes':60,
      'raw_replay':'results/active_blueprint_manipulation_v6/main_data/datasets','selection':'fixed matched update budget',
      'qwen_generation_max_repair_attempts_per_description':2,'qwen_token_limit_per_call':700,
      'training_only':'verified generic procedure and archived behavioral cloning targets'}
(root/'configs').mkdir(exist_ok=True)
(root/'configs'/'protocol.json').write_text(json.dumps(data,indent=2)+'\n')
PY
if [[ "${2:-}" == --prepare-only ]]; then exit 0; fi
export V6_DATA=results/active_blueprint_manipulation_v6/main_data/datasets
export V6_MODULE=v8.train
export V6_TIME=01:00:00
bash v6/hyak.sh "$out" v8 --label v8 --arches M --width 132 --seeds 1741,2647,3571 --steps 10000 --batch 384 --every 1250
