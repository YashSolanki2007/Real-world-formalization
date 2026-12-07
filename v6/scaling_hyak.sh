#!/usr/bin/env bash
set -euo pipefail
base=results/active_blueprint_manipulation_v6
out=${1:-results/active_blueprint_manipulation_v6_1_scaling}
mode=${2:-run}
if [[ "$mode" != run && "$mode" != --prepare-only ]]; then
    printf 'Usage: %s [output-directory] [--prepare-only]\n' "$0" >&2
    exit 2
fi
python3 -B - "$base" "$out" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

base, out = map(Path, sys.argv[1:])
dataset = base / 'main_data' / 'dataset_manifest.json'
manifest = json.loads(dataset.read_text())
for split in manifest['splits'].values():
    source = dataset.parent / split['file']
    if hashlib.sha256(source.read_bytes()).hexdigest() != split['sha256']:
        raise ValueError(f'V6 replay checksum failed for {source}')
assert manifest['splits']['train']['accepted_trajectories'] == 5162
(out / 'configs').mkdir(parents=True, exist_ok=True)
(out / 'dataset_manifest.json').write_bytes(dataset.read_bytes())
protocol = {
    'dataset_source': str(dataset), 'widths': {'A': 192, 'D': 132},
    'parameters': {'A': 1019954, 'D': 487394},
    'architecture': {'A': 'V6 information-matched numerical', 'D': 'V6 compiled semantics and sensitivities'},
    'seeds': [1741, 2647, 3571], 'matched_updates': 10000, 'batch': 384,
    'validate_every': 1250, 'test_split': 'test', 'episodes_per_group': 24,
    'target': {'familiar': .85, 'structural': .70},
    'continuation': {'extra_updates': 1250, 'minimum_relative_validation_mse_drop_last_two': .03,
                     'minimum_relative_validation_mse_drop_last_one': .01, 'learning_rate': .0003125},
}
(out / 'configs' / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
PY
if [[ "$mode" == --prepare-only ]]; then exit 0; fi
export V6_DATA="$base/main_data/datasets"
bash v6/hyak.sh "$out" scaling --label scaling --arches AD --widths 192 132 --seeds 1741,2647,3571 \
    --steps 10000 --batch 384 --every 1250 --extend-steps 1250
