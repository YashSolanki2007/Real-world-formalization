#!/usr/bin/env bash
set -euo pipefail
out="${1:-results/active_blueprint_manipulation_v7}"
export V6_DATA=results/active_blueprint_manipulation_v6/main_data/datasets
export V6_MODULE=v7.train
export V6_TIME=01:00:00
python3 -B - "$out" <<'PY'
import json
from pathlib import Path
import sys
root=Path(sys.argv[1])
audit=json.loads((root/'compiler_verification.json').read_text())
assert audit['passed'] and audit['data_sha_verified']
assert (root/'pretraining_failures.csv').is_file()
config={'architectures':{'I':'environmental','J':'environmental and procedural'}, 'width':132,
        'parameters':audit['engine']['parameters'],'seeds':[1741,2647,3571], 'updates':10000,'batch':384,
        'evaluation':'744 archived V6 test episodes per seed','optimizer':'V6 AdamW cosine, same draws and loss',
        'checkpoint_selection':'fixed matched budget, the V6.1 comparison protocol','resource_limit':'one H200, 60 minutes',
        'causal_subset':'first six V6 scenes per familiar place_A, midpoint, weighted, structural edit, and feasible axis swap, seed 1741'}
(root/'configs').mkdir(exist_ok=True)
(root/'configs'/'protocol.json').write_text(json.dumps(config,indent=2)+'\n')
PY
bash v6/hyak.sh "$out" v7 --label v7 --arches IJ --width 132 --seeds 1741,2647,3571 --steps 10000 --batch 384 --every 1250
