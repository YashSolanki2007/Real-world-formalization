# Reproduce V10

Run from the project root. The simulator and original score thresholds stay
fixed. Rollout scoring uses only realized physical trajectories. Candidate
planning uses public geometry and analytic or learned predicted object
displacement without calls to the simulator.

```bash
out=results/object_motion_planning_v10
export V52_BUILD="$PWD/$out/.runtime"
export PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD"
python3 -B -m v10.fixtures
python3 -B -m v10.evaluate --mode nominal --out "$out"
python3 -B -m v10.response prepare --out "$out"
python3 -B -m v10.response fit --out "$out"
python3 -B -m v10.evaluate --mode learned --splits coordination,disturbance,edits,original --out "$out"
python3 -B -m v10.response prepare --stress --out "$out/contact_stress"
python3 -B -m v10.response fit --out "$out/contact_stress"
python3 -B -m v10.evaluate --mode learned --stress --splits coordination,disturbance,edits,original --out "$out"
python3 -B -m v10.evaluate --splits same_scene_no_impulse --only v9,one,two,two_immediate --out "$out"
python3 -B -m v10.evaluate --mode learned --splits same_scene_no_impulse --only history --out "$out"
python3 -B -m v10.blocked
python3 -B -m v10.contact_edit
python3 -B -m v10.language --out "$out"
python3 -B -m v10.language --physical --out "$out"
python3 -B -m v10.report --out "$out"
python3 -B -m unittest discover -s tests
```

The language probe uses the recorded Ollama `qwen3:8b` digest with opaque prompt
IDs. The same requested clauses are presented to both representations. The
contact-stress follow-up preserves the training budget and architecture and
changes the contact and disturbance conditions used to gather outcomes.
