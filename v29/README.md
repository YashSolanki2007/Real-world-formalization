# V29 · Continual acquisition of executable load models

[Results and limitations](../results/v29_h200/REPORT.md) · [Main protocol](../results/v29_h200/protocol.json) · [Tests](../tests/test_v29.py)

The replay uses frozen Qwen outputs to model a local policy, an occasional teacher and the always-teacher counterfactual from identical probe tables. The simulator and library run on the CPU. Probe generation, proposal selection, admission, reuse and scoring are separate operations. The experiment requires no Internet inference service.

## Replay from the included outputs

Run from the project root. Scoring used Python 3.9 and NumPy 2.0.2, with Matplotlib 3.9.4 for the two charts. Hyak's existing V24 environment passed the V25, V27, V28 and V29 test modules. The project uses the V28 motor files under `results/v28_h200`.

```bash
python3 -B -m pytest -q tests/test_v29.py
for mode in open large choice choice-large; do
    python3 -B -m v29.evaluate "$mode"
done
for mode in open choice choice-large; do
    for size in 0.5B 1.5B; do
        python3 -B -m v29.evaluate "$mode" --size "$size"
    done
done
python3 -B -m v29.numeric
python3 -B -m v29.subsets all open large choice choice-large
python3 -B -m v29.repair
python3 -B -m v29.guards
python3 -B -m v29.bridge open large choice
python3 -B -m v29.metrics
python3 -B -m v29.figures
```

The loaders verify the SHA-256 of each request file against the receipt. For Qwen2.5 the sampler saved before and after file hashes. For 27B it checked weight file names, sizes and timestamps and saved a model config digest. There were no optimizer steps. The episode traces are gzip-compressed JSON lines, with model source, task success, error, actuator extrema, program, library size and routing decisions. The summary JSON files include admissions and fault-injection outcomes. The raw results and all input prompts are in [the results directory](../results/v29_h200).

## Inference on Tillicum

Use the study directory inside the previous V24 environment, with `v27`, `v28`, `v29`, `inputs` and `results` under it. The shell scripts reuse the V27 weight layout and the V24 environment one directory above. They request one mathai H200 each. They assume UW's shared checkpoint and vLLM container paths. The stored student and teacher prompts already contain everything needed for CPU replay.

```bash
mkdir -p inputs results
../env/bin/python -B -m v29.requests initial
../env/bin/python -B -m v29.requests memory
../env/bin/python -B -m v29.options base
sbatch v29/h200.sh
sbatch v29/choice.sh
# After the open run has created inputs/teacher.json
sbatch v29/large.sh teacher base choice-base
```

The initial open call and the later candidate experiment use V27's sampler on Hugging Face weights. The 27B job uses the shared Qwen3.8-27B weights with offline vLLM 0.28.0. Initial job 643826 failed because launching the file directly shadowed the requests package. The module invocation in 643827 succeeded. [Slurm receipts](../results/v29_h200/jobs.txt) identify the three completed jobs. Transfer generated request files into `results/v29_h200/inputs` and job outputs into `results/v29_h200` before scoring. Regenerated outputs can differ with runtime and hardware.

## Local on-demand pilot

With Ollama running on localhost and Qwen3 4B and 8B already installed, use the following commands. This pilot only connects to the loopback interface. It runs the final 50 cases from one stream with a new empty library. It then scores 24 combinations using that library and joint subset search without invoking an LM.

```bash
python3 -B -m v29.live
python3 -B -m v29.live --enum
```

## Implementation map

- [design.py](design.py) defines the scenario schedules, measured calibration data, load simulator and 80 primitive functions. Signed powers operate on unit-normalized inputs. Fitted coefficients carry the output unit. The bounded V29 parser uses this specialized vocabulary rather than unrestricted expression evaluation.
- [requests.py](requests.py) handles direct expression prompts, local draft diagnostics and template-to-English notes. [options.py](options.py) separately produces six candidate laws using the first ten probes.
- [runtime.py](runtime.py) verifies proposals against three groups of observations, stores successful rules and implements A–M. [control.py](control.py) runs the frozen motor, action limits and physical plant. Fixed motor and oracle comparisons never read an LM response.
- [evaluate.py](evaluate.py) writes the full matched comparison. R disables both LMs after acquisition. Z uses the known apparatus labels to compose the latest successful programs with no fresh probes. C is always connected. Other methods disable teacher calls outside the stream.
- [numeric.py](numeric.py) uses the smallest rounded error from exactly the same shortlist as the selector models. [subsets.py](subsets.py) is a post-hoc alternative to greedy combination. It selects a best positive fit of one, then two, then three terms, taking the first size with training RMSE under 0.10 and applying the normal checks. No test rollout is used to choose the terms.
- [repair.py](repair.py) tests whether expansion on 24 mixtures per seed helps on new draws. [guards.py](guards.py) measures the detection of exponent and applicability faults. [bridge.py](bridge.py) binds speed functions to a simulated two-link arm and contact pusher with newly estimated coefficients.

The chosen goal is simulated execution. There is no physical hardware driver, on-device real-time controller or Go1 run in V29. V30 and V31 are separate work.
