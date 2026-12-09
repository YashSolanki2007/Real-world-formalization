# Reproduce V9

Run from the project root. The benchmark reads the archived V8 checkpoints and
V6 replay in place. V9 outputs are written to a separate results directory.

```bash
out=results/geometric_blueprint_recovery_v9
export V52_BUILD="$PWD/$out/.runtime"
export PYTHONPATH="$PWD/results/semantic_blueprint_v5/.runtime:$PWD"
python3 -B -m v9.stages
python3 -B -m v9.learn collect --out "$out"
python3 -B -m v9.learn train --out "$out"
python3 -B -m v9.evaluate --out "$out"
python3 -B -m v9.tasks
python3 -B -m v9.report --out "$out"
python3 -B -m unittest discover -s tests
```

The typed-language probe uses the installed local Ollama `qwen3:8b`. It records
individual prompts and responses. The original run first tried a broad union of
three task forms. Its two failures were retried using a form selected by the
caller, with mandatory constraints passed separately. Existing verified attempt
records are reused on rerun.

The two learned variants use the same compact residual architecture and consume
the same number of samples. The geometric approach and contact remain active
throughout. The deterministic contact-feedback reference uses the same
observation-derived teaching rule as the residual fits and no neural model.
