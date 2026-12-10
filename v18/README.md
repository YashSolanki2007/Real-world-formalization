# V18 pilot

The plain-text world specification is in [sliding.blueprint](sliding.blueprint). The speed objective is sent as a separate prompt section. Qwen is a frozen numerical coach. One experiment keeps the learned feedback policy fixed and varies the equilibrium motor command. A second experiment trains matched neural policies that predict the full motor command from observations and the selected handoff.

Use Python with NumPy, PyTorch, Transformers and the pinned model revision specified in coach.py. The pilot used Apple's MPS device. CPU and CUDA can be selected explicitly.

```bash
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python -m v18.coach --model /path/to/qwen2.5-1.5b-instruct --batch 16 \
  --max-tokens 96 --device mps --out results/qwen_blueprint_handoff_final
python -m v18.control --out results/qwen_blueprint_handoff_final
python -m v18.report results/qwen_blueprint_handoff_final
```

The results folder holds Qwen's outputs, cached prompt and post-calculation activations, fitted readouts, policy checkpoints, and complete simulated rollouts for the shared feedback comparison. The numerical calculation can be audited independently of the final JSON formatting. Train and test contexts are disjoint over the held-out coefficients, and model selection for the readouts holds out complete training coefficients.

The initial diagnostic run is retained in `results/qwen_blueprint_handoff`. It used left-padded generation and an earlier blueprint without the worked example. Most replies were repeated punctuation and the readable replies reached the generation limit. The padding-free rerun with a strict `FINAL` marker check is retained in `results/qwen_blueprint_handoff_retry`. The final report uses the same 60 rerun completions and accepts correctly formed answer objects with or without the marker. To score the cached text again, pass `--replay results/qwen_blueprint_handoff_retry` to the coaching command above.

## Constrained-output follow-up

```bash
python -m v18.constrained --model /path/to/qwen2.5-1.5b-instruct --batch 10 \
  --out results/qwen_output_constraint
python -m v18.constrained --model /path/to/qwen2.5-1.5b-instruct \
  --repair-from results/qwen_blueprint_handoff_final --out results/qwen_output_constraint
python -m v18.score_constraints --out results/qwen_output_constraint
```

The first command compares two decoding modes on the same prompts. The second uses the original cached calculations to complete missing handoffs. The scorer holds the original V18 controllers fixed and evaluates the exact-answer substitution alongside the Qwen outputs.

## Resistance-law edit

```bash
python -m v18.law_swap --model /path/to/qwen2.5-1.5b-instruct --out results/v18_law_swap
python -m v18.score_law_swap --out results/v18_law_swap
python -m v18.law_swap --model /path/to/qwen2.5-1.5b-instruct \
  --blueprint v18/law_swap_examples.blueprint --out results/v18_law_swap_examples
python -m v18.score_law_swap --out results/v18_law_swap_examples
```

These runs pair dry friction and speed-dependent drag at the same mass, coefficient, and target speed, using the original saved controller. The second prompt includes worked examples of both laws in every condition. Scoring compares current and stale Qwen guidance with a numeric equation baseline and an exact answer computed from the simulator.

For a thinking model in local Ollama, reuse the same 24 prompts and scoring:

```bash
ollama pull qwen3.5:4b
python -m v18.law_swap_ollama --model qwen3.5:4b --out results/v18_law_swap_qwen35_4b
python -m v18.score_law_swap --out results/v18_law_swap_qwen35_4b
```

The model reasons before emitting the same handoff fields. The runner checkpoints each answer, retries responses cut off at the token limit, and requests a constrained JSON completion for remaining format failures. For the size decision, the score report requires at least 8 of 9 correct guidance directions, at least 10 of 12 drag commands within 0.02 m/s², and at most 0.05 m/s of post-swap speed error on cases that require a different command.

For a short-answer run with the published Quark 9B Q8 weights:

```bash
ollama pull FirstPrinciples/quark-q8
python -m v18.law_swap_ollama --model FirstPrinciples/quark-q8:latest \
  --out results/v18_law_swap_quark_9b --no-think --budget 96
python -m v18.score_law_swap --out results/v18_law_swap_quark_9b
```
