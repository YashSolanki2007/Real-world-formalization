# V34 · Calibrating frozen vision–language–action policies

[Study report](../results/v34/REPORT.md) · [Trial scores](../results/v34/scores.csv) · [Summary](../results/v34/summary.json) · [Replay](../results/v34/replay.gif)

Run from the project root. Use a separate copy for fresh experiments. The included results suffice for audit and visualization with Python 3.9+, NumPy, Pillow, Matplotlib and pytest. No model services are needed.

```bash
python3 -B -m v34.metrics
python3 -B -m v34.gating
python3 -B -m v34.visuals
python3 -B -m pytest -q tests/test_v34.py
```

## Make the calibration library

The original CPU probes were simulated with Python 3.12, NumPy 1.26.4, hf-libero 0.1.6, robosuite 1.4 and MuJoCo 3.3.7. Use the LIBERO assets and configuration described below. To audit from archived probes, skip collection. To reuse Qwen outputs, leave messages.json in place. The solver checks the stored prompt contents and exact input digests before using the receipts. Use the original NumPy version if float rounding changes a packet.

```bash
mkdir -p results/v34
python -B -m v34.identify
python -B -c 'from v34.identify import collect; collect(clean=True)'
python -B -m v34.discover
python -B -c 'from v34.discover import solve; solve()'
python -B -m v34.memory
```

For new Qwen inference, copy the code and messages.json to the Hyak study directory. Submit both jobs from there. These jobs use the mathai allocation and local models under /gpfs/models in the vLLM 0.28.0 container. Copy both JSON receipts back before solving. The practical cascade in the report was reconstructed after generating both sets of responses.

```bash
sbatch v34/qwen.sh 4
sbatch v34/qwen.sh 27
# After both jobs finish, use the same CPU environment as above
python -B -c 'from v34.discover import solve; solve(True)'
```

## Prepare the simulator and checkpoints

The policy jobs ran on Tillicum H200 GPUs. V34_HOME points to scratch containing an env virtual environment, simulator assets and weights. The [environment snapshot](../results/v34/environment.txt) records the Python 3.11.15 environment. LeRobot 0.4.4 with smolvla and libero extras, torch 2.7.1, sentencepiece, h5py and the versions of the numerical libraries in the snapshot are important. The unused rerun-sdk distribution declares a newer NumPy requirement. Use the recorded versions with a no-dependencies installation if the resolver conflicts.

Place the following public model files in V34_HOME.

| Directory | Repository or source | Revision and files |
| --- | --- | --- |
| smolvla | lerobot/smolvla_libero | 1611e7bf8e0769ca05e39c7604fdee32a96dd82d |
| pi05 | lerobot/pi05_libero_finetuned_v044 | 7152f13e34c6c115d808aea0e5d08aca74eac14b |
| tokenizer | HuggingFaceTB/SmolVLM2-500M-Video-Instruct | Processor and tokenizer configuration, vocabulary and merges |
| gemma | Google big_vision PaliGemma tokenizer | tokenizer.model with SHA-256 8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6 |
| assets | lerobot/libero-assets dataset | 0b3ea86be5fe169d0fd036ae63d1070ec09e90f6 |

For both policies include config.json, model.safetensors and the policy_preprocessor normalization safetensors. Point the installed libero/libero/assets at the downloaded asset directory and set LIBERO_CONFIG_PATH to V34_HOME/libero with the standard config.yaml for that installation. The π0.5 implementation requires a separate patched Transformers tree. The job script selects it only for that policy.

```bash
mkdir -p "$V34_HOME/pi_transformers"
curl -fsSL https://codeload.github.com/huggingface/transformers/tar.gz/dcddb970176382c0fcf4521b0c0e6fc15894dfe0 -o "$V34_HOME/patch.tar.gz"
tar -xzf "$V34_HOME/patch.tar.gz" -C "$V34_HOME/pi_transformers" --strip-components=1 --wildcards '*/src/transformers/*'
uv pip install --target "$V34_HOME/pi_transformers/src" --no-deps tokenizers==0.21.4
```

## Run and score

Copy v34 and results/v34/fits.json to the study directory. Start without prior JSONL files. The jobs resume by tag and will reuse anything present. Keep failed batches with camera errors outside the results directory and rerun their entire shard. GPU jobs use the Hyak allocation.

```bash
for model in smolvla pi05; do
  for shard in 0 1; do
    sbatch v34/gpu.sh "$model" "$shard" paired
  done
  for stage in transfer stress check0 check1; do
    V34_MODULE=v34.extra sbatch v34/gpu.sh "$model" "$stage"
  done
done
# After completion, archive raw simulations before copying results locally
"$V34_HOME/env/bin/python" -B -m v34.archive
```

Copy the paired, check, transfer and stress JSONL files, traces.npz and replay.zip to results/v34 alongside the CPU results. Run the audit commands above. Each JSONL row is a unique episode. The columns in traces.npz are pre-step end-effector xyz, finger gap, seven requested actions, seven compensated commands and post-step xyz. The grip guard's extra holding ticks count against the horizon and do not emit trace rows. The replay contains sampled camera images from the first primary trial. The score table expands equivalent fitted rules that share one exact rollout. A matched start uses the same task, initial index, seed and physics, with separate control conditions. The metrics check state and camera hashes before aggregating.
