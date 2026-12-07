# Reproduction

Run one or two Hyak allocations from the root using the approved Tillicum SSH
control socket named `.v6-ssh`. The launcher streams checksummed datasets and
the local source snapshot. Its only remote build location is inside the
authorized project subtree.

```sh
out=results/active_blueprint_manipulation_v6
export V52_BUILD="$PWD/$out/.runtime"
python3 -B -m v6.audit
python3 -B -m v6.data --out "$out" --count 175 --validation 23
bash v6/hyak.sh "$out" pilot --label pilot --steps 5200 --batch 384 --arches ACD --progress
python3 -B -m v6.evaluate --out "$out" --split pilot --label pilot --cases 20 --familiar --no-references

mkdir -p "$out/main_data/configs" "$out/pilot"
cp "$out/configs/protocol.json" "$out/main_data/configs/"
mv "$out/checkpoints" "$out/runs" "$out/training" "$out/training_progress" "$out/pilot/"
python3 -B -m v6.data --out "$out/main_data" --count 505 --validation 48
V6_DATA="$out/main_data/datasets" bash v6/hyak.sh "$out" primary --label primary --arches ACD --seeds 1741,2647,3571 --steps 10000 --every 1250 --progress
V6_DATA="$out/main_data/datasets" bash v6/hyak.sh "$out" diagnostics --label diagnostics --arches BEZY --seeds 1741 --steps 10000 --every 1250
V6_DATA="$out/main_data/datasets" V6_MODULE=v6.train_refine V6_CHECKPOINT="$out/checkpoints/D-s1741-w96.pt" bash v6/hyak.sh "$out" refine --steps 7500 --batch 320
V6_DATA="$out/main_data/datasets" bash v6/hyak.sh "$out" deeper --label deeper --arches H --steps 10000 --width 116 --every 1250
python3 -B -m v6.evaluate --out "$out" --split test --label full --cases 24 --causal --capture
bash v6/finalize.sh "$out"
```

Run the progress renderer concurrently with primary training using
`python3 -B -m v6.media "$out" --progress --until "$out/completion-primary.json"`.
The pilot sizes, progression and holdout gate selections are recorded in the
machine-readable protocol and selection files. The supplemental three-event
fixture was specified before inspecting neural test episodes. It was added as
a separate secondary suite while the matched models were training.
