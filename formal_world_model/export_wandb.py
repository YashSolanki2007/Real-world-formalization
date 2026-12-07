"""Replay the original local telemetry and artifacts into Weights & Biases."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import errno
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

from .report import load


def display_trace(original):
    row = original.copy()
    for key in ("actual_states", "predicted_states"):
        states = row.get(key, [])
        limit = min(14, len(states))
        selected = [round(i * (len(states)-1) / max(limit-1, 1)) for i in range(limit)]
        row[key] = [{"t": step, "grid": "".join(map(str, states[step][0])),
                     "state": states[step][1]} for step in selected]
    return row


def rollout_table(wandb, traces):
    rows = [display_trace(trace) for trace in traces]
    columns = sorted(set().union(*(row.keys() for row in rows)))
    cells = [[json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value
              for value in (row.get(key) for key in columns)] for row in rows]
    return wandb.Table(columns=columns, data=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--archive", action="store_true", help="Pack finished offline runs into one gzip archive.")
    args = parser.parse_args()
    if args.archive and args.mode != "offline":
        parser.error("--archive is only supported with offline runs")
    folder = args.results.resolve()
    project_root = Path(__file__).resolve().parents[1]
    if not folder.is_relative_to(project_root):
        raise ValueError("Keep W&B export files inside the project directory")
    workspace = project_root / ".runtime" / "wandb"
    workspace.mkdir(parents=True, exist_ok=True)
    for name in ("WANDB_CACHE_DIR", "WANDB_CONFIG_DIR", "WANDB_DATA_DIR", "TMPDIR"):
        os.environ[name] = str(workspace)
    import tempfile
    tempfile.tempdir = str(workspace)
    import wandb

    manifest, groups = load(folder)
    telemetry, traces = defaultdict(dict), {}
    for path in sorted(folder.glob("metrics-*.jsonl.gz")):
        with gzip.open(path, "rt") as handle:
            for line in handle:
                item = json.loads(line)
                name = item.pop("run")
                telemetry[name][(item["step"], item.get("phase"))] = item
    if (folder / "traces.jsonl.gz").exists():
        with gzip.open(folder / "traces.jsonl.gz", "rt") as handle:
            for line in handle:
                item = json.loads(line)
                traces[item["run"]] = item["traces"]

    official_dir = workspace / "sdk" if args.archive else folder
    official_dir.mkdir(parents=True, exist_ok=True)
    archive_name = "wandb-offline.tar.gz"
    archive_bytes = BytesIO()
    archive_context = tarfile.open(fileobj=archive_bytes, mode="w:gz", compresslevel=5) if args.archive else nullcontext()
    count = 0
    with archive_context as archive:
        for result in (result for runs in groups.values() for result in runs):
            config = result["config"]
            name = config["run"]
            with wandb.init(project=manifest["wandb_project"], group=manifest["wandb_group"], name=name,
                            config=config, dir=str(official_dir), mode=args.mode,
                            settings=wandb.Settings(console="off", disable_git=True)) as run:
                run.define_metric("step")
                run.define_metric("*", step_metric="step")
                for event in telemetry[name].values():
                    run.log(event)
                if rows := traces.get(name):
                    run.log({"representative_rollouts": rollout_table(wandb, rows)})
                if name == f"primary-D-{manifest['seeds'][0]}-full":
                    media = {}
                    for filename in ("comparison.png", "policy-pmf.png", "example-success.gif", "example-failure.gif"):
                        path = folder / filename
                        if path.exists():
                            media[path.stem] = wandb.Image(str(path)) if filename.endswith(".png") else \
                                wandb.Video(str(path), format="gif")
                    if media:
                        run.log(media)
                for key in ("raw", "editing", "dynamics", "dynamics_composition", "diversity", "causal", "guided"):
                    if key in result:
                        run.summary[key] = result[key]
                if archive is None:
                    artifact = wandb.Artifact(name, type="evaluation")
                    with artifact.new_file("evaluation.json", mode="w") as handle:
                        json.dump(result, handle, allow_nan=False)
                    artifact.add_file(str(folder / "manifest.json"), name="dataset.json")
                    if result.get("checkpoint"):
                        artifact.add_file(str(folder / result["checkpoint"]))
                    run.log_artifact(artifact)
                offline_dir = Path(run.dir).parent
            if archive is not None:
                expected = (official_dir / "wandb").resolve()
                if offline_dir.parent.resolve() != expected or not offline_dir.name.startswith("offline-run-"):
                    raise RuntimeError(f"Unexpected W&B directory {offline_dir}")
                if len(list(offline_dir.glob("run-*.wandb"))) != 1:
                    raise RuntimeError(f"Missing W&B datastore for {name}")
                archive.add(offline_dir, arcname=f"wandb/{offline_dir.name}")
                archive.fileobj.flush()
                shutil.rmtree(offline_dir)
            count += 1
            print(f"Exported {name} ({count})", flush=True)
        if archive is not None:
            archive.add(folder / "manifest.json", arcname="dataset/manifest.json")
    if args.archive:
        archive_bytes.seek(0)
        with tarfile.open(fileobj=archive_bytes, mode="r:gz") as verified:
            datastores = [member for member in verified if member.isfile() and member.name.endswith(".wandb")]
            if len(datastores) != count:
                raise RuntimeError("Offline archive is missing run data")
            for member in datastores:
                data = verified.extractfile(member).read()
                if not data.startswith(b":W&B") or b"training/action" not in data:
                    raise RuntimeError(f"Missing telemetry in W&B datastore {member.name}")
        data = archive_bytes.getvalue()
        chunk_size = 90 * 1024
        names = []
        for i, offset in enumerate(range(0, len(data), chunk_size)):
            name = f"{archive_name}.part-{i:02}" if len(data) > chunk_size else archive_name
            for attempt in range(24):
                try:
                    (folder / name).write_bytes(data[offset:offset+chunk_size])
                    break
                except OSError as error:
                    if error.errno not in (errno.EDQUOT, errno.ENOSPC) or attempt == 23:
                        raise
                    time.sleep(min(7, 1 + attempt))
            names.append(name)
        digest = hashlib.sha256(data).hexdigest()
        committed = hashlib.sha256()
        for name in names:
            committed.update((folder / name).read_bytes())
        if committed.hexdigest() != digest:
            raise RuntimeError("Offline archive failed its read-back checksum")
        marker = {"runs": count, "archive_parts": names, "sha256": digest}
        (folder / "wandb-offline.verified.json").write_text(json.dumps(marker) + "\n")


if __name__ == "__main__":
    main()
