"""Stage immutable Qwen checkpoints using only required tokenizer and tensor files."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

PIN = json.loads(Path(__file__).with_name("models.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("sizes", nargs="+", choices=tuple(PIN))
    args = parser.parse_args()
    for size in args.sizes:
        dest = args.out / size
        print(size, PIN[size], dest, flush=True)
        snapshot_download(
            f"Qwen/Qwen2.5-{size}-Instruct",
            revision=PIN[size],
            local_dir=dest,
            allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json", "generation_config.json",
                            "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"],
            max_workers=3,
        )


if __name__ == "__main__":
    main()
