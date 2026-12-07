"""Reproduce the Stage 1 in-memory H200 smoke test from verified source shards."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent
manifest = json.loads((folder / "stage1_source_manifest.json").read_text())
source = gzip.decompress(b"".join((folder / name).read_bytes() for name in manifest["parts"]))
if hashlib.sha256(source).hexdigest() != manifest["source_sha256"]:
    raise SystemExit("V2 Stage 1 source checksum mismatch")
if "--verify-only" in sys.argv:
    compile(source, "<stage1-source>", "exec")
    print("Verified the V2 Stage 1 source archive")
else:
    sys.path.insert(0, str(folder.parent.parent))
    exec(compile(source, "<stage1-source>", "exec"))
