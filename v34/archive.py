"""Export measured traces losslessly and a small replay of the soup trial."""

import json

import numpy as np

from .identify import ROOT


def rows():
    for pattern in (
        "*-paired-*.jsonl",
        "*-transfer.jsonl",
        "*-stress.jsonl",
        "*-check?.jsonl",
    ):
        for p in sorted(ROOT.glob(pattern)):
            yield from map(json.loads, p.read_text().splitlines())


def pack():
    import zipfile

    import cv2

    traces = {}
    with zipfile.ZipFile(ROOT / "replay.zip", "w") as z:
        for r in rows():
            tag = r["tag"]
            with np.load(ROOT / (tag + ".npz")) as data:
                traces[tag] = data["trace"]
                if (
                    r["level"] == "ordinary"
                    and r["case"] == 0
                    and r["init"] == 1
                    and r["method"] in ("original", "none", "search")
                ):
                    for i, img in enumerate(data["frames"]):
                        ok, buf = cv2.imencode(
                            ".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 91]
                        )
                        assert ok
                        z.writestr(f"{tag}/{i:03}.jpg", buf.tobytes())
    np.savez_compressed(ROOT / "traces.npz", **traces)
    print(len(traces))


if __name__ == "__main__":
    pack()
