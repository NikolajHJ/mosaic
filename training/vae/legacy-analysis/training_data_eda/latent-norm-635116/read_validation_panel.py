from pathlib import Path
import argparse
import base64
from contextlib import ExitStack
import json
import random
import struct

parser = argparse.ArgumentParser(description="Export the fixed 5,000-graph validation panel to stdout.")
parser.add_argument("--view", type=Path, required=True)
view = parser.parse_args().view
manifest = json.loads((view / "manifest.json").read_text())
dataset_sha256 = "64247d04ec1f94d00320bb1e5a0d9c5540419eb37830050d3100775bf4385e18"
assert manifest["dataset_sha256"] == dataset_sha256
source = Path(manifest["provenance"]["parent_cache"])
base = manifest["provenance"]["source_counts"]["val"]
count = manifest["counts"]["val"]
seed = 20261126
indices = sorted(random.Random(seed).sample(range(count), k=5000))
header = struct.Struct("<BH")
records = []
with ExitStack() as stack:
    maps = {split: [stack.enter_context((source / f"{split}.{ext}.bin").open("rb"))
                    for ext in ("offsets", "graphs")] for split in ("val", "train")}
    extra = stack.enter_context((view / "val-added.u32").open("rb"))
    for row in indices:
        if row < base:
            split, idx = "val", row
        else:
            extra.seek((row - base) * 4)
            split, idx = "train", struct.unpack("<I", extra.read(4))[0]
        offsets, graphs = maps[split]
        offsets.seek(idx * 8)
        start, stop = struct.unpack("<QQ", offsets.read(16))
        graphs.seek(start)
        record = graphs.read(stop - start)
        size, bonds = header.unpack_from(record)
        prefix = header.size + 2 * size + 3 * bonds
        assert 1 <= size <= 50 and prefix < len(record)
        records.append([row, base64.b64encode(record[:prefix]).decode("ascii")])
print(json.dumps(dict(dataset_sha256=dataset_sha256, split="val", population=count, seed=seed,
                      sampling="random.Random.sample without replacement", spec=manifest["spec"], records=records),
                 separators=(",", ":")))
