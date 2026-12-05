"""Build only the Base Newton extension of the sealed 100-seed Tiny comparison."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

TINY_MANIFEST = "760184573363c39e54330fc453fc950634dcc5b5ea8326b1cc86f3296c022178"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(tiny, out, cache):
    manifest = (tiny/"sources.sha256").read_bytes()
    if digest(manifest) != TINY_MANIFEST:
        raise ValueError("Unknown Tiny cohort")
    files = {}
    for line in manifest.decode().splitlines():
        sha, name = line.split()
        data = (tiny/name).read_bytes()
        if digest(data) != sha:
            raise ValueError(f"Changed Tiny input: {name}")
        files[name] = data
    for name in ("run_cohort.sh", "cohort_worker.py", "cohort_gate.py", "base_native.py", "model_assets.py"):
        files[name] = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
    config = json.loads(files["cohort.json"])
    config.update(seeds=10, scorer="base", tiny_manifest=TINY_MANIFEST, cache_dir=cache)
    files["cohort.json"] = json.dumps(config, indent=2).encode()
    files["sources.sha256"] = "".join(f"{digest(v)}  {k}\n" for k,v in files.items()).encode()
    out.mkdir()
    with tarfile.open(out/"bundle.tar.gz", "w:gz") as tar:
        for k,v in files.items():
            (out/k).write_bytes(v)
            tar.add(out/k, arcname=k)
    print(digest(files["sources.sha256"]))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
