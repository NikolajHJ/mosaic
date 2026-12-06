"""Stage three official checkpoints. Keep only the BRD4 embedding from ESM-2 3B.

The versioned objects are pinned by byte size and the provider's object ETag.
Every complete local file also gets a SHA-256 receipt. The ESM weights are
downloaded on node-local scratch inside the Mini-ESM allocation.
"""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


SOURCE = Path("/work3/s234818/latentmol/protenix_occupancy/assets/Protenix-510faf9f5cc8fbbbb8d9055934d3fa7e6877c76d")
DEPS = Path("/work3/s234818/latentmol/protenix_occupancy/environment-attempt003/deps")
CACHE = Path("/work3/s234818/mosaic/cache/protenix-seven-native")
ORIGIN = "https://protenix.tos-cn-beijing.volces.com/checkpoint/"
VARIANTS = {
    "mini_default": ("protenix_mini_default_v0.5.0", 537049294, "178e8cb876c1642c406dde18336a2ae5-33"),
    "base_v1": ("protenix_base_default_v1.0.0", 1475950125, "f21d20a2d53ae98265b0025844d14602-88"),
    "mini_esm": ("protenix_mini_esm_v0.5.0", 541640990, "f539e631f52aa3bb78bd9d8380e836d0-33"),
}
ESM_NAME = "esm2_t36_3B_UR50D"
ESM_FILES = {
    "models/" + ESM_NAME + ".pt": (5678116398, "34533353c10c4fe3aceb2c1ad2867827-677"),
    "regression/" + ESM_NAME + "-contact-regression.pt": (6759, "8952a38a650c0d683a46538c054c92f2"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


@contextmanager
def exclusive(path):
    import fcntl  # HPC-only filesystem lock, imported on use.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield


def _fetch_parts(temp, url, size, etag, part_bytes):
    """Download pinned multipart ranges directly into one partial file.

    A partial file shares its eventual disk blocks with the committed object.
    A range only enters the resume journal after all its bytes have arrived.
    """
    journal = temp.with_suffix(".parts.json")
    completed = set()
    if temp.exists() and journal.exists():
        state = json.loads(journal.read_bytes())
        if state["etag"] == etag and temp.stat().st_size == size:
            completed.update(state["completed"])
    parts = (size + part_bytes - 1) // part_bytes
    fd = os.open(temp, os.O_RDWR | os.O_CREAT, 0o640)

    def one_part(index):
        start = index * part_bytes
        stop = min(size, start + part_bytes) - 1
        req = Request(url, headers={"Range": f"bytes={start}-{stop}", "If-Match": '"' + etag + '"'})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=90) as src:
                    if (src.status != 206 or src.headers.get("ETag", "").strip('"') != etag or
                            src.headers.get("Content-Range") != f"bytes {start}-{stop}/{size}"):
                        raise ValueError("Provider changed range or checkpoint identity")
                    offset = start
                    for block in iter(lambda: src.read(1 << 20), b""):
                        if offset + len(block) > stop + 1 or os.pwrite(fd, block, offset) != len(block):
                            raise OSError("Unexpected range length or short disk write")
                        offset += len(block)
                    if offset != stop + 1:
                        raise OSError("Incomplete checkpoint range")
                return index
            except (URLError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    try:
        os.ftruncate(fd, size)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(one_part, i) for i in range(parts) if i not in completed]
            for result in as_completed(futures):
                completed.add(result.result())
                atomic_json(journal, dict(etag=etag, completed=sorted(completed)))
    finally:
        os.close(fd)
    return journal


def fetch(directory, url, size, etag, part_bytes):
    """Resume an interrupted download only from the same authenticated object."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / url.rsplit("/", 1)[1]
    receipt = path.with_suffix(".receipt.json")
    with exclusive(path.with_suffix(".lock")):
        if path.is_file() and receipt.is_file():
            record = json.loads(receipt.read_bytes())
            if (path.stat().st_size == size and record["url"] == url and record["etag"] == etag
                    and record["sha256"] == sha256(path)):
                return path, record
            raise ValueError(f"Previously authenticated checkpoint changed: {path}")
        temp = path.with_suffix(".partial")
        offset = temp.stat().st_size if temp.exists() else 0
        journal = None
        if url.startswith(ORIGIN):
            journal = _fetch_parts(temp, url, size, etag, part_bytes)
        elif offset < size:
            request = Request(url, headers={"If-Match": '"' + etag + '"',
                                            **({"Range": f"bytes={offset}-"} if offset else {})})
            with urlopen(request, timeout=120) as src:
                if (src.headers.get("ETag", "").strip('"') != etag
                        or (offset and (src.status != 206 or
                            not src.headers.get("Content-Range", "").startswith(f"bytes {offset}-")))):
                    raise ValueError("Provider checkpoint identity/range changed")
                with temp.open("ab" if offset else "wb") as dst:
                    shutil.copyfileobj(src, dst, length=4 << 20)
        if temp.stat().st_size != size:
            raise ValueError(f"Incomplete file {temp}, retry staging")
        digest = hashlib.sha256()
        part_hashes = []
        with temp.open("rb") as file:
            for block in iter(lambda: file.read(part_bytes), b""):
                digest.update(block)
                part_hashes.append(hashlib.md5(block).digest())
        local_etag = (hashlib.md5(b"".join(part_hashes)).hexdigest() + "-" + str(len(part_hashes))
                      if "-" in etag else part_hashes[0].hex())
        if local_etag != etag:
            raise ValueError(f"Downloaded bytes differ from pinned object ETag: {path.name}")
        record = dict(url=url, bytes=size, etag=etag, sha256=digest.hexdigest())
        atomic_json(receipt, record)
        temp.replace(path)
        if journal is not None:
            journal.unlink(missing_ok=True)
        return path, record


def stage_variant(name, directory=CACHE):
    variant, size, tag = VARIANTS[name]
    return fetch(directory, ORIGIN + variant + ".pt", size, tag, 16 << 20)


def protein_embedding(sequence, directory=CACHE):
    """Use the same fair-esm loader and final-layer extraction as upstream."""
    import torch
    from protenix.data.esm.compute_esm import compute_ESM_embeddings, load_esm_model

    sequence_hash = hashlib.sha256(sequence.encode("ascii")).hexdigest()
    path = directory / ("brd4-esm2-3b-" + sequence_hash + ".pt")
    metadata = path.with_suffix(".json")
    with exclusive(path.with_suffix(".lock")):
        if not path.is_file() or not metadata.is_file():
            scratch = Path(os.environ.get("TMPDIR", "/tmp")).resolve()
            if str(scratch).startswith(("/work", "/zhome", "/home")):
                scratch = Path("/tmp")
            if shutil.disk_usage(scratch).free < (6100 << 20):
                raise OSError(f"ESM embedding requires 6 GiB free temporary space in {scratch}")
            with tempfile.TemporaryDirectory(prefix="seven-protenix-esm-", dir=scratch) as tmp:
                tmp = Path(tmp)
                receipts = []
                for part, (size, tag) in ESM_FILES.items():
                    _, record = fetch(tmp, "https://dl.fbaipublicfiles.com/fair-esm/" + part, size, tag, 8 << 20)
                    receipts.append(record)
                # fair-esm's original checkpoints store their architecture configuration as Python types.
                # Only allow its legacy loader after authenticating both full files above.
                original = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
                os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
                try:
                    net, alphabet = load_esm_model("esm2-3b", str(tmp))
                    rows = compute_ESM_embeddings("esm2-3b", net, alphabet, ["brd4"], [sequence], str(tmp))
                finally:
                    if original is None:
                        os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
                    else:
                        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = original
                embedding = rows["brd4"].detach().cpu().float().contiguous()
                if embedding.shape != (len(sequence), 2560) or not embedding.isfinite().all() or not embedding.any():
                    raise ValueError("Invalid ESM embedding")
                del net, alphabet, rows
                torch.cuda.empty_cache()
                staged = path.with_suffix(".partial")
                torch.save(embedding, staged)
                atomic_json(metadata, dict(sequence_sha256=sequence_hash, shape=list(embedding.shape),
                                           weights=receipts, layer=36, sha256=sha256(staged)))
                staged.replace(path)
        info = json.loads(metadata.read_bytes())
        if info["sequence_sha256"] != sequence_hash or sha256(path) != info["sha256"]:
            raise ValueError("Cached BRD4 ESM embedding differs from receipt")
        return torch.load(path, map_location="cpu", weights_only=True), info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", choices=tuple(VARIANTS), nargs="+")
    cli.add_argument("--cache", type=Path, default=CACHE)
    args = cli.parse_args()
    for name in args.names:
        print(json.dumps(stage_variant(name, args.cache)[1]), flush=True)
