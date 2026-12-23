"""Benchmark chunked Protenij triangle attention against saved Base scores."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from score_base import METRICS, finite_score, read_result, score
from score_panel import save


CHUNKS = (16, 32, 64)
TARGET = "Q04609"


def install_triangle_chunks(chunk_size):
    import jax
    import jax.numpy as jnp
    from protenix.protenij import TriangleAttention

    def chunked_attention(self, x, mask):
        if mask is None:
            mask = jnp.ones_like(x, shape=x.shape[:-1])
        if not self.starting:
            x = jnp.swapaxes(x, -3, -2)
            mask = jnp.swapaxes(mask, -2, -1)
        x = self.layer_norm(x)
        triangle_bias = jnp.moveaxis(self.linear(x), -1, -3)[..., None, :, :, :]

        # Keep the global triangle bias, but combine it with mask bias locally.
        rows = jnp.moveaxis(x, -3, 0)
        masks = jnp.moveaxis(mask, -2, 0)

        def attention(row_chunk, mask_chunk):
            row_chunk = jnp.moveaxis(row_chunk, 0, -3)
            mask_chunk = jnp.moveaxis(mask_chunk, 0, -2)
            mask_bias = (self.inf * (mask_chunk - 1))[..., :, None, None, :]
            result = self.mha(q_x=row_chunk, kv_x=row_chunk,
                              biases=[mask_bias, triangle_bias])
            return jnp.moveaxis(result, -3, 0)

        count = rows.shape[0]
        whole = count // chunk_size * chunk_size
        parts = []
        if whole:
            blocks = rows[:whole].reshape((-1, chunk_size, *rows.shape[1:]))
            mask_blocks = masks[:whole].reshape((-1, chunk_size, *masks.shape[1:]))
            result = jax.lax.map(lambda inputs: attention(*inputs), (blocks, mask_blocks))
            parts.append(result.reshape((whole, *rows.shape[1:])))
        if whole < count:
            parts.append(attention(rows[whole:], masks[whole:]))
        x = jnp.moveaxis(jnp.concatenate(parts, axis=0), 0, -3)
        return x if self.starting else jnp.swapaxes(x, -3, -2)

    TriangleAttention.__call__ = chunked_attention


def reference_pairs(reference):
    with (reference / "scores.tsv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream, delimiter="\t")
                if row["uniprot"] == TARGET]
    if len(rows) != 11 or any(not finite_score(row["base_" + key])
                              for row in rows for key in METRICS):
        raise ValueError("Expected 11 complete reference assignments")
    return rows


def worker(args):
    import score_base

    original_loader = score_base.load_base

    def load_chunked(assets, checkpoint):
        model = original_loader(assets, checkpoint)
        install_triangle_chunks(args.chunk)
        return model

    score_base.load_base = load_chunked
    pairs = [f"{TARGET}/pairs/{row['pair_id']}" for row in reference_pairs(args.reference)]
    score(SimpleNamespace(output=args.output, source=args.source, assets=args.assets,
                          checkpoint=args.checkpoint, no_msa=True, msa_cache=None, msa_depth=512), pairs)


def gpu_memory(pid):
    query = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return sum(int(fields[1]) for line in query.stdout.splitlines()
               if len(fields := line.split(",")) == 2 and fields[0].strip() == str(pid)
               and fields[1].strip().isdigit())


def benchmark(args):
    args.output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "worker",
               "--chunk", str(args.chunk), "--source", str(args.source),
               "--reference", str(args.reference), "--output", str(args.output),
               "--assets", str(args.assets), "--checkpoint", str(args.checkpoint)]
    start = time.monotonic()
    process = subprocess.Popen(command)
    peak = 0
    samples = 0
    with (args.output / "gpu-memory.tsv").open("w") as stream:
        stream.write("elapsed_seconds\tprocess_gpu_memory_mib\n")
        try:
            while process.poll() is None:
                used = gpu_memory(process.pid)
                peak = max(peak, used)
                samples += 1
                stream.write(f"{time.monotonic() - start:.3f}\t{used}\n")
                stream.flush()
                time.sleep(1)
        except BaseException:
            process.terminate()
            process.wait()
            raise
    save(args.output / "benchmark.json",
         {"chunk_size": args.chunk, "runtime_seconds": time.monotonic() - start,
          "peak_sampled_gpu_memory_mib": peak, "memory_samples": samples,
          "exit_code": process.returncode})
    if process.returncode:
        raise SystemExit(process.returncode)


def collect(args):
    rows = reference_pairs(args.reference)
    summaries = []
    with (args.output / "score-comparison.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=(
            "chunk_size", "uniprot", "pair_id", "metric", "reference", "chunked",
            "absolute_difference", "error"))
        writer.writeheader()
        for size in CHUNKS:
            folder = args.output / f"chunk-{size}"
            receipt = folder / "benchmark.json"
            summary = json.loads(receipt.read_text()) if receipt.exists() else {"chunk_size": size}
            diffs = {key: [] for key in METRICS}
            complete = 0
            for row in rows:
                result = read_result(folder, f"{TARGET}/pairs/{row['pair_id']}")
                complete += all(finite_score(result.get(key)) for key in METRICS)
                for key in METRICS:
                    old = float(row["base_" + key])
                    value = result.get(key)
                    diff = abs(float(value) - old) if finite_score(value) else None
                    if diff is not None:
                        diffs[key].append(diff)
                    writer.writerow({"chunk_size": size, "uniprot": TARGET,
                                     "pair_id": row["pair_id"], "metric": key,
                                     "reference": old, "chunked": value, "absolute_difference": diff,
                                     "error": result.get("contact_error") or result.get("pae_error")
                                     or result.get("scoring_error")})
            summary.update(complete_assignments=complete,
                           max_absolute_difference={key: max(values, default=None)
                                                    for key, values in diffs.items()})
            summaries.append(summary)
    save(args.output / "summary.json", summaries)
    print(json.dumps(summaries, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("worker", "benchmark", "collect"))
    parser.add_argument("--chunk", type=int, choices=CHUNKS)
    for name in ("source", "reference", "output", "assets", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.stage in ("benchmark", "worker") and args.chunk is None:
        parser.error("--chunk is required for scoring")
    {"benchmark": benchmark, "worker": worker, "collect": collect}[args.stage](args)


if __name__ == "__main__":
    main()
