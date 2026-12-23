"""Sequence-keyed unpaired protein alignments shared by ligand scoring models."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from mosaic.cache import resolve_cache


def alignment_rows(a3m, sequence):
    from mosaic.alphafold.data.parsers import parse_a3m

    parsed = parse_a3m(a3m)
    if not parsed.sequences or parsed.sequences[0] != sequence:
        raise ValueError("MSA query does not match the scored protein sequence")
    seen = set()
    rows = []
    for aligned, deletions in zip(parsed.sequences, parsed.deletion_matrix, strict=True):
        if len(aligned) != len(sequence):
            raise ValueError("MSA row does not match the protein length")
        if aligned not in seen:
            rows.append((aligned, deletions))
            seen.add(aligned)
    return rows


def protein_alignment(sequence, cache=None, max_rows=512):
    """Fetch one ColabFold alignment per sequence and cache a depth-limited A3M."""
    import fcntl

    if max_rows < 2:
        raise ValueError("MSA depth must allow homolog sequences")
    root = resolve_cache(cache, "msa", "ligand-scoring", create=True)
    key = hashlib.sha256(sequence.encode()).hexdigest()
    raw = root / f"{key}.a3m"
    limited = root / f"{key}-{max_rows}.a3m"
    with (root / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not raw.exists():
            from boltz.data.msa.mmseqs2 import run_mmseqs2

            with TemporaryDirectory(dir=root) as work:
                result = run_mmseqs2([sequence], prefix=str(Path(work) / "search"),
                                     use_env=True, use_filter=True, use_pairing=False,
                                     host_url="https://api.colabfold.com")
            a3m = (result[0] if isinstance(result, tuple) else result)[0]
            alignment_rows(a3m, sequence)
            temporary = raw.with_suffix(".partial")
            temporary.write_text(a3m)
            temporary.replace(raw)
        if not limited.exists():
            from mosaic.alphafold.data.parsers import parse_fasta

            a3m = raw.read_text()
            rows = alignment_rows(a3m, sequence)[:max_rows]
            if len(rows) < 2:
                raise ValueError(f"No homologous sequences found for {key}")
            originals, descriptions = parse_fasta(a3m)
            lines = []
            selected = {row for row, _ in rows}
            for original, description in zip(originals, descriptions, strict=True):
                aligned = "".join(aa for aa in original if not aa.islower())
                if aligned in selected:
                    lines.extend((f">{description}", original))
                    selected.remove(aligned)
            temporary = limited.with_suffix(".partial")
            temporary.write_text("\n".join(lines) + "\n")
            temporary.replace(limited)
    return limited.resolve()


def protenix_msa_features(features, sequences, protein_tokens, paths):
    """Build native Protenix MSA channels on protein and ligand token axes."""
    import numpy as np
    from protenix.data.constants import PRO_STD_RESIDUES, STD_RESIDUES_WITH_GAP, PROT_STD_RESIDUES_ONE_TO_THREE

    alphabet = {aa: PRO_STD_RESIDUES[name] for aa, name in PROT_STD_RESIDUES_ONE_TO_THREE.items()}
    gap = STD_RESIDUES_WITH_GAP["-"]
    alphabet["-"] = gap
    query = np.asarray(features["restype"]).argmax(-1)
    profile = np.asarray(features["restype"], dtype=np.float32).copy()
    deletion_mean = np.zeros(len(query), dtype=np.float32)
    columns = np.split(protein_tokens, np.cumsum([len(s) for s in sequences])[:-1])
    groups = {}
    for sequence, path, indices in zip(sequences, paths, columns, strict=True):
        if sequence not in groups:
            rows = alignment_rows(path.read_text(), sequence)
            encoded = np.asarray([[alphabet.get(aa, alphabet["X"]) for aa in row] for row, _ in rows], dtype=np.int32)
            deletions = np.asarray([d for _, d in rows], dtype=np.float32)
            groups[sequence] = (encoded, deletions, [])
        encoded, deletions, copies = groups[sequence]
        if not np.array_equal(encoded[0], query[indices]):
            raise ValueError("Protenix MSA tokens disagree with protein query")
        copies.append(indices)
        profile[indices] = np.eye(profile.shape[-1], dtype=np.float32)[encoded].mean(axis=0)
        deletion_mean[indices] = deletions.mean(axis=0)

    # Unpaired rows have gaps on other protein chains. Homomer copies share
    # their homolog alignment; ligand columns carry native single-token identity.
    template = query.copy()
    template[protein_tokens] = gap
    msa_rows = [query[None, :]]
    deletion_rows = [np.zeros((1, len(query)), dtype=np.float32)]
    for encoded, deletions, copies in groups.values():
        msa = np.repeat(template[None, :], len(encoded) - 1, axis=0)
        deletion = np.zeros(msa.shape, dtype=np.float32)
        for indices in copies:
            msa[:, indices] = encoded[1:]
            deletion[:, indices] = deletions[1:]
        msa_rows.append(msa)
        deletion_rows.append(deletion)
    deletion = np.concatenate(deletion_rows)
    return dict(msa=np.concatenate(msa_rows).astype(np.int32), profile=profile,
                deletion_mean=deletion_mean, has_deletion=(deletion > 0).astype(np.float32),
                deletion_value=(np.arctan(deletion / 3) * (2 / np.pi)).astype(np.float32))
