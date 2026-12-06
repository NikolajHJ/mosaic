import json

import numpy as np
import pytest

from latentmol.trajectory_io import create_trace, read_trace, write_states


def test_compressed_and_legacy_logs_match_and_cannot_be_overwritten(tmp_path):
    rows = [dict(step=i, x=[0.12345678912345679] * 20) for i in range(128)]
    legacy = tmp_path / "old.jsonl"
    legacy.write_text("".join(json.dumps(row) + "\n" for row in rows))
    plain, new = tmp_path / "new.jsonl", tmp_path / "new.jsonl.gz"
    with create_trace(plain) as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
            stream.flush()
    assert new.stat().st_size < legacy.stat().st_size
    for path in (plain, new, legacy):
        assert list(read_trace(path)) == rows
        with pytest.raises(FileExistsError):
            create_trace(path)
    plain.write_text("{}\n")
    with pytest.raises(ValueError, match="Ambiguous"):
        list(read_trace(new))


def test_state_block_roundtrips_original_dtype_bits_and_static_indices(tmp_path):
    batch = dict(steps=np.arange(200, 300), latent=np.zeros((100, 8), dtype="<f4"),
                 labels=np.ones((100, 32), dtype=np.int8))
    batch["latent"][0, :3] = [np.nan, -0.0, np.inf]
    metadata = dict(upper_left=np.arange(32))
    compressed = write_states(tmp_path, **batch, metadata=metadata)
    assert compressed.name == "states-000200-000299.npz"
    old = tmp_path / "legacy.npz"
    np.savez(old, **batch, **metadata)
    assert compressed.stat().st_size < old.stat().st_size
    with np.load(compressed, allow_pickle=False) as actual, np.load(old, allow_pickle=False) as expected:
        assert set(actual.files) == set(expected.files)
        for name in actual.files:
            assert actual[name].dtype == expected[name].dtype
            assert actual[name].shape == expected[name].shape
            assert actual[name].tobytes() == expected[name].tobytes()
    with pytest.raises(FileExistsError):
        write_states(tmp_path, **batch)


def test_failed_write_leaves_no_visible_batch_or_temporary_file(tmp_path, monkeypatch):
    def fail(stream, **arrays):
        stream.write(b"incomplete")
        raise OSError("full")

    monkeypatch.setattr(np, "savez_compressed", fail)
    with pytest.raises(ValueError, match="non-object"):
        write_states(tmp_path, steps=[1], data=[None])
    with pytest.raises(OSError, match="full"):
        write_states(tmp_path, steps=[1], data=[1])
    assert not list(tmp_path.iterdir())
