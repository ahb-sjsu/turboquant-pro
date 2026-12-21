"""Crash-safe writes and confined shard paths (issue #369).

An interrupted manifest rewrite left a truncated manifest.json and the sharded
index could not be opened; side files were rewritten in place; a manifest could
name shard paths outside the index directory."""

import json
import os

import numpy as np
import pytest

from turboquant_pro import _atomic
from turboquant_pro.sharded_index import ShardedIndex

X = np.random.default_rng(0).standard_normal((4000, 32)).astype(np.float32)


def test_failed_write_leaves_the_old_file_and_no_temp(tmp_path, monkeypatch):
    path = tmp_path / "doc.json"
    _atomic.write_json(path, {"v": 1})

    class Boom(Exception):
        pass

    with pytest.raises(Boom):
        with _atomic.atomic_open(path, "w", encoding="utf-8") as f:
            f.write('{"v": 2, "trunc')
            raise Boom
    assert json.loads(path.read_text(encoding="utf-8")) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["doc.json"]


def test_unserializable_document_leaves_the_old_file(tmp_path):
    path = tmp_path / "doc.json"
    _atomic.write_json(path, {"v": 1})
    with pytest.raises(TypeError):
        _atomic.write_json(path, {"v": object()})
    assert json.loads(path.read_text(encoding="utf-8")) == {"v": 1}


def test_interrupted_ivf_build_keeps_the_index_openable(tmp_path, monkeypatch):
    out = str(tmp_path / "shards")
    sh = ShardedIndex.create(X, out, shard_size=1000)
    manifest = os.path.join(out, "manifest.json")

    real = _atomic.os.replace

    def crash_on_manifest(src, dst):
        if str(dst).endswith("manifest.json"):
            raise KeyboardInterrupt  # the process dies before the rename
        return real(src, dst)

    monkeypatch.setattr(_atomic.os, "replace", crash_on_manifest)
    with pytest.raises(KeyboardInterrupt):
        sh.build_ivf(nlist=8)
    monkeypatch.undo()
    back = ShardedIndex.open(manifest)
    ids, _ = back.search(X[:3], k=1)
    assert ids.shape == (3, 1)
    assert not [p for p in os.listdir(out) if p.endswith(".tmp")]


@pytest.mark.parametrize("bad", ["../elsewhere.tqe", "/abs/shard.tqe", ""])
def test_manifest_shard_paths_must_stay_inside(tmp_path, bad):
    out = str(tmp_path / "shards")
    ShardedIndex.create(X, out, shard_size=2000)
    manifest = os.path.join(out, "manifest.json")
    man = json.load(open(manifest, encoding="utf-8"))
    man["shards"][1]["path"] = bad
    json.dump(man, open(manifest, "w", encoding="utf-8"))
    with pytest.raises(ValueError, match="shard path"):
        ShardedIndex.open(manifest)


def test_pca_save_keeps_the_npz_suffix_rule(tmp_path):
    from turboquant_pro import PCAMatryoshka

    pca = PCAMatryoshka(input_dim=32, output_dim=8)
    pca.fit(X[:500])
    pca.save(str(tmp_path / "model"))
    assert (tmp_path / "model.npz").exists()
    back = PCAMatryoshka.load(str(tmp_path / "model.npz"))
    np.testing.assert_array_equal(back._components, pca._components)
