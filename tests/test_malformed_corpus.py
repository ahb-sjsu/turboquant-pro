"""Every Python reader refuses every file of the malformed corpus, cleanly.

The corpus is ``tests/malformed/make_corpus.py`` (the Rust reader runs the same
files in the rust-reader workflow). Clean means ``ValueError`` (which
``IndexCorruptionError`` is) within seconds: never a crash, a huge allocation,
a ``RecursionError`` or minutes of rotation work (issue #367).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import time

import pytest

from turboquant_pro import format as tqf
from turboquant_pro.hnsw import CompressedHNSW
from turboquant_pro.index import TQEIndex
from turboquant_pro.index_file import verify_sections
from turboquant_pro.pgvector import TurboQuantPGVector

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


corpus_mod = _load(
    "tqp_malformed_corpus", ROOT / "tests" / "malformed" / "make_corpus.py"
)
reader = _load("tqe1_reference_reader", ROOT / "contrib" / "tqe1_reader.py")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = tmp_path_factory.mktemp("malformed")
    return out, corpus_mod.build(str(out))


def _refused(fn, path, seconds=10.0):
    t0 = time.perf_counter()
    with pytest.raises(ValueError):
        fn(str(path))
    assert time.perf_counter() - t0 < seconds, f"{fn.__name__} took too long on {path}"


def _tqe_parse(path):
    return tqf.unpack_batch(pathlib.Path(path).read_bytes())


def _ref_parse(path):
    return reader.read_records(pathlib.Path(path).read_bytes())


def _open_ram(path):
    return TQEIndex.open(path)


def _open_mmap(path):
    return TQEIndex.open(path, mmap=True, verify=True)


def _hnsw_load(path):
    return CompressedHNSW.load(path, TurboQuantPGVector(dim=32, bits=3, seed=5))


def test_corpus_covers_every_kind(corpus):
    _, manifest = corpus
    assert {m["kind"] for m in manifest.values()} == {"tqe", "tqix", "tqhnsw"}
    assert len(manifest) >= 20


def test_every_reader_refuses_every_file(corpus):
    out, manifest = corpus
    for name, m in sorted(manifest.items()):
        path = out / name
        if m["kind"] == "tqe":
            if m["stage"] == "parse":
                _refused(_tqe_parse, path)
                _refused(_ref_parse, path)
            _refused(reader.decode_file, path)
        elif m["kind"] == "tqix":
            _refused(_open_ram, path)
            _refused(_open_mmap, path)
        else:
            _refused(_hnsw_load, path)


def test_layout_errors_are_caught_before_any_crc(corpus):
    out, _ = corpus
    for name in ("tqix_overlap_bomb.tqix", "tqix_section_in_directory.tqix"):
        _refused(verify_sections, out / name, seconds=2.0)


def test_one_quantizers_batch_decodes_within_the_budget(tmp_path):
    """The budget counts distinct rotations, not records."""
    import numpy as np

    q = TurboQuantPGVector(dim=256, bits=3, seed=3)
    x = np.random.default_rng(0).standard_normal((50, 256)).astype(np.float32)
    p = tmp_path / "ok.tqe"
    p.write_bytes(tqf.pack_batch([q.compress_embedding(v) for v in x]))
    assert reader.decode_file(str(p)).shape == (50, 256)
