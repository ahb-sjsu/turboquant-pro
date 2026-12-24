"""The method families of the issue #378 benchmark and their registered grid.

A *build* is one stored index. A *search point* is one setting of the knobs a
search takes on that index. ``FAMILIES[name]`` gives, for an arm:

- ``builds(meta)``            the registered builds, each a dict with an ``id``;
- ``searches(build, meta)``   the registered search points of a build, each a
  dict with an ``id`` and a ``rerank`` factor (0 = none);
- ``build(...)``, ``load(...)``, ``search(...)``.

``search`` returns ``kk`` candidate row numbers per query (-1 pads). When a
search point has ``rerank = r > 0`` the harness asks for ``kk = 10 r``
candidates and re-scores them exactly from the float32 rows, with one routine
shared by every family (``common.rerank``); ScaNN reorders natively instead and
SVS and usearch are run as they are. Peer libraries are imported inside the
functions, so a family whose library is missing fails alone.
"""

from __future__ import annotations

import os

import numpy as np
from common import K, nlist_for, train_rows

NPROBES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
FLAT_TRAIN = 200_000
TQ_BLOCK = 200_000  # TQEIndex.create fits its basis on this many leading rows
TQ_ONE_SHOT_ROWS = 2_000_000


def _ivf_train(corpus, n, nlist, seed):
    return np.ascontiguousarray(corpus[train_rows(n, 40 * nlist, seed)], np.float32)


def _flat_train(corpus, n, seed):
    return np.ascontiguousarray(corpus[train_rows(n, FLAT_TRAIN, seed)], np.float32)


def _pad(ids, kk):
    ids = np.asarray(ids, dtype=np.int64)
    if ids.ndim == 1:
        ids = ids[None, :]
    if ids.shape[1] < kk:
        ids = np.pad(ids, ((0, 0), (0, kk - ids.shape[1])), constant_values=-1)
    return ids[:, :kk]


def _reranks(values):
    return [{"id": f"r{r}", "rerank": r} for r in values]


def _probe_points(reranks, extra=()):
    pts = [
        {"id": f"p{p}-r{r}", "nprobe": p, "rerank": r} for p in NPROBES for r in reranks
    ]
    return pts + list(extra)


class Family:
    name = ""
    modules: tuple = ()

    def preload(self):
        """Import the family's libraries, so their own memory is in the baseline
        that the index's resident memory is measured against."""
        import importlib

        for m in self.modules:
            importlib.import_module(m)

    def builds(self, meta):
        raise NotImplementedError

    def searches(self, build, meta):
        raise NotImplementedError

    def build(self, cfg, corpus, meta, threads, out, seed):
        raise NotImplementedError

    def load(self, cfg, meta, out, threads):
        raise NotImplementedError

    def search(self, h, q, kk, sp, threads):
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# turboquant-pro                                                              #
# --------------------------------------------------------------------------- #
def _tq_warm(ivf: bool) -> None:
    """Build and search a throwaway index of random rows, so that everything the
    library loads on first use (the compiled kernel, lazily imported modules) is
    in the memory baseline and not in the index's figure. The rows are few (64 KB)
    because memory the throwaway frees can be reused by the index measured next."""
    from turboquant_pro import TQEIndex
    from turboquant_pro.ivf import IVFIndex

    x = np.random.default_rng(0).standard_normal((512, 32)).astype(np.float32)
    if ivf:
        ix = IVFIndex.create(x, bits=4, nlist=4, seed=0, keep_originals=False)
        ix.search(x[:4], k=K, nprobe=2, mode="fast")
    else:
        ix = TQEIndex.create(x, bits=4, seed=0, keep_originals=False)
        ix.search(x[:4], k=K, mode="fast")


def _tq_dims(d):
    return [d] if d <= 256 else [d, d // 2, d // 4]


class TQFlat(Family):
    modules = ("turboquant_pro", "turboquant_pro.ivf", "turboquant_pro._adc")
    name = "tq-flat"

    def preload(self):
        super().preload()
        _tq_warm(ivf=False)

    def builds(self, meta):
        d = meta["dim"]
        return [
            {
                "id": f"b{b}-" + ("full" if od == d else f"d{od}"),
                "bits": b,
                "out_dim": od,
            }
            for b in (2, 3, 4)
            for od in _tq_dims(d)
        ]

    def searches(self, build, meta):
        return _reranks((0, 2, 5, 10))

    def build(self, cfg, corpus, meta, threads, out, seed):
        from turboquant_pro import TQEIndex

        # A corpus above TQ_ONE_SHOT_ROWS is coded in blocks (Amendment 2): the
        # one-shot build peaks at several times the corpus in memory. The basis is
        # fitted on the first TQ_BLOCK rows either way, so the two builds agree up
        # to float rounding in the projection.
        n = meta["n"]
        first = n if n <= TQ_ONE_SHOT_ROWS else TQ_BLOCK
        idx = TQEIndex.create(
            corpus[:first],
            output_dim=cfg["out_dim"],
            bits=cfg["bits"],
            seed=seed,
            metric=meta["metric"],
            keep_originals=False,
            train_cap=TQ_BLOCK,
        )
        for s in range(first, n, TQ_BLOCK):
            idx.add(corpus[s : s + TQ_BLOCK])
        idx.save(os.path.join(out, "index.tqe"))

    def load(self, cfg, meta, out, threads):
        from turboquant_pro import TQEIndex

        return TQEIndex.open(os.path.join(out, "index.tqe"))

    def search(self, h, q, kk, sp, threads):
        return _pad(h.search(q, k=kk, mode="fast")[0], kk)


class TQIVF(Family):
    modules = ("turboquant_pro", "turboquant_pro.ivf", "turboquant_pro._adc")
    name = "tq-ivf"

    def preload(self):
        super().preload()
        _tq_warm(ivf=True)

    def builds(self, meta):
        if meta["metric"] != "cosine":
            return []  # IVFIndex scores cosine only: reported as not supported
        d = meta["dim"]
        dims = [d] if d <= 256 else [d, d // 2]
        return [
            {
                "id": f"b{b}-" + ("full" if od == d else f"d{od}"),
                "bits": b,
                "out_dim": od,
            }
            for b in (3, 4)
            for od in dims
        ]

    def searches(self, build, meta):
        return _probe_points(
            (0, 5),
            [{"id": f"adaptive-r{r}", "nprobe": None, "rerank": r} for r in (0, 5)],
        )

    def build(self, cfg, corpus, meta, threads, out, seed):
        from turboquant_pro.ivf import IVFIndex

        ivf = IVFIndex.create(
            corpus,
            output_dim=cfg["out_dim"],
            bits=cfg["bits"],
            nlist=nlist_for(meta["n"]),
            seed=seed,
            keep_originals=False,
        )
        ivf.save(os.path.join(out, "index.ivf"))

    def load(self, cfg, meta, out, threads):
        from turboquant_pro.ivf import IVFIndex

        return IVFIndex.open(os.path.join(out, "index.ivf"))

    def search(self, h, q, kk, sp, threads):
        return _pad(h.search(q, k=kk, nprobe=sp["nprobe"], mode="fast")[0], kk)


# --------------------------------------------------------------------------- #
# FAISS                                                                       #
# --------------------------------------------------------------------------- #
def _faiss_metric(meta, native_l2=False):
    import faiss

    if meta["metric"] == "l2" or native_l2:
        return faiss.METRIC_L2  # on normalized rows L2 ranks as cosine does
    return faiss.METRIC_INNER_PRODUCT


class _Faiss(Family):
    modules = ("faiss",)
    native_l2 = False

    def make(self, cfg, meta):
        raise NotImplementedError

    def is_ivf(self, cfg):
        return bool(cfg.get("ivf"))

    def build(self, cfg, corpus, meta, threads, out, seed):
        import faiss

        faiss.omp_set_num_threads(threads)
        ix = self.make(cfg, meta)
        n = meta["n"]
        if not ix.is_trained:
            if self.is_ivf(cfg):
                faiss.extract_index_ivf(ix).cp.seed = seed
                ix.train(_ivf_train(corpus, n, nlist_for(n), seed))
            else:
                ix.train(_flat_train(corpus, n, seed))
        for s in range(0, n, 500_000):
            ix.add(np.ascontiguousarray(corpus[s : s + 500_000], np.float32))
        faiss.write_index(ix, os.path.join(out, "index.faiss"))

    def load(self, cfg, meta, out, threads):
        import faiss

        faiss.omp_set_num_threads(threads)
        return faiss.read_index(os.path.join(out, "index.faiss"))

    def search(self, h, q, kk, sp, threads):
        import faiss

        if "nprobe" in sp:
            faiss.extract_index_ivf(h).nprobe = int(sp["nprobe"])
        return _pad(h.search(q, kk)[1], kk)

    def searches(self, build, meta):
        return _probe_points((0, 5)) if self.is_ivf(build) else _reranks((0, 5))


class FaissFlat(_Faiss):
    name = "faiss-flat"

    def builds(self, meta):
        return [{"id": "flat"}]

    def searches(self, build, meta):
        return _reranks((0,))

    def make(self, cfg, meta):
        import faiss

        return faiss.IndexFlat(meta["dim"], _faiss_metric(meta))


class FaissSQ(_Faiss):
    name = "faiss-sq"

    def builds(self, meta):
        return [
            {"id": "sq4", "qt": "QT_4bit"},
            {"id": "sq8", "qt": "QT_8bit"},
            {"id": "sq4fs", "factory": "SQ4fs"},
        ]

    def make(self, cfg, meta):
        import faiss

        if "factory" in cfg:
            return faiss.index_factory(meta["dim"], cfg["factory"], _faiss_metric(meta))
        return faiss.IndexScalarQuantizer(
            meta["dim"], getattr(faiss.ScalarQuantizer, cfg["qt"]), _faiss_metric(meta)
        )


class FaissTurboQ(_Faiss):
    """FAISS's own TurboQuant: the ``QT_{b}bit_tq`` scalar quantizer types
    (factory ``SQtq{b}``), flat at 2 to 5 bits and under IVF at 4 bits."""

    name = "faiss-turboq"

    def builds(self, meta):
        flat = [{"id": f"tq{b}", "qt": f"QT_{b}bit_tq"} for b in (2, 3, 4, 5)]
        return flat + [{"id": "ivf-tq4", "ivf": True, "sq": "SQtq4"}]

    def make(self, cfg, meta):
        import faiss

        if cfg.get("ivf"):
            return faiss.index_factory(
                meta["dim"],
                f"IVF{nlist_for(meta['n'])},{cfg['sq']}",
                _faiss_metric(meta),
            )
        return faiss.IndexScalarQuantizer(
            meta["dim"], getattr(faiss.ScalarQuantizer, cfg["qt"]), _faiss_metric(meta)
        )


class FaissPQfs(_Faiss):
    name = "faiss-pqfs"

    def builds(self, meta):
        d = meta["dim"]
        out = []
        for m in (d // 2, d // 4):
            if d % m:
                continue
            out.append({"id": f"pq{m}", "m": m})
            out.append({"id": f"ivf-pq{m}", "m": m, "ivf": True})
        return out

    def make(self, cfg, meta):
        import faiss

        fs = f"PQ{cfg['m']}x4fs"
        if cfg.get("ivf"):
            fs = f"IVF{nlist_for(meta['n'])},{fs}"
        return faiss.index_factory(meta["dim"], fs, _faiss_metric(meta))


class FaissRaBitQ(_Faiss):
    """FAISS IVF RaBitQ in its native L2 metric, plain and fast-scan."""

    name = "faiss-rabitq"
    native_l2 = True

    def builds(self, meta):
        return [
            {"id": "rabitq1", "ivf": True, "q": "RaBitQ"},
            {"id": "rabitq2", "ivf": True, "q": "RaBitQ2"},
            {"id": "rabitq4", "ivf": True, "q": "RaBitQ4"},
            {"id": "rabitqfs1", "ivf": True, "q": "RaBitQfs"},
            {"id": "rabitqfs4", "ivf": True, "q": "RaBitQfs4"},
        ]

    def make(self, cfg, meta):
        import faiss

        return faiss.index_factory(
            meta["dim"], f"IVF{nlist_for(meta['n'])},{cfg['q']}", faiss.METRIC_L2
        )


# --------------------------------------------------------------------------- #
# rabitqlib                                                                   #
# --------------------------------------------------------------------------- #
class RaBitQLib(Family):
    modules = ("rabitqlib",)
    name = "rabitqlib"

    def builds(self, meta):
        return [{"id": f"b{b}", "nbits": b} for b in (1, 2, 4)]

    def searches(self, build, meta):
        return _probe_points((0, 5))

    def build(self, cfg, corpus, meta, threads, out, seed):
        import rabitqlib

        n, nlist = meta["n"], nlist_for(meta["n"])
        ix = rabitqlib.IvfIndex(
            meta["dim"], nlist, nbits=cfg["nbits"], metric="l2", seed=seed
        )
        ix.train(_ivf_train(corpus, n, nlist, seed), num_threads=threads)
        for s in range(0, n, 500_000):
            ix.add(
                np.ascontiguousarray(corpus[s : s + 500_000], np.float32),
                num_threads=threads,
            )
        ix.save(os.path.join(out, "index.rabitq"))

    def load(self, cfg, meta, out, threads):
        import rabitqlib

        return rabitqlib.IvfIndex.load(os.path.join(out, "index.rabitq"))

    def search(self, h, q, kk, sp, threads):
        res = h.search(q, kk, int(sp["nprobe"]), num_threads=threads)
        ids = next(a for a in res if np.asarray(a).dtype.kind in "iu")
        return _pad(ids, kk)


# --------------------------------------------------------------------------- #
# ScaNN                                                                       #
# --------------------------------------------------------------------------- #
class ScaNN(Family):
    modules = ("scann",)
    """Tree, asymmetric hashing, and ScaNN's own reordering from the rows it
    keeps. Reordering is native, so the harness rerank is off."""

    name = "scann"

    def builds(self, meta):
        return [{"id": "tree-ah2-reorder"}]

    def searches(self, build, meta):
        return [
            {"id": f"l{leaves}-ro{ro}", "leaves": leaves, "reorder": ro, "rerank": 0}
            for leaves in NPROBES
            for ro in (50, 200)
        ]

    def build(self, cfg, corpus, meta, threads, out, seed):
        import scann

        n, nlist = meta["n"], nlist_for(meta["n"])
        l2 = meta["metric"] == "l2"
        b = scann.scann_ops_pybind.builder(
            np.ascontiguousarray(corpus, np.float32),
            K,
            "squared_l2" if l2 else "dot_product",
        )
        b = b.tree(
            num_leaves=nlist,
            num_leaves_to_search=16,
            training_sample_size=min(n, 40 * nlist),
        )
        b = (
            b.score_ah(2)
            if l2
            else b.score_ah(2, anisotropic_quantization_threshold=0.2)
        )
        b.set_n_training_threads(threads)
        searcher = b.reorder(200).build()
        os.makedirs(os.path.join(out, "scann"), exist_ok=True)
        searcher.serialize(os.path.join(out, "scann"))

    def load(self, cfg, meta, out, threads):
        import scann

        s = scann.scann_ops_pybind.load_searcher(os.path.join(out, "scann"))
        s.set_num_threads(threads)
        return s

    def search(self, h, q, kk, sp, threads):
        fn = h.search_batched if threads <= 1 else h.search_batched_parallel
        ids, _ = fn(
            q,
            final_num_neighbors=kk,
            pre_reorder_num_neighbors=int(sp["reorder"]),
            leaves_to_search=int(sp["leaves"]),
        )
        return _pad(ids, kk)


# --------------------------------------------------------------------------- #
# usearch                                                                     #
# --------------------------------------------------------------------------- #
class USearch(Family):
    modules = ("usearch.index",)
    name = "usearch"

    def builds(self, meta):
        return [{"id": dt, "dtype": dt} for dt in ("i8", "f16")]

    def searches(self, build, meta):
        return [
            {"id": f"ef{e}", "expansion": e, "rerank": 0}
            for e in (16, 32, 64, 128, 256, 512)
        ]

    def _new(self, cfg, meta):
        from usearch.index import Index

        return Index(
            ndim=meta["dim"],
            metric="l2sq" if meta["metric"] == "l2" else "cos",
            dtype=cfg["dtype"],
            connectivity=16,
            expansion_add=128,
        )

    def build(self, cfg, corpus, meta, threads, out, seed):
        ix = self._new(cfg, meta)
        for s in range(0, meta["n"], 500_000):
            blk = np.ascontiguousarray(corpus[s : s + 500_000], np.float32)
            ix.add(np.arange(s, s + len(blk), dtype=np.int64), blk, threads=threads)
        ix.save(os.path.join(out, "index.usearch"))

    def load(self, cfg, meta, out, threads):
        ix = self._new(cfg, meta)
        ix.load(os.path.join(out, "index.usearch"))
        return ix

    def search(self, h, q, kk, sp, threads):
        h.expansion_search = int(sp["expansion"])
        return _pad(h.search(q, kk, threads=threads).keys, kk)


# --------------------------------------------------------------------------- #
# Intel SVS                                                                   #
# --------------------------------------------------------------------------- #
class SVS(Family):
    modules = ("svs",)
    """Vamana graph over LVQ-compressed rows."""

    name = "svs"

    def builds(self, meta):
        return [
            {"id": "lvq8", "primary": 8, "residual": 0},
            {"id": "lvq4x8", "primary": 4, "residual": 8},
        ]

    def searches(self, build, meta):
        return [
            {"id": f"w{w}", "window": w, "rerank": 0}
            for w in (10, 20, 40, 80, 160, 320)
        ]

    @staticmethod
    def _distance(meta):
        import svs

        return svs.DistanceType.L2 if meta["metric"] == "l2" else svs.DistanceType.MIP

    def build(self, cfg, corpus, meta, threads, out, seed):
        import svs

        vecs = os.path.join(out, "data.fvecs")
        svs.write_vecs(np.ascontiguousarray(corpus, np.float32), vecs)
        loader = svs.LVQLoader(
            svs.VectorDataLoader(vecs, svs.DataType.float32, dims=meta["dim"]),
            primary=cfg["primary"],
            residual=cfg["residual"],
        )
        l2 = meta["metric"] == "l2"
        params = svs.VamanaBuildParameters(
            alpha=1.2 if l2 else 0.95, graph_max_degree=32, window_size=128
        )
        ix = svs.Vamana.build(params, loader, self._distance(meta), num_threads=threads)
        ix.save(
            os.path.join(out, "config"),
            os.path.join(out, "graph"),
            os.path.join(out, "data"),
        )
        os.remove(vecs)

    def load(self, cfg, meta, out, threads):
        import svs

        return svs.Vamana(
            os.path.join(out, "config"),
            svs.GraphLoader(os.path.join(out, "graph")),
            svs.LVQLoader(os.path.join(out, "data")),
            self._distance(meta),
            num_threads=threads,
        )

    def search(self, h, q, kk, sp, threads):
        h.num_threads = threads
        h.search_window_size = max(int(sp["window"]), kk)
        return _pad(h.search(q, kk)[0], kk)


FAMILIES = {
    f.name: f
    for f in (
        TQFlat(),
        TQIVF(),
        FaissFlat(),
        FaissSQ(),
        FaissTurboQ(),
        FaissPQfs(),
        FaissRaBitQ(),
        RaBitQLib(),
        ScaNN(),
        USearch(),
        SVS(),
    )
}


def grid(meta) -> list[dict]:
    """Every registered (family, build) of an arm."""
    return [
        {"family": name, "build": b}
        for name, fam in FAMILIES.items()
        for b in fam.builds(meta)
    ]
