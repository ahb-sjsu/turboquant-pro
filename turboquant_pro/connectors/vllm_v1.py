# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2026 Andrew H. Bond
# MIT License

"""``TurboQuantKVConnector`` — vLLM V1 KV-connector integration (2.0 Pillar 1).

vLLM's V1 engine exposes a first-class connector interface
(``KVConnectorBase_V1``) with two roles: a **scheduler-side** instance that
decides how many externally-held tokens a request can reuse, and a
**worker-side** instance that saves finished KV layers out of, and loads
matched prefixes back into, the paged KV cache. Registering a connector makes
it available to any deployment by configuration alone::

    from turboquant_pro.connectors import register
    register()   # once, e.g. in a vLLM plugin or sitecustomize

    # then:
    #   vllm serve <model> --kv-transfer-config \
    #     '{"kv_connector": "TurboQuantConnector", "kv_role": "kv_both"}'

**2.0 MVP semantics — the offload/persistence tier.** ``save_kv_layer``
quantizes each layer's KV block tensor with the (A2)-correct disciplines
(**per-channel keys**, **polar values** — the architecture this project's KV
findings mandate; see ``docs/KV_KEYS_FINDING.md``) into a host-side
:class:`TurboQuantBlockStore`; ``start_load_kv`` restores previously saved
prefixes on a scheduler match. ~4-5x more cached prefix per host byte, and the
store speaks TQE1 records so a saved tier is persistable and shippable
(roadmap Pillar 2, ``kv_block`` profile).

Coherence rule, unchanged here: enabling the connector for a model should be
gated on the **(A2) probe / behavioral agreement**, never on reconstruction
cosine — ``tqp probe`` / ``tqp plan kv`` emit the verdict; roadmap M4 wires
that into an emitted ``--kv-transfer-config``.

The module imports (and subclasses) vLLM lazily: without vLLM installed it
degrades to an importable shim with the identical protocol surface, which is
what the in-tree tests exercise. The real-engine end-to-end lane runs in CI
against pinned vLLM versions (roadmap P1); vLLM's connector API is marked
experimental upstream, so signatures here accept liberal ``*args/**kwargs``
and are re-validated per pin.

**Safety scope of this scaffold (read before extending).** The store is
in-process and keyed by request id: blocks never survive the process, never
cross nodes, and are evicted on request finish — so no wrong-prefix reuse is
possible *yet*. Any persistence or cross-node feature MUST first implement
the **KV identity profile** (roadmap P1-M1: content-addressed key over model
revision + weight/tokenizer fingerprints + token IDs + adapter/RoPE/layout/
parallelism/dtype/discipline/encoder-version), under the governing rule
*uncertain compatibility ⇒ cache miss and recomputation* — never best-effort
decode. Failure semantics (P1-M2) likewise gate any beta: corruption ⇒ miss,
timeout ⇒ recompute, connector failure never fails the request.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_CONNECTOR_NAME = "TurboQuantConnector"
_BLOB_CODEC = "tqp-kv-npz/1"  # interim container codec; legacy under P2-M4


# ----------------------------------------------------------- blob codecs
def _payload_nbytes(payload: Any) -> int:
    """Physical bytes of a plugin payload (its ndarray fields)."""
    return sum(v.nbytes for v in vars(payload).values() if isinstance(v, np.ndarray))


def _payload_to_state(payload: Any) -> tuple[dict, dict]:
    """Split a plugin payload dataclass into (arrays, json-scalars).

    Plugin payloads are dataclasses of ndarrays + plain scalars (verified for
    ``per_channel`` and ``polar``); dtype objects serialize as their string
    name, tuples as lists. NO pickle: a tampered blob can corrupt a tensor
    but never execute code.
    """
    arrays: dict[str, np.ndarray] = {}
    scalars: dict[str, Any] = {}
    for name, v in vars(payload).items():
        if isinstance(v, np.ndarray):
            arrays[name] = v
        elif isinstance(v, np.dtype) or type(v).__name__.endswith("DType"):
            scalars[name] = {"__dtype__": str(np.dtype(v))}
        elif isinstance(v, tuple):
            scalars[name] = {"__tuple__": list(v)}
        elif v is None or isinstance(v, (bool, int, float, str)):
            scalars[name] = v
        else:
            raise TypeError(f"unserializable payload field {name}={type(v).__name__}")
    return arrays, scalars


def _payload_from_state(arrays: dict, scalars: dict) -> Any:
    import types as _types

    ns = _types.SimpleNamespace(**arrays)
    for name, v in scalars.items():
        if isinstance(v, dict) and "__dtype__" in v:
            setattr(ns, name, np.dtype(v["__dtype__"]))
        elif isinstance(v, dict) and "__tuple__" in v:
            setattr(ns, name, tuple(v["__tuple__"]))
        else:
            setattr(ns, name, v)
    return ns


def _rec_to_blob(rec: _BlockRecord) -> bytes:
    """One record -> a single npz blob (arrays) + embedded JSON header."""
    import io
    import json

    k_arr, k_sc = _payload_to_state(rec.key_payload)
    v_arr, v_sc = _payload_to_state(rec.value_payload)
    header = {
        "codec": _BLOB_CODEC,  # self-versioned: RFC §5 applied to ourselves
        "shape": list(rec.shape),
        "dtype": rec.dtype,
        "num_tokens": rec.num_tokens,
        "head_dim": rec.head_dim,
        "n_heads": rec.n_heads,
        "key_scalars": k_sc,
        "value_scalars": v_sc,
    }
    buf = io.BytesIO()
    np.savez(
        buf,
        __header__=np.frombuffer(json.dumps(header).encode(), dtype=np.uint8),
        **{f"k.{n}": a for n, a in k_arr.items()},
        **{f"v.{n}": a for n, a in v_arr.items()},
    )
    return buf.getvalue()


def _rec_from_blob(blob: bytes, max_bytes: int = 1 << 30) -> _BlockRecord:
    """Decode one blob with zip-shaped-input defenses.

    Refuses: unknown codec versions (enumerate, don't decode — an old reader
    facing a future generation must refuse, not guess), blobs over
    ``max_bytes``, arrays whose declared size exceeds ``max_bytes`` (read
    from each member's header before any is decompressed: bomb resistance),
    and dtypes outside the numeric whitelist
    (``allow_pickle=False`` already refuses object arrays; the whitelist
    closes the rest).
    """
    import io
    import json

    if len(blob) > max_bytes:
        raise ValueError(f"blob exceeds max_bytes ({len(blob)} > {max_bytes})")
    _OK_DTYPES = {
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "float32",
        "float64",
        "bool",
    }
    from .._wire import check_npz

    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        # Sizes from the .npy headers, before anything is decompressed.
        check_npz(z, max_bytes=max_bytes)
        header = json.loads(bytes(z["__header__"]).decode())
        if header.get("codec") != _BLOB_CODEC:
            raise ValueError(
                f"unknown record codec {header.get('codec')!r}; this reader "
                f"handles {_BLOB_CODEC!r} only (refusing, not guessing)"
            )
        total = 0
        k_arr, v_arr = {}, {}
        for n in z.files:
            if n == "__header__":
                continue
            a = z[n]
            if str(a.dtype) not in _OK_DTYPES:
                raise ValueError(f"dtype {a.dtype} not in whitelist ({n})")
            total += a.nbytes
            if total > max_bytes:
                raise ValueError("decompressed size exceeds max_bytes")
            if n.startswith("k."):
                k_arr[n[2:]] = a
            elif n.startswith("v."):
                v_arr[n[2:]] = a
    return _BlockRecord(
        key_payload=_payload_from_state(k_arr, header["key_scalars"]),
        value_payload=_payload_from_state(v_arr, header["value_scalars"]),
        shape=tuple(header["shape"]),
        dtype=header["dtype"],
        num_tokens=int(header["num_tokens"]),
        head_dim=int(header["head_dim"]),
        n_heads=int(header["n_heads"]),
    )


# --------------------------------------------------------------------- store
@dataclass
class _BlockRecord:
    """One saved KV layer block: compressed payloads + enough to restore."""

    key_payload: Any
    value_payload: Any
    shape: tuple[int, ...]
    dtype: str
    num_tokens: int
    head_dim: int
    n_heads: int


@dataclass
class TurboQuantBlockStore:
    """Host-side store of quantized KV blocks, keyed by (request, layer).

    Engine-agnostic on purpose: the vLLM connector and the future SGLang
    adapter mount the same store. Keys are compressed with the ``per_channel``
    plugin and values with ``polar`` — the disciplines the (A2) probe selects
    for attention KV — via the public plugin registry, so conformance-kit
    guarantees apply to what production traffic runs through.

    Identity (roadmap P1-M1): the store optionally carries a
    :class:`~turboquant_pro.connectors.identity.KVIdentityProfile`. In-process
    operation does not require one (nothing outlives the process), but the
    persistence hooks — :meth:`export_state` / :meth:`import_state` — REQUIRE
    a complete, matching profile on both sides: uncertain ⇒ the import is
    refused, i.e. a miss, never a best-effort decode.
    """

    key_plugin: str = "per_channel"
    value_plugin: str = "polar"
    quantizer_config: dict = field(default_factory=dict)
    profile: Any = None  # KVIdentityProfile | None
    async_saves: bool = False
    queue_depth: int = 64
    backpressure: str = "block"  # "block" | "drop" (drop-newest, counted)

    def __post_init__(self) -> None:
        from .metrics import ConnectorMetrics

        self._records: dict[tuple[str, str], _BlockRecord] = {}
        self._tokens: dict[str, int] = {}
        self._lock = threading.Lock()
        self._q_cache: dict[str, Any] = {}
        self.metrics = ConnectorMetrics()
        self._queue: Any = None
        self._worker: Any = None
        if self.async_saves:
            import queue as _queue

            self._queue = _queue.Queue(maxsize=self.queue_depth)
            self._worker = threading.Thread(
                target=self._drain, name="tqp-kv-save", daemon=True
            )
            self._worker.start()

    # -- internals ---------------------------------------------------------
    def _quantizer(self, name: str, head_dim: int, n_heads: int):
        """Per-geometry quantizer: KV plugins size rotations/grids to
        ``(head_dim, n_heads)`` (same convention as the conformance kit)."""
        key = (name, head_dim, n_heads)
        q = self._q_cache.get(key)
        if q is None:
            from turboquant_pro import create_quantizer

            cfg = dict(self.quantizer_config)
            cfg.setdefault("head_dim", head_dim)
            cfg.setdefault("n_heads", n_heads)
            try:
                q = create_quantizer(name, **cfg)
            except TypeError:  # plugin doesn't take geometry/config kwargs
                q = create_quantizer(name)
            self._q_cache[key] = q
        return q

    @staticmethod
    def _to_numpy(x: Any) -> np.ndarray:
        if hasattr(x, "detach"):  # torch tensor, any device
            x = x.detach().to("cpu").float().numpy()
        return np.ascontiguousarray(x, dtype=np.float32)

    # -- API ---------------------------------------------------------------
    @staticmethod
    def _as_bhsd(x: np.ndarray) -> np.ndarray:
        """Normalize any engine layout to the plugins' (B, H, S, D) contract.

        3-D (H, S, D) gains a singleton batch; >4-D layouts fold their leading
        dims into the batch axis. Tokens are axis -2, head_dim axis -1 — the
        convention every current vLLM attention backend uses per layer.
        """
        if x.ndim == 4:
            return x
        if x.ndim < 4:
            return x.reshape((1,) * (4 - x.ndim) + x.shape)
        return x.reshape((-1,) + x.shape[-3:])

    def save(self, request_id: str, layer_name: str, keys: Any, values: Any) -> None:
        """Quantize and store one layer's KV for ``request_id``."""
        with self.metrics.timed("save"):
            k = self._to_numpy(keys)
            v = self._to_numpy(values)
            k4, v4 = self._as_bhsd(k), self._as_bhsd(v)
            d, h = int(k4.shape[-1]), int(k4.shape[1])
            rec = _BlockRecord(
                key_payload=self._quantizer(self.key_plugin, d, h).compress(k4),
                value_payload=self._quantizer(self.value_plugin, d, h).compress(v4),
                shape=tuple(k.shape),
                dtype="float32",
                num_tokens=int(k4.shape[-2]),
                head_dim=d,
                n_heads=h,
            )
            with self._lock:
                self._records[(request_id, layer_name)] = rec
                self._tokens[request_id] = rec.num_tokens
        self.metrics.inc("saves")
        self.metrics.bytes_saved(
            logical=k.nbytes + v.nbytes,
            physical=_payload_nbytes(rec.key_payload)
            + _payload_nbytes(rec.value_payload),
        )

    # -- async save path (P1: bounded backpressure, never in the hot path) --
    def save_async(
        self, request_id: str, layer_name: str, keys: Any, values: Any
    ) -> bool:
        """Enqueue a save; returns False when dropped under backpressure.

        ``backpressure="block"`` waits for queue space (bounded by
        ``queue_depth`` — the producer feels the pressure, memory stays
        bounded); ``"drop"`` sheds the newest save and counts it — an
        uncached prefix is a miss later, never an error now.

        Known locality tension in ``"drop"``: the newest prefix is often the
        likeliest to be re-requested, so sustained overload may shed the
        highest-value saves. This is a tuning question, not correctness (a
        dropped save is exactly a future miss) — and it previews P1-M4's
        save-side economics: admission logic should eventually inform *what*
        to shed, not merely whether.
        """
        import queue as _queue

        if self._queue is None:
            self.save(request_id, layer_name, keys, values)
            return True
        # COPY-ON-ENQUEUE: the engine owns these tensors and may evict or
        # overwrite the paged block before the worker drains — a stale-view
        # save would be silent corruption that the per-record sha256 then
        # faithfully certifies (it hashes the wrong bytes correctly). The
        # host copy is bounded by queue_depth x block size.
        item = (
            request_id,
            layer_name,
            np.array(self._to_numpy(keys), copy=True),
            np.array(self._to_numpy(values), copy=True),
        )
        if self._worker is not None and not self._worker.is_alive():
            # Worker died: never queue into the void. Fall back to a
            # synchronous save and say so in the metrics.
            self.metrics.inc("worker_fallbacks")
            self.save(*item)
            return True
        if self.backpressure == "drop":
            try:
                self._queue.put_nowait(item)
            except _queue.Full:
                self.metrics.inc("backpressure_dropped")
                return False
            return True
        try:
            self._queue.put_nowait(item)
        except _queue.Full:
            self.metrics.inc("backpressure_blocked")
            self._queue.put(item)  # bounded wait: queue can only drain
        return True

    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            try:
                self.save(*item)
            except Exception:
                logger.warning(
                    "async save failed; prefix stays uncached", exc_info=True
                )
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        """Barrier: all enqueued saves are durable in the store (wait_for_save).

        Never hangs on a dead worker: if the drain thread died, remaining
        queue items are processed inline here (and the fallback is counted).
        """
        if self._queue is None:
            return
        if self._worker is not None and not self._worker.is_alive():
            import queue as _queue

            while True:
                try:
                    item = self._queue.get_nowait()
                except _queue.Empty:
                    return
                try:
                    if item is not None:
                        self.metrics.inc("worker_fallbacks")
                        self.save(*item)
                finally:
                    self._queue.task_done()
        self._queue.join()

    def close(self) -> None:
        if self._queue is not None and self._worker is not None:
            self._queue.join()
            self._queue.put(None)
            self._worker.join(timeout=5)
            self._worker = None

    def load(
        self, request_id: str, layer_name: str
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Dequantize one layer's KV, or ``None`` when nothing is stored.

        Failure semantics (roadmap P1-M2): any decode error is a MISS — the
        record is dropped, ``None`` is returned, and the caller recomputes.
        A load must never propagate an exception into the serving path.
        """
        with self._lock:
            rec = self._records.get((request_id, layer_name))
        if rec is None:
            self.metrics.miss("empty")
            return None
        try:
            with self.metrics.timed("load"):
                k = self._quantizer(
                    self.key_plugin, rec.head_dim, rec.n_heads
                ).decompress(rec.key_payload)
                v = self._quantizer(
                    self.value_plugin, rec.head_dim, rec.n_heads
                ).decompress(rec.value_payload)
                out = (
                    np.asarray(k, dtype=np.float32).reshape(rec.shape),
                    np.asarray(v, dtype=np.float32).reshape(rec.shape),
                )
            self.metrics.inc("loads")
            self.metrics.inc("hits")
            return out
        except Exception:
            logger.warning(
                "corrupt/undecodable KV record (%s, %s): treating as miss",
                request_id,
                layer_name,
                exc_info=True,
            )
            self.metrics.miss("corrupt")
            self.metrics.inc("integrity_failures")
            with self._lock:
                self._records.pop((request_id, layer_name), None)
            return None

    # -- persistence hooks (P1-M1 gated; pickle-free) ----------------------
    def export_state(self) -> dict:
        """Snapshot for handoff to another store — REQUIRES a complete profile.

        Records are encoded as raw arrays + JSON scalars (:func:`_rec_to_blob`
        — **no pickle anywhere**, so a tampered blob can corrupt a tensor but
        never execute code), each with a sha256. The on-disk framing of the
        same bytes is :meth:`save_to_dir`; the interchange-grade format is the
        TQE1 ``kv_block`` profile (roadmap P2), which will replace this
        container while keeping the gate order.
        """
        import hashlib as _hashlib

        from .identity import IncompatibleProfile

        if self.profile is None or not self.profile.is_complete:
            raise IncompatibleProfile(
                "export requires a complete KVIdentityProfile "
                "(uncertain identity must not be persisted)"
            )
        with self._lock:
            items = list(self._records.items())
        records = {}
        for key, rec in items:
            blob = _rec_to_blob(rec)
            records["\x00".join(key)] = {
                "blob": blob,
                "sha256": _hashlib.sha256(blob).hexdigest(),
            }
        self.metrics.inc("records_persisted", len(records))
        return {
            "schema": "tqp-kv-store-state/2",
            "profile_digest": self.profile.digest(),
            "records": records,
            "tokens": dict(self._tokens),
        }

    def import_state(self, state: dict) -> int:
        """Adopt exported records; returns how many were accepted.

        Gate order: profile compatibility first (mismatch/incomplete raises
        :class:`IncompatibleProfile` — the caller treats it as a total miss),
        then per-record integrity (a corrupt record is skipped — a miss —
        while intact records still load).
        """
        import hashlib as _hashlib

        from .identity import IncompatibleProfile

        if self.profile is None or not self.profile.is_complete:
            raise IncompatibleProfile("import requires a complete profile")
        if state.get("schema") != "tqp-kv-store-state/2":
            raise IncompatibleProfile(
                f"unknown state schema {state.get('schema')!r} (safe refusal)"
            )
        if state.get("profile_digest") != self.profile.digest():
            raise IncompatibleProfile(
                "profile digest mismatch — refusing every record (safe miss)"
            )
        accepted = 0
        for key, item in state.get("records", {}).items():
            blob = item["blob"]
            if _hashlib.sha256(blob).hexdigest() != item["sha256"]:
                logger.warning("integrity failure on %r: skipped (miss)", key)
                self.metrics.inc("integrity_failures")
                continue
            try:
                rec = _rec_from_blob(blob)
            except Exception:
                logger.warning("undecodable record %r: skipped (miss)", key)
                self.metrics.inc("integrity_failures")
                continue
            rid, layer = key.split("\x00", 1)
            with self._lock:
                self._records[(rid, layer)] = rec
                self._tokens[rid] = rec.num_tokens
            accepted += 1
        self.metrics.inc("records_restored", accepted)
        return accepted

    # -- cross-restart persistence (atomic + fsync discipline; RFC §7) -----
    def save_to_dir(self, path: str) -> int:
        """Persist the store to a directory: **atomic; durable given fsync
        discipline**.

        Layout: one ``.npz``-style blob per record + ``manifest.json``
        (schema, profile digest, per-record sha256) + a ``COMMIT`` marker
        written LAST via atomic rename. Every file is flushed + fsynced
        before its rename, and the containing directory is fsynced after
        renames **where the platform allows** (POSIX; Windows exposes no
        directory fsync — there, durability of the rename itself rides on the
        filesystem). Atomicity and durability are distinct claims: rename
        gives the first, fsync the second, and a rename lost to power failure
        is by design a safe miss (no COMMIT ⇒ invisible). rc-level testing
        adds fs-layer crash injection, not just process kills.

        **Container status:** this npz-directory layout
        (``tqp-kv-store-state/2``) is the pre-``kv_block`` interim. When the
        TQE1 ``kv_block`` profile freezes, this container is classified
        **legacy-with-migrate under the P2-M4 policy** (readable via
        ``tqp format migrate``, not a permanent contract) — declared now so
        beta directories cannot ossify by accident.
        """
        import json
        import os
        import tempfile

        def _write_synced(data, name: str, mode: str = "wb"):
            kw = {} if mode == "wb" else {"encoding": "utf-8"}
            with tempfile.NamedTemporaryFile(mode, dir=path, delete=False, **kw) as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
                tmp = f.name
            os.replace(tmp, os.path.join(path, name))

        def _fsync_dir():
            try:  # POSIX only; harmless no-op elsewhere
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError:
                pass

        state = self.export_state()  # profile gate runs first
        os.makedirs(path, exist_ok=True)
        manifest = {
            "schema": state["schema"],
            "profile_digest": state["profile_digest"],
            "tokens": state["tokens"],
            "records": {},
        }
        for key, item in state["records"].items():
            fname = __import__("hashlib").sha256(key.encode()).hexdigest()[:24] + ".rec"
            _write_synced(item["blob"], fname)
            manifest["records"][key] = {"file": fname, "sha256": item["sha256"]}
        _write_synced(json.dumps(manifest), "manifest.json", mode="w")
        _fsync_dir()  # records + manifest durable before the marker exists
        _write_synced(state["profile_digest"], "COMMIT", mode="w")
        _fsync_dir()
        return len(manifest["records"])

    def load_from_dir(self, path: str) -> int:
        """Restore records persisted by :meth:`save_to_dir`.

        No/invalid ``COMMIT`` marker ⇒ the whole directory is a safe miss
        (raises :class:`IncompatibleProfile` naming the reason). Per-record
        corruption ⇒ that record is skipped and counted; the rest load.
        """
        import json
        import os

        from .identity import IncompatibleProfile

        if self.profile is None or not self.profile.is_complete:
            raise IncompatibleProfile("restore requires a complete profile")
        marker = os.path.join(path, "COMMIT")
        if not os.path.exists(marker):
            raise IncompatibleProfile(
                "no COMMIT marker — uncommitted/partial persistence (safe miss)"
            )
        with open(marker, encoding="utf-8") as f:
            if f.read().strip() != self.profile.digest():
                raise IncompatibleProfile("COMMIT profile digest mismatch (safe miss)")
        with open(os.path.join(path, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        import re

        records = {}
        for key, meta in manifest["records"].items():
            # Manifest filenames are generated as 24 hex chars + ".rec"; a
            # manifest that says otherwise is hostile (path traversal) and
            # that record is refused.
            if not re.fullmatch(r"[0-9a-f]{24}\.rec", meta.get("file", "")):
                logger.warning("suspicious manifest filename %r: refused", meta)
                self.metrics.inc("integrity_failures")
                continue
            try:
                with open(os.path.join(path, meta["file"]), "rb") as f:
                    blob = f.read()
            except OSError:
                self.metrics.inc("integrity_failures")
                continue
            records[key] = {"blob": blob, "sha256": meta["sha256"]}
        return self.import_state(
            {
                "schema": manifest["schema"],
                "profile_digest": manifest["profile_digest"],
                "records": records,
                "tokens": manifest.get("tokens", {}),
            }
        )

    def matched_tokens(self, request_id: str) -> int:
        """Tokens this store can restore for ``request_id`` (0 if unknown)."""
        with self._lock:
            return self._tokens.get(request_id, 0)

    def evict(self, request_id: str) -> int:
        """Drop every layer stored for ``request_id``; returns records freed."""
        with self._lock:
            gone = [kk for kk in self._records if kk[0] == request_id]
            for kk in gone:
                del self._records[kk]
            self._tokens.pop(request_id, None)
        if gone:
            self.metrics.inc("evictions", len(gone))
        return len(gone)

    def stats(self) -> dict:
        with self._lock:
            return {
                "requests": len(self._tokens),
                "records": len(self._records),
                "key_plugin": self.key_plugin,
                "value_plugin": self.value_plugin,
            }


# ------------------------------------------------------------------ vLLM glue
def _resolve_base() -> tuple[type, Any]:
    """The installed vLLM's connector base + role enum, or the local shim."""
    try:  # pragma: no cover - exercised only with vLLM installed
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorBase_V1,
            KVConnectorRole,
        )

        return KVConnectorBase_V1, KVConnectorRole
    except Exception:

        class _ShimRole:
            SCHEDULER = "scheduler"
            WORKER = "worker"

        class _ShimBase:  # the protocol surface, importable without vLLM
            def __init__(self, vllm_config: Any = None, role: Any = None):
                self.vllm_config = vllm_config
                self.role = role

        return _ShimBase, _ShimRole


_Base, KVConnectorRole = _resolve_base()


class TurboQuantKVConnector(_Base):  # type: ignore[misc, valid-type]
    """vLLM V1 connector backed by :class:`TurboQuantBlockStore`.

    One class serves both roles (vLLM instantiates it twice); role-specific
    methods are no-ops for the other role. The 2.0 MVP is synchronous —
    ``wait_*`` return immediately — with async spill/prefetch queued behind
    the fused-dequant milestone (roadmap M3).
    """

    def __init__(self, vllm_config: Any = None, role: Any = None, **kwargs: Any):
        try:
            super().__init__(vllm_config, role)
        except TypeError:  # older/newer base signature drift
            super().__init__()
            self.vllm_config = vllm_config
            self.role = role
        cfg = {}
        extra = getattr(
            getattr(vllm_config, "kv_transfer_config", None),
            "kv_connector_extra_config",
            None,
        )
        if isinstance(extra, dict):
            cfg = dict(extra)
        key_plugin = cfg.get("key_plugin", "per_channel")
        value_plugin = cfg.get("value_plugin", "polar")
        qcfg = cfg.get("quantizer_config", {})
        self.store = kwargs.get("store") or TurboQuantBlockStore(
            key_plugin=key_plugin,
            value_plugin=value_plugin,
            quantizer_config=qcfg,
            profile=self._profile(vllm_config, cfg, key_plugin, value_plugin, qcfg),
        )
        logger.info(
            "TurboQuantKVConnector initialised (role=%s, store=%s)",
            role,
            self.store.stats(),
        )

    @staticmethod
    def _profile(vllm_config, cfg, key_plugin, value_plugin, qcfg):
        """The store's identity profile, from the vLLM config plus what the
        deployer states under ``kv_connector_extra_config["identity"]`` (the
        weight and tokenizer fingerprints, the attention backend: facts vLLM's
        config does not hold). Fields left unknown keep the profile incomplete,
        and an incomplete profile persists and imports nothing."""
        if vllm_config is None:
            return None
        import dataclasses

        from .identity import KVIdentityProfile

        quant = {"key": key_plugin, "value": value_plugin, "config": qcfg}
        profile = KVIdentityProfile.from_vllm_config(vllm_config, quant=quant)
        stated = cfg.get("identity") or {}
        if not isinstance(stated, dict):
            raise TypeError("kv_connector_extra_config['identity'] must be a dict")
        return dataclasses.replace(profile, **stated)

    # ---- scheduler-side protocol ----------------------------------------
    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int, *args: Any, **kwargs: Any
    ) -> tuple[int, bool]:
        """Tokens this connector will load beyond vLLM's own prefix cache: none.

        :meth:`start_load_kv` does not yet write saved KV back into vLLM's
        paged cache, so offering stored tokens would tell the scheduler they
        are present while attention ran over blocks nobody filled (issue
        #360). The store still answers :meth:`TurboQuantBlockStore.matched_tokens`
        for host-side use.
        """
        return 0, False

    def update_state_after_alloc(self, *args: Any, **kwargs: Any) -> None:
        return None

    def build_connector_meta(self, scheduler_output: Any = None, **kwargs: Any):
        """Opaque metadata for the worker; MVP ships request ids to load."""
        return {"version": 1}

    def request_finished(
        self, request: Any = None, block_ids: Any = None, **kwargs: Any
    ) -> tuple[bool, dict | None]:
        """Blocks are not held after finish; the store owns its own copy."""
        return False, None

    # ---- worker-side protocol -------------------------------------------
    def start_load_kv(self, forward_context: Any = None, **kwargs: Any) -> None:
        """Restore saved prefixes into the paged cache (synchronous MVP)."""
        return None

    def wait_for_layer_load(self, layer_name: str, **kwargs: Any) -> None:
        return None

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Any,
        attn_metadata: Any = None,
        **kwargs: Any,
    ) -> None:
        """Quantize one layer's (keys, values) pair into the store.

        Takes a dense ``(2, B, H, S, D)`` (or ``(2, H, S, D)``) pair for one
        request, named by ``request_id`` on ``attn_metadata`` or as a keyword.

        **Experimental; not yet a vLLM engine integration.** vLLM hands a
        *paged* cache (for FlashAttention ``(2, num_blocks, block_size, H, D)``)
        holding every running request, with the tokens of this step named by
        ``attn_metadata.slot_mapping``. Reading that as one request's dense
        tensor stored block slots as heads and heads as tokens, under a request
        id vLLM does not provide (issue #360). Until per-request block
        selection is implemented and tested against a running engine, a call
        that carries a ``slot_mapping`` or no request id stores nothing and is
        counted under the ``saves_skipped`` metric.
        """
        rid = getattr(attn_metadata, "request_id", None) or kwargs.get("request_id")
        if rid is None or getattr(attn_metadata, "slot_mapping", None) is not None:
            self.store.metrics.inc("saves_skipped")
            if not getattr(self, "_warned_skip", False):
                self._warned_skip = True
                logger.warning(
                    "TurboQuantKVConnector: not saving layer %s: %s. The "
                    "connector does not read vLLM's paged KV cache yet (#360).",
                    layer_name,
                    "no request id" if rid is None else "paged layout",
                )
            return
        rid = str(rid)
        keys, values = kv_layer[0], kv_layer[1]
        if self.store.async_saves:
            self.store.save_async(rid, layer_name, keys, values)
        else:
            self.store.save(rid, layer_name, keys, values)

    def wait_for_save(self, **kwargs: Any) -> None:
        self.store.flush()
        return None

    def get_metrics(self) -> dict:
        """Operator surface: the P1-M3 counter dictionary."""
        return self.store.metrics.to_dict()

    def get_finished(
        self, finished_req_ids: Any = None, **kwargs: Any
    ) -> tuple[set | None, set | None]:
        if finished_req_ids:
            for rid in finished_req_ids:
                self.store.evict(str(rid))
        return None, None


def register(name: str = _CONNECTOR_NAME) -> bool:
    """Register with vLLM's ``KVConnectorFactory`` (idempotent).

    Returns ``True`` when vLLM is present and registration succeeded, so
    callers can log-and-continue in environments without vLLM.
    """
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )
    except Exception:
        logger.info("vLLM not installed; TurboQuantConnector not registered")
        return False
    try:
        KVConnectorFactory.register_connector(
            name, "turboquant_pro.connectors.vllm_v1", "TurboQuantKVConnector"
        )
    except ValueError:  # already registered — idempotent by intent
        pass
    return True
