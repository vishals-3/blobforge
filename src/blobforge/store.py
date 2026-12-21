"""blobforge: a content-addressed object storage core.

Pipeline for a PUT:

    object bytes
      -> content-defined chunking (gear rolling hash)
      -> SHA-256 content address per chunk  (dedup: known chunk = no write)
      -> Reed-Solomon k+m erasure coding per new chunk
      -> rendezvous (HRW) placement of the k+m shards on distinct
         simulated nodes, each shard with its own SHA-256 checksum
      -> versioned manifest (ordered chunk ids) committed under the key

Reads verify shard checksums (bit-rot detection), skip dead/corrupt
shards, and reconstruct from any k survivors.  ``scrub()`` audits every
shard and repairs missing/corrupt ones back to full redundancy;
``collect_garbage()`` mark-sweeps chunks no live version or in-flight
multipart upload references.

Nodes are simulated in-process (dicts), which keeps failure injection --
kill a node, flip a bit -- deterministic and testable.  See
ARCHITECTURE.md for the design and README.md for honest limits.
"""
from __future__ import annotations

import hashlib
import threading
import uuid
from dataclasses import dataclass, field

from .chunking import ChunkConfig, chunk_boundaries, chunk_id
from .erasure import ReedSolomon


class BlobForgeError(Exception):
    pass


class NotFoundError(BlobForgeError):
    pass


class UnavailableError(BlobForgeError):
    """Too few healthy shards survive to reconstruct a chunk."""


class IntegrityError(BlobForgeError):
    """Reconstructed bytes do not match their content address."""


@dataclass
class Placement:
    node_id: int
    shard_index: int
    checksum: str  # SHA-256 of the shard bytes as written


@dataclass
class ChunkMeta:
    chunk_id: str
    size: int          # original chunk length (before padding)
    shard_len: int
    placements: dict[int, Placement] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectVersion:
    key: str
    version: int
    size: int
    sha256: str
    chunks: tuple[str, ...]
    metadata: dict
    seq: int


@dataclass
class _Part:
    chunks: tuple[str, ...]
    size: int
    sha256: str


@dataclass
class _Upload:
    upload_id: str
    key: str
    parts: dict[int, _Part] = field(default_factory=dict)


@dataclass
class _Node:
    node_id: int
    alive: bool = True
    shards: dict[str, bytes] = field(default_factory=dict)  # "chunk:idx" -> bytes


@dataclass(frozen=True)
class ScrubReport:
    checked_chunks: int
    checked_shards: int
    corrupt_shards: int
    missing_shards: int
    repaired_shards: int
    orphans_removed: int
    unrepairable_chunks: tuple[str, ...]


@dataclass(frozen=True)
class GcReport:
    chunks_removed: int
    bytes_reclaimed: int  # logical chunk bytes (physical is ~overhead x)


@dataclass(frozen=True)
class Stats:
    objects: int
    versions: int
    unique_chunks: int
    logical_bytes: int        # sum over live versions
    unique_chunk_bytes: int   # after dedup, before erasure coding
    physical_bytes: int       # shards actually stored (incl. parity+padding)
    dedup_bytes_saved: int    # cumulative chunk bytes not re-stored
    nodes_alive: int
    nodes_total: int

    @property
    def dedup_ratio(self) -> float:
        return self.logical_bytes / self.unique_chunk_bytes \
            if self.unique_chunk_bytes else 1.0

    @property
    def storage_overhead(self) -> float:
        return self.physical_bytes / self.unique_chunk_bytes \
            if self.unique_chunk_bytes else 1.0


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BlobStore:
    def __init__(self, k: int = 4, m: int = 2, num_nodes: int = 8,
                 chunk_config: ChunkConfig | None = None) -> None:
        if num_nodes < 1:
            raise ValueError("num_nodes must be >= 1")
        self.rs = ReedSolomon(k, m)
        self.chunk_config = chunk_config or ChunkConfig()
        self._nodes = [_Node(i) for i in range(num_nodes)]
        self._chunks: dict[str, ChunkMeta] = {}
        self._objects: dict[str, dict[int, ObjectVersion]] = {}
        self._next_version: dict[str, int] = {}
        self._uploads: dict[str, _Upload] = {}
        self._seq = 0
        self._dedup_bytes_saved = 0
        self._lock = threading.RLock()
        # Observability for tests/bench: chunks decoded by the last range read.
        self.last_range_chunks_decoded = 0

    # ------------------------------------------------------------------ #
    # Placement: rendezvous (highest-random-weight) hashing.  Each node
    # gets a deterministic pseudo-random score for a chunk; shards go to
    # the highest-scoring alive nodes, so placement needs no coordinator,
    # is stable as nodes come and go, and spreads chunks evenly.
    # ------------------------------------------------------------------ #
    def _ranked_nodes(self, cid: str) -> list[_Node]:
        def score(node: _Node) -> int:
            digest = hashlib.sha256(f"{cid}:{node.node_id}".encode()).digest()
            return int.from_bytes(digest[:8], "big")
        return sorted((n for n in self._nodes if n.alive),
                      key=score, reverse=True)

    def _place_shard(self, meta: ChunkMeta, index: int, shard: bytes,
                     avoid: set[int]) -> bool:
        ranked = self._ranked_nodes(meta.chunk_id)
        if not ranked:
            return False
        # Prefer a node not already holding a shard of this chunk (a node
        # failure should cost at most one shard); co-locate only if forced.
        target = next((n for n in ranked if n.node_id not in avoid), None)
        if target is None:
            target = min(ranked, key=lambda n: len(n.shards))
        target.shards[f"{meta.chunk_id}:{index}"] = shard
        meta.placements[index] = Placement(target.node_id, index, _sha(shard))
        return True

    # ------------------------------------------------------------------ #
    # Ingest: chunk, dedup, erasure-code, place.
    # ------------------------------------------------------------------ #
    def _ingest(self, data: bytes) -> tuple[str, ...]:
        alive = sum(1 for n in self._nodes if n.alive)
        if data and alive < self.rs.k:
            raise UnavailableError(
                f"only {alive} nodes alive, need at least k={self.rs.k} "
                "to write durably")
        ids: list[str] = []
        for start, end in chunk_boundaries(data, self.chunk_config):
            chunk = data[start:end]
            cid = chunk_id(chunk)
            ids.append(cid)
            if cid in self._chunks:
                self._dedup_bytes_saved += len(chunk)
                continue
            shards = self.rs.encode(chunk)
            meta = ChunkMeta(cid, len(chunk), len(shards[0]))
            # Degraded write: if fewer than k+m nodes are alive, place what
            # we can (>= k, checked above); scrub() restores full redundancy
            # once nodes return.
            avoid: set[int] = set()
            for index, shard in enumerate(shards):
                if len(avoid) >= alive and alive < self.rs.n:
                    break  # one shard per alive node is the degraded cap
                if self._place_shard(meta, index, shard, avoid):
                    avoid.add(meta.placements[index].node_id)
            self._chunks[cid] = meta
        return tuple(ids)

    def _read_chunk(self, cid: str) -> bytes:
        meta = self._chunks.get(cid)
        if meta is None:
            raise NotFoundError(f"chunk {cid[:12]}... not found (GC'd?)")
        good: dict[int, bytes] = {}
        for index, placement in meta.placements.items():
            node = self._nodes[placement.node_id]
            if not node.alive:
                continue
            shard = node.shards.get(f"{cid}:{index}")
            if shard is None:
                continue
            if _sha(shard) != placement.checksum:
                continue  # bit rot: detected, treated as an erasure
            good[index] = shard
        if len(good) < self.rs.k:
            raise UnavailableError(
                f"chunk {cid[:12]}...: {len(good)} healthy shards, "
                f"need k={self.rs.k}")
        data = self.rs.decode(good, meta.size)
        if _sha(data) != cid:
            raise IntegrityError(f"chunk {cid[:12]}... failed SHA-256 check")
        return data

    # ------------------------------------------------------------------ #
    # Object API: versioned PUT/GET/DELETE, range reads.
    # ------------------------------------------------------------------ #
    def put(self, key: str, data: bytes,
            metadata: dict | None = None) -> int:
        """Store a new version of ``key``; returns the version number."""
        if not key:
            raise ValueError("key must be non-empty")
        data = bytes(data)
        with self._lock:
            chunks = self._ingest(data)
            return self._commit(key, chunks, len(data), _sha(data), metadata)

    def _commit(self, key: str, chunks: tuple[str, ...], size: int,
                sha256: str, metadata: dict | None) -> int:
        version = self._next_version.get(key, 1)
        self._next_version[key] = version + 1
        self._seq += 1
        self._objects.setdefault(key, {})[version] = ObjectVersion(
            key, version, size, sha256, chunks, dict(metadata or {}),
            self._seq)
        return version

    def _resolve(self, key: str, version: int | None) -> ObjectVersion:
        versions = self._objects.get(key)
        if not versions:
            raise NotFoundError(f"object {key!r} not found")
        if version is None:
            version = max(versions)
        try:
            return versions[version]
        except KeyError:
            raise NotFoundError(
                f"object {key!r} version {version} not found") from None

    def get(self, key: str, version: int | None = None) -> bytes:
        with self._lock:
            obj = self._resolve(key, version)
            data = b"".join(self._read_chunk(cid) for cid in obj.chunks)
            if _sha(data) != obj.sha256:
                raise IntegrityError(f"object {key!r} failed SHA-256 check")
            return data

    def get_range(self, key: str, start: int, end: int | None = None,
                  version: int | None = None) -> bytes:
        """Bytes in [start, end); only overlapping chunks are decoded."""
        with self._lock:
            obj = self._resolve(key, version)
            if start < 0 or start > obj.size:
                raise ValueError(f"start {start} out of range [0, {obj.size}]")
            end = obj.size if end is None else min(end, obj.size)
            if end < start:
                raise ValueError("end must be >= start")
            out = bytearray()
            offset = 0
            decoded = 0
            for cid in obj.chunks:
                size = self._chunks[cid].size
                if offset + size <= start or offset >= end:
                    offset += size
                    continue
                chunk = self._read_chunk(cid)
                decoded += 1
                lo = max(start - offset, 0)
                hi = min(end - offset, size)
                out += chunk[lo:hi]
                offset += size
            self.last_range_chunks_decoded = decoded
            return bytes(out)

    def head(self, key: str, version: int | None = None) -> ObjectVersion:
        with self._lock:
            return self._resolve(key, version)

    def list_keys(self) -> list[str]:
        with self._lock:
            return sorted(k for k, v in self._objects.items() if v)

    def list_versions(self, key: str) -> list[int]:
        with self._lock:
            return sorted(self._objects.get(key, {}))

    def delete_version(self, key: str, version: int) -> None:
        with self._lock:
            versions = self._objects.get(key, {})
            if version not in versions:
                raise NotFoundError(f"object {key!r} version {version} not found")
            del versions[version]
            if not versions:
                del self._objects[key]

    def delete(self, key: str) -> None:
        """Delete all versions.  Chunks become GC-eligible, not freed yet."""
        with self._lock:
            if key not in self._objects:
                raise NotFoundError(f"object {key!r} not found")
            del self._objects[key]

    # ------------------------------------------------------------------ #
    # Multipart upload: parts are ingested (chunked/deduped) as they
    # arrive; commit concatenates their manifests in part-number order;
    # abort drops the upload and leaves its chunks for GC.
    # ------------------------------------------------------------------ #
    def initiate_multipart(self, key: str) -> str:
        if not key:
            raise ValueError("key must be non-empty")
        with self._lock:
            upload_id = uuid.uuid4().hex
            self._uploads[upload_id] = _Upload(upload_id, key)
            return upload_id

    def _upload(self, upload_id: str) -> _Upload:
        try:
            return self._uploads[upload_id]
        except KeyError:
            raise NotFoundError(f"upload {upload_id!r} not found") from None

    def upload_part(self, upload_id: str, part_number: int,
                    data: bytes) -> str:
        """Upload (or overwrite) one part; returns the part's SHA-256."""
        if part_number < 1:
            raise ValueError("part_number must be >= 1")
        data = bytes(data)
        with self._lock:
            upload = self._upload(upload_id)
            chunks = self._ingest(data)
            upload.parts[part_number] = _Part(chunks, len(data), _sha(data))
            return _sha(data)

    def complete_multipart(self, upload_id: str,
                           part_numbers: list[int] | None = None) -> int:
        with self._lock:
            upload = self._upload(upload_id)
            numbers = sorted(upload.parts) if part_numbers is None \
                else sorted(part_numbers)
            if not numbers:
                raise ValueError("cannot complete an upload with no parts")
            missing = [n for n in numbers if n not in upload.parts]
            if missing:
                raise NotFoundError(f"parts not uploaded: {missing}")
            chunks: list[str] = []
            size = 0
            for n in numbers:
                chunks.extend(upload.parts[n].chunks)
                size += upload.parts[n].size
            # Whole-object checksum over the assembled bytes (also proves
            # every part chunk is readable before committing the manifest).
            data = b"".join(self._read_chunk(cid) for cid in chunks)
            version = self._commit(upload.key, tuple(chunks), size,
                                   _sha(data), {"multipart_parts": numbers})
            del self._uploads[upload_id]
            return version

    def abort_multipart(self, upload_id: str) -> None:
        with self._lock:
            self._upload(upload_id)
            del self._uploads[upload_id]

    # ------------------------------------------------------------------ #
    # Simulated cluster: failure injection.
    # ------------------------------------------------------------------ #
    def kill_node(self, node_id: int) -> None:
        with self._lock:
            self._nodes[node_id].alive = False

    def revive_node(self, node_id: int) -> None:
        with self._lock:
            self._nodes[node_id].alive = True

    def node_status(self) -> list[dict]:
        with self._lock:
            return [{"node_id": n.node_id, "alive": n.alive,
                     "shards": len(n.shards),
                     "bytes": sum(len(s) for s in n.shards.values())}
                    for n in self._nodes]

    def simulate_bit_rot(self, node_id: int | None = None) -> tuple[int, str, int]:
        """Flip one byte in one stored shard.  Returns (node, chunk, index).

        The shard's recorded checksum is *not* updated -- that mismatch is
        exactly how scrub/read paths detect the corruption.
        """
        with self._lock:
            candidates = [n for n in self._nodes if n.alive and n.shards
                          and (node_id is None or n.node_id == node_id)]
            if not candidates:
                raise NotFoundError("no stored shard to corrupt")
            node = candidates[0]
            shard_key = sorted(node.shards)[0]
            raw = bytearray(node.shards[shard_key])
            if not raw:
                raise NotFoundError("shard is empty")
            raw[0] ^= 0xFF
            node.shards[shard_key] = bytes(raw)
            cid, index = shard_key.rsplit(":", 1)
            return node.node_id, cid, int(index)

    # ------------------------------------------------------------------ #
    # Scrub / repair and garbage collection.
    # ------------------------------------------------------------------ #
    def scrub(self, repair: bool = True) -> ScrubReport:
        """Audit every shard checksum; rebuild missing/corrupt shards.

        A shard on a dead node counts as missing (its bytes may be fine,
        but they are unreachable); repair re-places it elsewhere and the
        stale copy becomes an orphan, swept once the node revives.
        """
        with self._lock:
            checked_shards = corrupt = missing = repaired = 0
            unrepairable: list[str] = []
            for meta in list(self._chunks.values()):
                good: dict[int, bytes] = {}
                bad: list[int] = []
                for index in range(self.rs.n):
                    placement = meta.placements.get(index)
                    if placement is None:
                        missing += 1
                        bad.append(index)
                        continue
                    checked_shards += 1
                    node = self._nodes[placement.node_id]
                    shard = node.shards.get(f"{meta.chunk_id}:{index}") \
                        if node.alive else None
                    if shard is None:
                        missing += 1
                        bad.append(index)
                    elif _sha(shard) != placement.checksum:
                        corrupt += 1
                        bad.append(index)
                    else:
                        good[index] = shard
                if not bad:
                    continue
                if len(good) < self.rs.k:
                    unrepairable.append(meta.chunk_id)
                    continue
                if not repair:
                    continue
                data = self.rs.decode(good, meta.size)
                if _sha(data) != meta.chunk_id:
                    unrepairable.append(meta.chunk_id)
                    continue
                rebuilt = self.rs.encode(data)
                avoid = {meta.placements[i].node_id for i in good}
                for index in bad:
                    old = meta.placements.get(index)
                    if old is not None and self._nodes[old.node_id].alive:
                        # Corrupt shard on a live node: overwrite in place.
                        node = self._nodes[old.node_id]
                        node.shards[f"{meta.chunk_id}:{index}"] = rebuilt[index]
                        meta.placements[index] = Placement(
                            old.node_id, index, _sha(rebuilt[index]))
                        repaired += 1
                    elif self._place_shard(meta, index, rebuilt[index], avoid):
                        avoid.add(meta.placements[index].node_id)
                        repaired += 1
            orphans = self._sweep_orphans() if repair else 0
            return ScrubReport(len(self._chunks), checked_shards, corrupt,
                               missing, repaired, orphans,
                               tuple(unrepairable))

    def _sweep_orphans(self) -> int:
        expected = {(p.node_id, f"{cid}:{i}")
                    for cid, meta in self._chunks.items()
                    for i, p in meta.placements.items()}
        removed = 0
        for node in self._nodes:
            if not node.alive:
                continue
            for shard_key in list(node.shards):
                if (node.node_id, shard_key) not in expected:
                    del node.shards[shard_key]
                    removed += 1
        return removed

    def collect_garbage(self) -> GcReport:
        """Mark-sweep: free chunks no version or pending upload references."""
        with self._lock:
            referenced: set[str] = set()
            for versions in self._objects.values():
                for obj in versions.values():
                    referenced.update(obj.chunks)
            for upload in self._uploads.values():
                for part in upload.parts.values():
                    referenced.update(part.chunks)
            removed = reclaimed = 0
            for cid in [c for c in self._chunks if c not in referenced]:
                meta = self._chunks.pop(cid)
                removed += 1
                reclaimed += meta.size
                for index, placement in meta.placements.items():
                    node = self._nodes[placement.node_id]
                    if node.alive:
                        node.shards.pop(f"{cid}:{index}", None)
                    # Dead node's copy is unreachable; scrub sweeps it as
                    # an orphan if the node ever revives.
            return GcReport(removed, reclaimed)

    def stats(self) -> Stats:
        with self._lock:
            versions = [o for v in self._objects.values() for o in v.values()]
            return Stats(
                objects=len(self._objects),
                versions=len(versions),
                unique_chunks=len(self._chunks),
                logical_bytes=sum(o.size for o in versions),
                unique_chunk_bytes=sum(m.size for m in self._chunks.values()),
                # Placed shards only; stale copies on dead nodes are
                # orphans awaiting scrub, not live redundancy.
                physical_bytes=sum(m.shard_len * len(m.placements)
                                   for m in self._chunks.values()),
                dedup_bytes_saved=self._dedup_bytes_saved,
                nodes_alive=sum(1 for n in self._nodes if n.alive),
                nodes_total=len(self._nodes),
            )
