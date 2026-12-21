# blobforge

[![CI](https://github.com/vishals-3/blobforge/actions/workflows/ci.yml/badge.svg)](https://github.com/vishals-3/blobforge/actions/workflows/ci.yml)

A content-addressed object storage core in dependency-free Python 3.11+:
the durability/dedup engine underneath an S3-style store, built from
scratch — content-defined chunking, SHA-256 deduplication, Reed-Solomon
erasure coding over GF(256), rendezvous-hashed shard placement on
simulated nodes, bit-rot detection with scrub/repair, versioned objects,
range reads, multipart uploads, and mark-sweep garbage collection.

No third-party packages. The Reed-Solomon codec and the GF(256)
arithmetic under it are implemented in this repo, not imported.

## Why erasure coding + CDC?

- **Durability per byte.** Triple replication tolerates 2 node losses at
  3.0x storage. Reed-Solomon k=4, m=2 tolerates the same 2 losses at
  1.5x; k=10, m=4 tolerates 4 at 1.4x. Any k of the k+m shards rebuild
  the chunk.
- **Dedup that survives edits.** Fixed-size chunks all shift when bytes
  are inserted early in a file. Content-defined chunking (gear rolling
  hash, as in FastCDC/Borg/restic) cuts where the content says so, so
  boundaries re-synchronise after an edit and unchanged regions keep
  their SHA-256 chunk ids — a test verifies >80% of chunks are shared
  after a mid-file insertion.

## Quickstart

```python
from blobforge import BlobStore

store = BlobStore(k=4, m=2, num_nodes=8)   # 4 data + 2 parity shards/chunk
store.put("photos/cat.jpg", open("cat.jpg", "rb").read())
store.put("photos/cat.jpg", new_bytes)     # version 2; version 1 kept
data = store.get("photos/cat.jpg")         # latest version
old  = store.get("photos/cat.jpg", version=1)
head = store.get_range("photos/cat.jpg", 0, 4096)  # decodes 1 chunk

store.kill_node(0); store.kill_node(1)     # lose 2 of 8 nodes
assert store.get("photos/cat.jpg") == new_bytes   # rebuilt from parity
report = store.scrub()                     # audit checksums, repair shards
print(report.repaired_shards, "shards rebuilt to full redundancy")

uid = store.initiate_multipart("big.iso")   # S3-style multipart upload
store.upload_part(uid, 1, part1)
store.upload_part(uid, 2, part2)
store.complete_multipart(uid)              # or abort_multipart(uid)

store.delete("photos/cat.jpg")
print(store.collect_garbage())             # frees unreferenced chunks
print(store.stats())                       # dedup ratio, overhead, ...
```

Run it without installing: `PYTHONPATH=src python3 your_script.py`, or
`pip install .` (setuptools, src layout).

## How it works

```
PUT bytes
  -> gear-hash CDC            (min 4 KiB / mask 16 KiB / max 64 KiB chunks)
  -> SHA-256 per chunk        (content address; known chunk = dedup hit)
  -> Reed-Solomon k+m         (systematic: data shards stored verbatim)
  -> rendezvous (HRW) hashing (shards on distinct simulated nodes,
                               per-shard SHA-256 checksum recorded)
  -> versioned manifest       (ordered chunk ids committed under the key)
```

- **Reads** verify every shard checksum; dead nodes and bit-rotted shards
  are treated as erasures and the chunk is reconstructed from any k
  survivors, then checked against its SHA-256 content address.
- **Scrub** audits all shards, rebuilds missing/corrupt ones (including
  restoring redundancy after node deaths and degraded writes), sweeps
  orphaned shards, and reports chunks that lost more than m shards as
  unrepairable instead of silently serving bad data.
- **GC** is mark-sweep: chunks referenced by any live version or
  in-flight multipart upload survive; everything else is freed.
- **Range reads** decode only the chunks overlapping the range.

Design details, invariants, and failure model: [ARCHITECTURE.md](ARCHITECTURE.md).

## Benchmarks (measured)

Local run, Python 3.12, single process, simulated in-memory nodes,
deterministic SHA-256-chain payloads (`python3 bench/bench.py`):

| Benchmark | Time | Throughput |
|---|---|---|
| CDC chunking, 4 MiB (16 KiB mask, 197 chunks, ~21 KiB avg) | 1018 ms | 3.9 MiB/s |
| Reed-Solomon encode k=4,m=2, 1 MiB | 5.5 ms | 183 MiB/s |
| Reed-Solomon decode, 2 data shards lost, 1 MiB | 6.1 ms | 165 MiB/s |
| Reed-Solomon decode k=10,m=4, 4 shards lost, 1 MiB | 10.5 ms | 96 MiB/s |
| PUT 4 MiB object (chunk + dedup + RS + placement) | 1048 ms | 3.8 MiB/s |
| PUT same 4 MiB again (100% dedup hit) | 1010 ms | 4.0 MiB/s |
| GET 4 MiB object (healthy) | 24.7 ms | 162 MiB/s |
| GET 4 MiB with 2 nodes dead (reconstruct) | 35.8 ms | 112 MiB/s |
| Scrub + repair after 2 node deaths (303 shards rebuilt) | 59.6 ms | 67 MiB/s |
| Range read 4 KiB from 4 MiB object | 0.1 ms | 1 of 197 chunks decoded |

Storage: 8 MiB logical (two copies of 4 MiB) → 4.0 MiB unique chunks
(dedup ratio 2.00x) → 6.0 MiB physical, i.e. exactly the 1.500x
(k+m)/k overhead. The honest bottleneck is CDC: the gear hash is a
per-byte Python loop (~4 MiB/s) and dominates PUT, while the erasure
codec runs at >100 MiB/s by pushing GF(256) multiplication into
`bytes.translate` tables and XOR into big-int arithmetic. A production
version would chunk in a native extension; the algorithm wouldn't change.

## Tests

21 unit tests, stdlib `unittest`, no dependencies:

```bash
python3 -m unittest discover -s tests -v
python3 bench/bench.py
```

Coverage includes: GF(256) field axioms; Reed-Solomon reconstruction
from **every** k-subset of shards for (k,m) in
{(1,1), (2,1), (4,2), (6,3), (10,4)}; CDC boundary re-synchronisation
after insertion; dedup of identical and near-duplicate objects; shard
placement on distinct nodes; survival of m node failures and clean
failure beyond m; bit-rot detection and scrub repair; redundancy
restoration after node death; unrepairable-chunk reporting; versioning;
range reads (including that only overlapping chunks decode); multipart
commit/abort/missing-part; GC preserving shared chunks; degraded writes
below k+m nodes and refusal below k.

CI (GitHub Actions, Python 3.12) runs the tests and the benchmark on
every push and pull request.

## Honest limits

- **Simulated nodes, in-memory only.** Nodes are dicts in one process;
  there is no networking, persistence, S3/HTTP API, auth, or multi-tenancy.
  This is the storage *core* (chunking/dedup/coding/placement/repair),
  not a deployable service. Failure injection (`kill_node`,
  `simulate_bit_rot`) is deliberately deterministic for testing.
- **Single process, coarse lock.** One `threading.RLock` guards the
  store; no concurrent-writer protocol, no consensus for manifests.
- **CDC throughput** is ~4 MiB/s in pure Python (see benchmarks).
- **Whole-object API.** `put`/`get` take/return `bytes`; no streaming,
  so very large objects must fit in memory (multipart parts likewise).
- **Chunk metadata is not itself erasure-coded or replicated** — losing
  the manifest/placement table loses the store, the same metadata-
  durability problem real systems solve with a replicated metadata tier.
- Dedup is exact-chunk only (no similarity/delta compression), and
  scrub is a full scan (no incremental/rate-limited background scrubber).

## Layout

```
src/blobforge/
  gf256.py     GF(256) arithmetic, matrix inversion over the field
  chunking.py  gear-hash content-defined chunking
  erasure.py   systematic Reed-Solomon encode/decode/repair
  store.py     BlobStore: placement, versions, multipart, scrub, GC
tests/test_blobforge.py
bench/bench.py
```

## License

MIT — see [LICENSE](LICENSE).
