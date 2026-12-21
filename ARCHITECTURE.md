# blobforge architecture

A single-process model of the storage core of an S3-style object store:
everything between "bytes arrive" and "bytes survive node loss", with
nodes simulated so failures are deterministic and testable.

## Components

### Content-defined chunking (`chunking.py`)

Gear rolling hash: `h = (h << 1) + GEAR[byte]` over a fixed-seed table.
A boundary is cut once the chunk reaches `min_size` and the low
`log2(avg_size)` bits of `h` are zero (probability `1/avg_size` per
byte), or unconditionally at `max_size`. Expected chunk size is roughly
`min_size + avg_size`. Because the hash depends only on recent content,
an insertion perturbs only nearby boundaries; later boundaries
re-synchronise, which is what makes dedup work on edited files. The gear
table seed is fixed forever: changing it would change every chunk id.

### Content addressing and dedup (`store.py:_ingest`)

Chunk id = SHA-256 of the chunk bytes. If the id is already in the chunk
table, ingest is a no-op for that chunk (counted in
`dedup_bytes_saved`); identical objects and shared regions across
objects/versions/parts therefore cost no extra storage. Objects are
manifests: ordered tuples of chunk ids plus size and whole-object
SHA-256. Versions are immutable manifests under a key with monotonic
version numbers (never reused, even after deletion).

### Reed-Solomon over GF(256) (`gf256.py`, `erasure.py`)

Field: primitive polynomial 0x11d, generator 2, exp/log tables.
Encoding matrix: Vandermonde rows `[x_i^0 … x_i^(k-1)]` for distinct
non-zero `x_i`, multiplied by the inverse of its top k rows. The product
is systematic (top k rows = identity, data shards verbatim, healthy
reads need no decode) and any k rows remain invertible, giving the
any-k-reconstructs property. Decoding inverts the k×k submatrix of
whichever shards survived (Gauss-Jordan over GF(256)) and applies it.

Performance trick: multiplying a shard by a GF constant is a byte-wise
map, so it is done with a precomputed 256-byte `bytes.translate` table;
XOR of shard vectors is done as big-int XOR. Both run in C, which is
why the codec exceeds 100 MiB/s in pure Python while the per-byte CDC
loop is the PUT bottleneck (~4 MiB/s).

Constraint: k + m ≤ 255 (GF(256) has 255 non-zero elements).

### Placement (`store.py:_ranked_nodes`, `_place_shard`)

Rendezvous (highest-random-weight) hashing: each alive node gets a
deterministic score `SHA-256(chunk_id:node_id)`; shards go to the
highest-scoring nodes, preferring nodes not already holding a shard of
the chunk, so one node failure costs at most one shard per chunk.
Placement needs no coordinator and is stable as nodes join/leave.
Co-location happens only when fewer alive nodes than shards force it
(e.g. repair while nodes are still dead).

### Failure model and reads

Nodes fail by `kill_node` (unreachable; bytes retained but inaccessible)
and corrupt by `simulate_bit_rot` (byte flipped, checksum not updated).
Every shard has a recorded SHA-256. A read collects shards that are on
alive nodes **and** match their checksum; corrupt/missing/dead shards
are erasures. With ≥ k good shards the chunk is reconstructed and
verified against its content address; with < k the read raises
`UnavailableError` — never partial or unverified data.

Writes require ≥ k alive nodes (else `UnavailableError`). With between
k and k+m−1 alive nodes, a degraded write places one shard per alive
node; scrub restores full k+m redundancy when nodes return.

### Scrub / repair (`store.py:scrub`)

Full audit: for every chunk, classify each of the k+m shard slots as
good, corrupt (checksum mismatch on a live node), or missing (no
placement, dead node, or absent bytes). If ≥ k are good, missing/corrupt
shards are rebuilt by decoding and re-encoding; corrupt shards on live
nodes are overwritten in place, others are re-placed by rendezvous
hashing avoiding nodes already holding the chunk. Stale copies left on
previously dead nodes become orphans and are swept when reachable.
Chunks with < k good shards are reported in `unrepairable_chunks`;
scrub never fabricates data. `scrub(repair=False)` is a dry-run audit.

### Multipart uploads

`initiate → upload_part* → complete | abort`, S3-style. Parts are
chunked/deduped/erasure-coded at upload time (so dedup applies across
parts and existing objects), may arrive out of order, and may be
overwritten. Complete concatenates part manifests in part-number order
and verifies the assembled bytes before committing a new version.
Abort drops the upload; its chunks become GC-eligible. In-flight parts
are GC roots, so GC cannot free chunks an upload still needs.

### Garbage collection (`store.py:collect_garbage`)

Mark-sweep, not refcounting: roots are all live object versions and all
pending multipart parts. Unreferenced chunk metadata is dropped and its
shards removed from alive nodes (copies on dead nodes become orphans
for scrub to sweep after revival). Deleting an object only removes
manifests; space is reclaimed at GC, matching real object stores'
async reclamation.

### Range reads

`get_range(key, start, end)` walks the manifest, decodes only chunks
overlapping `[start, end)`, and slices. `last_range_chunks_decoded`
exposes the count for tests/benchmarks.

## Invariants

1. A chunk id is the SHA-256 of its bytes; reconstructed chunks and
   whole objects are verified against their hashes before returning.
2. A committed version's manifest is immutable; version numbers are
   monotonic per key.
3. Shards of a chunk sit on distinct nodes whenever ≥ k+m nodes are
   alive at placement time.
4. GC never frees a chunk referenced by a live version or pending part.
5. Reads/scrub either return verified bytes or raise/report — no
   silent corruption path.

## What a production version would add

Networked node agents with a real RPC/data plane; persistent chunk and
manifest storage with the metadata tier itself replicated (Raft) or
erasure-coded; streaming PUT/GET; an S3-compatible HTTP API with auth;
background rate-limited scrubbing and rebalancing on node join/leave;
native (SIMD) CDC and GF arithmetic. The algorithms here — CDC, content
addressing, systematic Reed-Solomon, HRW placement, checksum scrub,
mark-sweep GC — are the ones those systems use; the simulation boundary
is the node/process layer, not the storage logic.
