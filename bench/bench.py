"""blobforge benchmarks.  Run: python3 bench/bench.py

Deterministic payloads (SHA-256 hash chain) so runs are comparable.
Numbers are single-machine, in-process, simulated-node figures -- they
measure the coding/chunking core, not a networked storage service.
"""
import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from blobforge import BlobStore, ChunkConfig, ReedSolomon, chunk_data  # noqa: E402

MIB = 1024 * 1024


def payload(n, seed=b"bench"):
    out = bytearray()
    counter = 0
    while len(out) < n:
        out += hashlib.sha256(seed + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:n])


def timed(label, fn, nbytes):
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    mib_s = (nbytes / MIB) / elapsed if elapsed else float("inf")
    print(f"| {label} | {elapsed * 1000:.1f} ms | {mib_s:.1f} MiB/s |")
    return result, elapsed


def main():
    print("| Benchmark | Time | Throughput |")
    print("|---|---|---|")

    data4 = payload(4 * MIB)
    cfg = ChunkConfig()  # 4 KiB min / 16 KiB avg / 64 KiB max
    chunks, _ = timed("CDC chunking, 4 MiB (16 KiB avg)",
                      lambda: chunk_data(data4, cfg), len(data4))
    print(f"  ({len(chunks)} chunks, avg {len(data4) // len(chunks)} bytes)")

    rs = ReedSolomon(4, 2)
    data1 = payload(MIB, seed=b"rs")
    shards, _ = timed("Reed-Solomon encode k=4,m=2, 1 MiB",
                      lambda: rs.encode(data1), len(data1))
    survivors = {2: shards[2], 3: shards[3], 4: shards[4], 5: shards[5]}
    timed("Reed-Solomon decode (2 data shards lost), 1 MiB",
          lambda: rs.decode(survivors, len(data1)), len(data1))
    rs_big = ReedSolomon(10, 4)
    shards_big = rs_big.encode(data1)
    keep = {i: shards_big[i] for i in range(4, 14)}
    timed("Reed-Solomon decode k=10,m=4 (4 lost), 1 MiB",
          lambda: rs_big.decode(keep, len(data1)), len(data1))

    store = BlobStore(k=4, m=2, num_nodes=8)
    timed("PUT 4 MiB object (chunk+dedup+RS+place)",
          lambda: store.put("obj", data4), len(data4))
    timed("PUT same 4 MiB again (100% dedup hit)",
          lambda: store.put("obj-copy", data4), len(data4))
    timed("GET 4 MiB object (healthy)", lambda: store.get("obj"), len(data4))
    store.kill_node(0)
    store.kill_node(1)
    timed("GET 4 MiB with 2 nodes dead (reconstruct)",
          lambda: store.get("obj"), len(data4))
    report, _ = timed("Scrub+repair after 2 node deaths",
                      store.scrub, len(data4))
    print(f"  (repaired {report.repaired_shards} shards, "
          f"{report.checked_chunks} chunks checked)")
    timed("Range read 4 KiB from 4 MiB object",
          lambda: store.get_range("obj", MIB, MIB + 4096), 4096)
    print(f"  (chunks decoded for range read: "
          f"{store.last_range_chunks_decoded} of "
          f"{store.stats().unique_chunks})")

    stats = store.stats()
    print()
    print(f"logical={stats.logical_bytes / MIB:.1f} MiB "
          f"unique_chunks={stats.unique_chunks} "
          f"unique_bytes={stats.unique_chunk_bytes / MIB:.1f} MiB "
          f"physical={stats.physical_bytes / MIB:.1f} MiB "
          f"dedup_ratio={stats.dedup_ratio:.2f}x "
          f"overhead={stats.storage_overhead:.3f}x "
          f"dedup_saved={stats.dedup_bytes_saved / MIB:.1f} MiB")
    assert store.get("obj") == data4
    print("integrity check: OK")


if __name__ == "__main__":
    main()
