import hashlib
import itertools
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from blobforge import (  # noqa: E402
    BlobStore, ChunkConfig, NotFoundError, ReedSolomon, UnavailableError,
    chunk_data, chunk_id,
)
from blobforge.gf256 import gf_div, gf_inverse, gf_mul, gf_pow  # noqa: E402

SMALL = ChunkConfig(min_size=1024, avg_size=4096, max_size=16384)


def payload(n, seed=b"blobforge"):
    """Deterministic pseudo-random bytes (hash chain), length n."""
    out = bytearray()
    counter = 0
    while len(out) < n:
        out += hashlib.sha256(seed + counter.to_bytes(4, "little")).digest()
        counter += 1
    return bytes(out[:n])


def make_store(**kw):
    kw.setdefault("chunk_config", SMALL)
    return BlobStore(**kw)


class TestGF256(unittest.TestCase):
    def test_field_axioms(self):
        for a in (1, 2, 3, 87, 200, 255):
            self.assertEqual(gf_mul(a, 1), a)
            self.assertEqual(gf_mul(a, gf_inverse(a)), 1)
            self.assertEqual(gf_div(a, a), 1)
            self.assertEqual(gf_pow(a, 255), 1)  # multiplicative group order
        self.assertEqual(gf_mul(0, 200), 0)
        with self.assertRaises(ZeroDivisionError):
            gf_inverse(0)


class TestReedSolomon(unittest.TestCase):
    def test_any_k_shards_reconstruct(self):
        for k, m in [(1, 1), (2, 1), (4, 2), (6, 3), (10, 4)]:
            rs = ReedSolomon(k, m)
            data = payload(1000 + k, seed=f"rs{k}-{m}".encode())
            shards = rs.encode(data)
            self.assertEqual(len(shards), k + m)
            # Systematic: data shards are verbatim slices of padded data.
            self.assertTrue(b"".join(shards[:k]).startswith(data))
            for keep in itertools.combinations(range(k + m), k):
                got = rs.decode({i: shards[i] for i in keep}, len(data))
                self.assertEqual(got, data, f"k={k} m={m} keep={keep}")

    def test_insufficient_shards_and_bad_params(self):
        rs = ReedSolomon(4, 2)
        shards = rs.encode(payload(100))
        with self.assertRaises(ValueError):
            rs.decode({0: shards[0], 1: shards[1]}, 100)
        with self.assertRaises(ValueError):
            ReedSolomon(0, 2)
        with self.assertRaises(ValueError):
            ReedSolomon(250, 10)  # exceeds GF(256) limit

    def test_empty_and_tiny(self):
        rs = ReedSolomon(4, 2)
        self.assertEqual(rs.decode({i: s for i, s in
                                    enumerate(rs.encode(b""))}, 0), b"")
        shards = rs.encode(b"x")
        self.assertEqual(rs.decode({2: shards[2], 3: shards[3],
                                    4: shards[4], 5: shards[5]}, 1), b"x")


class TestChunking(unittest.TestCase):
    def test_bounds_and_reassembly(self):
        data = payload(200_000)
        chunks = chunk_data(data, SMALL)
        self.assertEqual(b"".join(chunks), data)
        for chunk in chunks[:-1]:
            self.assertGreaterEqual(len(chunk), SMALL.min_size)
            self.assertLessEqual(len(chunk), SMALL.max_size)
        avg = len(data) / len(chunks)
        self.assertTrue(1024 < avg < 16384, f"avg chunk {avg:.0f}")

    def test_insertion_resyncs_boundaries(self):
        """CDC's point: a small insert must not shift every later chunk."""
        data = payload(300_000)
        before = {chunk_id(c) for c in chunk_data(data, SMALL)}
        edited = data[:5000] + b"INSERTED-BYTES" * 10 + data[5000:]
        after = {chunk_id(c) for c in chunk_data(edited, SMALL)}
        shared = len(before & after) / len(before)
        self.assertGreater(shared, 0.8, f"only {shared:.0%} chunks shared")


class TestBlobStore(unittest.TestCase):
    def test_roundtrip_sizes(self):
        store = make_store()
        for n in (0, 1, 3, 100, 4096, 100_000):
            data = payload(n, seed=f"n{n}".encode())
            store.put(f"obj-{n}", data)
            self.assertEqual(store.get(f"obj-{n}"), data)
        with self.assertRaises(NotFoundError):
            store.get("nope")

    def test_dedup_identical_and_overlapping(self):
        store = make_store()
        data = payload(120_000)
        store.put("a", data)
        chunks_after_a = store.stats().unique_chunks
        store.put("b", data)  # identical: zero new chunks
        stats = store.stats()
        self.assertEqual(stats.unique_chunks, chunks_after_a)
        self.assertEqual(stats.dedup_bytes_saved, len(data))
        self.assertAlmostEqual(stats.dedup_ratio, 2.0, places=5)
        # Near-duplicate shares most chunks.
        edited = data[:10_000] + b"z" * 500 + data[10_500:]
        store.put("c", edited)
        self.assertLess(store.stats().unique_chunks, chunks_after_a * 2)

    def test_shards_on_distinct_nodes(self):
        store = make_store(k=4, m=2, num_nodes=8)
        store.put("x", payload(50_000))
        for meta in store._chunks.values():
            nodes = [p.node_id for p in meta.placements.values()]
            self.assertEqual(len(nodes), 6)
            self.assertEqual(len(set(nodes)), 6, "shards must not co-locate")

    def test_survives_m_node_failures_then_fails(self):
        store = make_store(k=4, m=2, num_nodes=6)  # every node holds a shard
        data = payload(80_000)
        store.put("x", data)
        store.kill_node(0)
        store.kill_node(1)
        self.assertEqual(store.get("x"), data)  # m=2 losses tolerated
        store.kill_node(2)
        with self.assertRaises(UnavailableError):
            store.get("x")
        store.revive_node(2)
        self.assertEqual(store.get("x"), data)

    def test_bit_rot_detected_and_scrub_repairs(self):
        store = make_store()
        data = payload(80_000)
        store.put("x", data)
        store.simulate_bit_rot()
        store.simulate_bit_rot(node_id=1) if store._nodes[1].shards else None
        # Reads route around corrupt shards via checksum + parity.
        self.assertEqual(store.get("x"), data)
        report = store.scrub()
        self.assertGreaterEqual(report.corrupt_shards, 1)
        self.assertEqual(report.repaired_shards, report.corrupt_shards)
        self.assertEqual(report.unrepairable_chunks, ())
        clean = store.scrub()
        self.assertEqual((clean.corrupt_shards, clean.missing_shards), (0, 0))
        self.assertEqual(store.get("x"), data)

    def test_scrub_restores_redundancy_after_node_death(self):
        store = make_store(k=4, m=2, num_nodes=8)
        data = payload(80_000)
        store.put("x", data)
        store.kill_node(0)
        store.kill_node(1)
        report = store.scrub()
        self.assertGreater(report.missing_shards, 0)
        self.assertEqual(report.repaired_shards, report.missing_shards)
        # Full redundancy again: two *more* node deaths are survivable.
        alive = [n["node_id"] for n in store.node_status() if n["alive"]]
        store.kill_node(alive[0])
        store.kill_node(alive[1])
        self.assertEqual(store.get("x"), data)

    def test_unrepairable_when_too_many_shards_lost(self):
        store = make_store(k=2, m=1, num_nodes=3)
        store.put("x", payload(20_000))
        store.kill_node(0)
        store.kill_node(1)
        report = store.scrub()
        self.assertTrue(report.unrepairable_chunks)
        self.assertEqual(report.repaired_shards, 0)

    def test_versioning(self):
        store = make_store()
        self.assertEqual(store.put("doc", b"v1-content"), 1)
        self.assertEqual(store.put("doc", b"v2-content-longer"), 2)
        self.assertEqual(store.get("doc"), b"v2-content-longer")
        self.assertEqual(store.get("doc", version=1), b"v1-content")
        self.assertEqual(store.list_versions("doc"), [1, 2])
        self.assertEqual(store.head("doc", version=1).size, len(b"v1-content"))
        store.delete_version("doc", 1)
        with self.assertRaises(NotFoundError):
            store.get("doc", version=1)
        # Version numbers are monotonic even after deletion.
        self.assertEqual(store.put("doc", b"v3"), 3)

    def test_range_reads(self):
        store = make_store()
        data = payload(150_000)
        store.put("x", data)
        self.assertEqual(store.get_range("x", 0, 10), data[:10])
        self.assertEqual(store.get_range("x", 50_000, 50_100),
                         data[50_000:50_100])
        self.assertEqual(store.get_range("x", len(data) - 5), data[-5:])
        self.assertEqual(store.get_range("x", len(data)), b"")
        # A small range decodes only overlapping chunks, not the object.
        store.get_range("x", 60_000, 60_100)
        self.assertLessEqual(store.last_range_chunks_decoded, 2)
        self.assertGreater(store.stats().unique_chunks, 10)
        with self.assertRaises(ValueError):
            store.get_range("x", -1)
        with self.assertRaises(ValueError):
            store.get_range("x", 100, 50)

    def test_multipart_commit_and_abort(self):
        store = make_store()
        parts = [payload(30_000, seed=b"p1"), payload(30_000, seed=b"p2"),
                 payload(7_000, seed=b"p3")]
        uid = store.initiate_multipart("big")
        # Out-of-order part upload; commit assembles in part-number order.
        store.upload_part(uid, 2, parts[1])
        store.upload_part(uid, 1, parts[0])
        store.upload_part(uid, 3, parts[2])
        version = store.complete_multipart(uid)
        self.assertEqual(version, 1)
        self.assertEqual(store.get("big"), b"".join(parts))
        with self.assertRaises(NotFoundError):
            store.complete_multipart(uid)  # upload is consumed

        uid2 = store.initiate_multipart("abandoned")
        store.upload_part(uid2, 1, payload(40_000, seed=b"junk"))
        before = store.stats().unique_chunks
        store.abort_multipart(uid2)
        gc = store.collect_garbage()
        self.assertGreater(gc.chunks_removed, 0)
        self.assertLess(store.stats().unique_chunks, before)
        self.assertEqual(store.get("big"), b"".join(parts))

    def test_multipart_missing_part_rejected(self):
        store = make_store()
        uid = store.initiate_multipart("x")
        store.upload_part(uid, 1, b"hello")
        with self.assertRaises(NotFoundError):
            store.complete_multipart(uid, part_numbers=[1, 2])

    def test_gc_keeps_referenced_shared_chunks(self):
        store = make_store()
        data = payload(90_000)
        store.put("keep", data)
        store.put("drop", data)          # fully deduped against "keep"
        store.put("unique", payload(90_000, seed=b"other"))
        store.delete("drop")
        store.delete("unique")
        gc = store.collect_garbage()
        self.assertGreater(gc.chunks_removed, 0)   # "unique" chunks freed
        self.assertEqual(store.get("keep"), data)  # shared chunks survive
        again = store.collect_garbage()
        self.assertEqual(again.chunks_removed, 0)  # idempotent

    def test_degraded_write_and_repair(self):
        store = make_store(k=4, m=2, num_nodes=8)
        for node in (0, 1, 2):
            store.kill_node(node)  # 5 alive: k <= alive < k+m
        data = payload(60_000)
        store.put("x", data)
        self.assertEqual(store.get("x"), data)
        for node in (0, 1, 2):
            store.revive_node(node)
        report = store.scrub()
        self.assertGreater(report.repaired_shards, 0)
        for meta in store._chunks.values():
            self.assertEqual(len(meta.placements), 6)

    def test_write_refused_below_k_nodes(self):
        store = make_store(k=4, m=2, num_nodes=8)
        for node in range(5):
            store.kill_node(node)  # 3 alive < k=4
        with self.assertRaises(UnavailableError):
            store.put("x", payload(10_000))

    def test_stats_overhead_near_rs_ratio(self):
        store = make_store(k=4, m=2, num_nodes=8)
        store.put("x", payload(400_000))
        stats = store.stats()
        # Physical/unique ~= (k+m)/k = 1.5, plus per-chunk padding.
        self.assertTrue(1.45 < stats.storage_overhead < 1.65,
                        f"overhead {stats.storage_overhead:.3f}")


if __name__ == "__main__":
    unittest.main()
