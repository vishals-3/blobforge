"""Systematic Reed-Solomon erasure coding over GF(256), from scratch.

``k`` data shards + ``m`` parity shards; the original data can be rebuilt
from *any* ``k`` of the ``k + m`` shards, so up to ``m`` shard losses
(node failures, bit rot) are survivable at (k+m)/k storage overhead --
e.g. k=4, m=2 costs 1.5x instead of 3x for triple replication while
tolerating the same 2 failures.  This is the scheme behind S3/Backblaze/
Ceph-style durability.

Construction: start from a Vandermonde matrix V (row i is
[x_i^0, x_i^1, ..., x_i^(k-1)] for distinct non-zero x_i, so any k rows
are invertible), then multiply by the inverse of its top k rows.  The
result is *systematic* -- the top k rows become the identity, so data
shards are stored verbatim and reads need no decoding when nothing is
lost -- while any k rows of the product stay invertible, which is exactly
the any-k-reconstructs property.  Decoding inverts the k x k submatrix
formed by whichever shards survived.
"""
from __future__ import annotations

from .gf256 import apply_row, gf_pow, matrix_invert, matrix_mul


class ReedSolomon:
    def __init__(self, k: int, m: int) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if m < 0:
            raise ValueError("m must be >= 0")
        if k + m > 255:
            raise ValueError("k + m must be <= 255 (GF(256) limit)")
        self.k = k
        self.m = m
        self.n = k + m
        vandermonde = [[gf_pow(i + 1, j) for j in range(k)]
                       for i in range(self.n)]
        top_inverse = matrix_invert(vandermonde[:k])
        self.matrix = matrix_mul(vandermonde, top_inverse)
        # Sanity: systematic form means the top k rows are the identity.
        assert self.matrix[:k] == [[1 if i == j else 0 for j in range(k)]
                                   for i in range(k)]

    @property
    def overhead(self) -> float:
        return self.n / self.k

    def shard_len(self, data_len: int) -> int:
        return -(-data_len // self.k)  # ceil

    def encode(self, data: bytes) -> list[bytes]:
        """Split ``data`` into n shards (k data verbatim + m parity)."""
        if not data:
            return [b""] * self.n
        sl = self.shard_len(len(data))
        padded = data + bytes(sl * self.k - len(data))
        data_shards = [padded[i * sl:(i + 1) * sl] for i in range(self.k)]
        parity = [apply_row(self.matrix[self.k + i], data_shards)
                  for i in range(self.m)]
        return data_shards + parity

    def decode(self, shards: dict[int, bytes], original_len: int) -> bytes:
        """Rebuild the original bytes from any k shards, keyed by index."""
        if len(shards) < self.k:
            raise ValueError(
                f"need at least {self.k} shards, have {len(shards)}")
        chosen = sorted(shards)[:self.k]
        # Fast path: all data shards present, no matrix work.
        if chosen == list(range(self.k)):
            return b"".join(shards[i] for i in chosen)[:original_len]
        submatrix = [self.matrix[i] for i in chosen]
        inverse = matrix_invert(submatrix)
        survivors = [shards[i] for i in chosen]
        data_shards = [apply_row(inverse[i], survivors)
                       for i in range(self.k)]
        return b"".join(data_shards)[:original_len]

    def reconstruct_shard(self, index: int, shards: dict[int, bytes],
                          original_len: int) -> bytes:
        """Rebuild one missing/corrupt shard (for scrub/repair)."""
        if not 0 <= index < self.n:
            raise ValueError(f"shard index {index} out of range")
        data = self.decode(shards, original_len)
        return self.encode(data)[index]
