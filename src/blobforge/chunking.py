"""Content-defined chunking (CDC) with a gear rolling hash.

Fixed-size chunking breaks deduplication when bytes are inserted near the
start of a file: every later boundary shifts, so no chunk matches.  CDC
instead cuts where the *content* says so -- a rolling hash over recent bytes
hits a rare pattern -- so an insertion only disturbs chunks near the edit
and boundaries re-synchronise afterwards.  This is the technique behind
rsync-style delta sync, Borg/restic backups, and dedup in object stores.

Gear hash (used by FastCDC): ``h = (h << 1) + GEAR[byte]``.  Each byte's
influence decays as it is shifted out, giving an effective window without
explicitly maintaining one.  A boundary is declared when the low bits of
the hash are all zero, which happens with probability 1/avg_size per byte
once ``min_size`` is passed; ``max_size`` caps pathological runs.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterator

# Deterministic gear table: fixed seed so chunk boundaries (and therefore
# chunk ids) are stable across processes and versions.
_rng = random.Random(0xB10B)
GEAR: tuple[int, ...] = tuple(_rng.getrandbits(64) for _ in range(256))
_MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class ChunkConfig:
    min_size: int = 4 * 1024
    avg_size: int = 16 * 1024  # must be a power of two
    max_size: int = 64 * 1024

    def __post_init__(self) -> None:
        if self.min_size < 1:
            raise ValueError("min_size must be >= 1")
        if self.avg_size < 2 or self.avg_size & (self.avg_size - 1):
            raise ValueError("avg_size must be a power of two >= 2")
        if self.max_size < self.min_size:
            raise ValueError("max_size must be >= min_size")


def chunk_boundaries(data: bytes, config: ChunkConfig) -> Iterator[tuple[int, int]]:
    """Yield (start, end) spans.  Pure function of content + config."""
    mask = config.avg_size - 1
    n = len(data)
    start = 0
    h = 0
    gear = GEAR
    min_size, max_size = config.min_size, config.max_size
    for i in range(n):
        h = ((h << 1) + gear[data[i]]) & _MASK64
        length = i - start + 1
        if length >= max_size or (length >= min_size and (h & mask) == 0):
            yield start, i + 1
            start = i + 1
            h = 0
    if start < n:
        yield start, n


def chunk_data(data: bytes, config: ChunkConfig) -> list[bytes]:
    return [data[s:e] for s, e in chunk_boundaries(data, config)]


def chunk_id(chunk: bytes) -> str:
    """Content address of a chunk: its SHA-256 hex digest."""
    return hashlib.sha256(chunk).hexdigest()
