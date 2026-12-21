"""blobforge: content-addressed object storage core.

Content-defined chunking, SHA-256 dedup, Reed-Solomon erasure coding
over GF(256) implemented from scratch, simulated node placement/failure,
bit-rot scrub/repair, versioned objects, range reads, multipart uploads,
and mark-sweep GC.  Dependency-free Python 3.11+.
"""
from .chunking import ChunkConfig, chunk_boundaries, chunk_data, chunk_id
from .erasure import ReedSolomon
from .store import (
    BlobForgeError,
    BlobStore,
    GcReport,
    IntegrityError,
    NotFoundError,
    ObjectVersion,
    ScrubReport,
    Stats,
    UnavailableError,
)

__all__ = [
    "BlobForgeError",
    "BlobStore",
    "ChunkConfig",
    "GcReport",
    "IntegrityError",
    "NotFoundError",
    "ObjectVersion",
    "ReedSolomon",
    "ScrubReport",
    "Stats",
    "UnavailableError",
    "chunk_boundaries",
    "chunk_data",
    "chunk_id",
]

__version__ = "0.1.0"
