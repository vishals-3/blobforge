"""Arithmetic in GF(256), the finite field Reed-Solomon coding works over.

Field defined by the primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d),
the same polynomial used by QR codes and many storage systems.  Generator 2
is primitive for this polynomial, so powers of 2 cycle through all 255
non-zero elements; that gives exp/log tables that turn multiplication and
division into table lookups.

Everything here is implemented from scratch -- no third-party code.
"""
from __future__ import annotations

from functools import lru_cache

_POLY = 0x11D


def _build_tables() -> tuple[list[int], list[int]]:
    exp = [0] * 512  # doubled so log sums (max 254+254) need no modulo
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _POLY
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return exp, log


EXP, LOG = _build_tables()


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("division by zero in GF(256)")
    if a == 0:
        return 0
    return EXP[(LOG[a] - LOG[b]) % 255]


def gf_pow(a: int, power: int) -> int:
    if power == 0:
        return 1
    if a == 0:
        return 0
    return EXP[(LOG[a] * power) % 255]


def gf_inverse(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("0 has no inverse in GF(256)")
    return EXP[255 - LOG[a]]


@lru_cache(maxsize=256)
def mul_table(coeff: int) -> bytes:
    """256-byte translation table mapping x -> coeff * x.

    ``data.translate(mul_table(c))`` multiplies a whole shard by a constant
    in C speed, which is what makes pure-Python erasure coding usable:
    the per-byte work leaves the interpreter loop.
    """
    if coeff == 0:
        return bytes(256)
    if coeff == 1:
        return bytes(range(256))
    return bytes(gf_mul(coeff, x) for x in range(256))


def xor_bytes(parts: list[bytes]) -> bytes:
    """XOR equal-length byte strings via big-int arithmetic (C speed)."""
    if not parts:
        return b""
    acc = int.from_bytes(parts[0], "little")
    for part in parts[1:]:
        acc ^= int.from_bytes(part, "little")
    return acc.to_bytes(len(parts[0]), "little")


def apply_row(coeffs: list[int], shards: list[bytes]) -> bytes:
    """Compute sum(coeffs[i] * shards[i]) byte-wise over GF(256)."""
    terms = [
        shard.translate(mul_table(c))
        for c, shard in zip(coeffs, shards)
        if c != 0
    ]
    if not terms:
        return bytes(len(shards[0])) if shards else b""
    return xor_bytes(terms)


def matrix_invert(matrix: list[list[int]]) -> list[list[int]]:
    """Invert a square matrix over GF(256) by Gauss-Jordan elimination."""
    n = len(matrix)
    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("matrix must be non-empty and square")
    # Augment with the identity.
    aug = [list(row) + [1 if i == j else 0 for j in range(n)]
           for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            raise ValueError("matrix is singular over GF(256)")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        inv_pivot = gf_inverse(aug[col][col])
        aug[col] = [gf_mul(v, inv_pivot) for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [v ^ gf_mul(factor, p)
                          for v, p in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def matrix_mul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    rows, inner, cols = len(a), len(b), len(b[0])
    out = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        for t in range(inner):
            if a[i][t] == 0:
                continue
            ait = a[i][t]
            for j in range(cols):
                out[i][j] ^= gf_mul(ait, b[t][j])
    return out
