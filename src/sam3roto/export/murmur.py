"""MurmurHash3_x86_32 and the Cryptomatte ID conversion (PRD 10.1).

Ported from the Psyop Cryptomatte reference (BSD-3, https://github.com/Psyop/Cryptomatte),
which follows Austin Appleby's public-domain MurmurHash3.
"""

import struct

_C1, _C2 = 0xCC9E2D51, 0x1B873593
_M32 = 0xFFFFFFFF


def _rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & _M32


def _fmix(h: int) -> int:
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & _M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & _M32
    return h ^ (h >> 16)


def mmh3_32(data: bytes, seed: int = 0) -> int:
    """Unsigned 32-bit MurmurHash3_x86_32 of `data`."""
    h = seed & _M32
    n = len(data) // 4 * 4
    for (k,) in struct.iter_unpack("<I", data[:n]):
        k = (k * _C1) & _M32
        k = _rotl(k, 15)
        k = (k * _C2) & _M32
        h ^= k
        h = _rotl(h, 13)
        h = (h * 5 + 0xE6546B64) & _M32
    tail = data[n:]
    if tail:
        k = int.from_bytes(tail, "little")
        k = (k * _C1) & _M32
        k = _rotl(k, 15)
        k = (k * _C2) & _M32
        h ^= k
    return _fmix(h ^ len(data))


def hash_to_float(h: int) -> float:
    """`uint32_to_float32`: flip bit 23 if the exponent is all 0 or all 1, then reinterpret."""
    if (h >> 23) & 0xFF in (0, 255):
        h ^= 1 << 23
    return struct.unpack("<f", struct.pack("<I", h))[0]


def id_float(name: str) -> float:
    """The float stored in Cryptomatte pixels for an object name."""
    return hash_to_float(mmh3_32(name.encode("utf-8")))
