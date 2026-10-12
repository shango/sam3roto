"""Propagation windows (PRD 7, Chunking and memory)."""

OVERLAP = 10


def plan_windows(
    start: int, end: int, chunk_len: int, overlap: int = OVERLAP
) -> list[tuple[int, int]]:
    """Windows covering start..end inclusive, in propagation order.

    `end < start` means backward. Each window is returned as (seed, last) in propagation
    order; window k+1 starts `overlap` frames before window k ends and is seeded from
    the mask window k wrote at that frame.
    """
    if chunk_len <= overlap:
        raise ValueError(f"chunk_len {chunk_len} must exceed overlap {overlap}")
    step = 1 if end >= start else -1
    total = abs(end - start) + 1
    out = []
    seed = start
    while True:
        last = seed + step * (chunk_len - 1)
        if (last - end) * step >= 0 or total <= chunk_len:
            out.append((seed, end))
            return out
        out.append((seed, last))
        seed = last - step * (overlap - 1)
