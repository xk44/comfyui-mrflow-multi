from __future__ import annotations


def iter_frame_chunks(total: int, chunk: int) -> list[tuple[int, int]]:
    if total <= 0:
        raise ValueError("total must be > 0")
    if chunk <= 0:
        raise ValueError("chunk must be > 0")

    return [(start, min(start + chunk, total)) for start in range(0, total, chunk)]
