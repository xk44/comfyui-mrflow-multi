from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
NODE_DIR = ROOT / "ComfyUI-MrFlow-Multi"
sys.path.insert(0, str(NODE_DIR))

from mrflow_multi_video import iter_frame_chunks  # noqa: E402


def test_iter_frame_chunks_exact_division():
    assert iter_frame_chunks(8, 4) == [(0, 4), (4, 8)]


def test_iter_frame_chunks_remainder():
    assert iter_frame_chunks(10, 4) == [(0, 4), (4, 8), (8, 10)]


def test_iter_frame_chunks_chunk_larger_than_total():
    assert iter_frame_chunks(3, 8) == [(0, 3)]


def test_iter_frame_chunks_chunk_one():
    assert iter_frame_chunks(3, 1) == [(0, 1), (1, 2), (2, 3)]


@pytest.mark.parametrize("total, chunk", [(0, 1), (-1, 1), (1, 0), (1, -1)])
def test_iter_frame_chunks_rejects_non_positive_values(total, chunk):
    with pytest.raises(ValueError):
        iter_frame_chunks(total, chunk)
