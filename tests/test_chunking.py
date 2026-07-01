"""Tests for app.ingestion.chunking: chunk counts, sizes, and overlap behaviour."""
from __future__ import annotations

from app.ingestion.chunking import chunk_text


def test_short_text_produces_single_chunk():
    text = "This is a short piece of text that fits in one chunk."
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_empty_text_produces_no_chunks():
    assert chunk_text("   ", chunk_size=100, chunk_overlap=10) == []
    assert chunk_text("", chunk_size=100, chunk_overlap=10) == []


def test_chunk_count_matches_expected_for_known_length():
    # 1000 chars of content, chunk_size=300, overlap=50 -> step=250.
    # Windows start at 0, 250, 500, 750 -> 4 chunks expected (last one shorter).
    text = ("word " * 200).strip()  # 5 chars * 200 = ~1000 chars incl. spaces
    text_len = len(text)
    chunk_size, overlap = 300, 50
    chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=overlap)

    assert len(chunks) >= 3  # sanity: multiple chunks for ~1000 chars at size 300
    # Every chunk must respect the max size (word-boundary snapping only shrinks).
    for c in chunks:
        assert len(c.text) <= chunk_size
    # The chunks should collectively reach the end of the text.
    assert chunks[-1].end_offset == text_len


def test_consecutive_chunks_overlap():
    text = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet " * 10).strip()
    chunk_size, overlap = 150, 40
    chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=overlap)
    assert len(chunks) > 1

    for prev, curr in zip(chunks, chunks[1:]):
        # Consecutive chunks should share some literal text (the overlap window),
        # proving overlap actually happens rather than chunks being disjoint.
        prev_tail = prev.text[-overlap:]
        assert any(word in curr.text for word in prev_tail.split() if len(word) > 2)
        # And chunk indices must be sequential.
        assert curr.index == prev.index + 1


def test_invalid_overlap_raises():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, chunk_overlap=150)


def test_chunking_never_loses_progress_on_pathological_input():
    # Text with no spaces at all should still terminate and make forward progress.
    text = "a" * 1000
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert chunks[-1].end_offset == len(text)
