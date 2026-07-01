"""Fixed-size, overlapping character-based text chunking.

Chunking strategy: split text into windows of `chunk_size` characters with
`chunk_overlap` characters shared between consecutive chunks, breaking on a
whitespace boundary near the window edge when possible so words are not split
mid-token. This is simple, dependency-free, and its output size is easy to assert
on in tests (unlike token-based chunkers whose counts depend on a tokenizer).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    text: str
    index: int
    start_offset: int
    end_offset: int


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    """Split `text` into overlapping chunks.

    Guarantees:
      - Every chunk has length <= chunk_size (except possibly due to word-boundary
        snapping, which only ever shrinks a chunk, never grows it past chunk_size).
      - Consecutive chunks overlap by approximately `chunk_overlap` characters.
      - The final chunk always ends exactly at len(text).
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    text = text.strip()
    if not text:
        return []

    chunks: list[TextChunk] = []
    start = 0
    index = 0
    n = len(text)
    last_start = -1

    while start < n:
        end = min(start + chunk_size, n)
        # Snap end to the nearest preceding whitespace boundary, unless we're at the
        # very end of the text or that would shrink the chunk to near-nothing.
        if end < n:
            snap = text.rfind(" ", start, end)
            if snap != -1 and snap > start + int(chunk_size * 0.5):
                end = snap
        chunk_str = text[start:end].strip()
        if chunk_str:
            chunks.append(TextChunk(text=chunk_str, index=index, start_offset=start, end_offset=end))
            index += 1
        if end >= n:
            break
        next_start = end - chunk_overlap
        if next_start <= last_start:
            # Guard against zero/negative progress (e.g. pathological whitespace).
            next_start = end
        last_start = start
        start = next_start
    return chunks
