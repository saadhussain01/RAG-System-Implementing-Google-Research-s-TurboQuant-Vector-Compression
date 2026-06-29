"""
Chunking
--------
Splits raw documents into overlapping word-windows before embedding.
Overlap matters because TurboQuant (and any quantizer) compresses whatever
vector you hand it -- if a fact gets sliced across a hard chunk boundary
with zero overlap, no amount of clever indexing recovers it at query time.
This stage has nothing to do with the paper; it's pre-processing that
happens before any vector ever exists.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int


def chunk_text(text: str, chunk_size: int = 220, overlap: int = 40) -> list[str]:
    """Word-based sliding window chunking.

    chunk_size / overlap are in words, not tokens -- close enough for most
    embedding models (~0.75 tokens/word) and avoids pulling in a tokenizer
    just for splitting.
    """
    words = text.split()
    if not words:
        return []

    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def load_and_chunk_directory(
    directory: str | Path,
    chunk_size: int = 220,
    overlap: int = 40,
    extensions: tuple[str, ...] = (".txt", ".md"),
) -> list[Chunk]:
    """Walk a directory, chunk every matching file, return flat list of Chunks."""
    directory = Path(directory)
    all_chunks: list[Chunk] = []

    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in extensions:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        pieces = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for i, piece in enumerate(pieces):
            all_chunks.append(
                Chunk(text=piece, source=str(path.relative_to(directory)), chunk_index=i)
            )

    return all_chunks
