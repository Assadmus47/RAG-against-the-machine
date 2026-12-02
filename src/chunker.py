"""Split documents into chunks with exact character positions."""

from .models import Document, Chunk
from typing import List
from .loader import load_documents

def split_by_size(
    doc: Document, start: int, end: int, max_size: int
) -> List[Chunk]:
    """Split a region of a document into chunks of at most max_size chars.

    Args:
        doc: The document to split.
        start: Absolute index where the region starts.
        end: Absolute index where the region ends (exclusive).
        max_size: Maximum number of characters per chunk.

    Returns:
        A list of chunks covering the region, in order.
    """
    if max_size <= 0:
        raise ValueError("max_size must be positive")
    chunks: List[Chunk] = []
    pos = start
    while pos < end:
        chunk_end = min(pos + max_size, end)
        chunks.append(
            Chunk(
                file_path=doc.file_path,
                first_character_index=pos,
                last_character_index=chunk_end,
                text=doc.content[pos:chunk_end],
            )
        )
        pos = chunk_end
    return chunks
