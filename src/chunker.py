"""Split documents into chunks with exact character positions."""

from .models import Document, Chunk
from typing import List
from .loader import load_documents
import re
from typing import List, Pattern

MD_HEADING: Pattern[str] = re.compile(r"^#{1,6} ", re.MULTILINE)
PY_BLOCK: Pattern[str] = re.compile(
    r"^(?:@.*\n)*(?:async def|def|class) ", re.MULTILINE
)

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

def _chunk_on_boundaries(
    doc: Document, pattern: Pattern[str], max_size: int
) -> List[Chunk]:
    """Split a document at every match of a pattern, then by size.

    Args:
        doc: The document to split.
        pattern: Regex whose matches mark the start of a new section.
        max_size: Maximum number of characters per chunk.

    Returns:
        A list of chunks covering the whole document, in order.
    """
    starts = [m.start() for m in pattern.finditer(doc.content)]
    bounds = [0] + starts + [len(doc.content)]
    chunks: List[Chunk] = []
    for start, end in zip(bounds, bounds[1:]):
        if start < end:
            chunks.extend(split_by_size(doc, start, end, max_size))
    return chunks


def chunk_markdown(doc: Document, max_size: int) -> List[Chunk]:
    """Split a Markdown document into chunks along its headings.

    Args:
        doc: The Markdown document to split.
        max_size: Maximum number of characters per chunk.

    Returns:
        A list of chunks covering the whole document, in order.
    """
    return _chunk_on_boundaries(doc, MD_HEADING, max_size)


def chunk_python(doc: Document, max_size: int) -> List[Chunk]:
    """Split a Python file into chunks along top-level defs and classes.

    Decorators stay attached to the function or class they decorate.

    Args:
        doc: The Python document to split.
        max_size: Maximum number of characters per chunk.

    Returns:
        A list of chunks covering the whole document, in order.
    """
    return _chunk_on_boundaries(doc, PY_BLOCK, max_size)


def chunk_document(doc: Document, max_size: int) -> List[Chunk]:
    """Split a document with the strategy matching its file type.

    Args:
        doc: The document to split.
        max_size: Maximum number of characters per chunk.

    Returns:
        A list of chunks covering the whole document, in order.
    """
    if doc.file_path.endswith(".py"):
        return chunk_python(doc, max_size)
    return chunk_markdown(doc, max_size)
