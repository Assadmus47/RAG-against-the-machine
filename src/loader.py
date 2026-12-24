from .models import Document
from pathlib import Path
from typing import List

EXCLUDED_TOP_DIRS = {"tests", "benchmarks", "examples", "tools"}


def load_documents(raw_dir: str) -> List[Document]:
    """Load every Python and Markdown file found under a directory.

    Files under the top-level tests/ and benchmarks/ directories are
    skipped: they exercise the code but do not document it.

    Args:
        raw_dir: Root directory of the corpus (e.g. "data/raw").

    Returns:
        A list of Document objects, one per readable file.
    """
    result: List[Document] = []

    for ext in ("*.py", "*.md", "*.txt"):
        for file_path in Path(raw_dir).rglob(ext):
            parts = file_path.relative_to(raw_dir).parts
            if len(parts) > 2 and parts[1] in EXCLUDED_TOP_DIRS:
                continue
            try:
                content = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            result.append(Document(file_path=str(file_path), content=content))

    return result
