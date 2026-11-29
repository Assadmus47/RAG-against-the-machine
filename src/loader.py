from .models import Document
from pathlib import Path
from typing import List

def load_documents(raw_dir: str) -> List[Document]:
    """Load every Python and Markdown file found under a directory.

    Files that cannot be read or decoded as UTF-8 are skipped.

    Args:
        raw_dir: Root directory of the corpus (e.g. "data/raw").

    Returns:
        A list of Document objects, one per readable file.
    """
    result: List[Document] = []
    
    for ext in ("*.py", "*.md"):
        for file_path in Path(raw_dir).rglob(ext):
            try:
                content = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            result.append(Document(file_path=str(file_path), content=content))
        
    return result
