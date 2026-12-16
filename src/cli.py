"""Command-line interface of the RAG system, exposed with Python Fire."""

from typing import List

from tqdm import tqdm

from .chunker import chunk_document
from .index import BM25Index
from .loader import load_documents
from .models import Chunk


class RagCLI:
    """Commands of the RAG pipeline."""

    def index(
        self,
        max_chunk_size: int = 2000,
        raw_dir: str = "data/raw",
        index_path: str = "data/processed/index.pkl",
    ) -> None:
        """Build the BM25 index from the raw corpus and save it.

        Args:
            max_chunk_size: Maximum number of characters per chunk.
            raw_dir: Directory containing the corpus.
            index_path: Where to write the index.
        """
        if not isinstance(max_chunk_size, int) or not (
            1 <= max_chunk_size <= 2000
        ):
            print("Error: max_chunk_size must be an integer in [1, 2000]")
            return
        docs = load_documents(raw_dir)
        if not docs:
            print(f"Error: no .py or .md file found in {raw_dir}")
            return
        chunks: List[Chunk] = []
        for doc in tqdm(docs, desc="Chunking"):
            chunks.extend(chunk_document(doc, max_chunk_size))
        index = BM25Index()
        index.build(chunks)
        index.save(index_path)
        print(f"Indexed {len(docs)} files into {len(chunks)} chunks")
    
    def search(
        self,
        query: str,
        k: int = 5,
        index_path: str = "data/processed/index.pkl",
    ) -> None:
        """Print the top-k sources for a single query.

        Args:
            query: The question to search for.
            k: Number of sources to return.
            index_path: Path of the index built by the index command.
        """
        if not isinstance(query, str) or not query.strip():
            print("Error: query must be a non-empty string")
            return
        if not isinstance(k, int) or k <= 0:
            print("Error: k must be a positive integer")
            return
        try:
            index = BM25Index.load(index_path)
        except FileNotFoundError:
            print(f"Error: {index_path} not found. Run 'index' first.")
            return
        except (OSError, ValueError, EOFError, pickle.UnpicklingError):
            print(f"Error: {index_path} is not a valid index")
            return
        for chunk, score in index.search(query, k):
            print(
                f"{score:6.2f}  {chunk.file_path} "
                f"[{chunk.first_character_index}:"
                f"{chunk.last_character_index}]"
            )
