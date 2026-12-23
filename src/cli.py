"""Command-line interface of the RAG system, exposed with Python Fire."""

import pickle
from pathlib import Path
from typing import List, Dict
from pydantic import ValidationError

from tqdm import tqdm

from .chunker import chunk_document
from .index import BM25Index
from .loader import load_documents
from .models import (
    Chunk,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .evaluate import dataset_recall
from .generator import Generator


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

        try:
            index.save(index_path)
        except OSError:
            print(f"Error: cannot write index to {index_path}")
            return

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

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results",
        index_path: str = "data/processed/index.pkl",
    ) -> None:
        """Search every question of a dataset and save the results.

        Args:
            dataset_path: JSON file containing the questions (RagDataset).
            k: Number of sources to retrieve per question.
            save_directory: Directory where the results file is written.
            index_path: Path of the index built by the index command.
        """
        if not isinstance(k, int) or k <= 0:
            print("Error: k must be a positive integer")
            return
        try:
            text = Path(dataset_path).read_text(encoding="utf-8")
            dataset = RagDataset.model_validate_json(text)
        except OSError:
            print(f"Error: cannot read {dataset_path}")
            return
        except ValidationError:
            print(f"Error: {dataset_path} is not a valid dataset")
            return
        try:
            index = BM25Index.load(index_path)
        except FileNotFoundError:
            print(f"Error: {index_path} not found. Run 'index' first.")
            return
        except (OSError, ValueError, EOFError, pickle.UnpicklingError):
            print(f"Error: {index_path} is not a valid index")
            return

        all_results: List[MinimalSearchResults] = []
        for q in tqdm(dataset.rag_questions, desc="Searching"):
            sources = [
                MinimalSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                )
                for chunk, _ in index.search(q.question, k)
            ]
            all_results.append(
                MinimalSearchResults(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=sources,
                )
            )

        output = StudentSearchResults(search_results=all_results, k=k)
        out_path = Path(save_directory) / Path(dataset_path).name
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(output.model_dump_json(indent=2))
        except (OSError, UnicodeDecodeError):
            print(f"Error: cannot write {out_path}")
            return
        print(f"Saved student_search_results to {out_path}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Print recall@k of search results against a ground-truth dataset.

        Args:
            student_search_results_path: File written by search_dataset.
            dataset_path: Ground-truth dataset (AnsweredQuestions).
        """
        try:
            results = StudentSearchResults.model_validate_json(
                Path(student_search_results_path).read_text(encoding="utf-8")
            )
            gold = RagDataset.model_validate_json(
                Path(dataset_path).read_text(encoding="utf-8")
            )
        except OSError as e:
            print(f"Error: cannot read file ({e.filename})")
            return
        except UnicodeDecodeError:
            print("Error: a file is not valid UTF-8 text")
            return
        except ValidationError:
            print("Error: invalid search results or dataset file")
            return
        for k in (1, 3, 5, 10):
            if k <= results.k:
                recall = dataset_recall(results, gold, k)
                print(f"Recall@{k}: {recall:.3f}")

    def answer(
        self,
        query: str,
        k: int = 5,
        index_path: str = "data/processed/index.pkl",
    ) -> None:
        """Answer a single question using the retrieved context.

        Args:
            query: The question to answer.
            k: Number of chunks given to the model as context.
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
        chunks = [chunk for chunk, _ in index.search(query, k)]
        print(Generator().answer(query, chunks))

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        limit: int = 0,
    ) -> None:
        """Generate an answer for every question of a search results file.

        Args:
            student_search_results_path: File written by search_dataset.
            save_directory: Directory where the answers file is written.
            limit: If positive, only answer the first `limit` questions.
        """
        try:
            results = StudentSearchResults.model_validate_json(
                Path(student_search_results_path).read_text(encoding="utf-8")
            )
        except (OSError, UnicodeDecodeError):
            print(f"Error: cannot read {student_search_results_path}")
            return
        except ValidationError:
            print(f"Error: {student_search_results_path} is not valid")
            return
        questions = results.search_results
        if isinstance(limit, int) and limit > 0:
            questions = questions[:limit]
        print(f"Loaded {len(questions)} questions")

        generator = Generator()
        cache: Dict[str, str] = {}
        answers: List[MinimalAnswer] = []
        for r in tqdm(questions, desc="Answering"):
            try:
                chunks = [
                    source_to_chunk(s, cache) for s in r.retrieved_sources
                ]
            except (OSError, UnicodeDecodeError):
                chunks = []
            answers.append(
                MinimalAnswer(
                    question_id=r.question_id,
                    question=r.question,
                    retrieved_sources=r.retrieved_sources,
                    answer=generator.answer(r.question, chunks),
                )
            )

        output = StudentSearchResultsAndAnswer(
            search_results=answers, k=results.k
        )
        out_name = Path(student_search_results_path).name
        out_path = Path(save_directory) / out_name
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(output.model_dump_json(indent=2))
        except OSError:
            print(f"Error: cannot write {out_path}")
            return
        print(f"Saved student_search_results_and_answer to {out_path}")


def source_to_chunk(source: MinimalSource, cache: Dict[str, str]) -> Chunk:
    """Rebuild a chunk by reading the text a source points to.

    Args:
        source: The source location (file and character range).
        cache: File contents already read, keyed by path; updated in place.

    Returns:
        A chunk holding the source location and its text.
    """
    if source.file_path not in cache:
        cache[source.file_path] = Path(source.file_path).read_text(
            encoding="utf-8"
        )

    content = cache[source.file_path]
    start = source.first_character_index
    end = source.last_character_index

    return Chunk(
        file_path=source.file_path,
        first_character_index=start,
        last_character_index=end,
        text=content[start:end],
    )
