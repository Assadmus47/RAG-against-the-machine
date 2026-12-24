"""BM25 lexical index over document chunks."""

import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from .models import Chunk
from .tokenizer import tokenize


class BM25Index:
    """A BM25 index that ranks chunks by relevance to a query.

    Attributes:
        chunks: The indexed chunks.
        term_freqs: Word counts of each chunk (same order as chunks).
        doc_freq: Number of chunks containing each word.
        doc_lens: Length of each chunk, in tokens.
        avg_len: Average chunk length, in tokens.
        k1: Term frequency saturation parameter.
        b: Length normalization parameter.
    """

    def __init__(self, k1: float = 2.0, b: float = 0.75) -> None:
        """Create an empty index.

        Args:
            k1: Term frequency saturation parameter.
            b: Length normalization parameter.
        """
        self.chunks: List[Chunk] = []
        self.term_freqs: List[Counter[str]] = []
        self.doc_freq: Dict[str, int] = {}
        self.doc_lens: List[int] = []
        self.avg_len: float = 0.0
        self.k1 = k1
        self.b = b

    def build(self, chunks: List[Chunk]) -> None:
        """Compute all BM25 statistics for a list of chunks.

        Args:
            chunks: The chunks to index.
        """
        self.chunks = chunks
        self.term_freqs = [
            Counter(self._extra_tokens(c) + tokenize(c.text)) for c in chunks
        ]

        doc_freq: Counter[str] = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        self.doc_freq = dict(doc_freq)

        self.doc_lens = [sum(tf.values()) for tf in self.term_freqs]
        if self.doc_lens:
            self.avg_len = sum(self.doc_lens) / len(self.doc_lens)

    def _score(self, query_tokens: List[str], i: int) -> float:
        """Compute the BM25 score of one chunk for a query.

        Args:
            query_tokens: The tokenized query.
            i: Index of the chunk in self.chunks.

        Returns:
            The BM25 score; 0.0 if no query token appears in the chunk.
        """
        score = 0.0
        n = len(self.chunks)
        for word in query_tokens:
            tf = self.term_freqs[i][word]
            if tf == 0:
                continue
            df = self.doc_freq.get(word, 0)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
            norm = 1 - self.b + self.b * self.doc_lens[i] / self.avg_len
            score += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return score

    def search(self, query: str, k: int) -> List[Tuple[Chunk, float]]:
        """Return the k chunks that best match a query.

        Args:
            query: The search query.
            k: Number of results to return.

        Returns:
            (chunk, score) pairs sorted by decreasing BM25 score.
        """
        tokens = tokenize(query)
        scores = [self._score(tokens, i) for i in range(len(self.chunks))]
        order = sorted(
            range(len(self.chunks)), key=lambda i: scores[i], reverse=True
        )
        return [(self.chunks[i], scores[i]) for i in order[:max(k, 0)]]

    def save(self, path: str) -> None:
        """Write the index to a file.

        Args:
            path: Destination file path.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "BM25Index":
        """Read an index previously written by save.

        Args:
            path: Path of the saved index.

        Returns:
            The loaded index.

        Raises:
            ValueError: If the file does not contain a BM25Index.
        """
        with open(path, "rb") as f:
            index = pickle.load(f)
        if not isinstance(index, BM25Index):
            raise ValueError(f"{path} does not contain a BM25Index")
        return index

    @staticmethod
    def _extra_tokens(chunk: Chunk) -> List[str]:
        """Return extra tokens describing where a chunk comes from.

        Python chunks get the words of their full path; other chunks get
        no extra tokens.

        Args:
            chunk: The chunk to describe.

        Returns:
            The extra tokens to index with the chunk text.
        """
        if chunk.file_path.endswith(".py"):
            return tokenize(chunk.file_path)
        return []
