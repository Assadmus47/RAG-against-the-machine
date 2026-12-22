"""Retrieval evaluation: recall@k with an IoU overlap rule."""

from typing import List
from .models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Compute the intersection over union of two character ranges.

    Args:
        a: First source.
        b: Second source.

    Returns:
        The IoU in [0, 1]; 0.0 if the files differ or the ranges are empty.
    """
    if a.file_path != b.file_path:
        return 0.0
    s1, e1 = a.first_character_index, a.last_character_index
    s2, e2 = b.first_character_index, b.last_character_index
    intersection = max(0, min(e1, e2) - max(s1, s2))
    union = (e1 - s1) + (e2 - s2) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


IOU_THRESHOLD = 0.05


def question_recall(
    gold: List[MinimalSource], retrieved: List[MinimalSource], k: int
) -> float:
    """Compute the share of gold sources found in the top-k results.

    Args:
        gold: The correct sources for the question.
        retrieved: The sources returned by the system, best first.
        k: Number of top results to consider.

    Returns:
        The recall in [0, 1]; 1.0 if the question has no gold source.
    """
    if not gold:
        return 1.0
    top = retrieved[:k]
    found = 0
    for g in gold:
        if any(iou(g, r) >= IOU_THRESHOLD for r in top):
            found += 1
    return found / len(gold)


def dataset_recall(
    results: StudentSearchResults, gold: RagDataset, k: int
) -> float:
    """Compute the mean recall@k over all questions of a dataset.

    Args:
        results: The search results produced by search_dataset.
        gold: The ground-truth dataset (AnsweredQuestions).
        k: Number of top results to consider.

    Returns:
        The mean recall@k over the questions found in both files.
    """
    gold_by_id = {
        q.question_id: q.sources
        for q in gold.rag_questions
        if isinstance(q, AnsweredQuestion)
    }
    scores: List[float] = []
    for r in results.search_results:
        if r.question_id in gold_by_id:
            gold_sources = gold_by_id[r.question_id]
            retrieved = r.retrieved_sources
            scores.append(question_recall(gold_sources, retrieved, k))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)
