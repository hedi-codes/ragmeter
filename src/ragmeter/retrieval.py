"""Retrieval metrics for one question, plus a helper to average them.

Every metric takes the same inputs:
    retrieved: the ranked list your search returned (ids, best first), for example page paths.
    relevant:  the ids that count as correct for this question (your labels).
    k:         how many results to look at.

Repeated ids: with page labels, several chunks can come from the same page.
    precision_at_k counts every slot (each chunk takes up room in the prompt).
    The other metrics count an id only the first time it appears.
"""
import math
from collections.abc import Iterable, Sequence


def _check(relevant: Iterable[str], k: int) -> set[str]:
    relevant = set(relevant)
    if not relevant:
        raise ValueError("relevant is empty: every question needs at least 1 label")
    if k < 1:
        raise ValueError(f"k must be 1 or more, got {k}")
    return relevant


def _first_hits(retrieved: Sequence[str], relevant: set[str], k: int) -> list[int]:
    """Ranks (1-based, within the top k) where a relevant id appears for the first time."""
    seen, ranks = set(), []
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant and item not in seen:
            seen.add(item)
            ranks.append(rank)
    return ranks


def first_relevant_rank(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> int | None:
    """Rank of the first relevant result in the top k, or None for a miss."""
    ranks = _first_hits(retrieved, _check(relevant, k), k)
    return ranks[0] if ranks else None


def hit_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if at least 1 relevant id is in the top k, else 0.0. The mean over questions is the hit rate."""
    return 0.0 if first_relevant_rank(retrieved, relevant, k) is None else 1.0


def reciprocal_rank_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1 / rank of the first relevant result, or 0.0 for a miss. The mean over questions is MRR."""
    rank = first_relevant_rank(retrieved, relevant, k)
    return 0.0 if rank is None else 1 / rank


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Share of the k slots that hold a relevant id. Repeats count. Fewer than k results still divide by k."""
    relevant = _check(relevant, k)
    return sum(item in relevant for item in retrieved[:k]) / k


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Share of the relevant ids that appear in the top k."""
    relevant = _check(relevant, k)
    return len(_first_hits(retrieved, relevant, k)) / len(relevant)


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Normalized DCG with binary relevance (1 = relevant, 0 = not).

    DCG  = sum of 1 / log2(rank + 1) over the first appearance of each relevant id.
    IDCG = the same sum if all relevant ids sat at the top: ranks 1 .. min(k, number of relevant ids).
    NDCG = DCG / IDCG, from 0.0 (nothing relevant in the top k) to 1.0 (perfect order).
    """
    relevant = _check(relevant, k)
    dcg = sum(1 / math.log2(rank + 1) for rank in _first_hits(retrieved, relevant, k))
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / idcg


METRICS = {
    "hit_rate": hit_at_k,
    "mrr": reciprocal_rank_at_k,
    "precision": precision_at_k,
    "recall": recall_at_k,
    "ndcg": ndcg_at_k,
}


def evaluate(runs: Iterable[tuple[Sequence[str], Iterable[str]]], k: int) -> dict[str, float]:
    """Average every metric over many questions.

    runs: one (retrieved, relevant) pair per question.
    Returns {"hit_rate": ..., "mrr": ..., "precision": ..., "recall": ..., "ndcg": ..., "n": ...}.
    """
    runs = list(runs)
    if not runs:
        raise ValueError("runs is empty")
    scores = {
        name: sum(fn(retrieved, relevant, k) for retrieved, relevant in runs) / len(runs)
        for name, fn in METRICS.items()
    }
    scores["n"] = len(runs)
    return scores
