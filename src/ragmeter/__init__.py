"""ragmeter: test any RAG system. Retrieval metrics first; answer metrics and the judge come next."""
from ragmeter.retrieval import (
    evaluate,
    first_relevant_rank,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

__version__ = "0.1.0"

__all__ = [
    "evaluate",
    "first_relevant_rank",
    "hit_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank_at_k",
]
