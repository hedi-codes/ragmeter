"""ragmeter: test any RAG system. Retrieval metrics, an LLM judge for answers, and judge agreement."""
from ragmeter.agreement import agreement
from ragmeter.llm_judge import (
    build_judge_prompt,
    judge,
    ollama_llm,
    parse_verdict,
    unsupported_code_lines,
)
from ragmeter.retrieval import (
    evaluate,
    first_relevant_rank,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

__version__ = "0.2.0"

__all__ = [
    "agreement",
    "build_judge_prompt",
    "evaluate",
    "first_relevant_rank",
    "hit_at_k",
    "judge",
    "ndcg_at_k",
    "ollama_llm",
    "parse_verdict",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank_at_k",
    "unsupported_code_lines",
]
