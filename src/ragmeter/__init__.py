"""ragmeter: test any RAG system. Retrieval metrics, an LLM judge for answers, judge agreement,
synthetic test questions, and reports that compare two runs."""
from ragmeter.agreement import agreement
from ragmeter.llm_judge import (
    build_judge_prompt,
    judge,
    ollama_llm,
    parse_verdict,
    unsupported_code_lines,
)
from ragmeter.report import (
    compare,
    html_report,
    load_results,
    make_results,
    markdown_summary,
    save_results,
    score_runs,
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
from ragmeter.synthetic import (
    QUESTION_SCHEMA,
    build_question_prompt,
    check_question,
    generate_questions,
    longest_copied_run,
    parse_question,
    passages_from_folder,
    plan_questions,
    word_overlap,
    write_question,
)

__version__ = "0.4.0"

__all__ = [
    "QUESTION_SCHEMA",
    "agreement",
    "build_judge_prompt",
    "build_question_prompt",
    "check_question",
    "compare",
    "evaluate",
    "first_relevant_rank",
    "generate_questions",
    "hit_at_k",
    "html_report",
    "judge",
    "load_results",
    "longest_copied_run",
    "make_results",
    "markdown_summary",
    "ndcg_at_k",
    "ollama_llm",
    "parse_question",
    "parse_verdict",
    "passages_from_folder",
    "plan_questions",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank_at_k",
    "save_results",
    "score_runs",
    "unsupported_code_lines",
    "word_overlap",
    "write_question",
]
