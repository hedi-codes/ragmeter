# ragmeter

Test any RAG system: retrieval metrics, an LLM judge you can check against your own labels, synthetic test questions, and a CI gate that fails a pull request when scores drop.

```bash
pip install "git+https://github.com/hedi-codes/ragmeter@v0.4.0"
```

Not on PyPI. No required dependencies. Python 3.10 or later. The LLM parts call a local model through Ollama, or any function you pass in.

## Retrieval metrics

Give each function the ranked ids your search returned and the ids that are correct.

```python
from ragmeter import evaluate, ndcg_at_k

ndcg_at_k(["x", "x", "cors"], {"cors"}, k=5)   # 0.5: the right page is at rank 3

evaluate([(retrieved, relevant), ...], k=5)
# {"hit_rate": ..., "mrr": ..., "precision": ..., "recall": ..., "ndcg": ..., "n": ...}
```

| Metric | Question it answers | Order matters? |
|---|---|---|
| hit rate | Did any correct result make the top k? | No |
| MRR | How high is the first correct result? | Yes, first one only |
| precision | How much of the top k is correct? | No |
| recall | How many of the correct ids did we find? | No |
| nDCG | Are all the correct results near the top? | Yes, all of them |

Repeated ids (several chunks from one page): precision counts every slot; the others count an id once.

## Answer judge (LLM-as-judge)

Two binary criteria, each with its own prompt. The judge writes its check first, then a last line `VERDICT: pass` or `VERDICT: fail`. Two checks run before the LLM, as plain code: a bare "I don't know" is faithful (no claims) and not relevant (no answer), and for faithfulness, any line in a ``` code block that is not written out in a source fails the answer (`unsupported_code_lines`).

| Criterion | Question it answers | Sees the sources? |
|---|---|---|
| faithfulness | Is every claim in the answer supported by the sources? | Yes |
| relevance | Does the answer address the question that was asked? | No |

```python
from ragmeter import judge, ollama_llm

llm = ollama_llm("qwen2.5:7b")          # or any function: prompt string -> reply string
judge("faithfulness", question, answer, llm, contexts=[chunk1, chunk2])
# {"verdict": "fail", "critique": "Port 8000 is not in the sources.", "raw": "..."}
```

## Judge agreement

A judge is only useful if it agrees with you. Label examples yourself, then compare.

```python
from ragmeter import agreement

agreement(my_labels, judge_labels)
# {"n": 30, "agreement": 0.87, "tpr": 0.9, "tnr": 0.8, "tp": ..., "fn": ..., "tn": ..., "fp": ..., "disagree": [3, 17, ...]}
```

TPR: of the answers you passed, how many the judge passed. TNR: of the answers you failed, how many the judge failed. Report both, because a judge that passes everything gets high raw agreement when most answers are good.

## Judge results on docs-rag

50 answers from docs-rag, a RAG app over the FastAPI docs (25 questions, each answered with vector search and with hybrid + rerank, by llama3.1:8b), labeled pass/fail by hand. The judge was tuned on 20 dev examples, then frozen and run once on 30 held-out test examples.

| Judge: qwen2.5:7b + code check | n | Agreement | TPR | TNR |
|---|---|---|---|---|
| Faithfulness, dev (tuned on these) | 20 | 90% | 90% | 90% |
| **Faithfulness, test (held out)** | 30 | **77%** | 76% | 78% |
| Relevance, test | 30 | 77% | 77% | n/a, no failing labels |

The honest number is the test row. The drop from 90% to 77% is what tuning on 20 examples costs.

What the judge still gets wrong (7 test misses):
- Hedged answers: sentences like "the sources don't say whether X" are marked unsupported (3).
- Too literal: a claim that directly follows from a source is marked unsupported (2).
- Misses a subtle unsupported inference (2).
- Relevance drifts into completeness: "does not give specific details" counts as a fail.

Limits: 50 labels is small. Hamel Husain suggests about 100 per failure mode, so treat these numbers as rough. The prompt history and the score of each version are in `src/ragmeter/llm_judge.py`.

## Synthetic test questions

Writing test questions by hand is slow. `ragmeter` can draft them: an LLM reads one passage and writes a question that the passage answers, so the passage's document is the expected answer.

```python
from ragmeter import QUESTION_SCHEMA, ollama_llm, passages_from_folder, plan_questions, write_question

passages = passages_from_folder("docs/")        # or your own chunks: [{"doc_id", "heading", "text"}]
plan = plan_questions(passages, n=40, seed=42)  # 1 passage per document, style x persona spread evenly
llm = ollama_llm("qwen2.5:7b", format=QUESTION_SCHEMA)
rows = [write_question(item, llm) for item in plan]
# {"question": ..., "quote": ..., "doc_id": ..., "style": "paraphrase", "overlap": 0.4, "problems": []}
```

- **Dimensions, not luck.** Each question gets one style (paraphrase, keyword, detail) and one persona (beginner, experienced). Code assigns them evenly; the LLM only writes the words.
- **Checks by code.** `quote_not_in_passage`: the sentence that should answer the question is not in the passage. `mentions_source`: says "the passage" or "the document". `copies_passage`: 6 or more words in a row copied from the passage.
- **`overlap`**: the share of the question's words that appear in the passage. Generated questions tend to score higher than real ones, which makes them easier for keyword search.

Review every question before you use it. The checks catch known mistakes, not all of them. Questions come from one passage each (single-hop), so they cannot test questions whose answer needs two pages.

### Results on docs-rag

40 questions on 40 FastAPI docs pages, written by qwen2.5:7b (about 2 seconds each), then reviewed by hand.

| Review decision | Questions |
|---|---|
| Used as written | 0 |
| Kept after a rewrite | 28 |
| Dropped | 12 |

- The checks flagged 8 questions, and all 8 needed a rewrite or a drop. The other 32 were not flagged, and all 32 needed work too. A flag is a reliable warning, but no flag does not mean the question is good.
- Use the generator for drafts. It picks the pages and the facts to ask about, and a person writes the final question.

## Reports and the CI gate

Save each eval run as a results file, then compare two runs.

```python
from ragmeter import make_results, save_results, score_runs

systems = {"Hybrid + rerank": score_runs(runs, k=5, questions=question_texts)}
save_results(make_results(systems, k=5, label="my-rag"), "eval/results.json")
```

```bash
ragmeter report eval/results.json --html report.html
ragmeter compare main.json eval/results.json --max-drop 0.05 \
    --systems "Hybrid + rerank" --metrics hit_rate,mrr --html report.html
```

- `compare` exits with 1 if a gated score fell by more than `--max-drop` (0.05 = 5 points), else 0.
- Gate a few headline scores. The rest are still shown, as diagnostics.
- The HTML report is one file with no JavaScript. It lists every question with its top k results, and puts the questions that changed first: newly missed, newly found, moved down, moved up.
- A hit rate change is also shown in questions. Over n questions, one question moves the hit rate by 1/n, so with 30 questions a drop of 0.033 is one question.

### GitHub Action

Commit your results file. On each pull request, the action compares it with the same file on the base branch, writes a summary on the run page, and uploads the HTML report as an artifact.

```yaml
on: pull_request
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
      - uses: hedi-codes/ragmeter@v0.4.0
        with:
          results: eval/results.json
          systems: Hybrid + rerank
          metrics: hit_rate,mrr
          max-drop: "0.05"
```

| Input | Default | Meaning |
|---|---|---|
| `results` | required | Results file in this branch |
| `baseline` | empty | A baseline file. If empty, read `results` from `baseline-ref` |
| `baseline-ref` | the PR base branch | Where the baseline comes from |
| `max-drop` | `0.05` | Largest allowed drop |
| `metrics`, `systems` | all | What is gated |

If the base branch has no results file yet, the run passes with a note. The action does not run your RAG system; you run the eval and commit the results. A real example: [docs-rag](https://github.com/hedi-codes/docs-rag).

## Develop

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
