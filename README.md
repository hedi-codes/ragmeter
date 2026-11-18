# ragmeter

Test any RAG system. Work in progress.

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

## Develop

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
