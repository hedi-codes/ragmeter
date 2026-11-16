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

## Develop

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
